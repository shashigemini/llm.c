#!/bin/bash
# Two-node ROCm-only training (192.168.1.3 + 192.168.1.4, both gfx1150 APUs).
#
# Differences from run_gpt2_124M_mpi.sh:
#   - Only the two ROCm nodes; no CUDA hosts → drop heterogeneous workarounds.
#   - PRECISION=FP32 + `-pm mpi`: per docs/heterogeneous_distributed_training.md
#     this is the only validated working configuration on these gfx1150 APUs.
#     We tried `-pm tcp` with NO_USE_MPI=1+BF16 to get RCCL gradient sync, but
#     RCCL crashes on the first collective (it misdetects gfx1150 as gfx9 — see
#     "GFX9 cheap fence is OFF" in NCCL_DEBUG=INFO output) — known RCCL/gfx11
#     compatibility issue, separate from MPI plumbing.
#     Net effect: gradient sync is CPU-staged MPI_Allreduce; grad_accum=4
#     amortizes the cost.
#   - Larger micro-batch and grad accumulation since gfx1150 APUs share system
#     RAM (effectively 16+ GB usable, vs the 4 GB Quadro M1200 cap on .7/.8).
#   - Drop `--prtemca prte_hetero_nodes 1` and topology overrides — the two
#     ROCm nodes report symmetric hwloc signatures.
set -e

binary_path="/home/mpiuser/llm.c/train_gpt2cu"
repo_path="/home/mpiuser/llm.c"
dest_path="/home/mpiuser/"
out_dir="/home/mpiuser/llm.c/dev/data/fineweb/log_gpt2_124M_rocm"
train_data_path='/home/mpiuser/llm.c/fineweb100B/fineweb_train_*.bin'
val_data_path='/home/mpiuser/llm.c/fineweb100B/fineweb_val_*.bin'
hostfile="/tmp/hosts_rocm.txt"

# Build a 2-host hostfile on the fly (avoids editing the shared hosts.txt).
cat > "$hostfile" <<EOF
192.168.1.3 slots=1
192.168.1.4 slots=1
EOF

# Build locally (rank-0 node, .3) — BF16 for max throughput.
make OPENMPI_DIR=/opt/openmpi PRECISION=FP32 train_gpt2cu

# Sync + remote rebuild on .4 only.
for host in "192.168.1.4"; do
    echo "Syncing and compiling on $host..."
    rsync -avz --exclude 'train_gpt2cu' --exclude 'build' --exclude 'dev' \
        $repo_path $USER@$host:$dest_path
    ssh -o StrictHostKeyChecking=no $USER@$host \
        "cd $repo_path && rm -f train_gpt2cu && make OPENMPI_DIR=/opt/openmpi PRECISION=FP32 train_gpt2cu"
done

export NCCL_DEBUG=WARN
export HIP_VISIBLE_DEVICES=0
export NCCL_SOCKET_IFNAME=eth0
export OMPI_MCA_btl_tcp_if_include=eth0
# APU workarounds: P2P/SHM transports don't work on gfx1150 integrated GPUs.
export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=1
export NCCL_NET_GDR_LEVEL=0
export NCCL_DMABUF_ENABLE=0

mkdir -p "$out_dir"

# -b 8 * -t 1024 * np 2 = 16384 tokens/optimizer-step base.
# -d 65536 → grad_accum_steps = 65536 / 16384 = 4 → 4 RCCL allreduces per step
# instead of 1 per micro-step, amortizing the slow LAN sync.
mpirun --prefix /opt/openmpi -np 2 -hostfile "$hostfile" \
    --bind-to none \
    --map-by :OVERSUBSCRIBE \
    --mca oob_tcp_if_include eth0 \
    -x OMPI_MCA_btl_tcp_eager_limit=131072 \
    -x OMPI_MCA_btl_tcp_sndbuf=4194304 \
    -x OMPI_MCA_btl_tcp_rcvbuf=4194304 \
    -x NCCL_DEBUG=WARN \
    -x NCCL_SOCKET_IFNAME=$NCCL_SOCKET_IFNAME \
    -x OMPI_MCA_btl_tcp_if_include=$NCCL_SOCKET_IFNAME \
    -x UCX_NET_DEVICES=$NCCL_SOCKET_IFNAME \
    -x HIP_VISIBLE_DEVICES=0 \
    -x NCCL_P2P_DISABLE=1 \
    -x NCCL_SHM_DISABLE=1 \
    -x NCCL_NET_GDR_LEVEL=0 \
    -x NCCL_DMABUF_ENABLE=0 \
    $binary_path \
    -i "$train_data_path" \
    -j "$val_data_path" \
    -o "$out_dir" \
    -v 250 -s 250 -lg 1 -g 64 \
    -h 1 -hm 100 \
    -b 8 -t 1024 \
    -d 65536 \
    -r 1 \
    -z 1 \
    -c 0.1 \
    -l 0.0006 \
    -q 0.1 \
    -u 700 \
    -n 4 \
    -y 0 \
    -e d6 \
    -pn 2 \
    -pg 1 \
    -pm mpi 2>&1 | tee -a "$out_dir/training_script.log"
