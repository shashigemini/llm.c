#!/bin/bash
set -e

# NOTE: change the following to match your system
binary_path="/home/mpiuser/llm.c/train_gpt2cu"
repo_path="/home/mpiuser/llm.c"
dest_path="/home/mpiuser/"
out_dir="/home/mpiuser/llm.c/dev/data/fineweb/log_gpt2_124M_multi"
train_data_path='/home/mpiuser/llm.c/fineweb100B/fineweb_train_*.bin'
val_data_path='/home/mpiuser/llm.c/fineweb100B/fineweb_val_*.bin'

# Build locally first
make OPENMPI_DIR=/opt/openmpi PRECISION=FP32 train_gpt2cu

# Sync source code to all worker nodes and rebuild
# We remove the stale binary first so a failed build doesn't leave an old incompatible one running
for host in "192.168.1.4" "192.168.1.7" "192.168.1.8"; do
    echo "Syncing and compiling on $host..."
    rsync -avz --exclude 'train_gpt2cu' --exclude 'build' --exclude 'dev' $repo_path $USER@$host:$dest_path
    ssh -o StrictHostKeyChecking=no $USER@$host \
        "export PATH=\$PATH:/usr/local/cuda/bin && cd $repo_path && rm -f train_gpt2cu && make OPENMPI_DIR=/opt/openmpi PRECISION=FP32 train_gpt2cu"
done

# Use this for NCCL/RCCL debugging if you run into issues
export NCCL_DEBUG=WARN
# export NCCL_DEBUG_SUBSYS=ALL
export HIP_VISIBLE_DEVICES=0

# NOTE: change the following environment variables to match your system
export NCCL_SOCKET_IFNAME=eth0
export OMPI_MCA_btl_tcp_if_include=eth0
# APU workarounds: disable P2P and SHM transports
export NCCL_P2P_DISABLE=1
export NCCL_SHM_DISABLE=1
export NCCL_NET_GDR_LEVEL=0
export NCCL_DMABUF_ENABLE=0

mkdir -p $out_dir

# -np 4 total ranks across all 4 hosts (1 GPU each)
# -d total_batch_size must equal B * T * num_processes = 4 * 1024 * 4 = 16384
# --prtemca prte_hetero_nodes 1: required because node .4 reports a NON-SYMMETRIC hwloc
#   topology signature; without this PRRTE segfaults trying to merge it with the symmetric
#   sigs from .3/.7/.8 during 4-node startup.
# --bind-to none / --map-by :OVERSUBSCRIBE: skip topology-based binding to keep the
#   hetero-nodes path on the simple slot-allocation branch.
# --mca oob_tcp_if_include eth0: pin the OOB control plane to ethernet (Bug 6).
mpirun --prefix /opt/openmpi -np 4 -hostfile scripts/multi_node/hosts.txt \
    --prtemca prte_hetero_nodes 1 \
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
    -x CUDA_VISIBLE_DEVICES=0 \
    -x NCCL_P2P_DISABLE=1 \
    -x NCCL_SHM_DISABLE=1 \
    -x NCCL_NET_GDR_LEVEL=0 \
    -x NCCL_DMABUF_ENABLE=0 \
    $binary_path \
    -i "$train_data_path" \
    -j "$val_data_path" \
    -o $out_dir \
    -v 250 -s 250 -lg 1 -g 64 \
    -h 1 -hm 100 \
    -b 4 -t 1024 \
    -d 65536 \
    -r 2 \
    -z 1 \
    -c 0.1 \
    -l 0.0006 \
    -q 0.1 \
    -u 700 \
    -n 16 \
    -y 1 \
    -e d6 \
    -pn 4 \
    -pm mpi 2>&1 | tee -a "$out_dir/training_script.log"
