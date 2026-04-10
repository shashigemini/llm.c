
make PRECISION=FP32 GPU_COMPUTE_CAPABILITY=50 train_gpt2cu

# NOTE: change the following to match your system
binary_path="/home/mpiuser/llm.c/train_gpt2cu"
repo_path="/home/mpiuser/llm.c"
dest_path="/home/mpiuser/"
out_dir="/home/mpiuser/llm.c/dev/data/fineweb/log_gpt2_124M_multi"
train_data_path='/home/mpiuser/llm.c/fineweb100B/fineweb_train_*.bin'
val_data_path='/home/mpiuser/llm.c/fineweb100B/fineweb_val_*.bin'
# You can find these names either in `/etc/hosts`` file or in the terminal (user@host:~$).
host1="192.168.1.1"  # master and worker node
host2="192.168.1.2"  # worker node

# In case the file system is shared this is a no-op.
# Otherwise, we need to copy the binary to all nodes.
rsync -avz $repo_path $USER@$host2:$dest_path

# Use this for NCCL debugging if you run into issues
export NCCL_DEBUG=WARN
# export NCCL_DEBUG_SUBSYS=ALL
export CUDA_VISIBLE_DEVICES=0

# Optimization flags
# export NCCL_NET_GDR_LEVEL=2  # use GPUDirect RDMA - allows for direct memory access between GPUs across different nodes by bypassing the CPU
# export NCCL_IB_DISABLE=0  # use InfiniBand if available

# NOTE: change the following environment variables to match your system - or comment them out if you don't need them
export NCCL_SOCKET_IFNAME=enp0s31f6
export OMPI_MCA_btl_tcp_if_include=enp0s31f6
# export NCCL_P2P_LEVEL=PXB

nohup mpirun -np 2 -hostfile scripts/multi_node/hosts.txt \
    -x NCCL_DEBUG=WARN \
    -x NCCL_SOCKET_IFNAME=$NCCL_SOCKET_IFNAME \
    -x FI_PROVIDER=tcp \
    -x FI_TCP_IFACE=$NCCL_SOCKET_IFNAME \
    -x CUDA_VISIBLE_DEVICES=0 \
    $binary_path \
    -i "$train_data_path" \
    -j "$val_data_path" \
    -o $out_dir \
    -v 1 -s 1 -lg 1 -g 64 \
    -h 1 -hm 100 \
    -b 4 -t 1024 \
    -d 2097152 \
    -r 2 \
    -z 1 \
    -c 0.1 \
    -l 0.0006 \
    -q 0.1 \
    -u 700 \
    -n 4 \
    -y 1 \
    -e d6 \
    -pi mpi > /home/mpiuser/llm.c/dev/data/fineweb/log_gpt2_124M_multi/output.log 2>&1 &


