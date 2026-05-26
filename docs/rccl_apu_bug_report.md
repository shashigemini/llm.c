# RCCL Multi-Node Segfault on AMD APUs (gfx1150/Strix Halo)

## Overview
When attempting to run multi-node distributed training using `llm.c` on AMD Ryzen AI APUs (such as the Ryzen AI 9 365, `gfx1150`), the application consistently crashes with a Segmentation Fault during the first collective communication operation (e.g., `ncclAllReduce`). 

This document serves as a detailed bug report outlining the symptoms, root cause, architectural differences leading to the bug, and why standard workarounds fail.

## Symptoms
- **Single-Node Success**: When running with `nranks=1`, RCCL initializes and the training loop executes successfully.
- **Multi-Node Crash**: When running with `nranks > 1` (even with just 2 nodes), the application segfaults.
- **Crash Location**: The crash occurs at a deterministic memory address offset (`0x43020`) deep within the `librccl.so` network transport kernel, executing through `libamdhip64.so`.
- **Initialization Succeeds**: When running with `NCCL_DEBUG=INFO`, the logs show `ncclCommInitRank ... Init COMPLETE`. The crash happens exactly when the first network sync (`nBytes:16` corresponding to the barrier/buffer sync) is attempted.

### Example Crash Trace
```text
[0] NCCL INFO ncclCommInitRank_impl ... Init COMPLETE
[0] NCCL INFO pre-adjustment threadThreshold:8 nBytes:16 nc:2
Caught signal 11 (Segmentation fault: address not mapped to object at address 0x43020)
==== backtrace ====
 0  /opt/ucx/lib/libucs.so.0(ucs_handle_error)
 1  /opt/rocm-7.2.1/lib/libamdhip64.so.7
 ...
 9  /opt/rocm-7.2.1/lib/librccl.so.1
```

## Root Cause & Architectural Context
RCCL (AMD's port of NCCL) is highly optimized for **Discrete GPUs** (dGPUs) in data-center environments (e.g., MI300X, MI250). On a dGPU, the GPU has dedicated physical VRAM soldered to the board, communicating with the system via a PCIe bus. RCCL relies on hardware features like **GPUDirect RDMA** and **PCIe Peer-to-Peer (P2P)** to move data efficiently, bypassing the CPU by handing Direct Memory Access (DMA) handles directly to the Network Interface Card (NIC).

**APUs (Unified Memory Architecture)** like the Ryzen AI series put the CPU and GPU on the same silicon die, sharing the exact same physical DDR5 System RAM. 
- The ROCm driver exposes this shared memory via a tiny BIOS-configured **VRAM** carve-out (e.g., 512 MiB) and a massive **GTT** pool (the rest of the system RAM).
- Because the memory is physically unified, APUs **do not support** standard PCIe memory registration or IPC (Inter-Process Communication) memory handles in the way RCCL expects.

### The Specific Bug (RCCL 2.27.7)
When RCCL prepares to send data over the network, it calls HIP runtime functions (like `hipIpcGetMemHandle`) to prepare the memory for the NIC. On an APU, the ROCm driver correctly responds that PCIe memory handles are unsupported for unified system memory (internally logging `hipIpcGetMemHandle failed : invalid argument`).

Instead of gracefully falling back to a standard CPU-based network transfer, RCCL's fallback network code fails to handle the error properly. It receives an empty/null memory handle from the driver and attempts to use it anyway. Accessing this null pointer (offset by `0x43020` for a struct member) causes the Linux kernel to instantly kill the process with a Segmentation Fault.

**Reference**: This exact behavior was initially tracked publicly by AMD in `ROCm/rccl` Issue [#1454](https://github.com/ROCm/rccl/issues/1454) ("RCCL is completely broken in most configurations"). 

> [!WARNING]
> **Issue Status Update**: Although Issue #1454 was marked as "closed" on GitHub on January 22, 2026, it was not actually fixed. It was closed because AMD **migrated** it to their internal systems meta-tracker: **`ROCm/rocm-systems` Issue [#2779](https://github.com/ROCm/rocm-systems/issues/2779)**. 
> 
> As verified via the GitHub API, Issue #2779 remains in an `"open"` state. The bug is still under active investigation by AMD, and no fix has been compiled into the stable ROCm release trains (including the `ROCm 7.2.1` builds currently deployed).
## Failed Workarounds
Attempting to force RCCL to use CPU-only networking via environment variables does not prevent the crash, indicating the bug is deeply embedded in the transport initialization code regardless of configuration.

The following standard variables were tested and **failed to resolve the crash**:
- `NCCL_P2P_DISABLE=1` (Disables Peer-to-Peer)
- `NCCL_SHM_DISABLE=1` (Disables Shared Memory transports)
- `NCCL_NET_GDR_LEVEL=0` (Disables GPU-Direct RDMA)
- `NCCL_DMABUF_ENABLE=0` (Disables DMA buffer sharing)
- `NCCL_CUMEM_ENABLE=0` (Disables Virtual Memory Management APIs)

Additionally, forcing all model allocations to `hipMallocManaged` (Unified Memory) to free up the 512 MiB VRAM for RCCL's internal buffers did not prevent the crash.

## Proposed Solutions

Since RCCL 2.27.7 is fundamentally incompatible with multi-node training on this APU architecture, there are two primary paths forward:

### 1. The MPI Fallback Route (Recommended for Stability)
Remove RCCL from the codebase for multi-node setups and replace all `ncclAllReduce` and `ncclAllGather` calls with standard `MPI_Allreduce` and `MPI_Allgather`. 
- **Mechanism**: Copy gradients from GPU to CPU -> use MPI to sync over Ethernet -> copy synced gradients back to GPU.
- **Pros**: Guaranteed to work across any network and hardware topology.
- **Cons**: Significant performance penalty due to GPU<->CPU memory staging and lack of GPU-direct network transfers.

### 2. The Bleeding-Edge Route (Nightly Builds)
Wait for or install bleeding-edge nightly builds of the ROCm/RCCL stack from AMD's internal development branches (e.g., "TheRock" or "rocm-systems").
- **Pros**: Maintains high performance and requires zero code changes to `llm.c`.
- **Cons**: Nightly builds can introduce other system instabilities, and there is no guarantee the APU networking edge cases have been fully patched yet.
