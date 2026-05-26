# Heterogeneous Distributed Training: AMD ROCm + Nvidia CUDA

## Overview

This document describes the architecture, known bugs, and solutions discovered while
integrating Nvidia CUDA nodes (`192.168.1.7`, `192.168.1.8`) into an existing AMD ROCm
cluster (`192.168.1.3`, `192.168.1.4`) for distributed `llm.c` training. The goal was
a single `mpirun` job spanning all four nodes using CPU-staged `MPI_Allreduce` for
cross-vendor gradient synchronisation.

### Cluster Topology

| IP | Hostname | GPU | Stack |
|----|----------|-----|-------|
| 192.168.1.3 | node3-ROCM | AMD Radeon (gfx1150) | ROCm 7.2.1 / RCCL |
| 192.168.1.4 | node4-ROCM | AMD Radeon (gfx1150) | ROCm 7.2.1 / RCCL |
| 192.168.1.7 | nodeg-precision-5520 | Nvidia Quadro M1200 | CUDA / NCCL |
| 192.168.1.8 | nodeh-precision-5520 | Nvidia Quadro M1200 | CUDA / NCCL |

All nodes share `/opt/openmpi` (OpenMPI 5.0.10) and `/opt/ucx` (UCX 1.15.0) built from
source.

---

## Bugs Found and Fixed

### Bug 1 — Missing shebang and premature `make` call

**File:** `scripts/multi_node/run_gpt2_124M_mpi.sh`

**Symptom:** Running the script without `bash` explicitly would parse it with `/bin/sh`,
causing unexpected behaviour. More critically, the bare `make` command appeared on line 2
*before* any shell variables (`$repo_path`, `$USER`, etc.) were defined, so the first
build always used default Make variables.

**Fix:**
```diff
+#!/bin/bash
+set -e
+
+# NOTE: change the following to match your system
+binary_path="/home/mpiuser/llm.c/train_gpt2cu"
+repo_path="/home/mpiuser/llm.c"
+...
+
+# Build locally first
 make OPENMPI_DIR=/opt/openmpi PRECISION=FP32 train_gpt2cu
-
-binary_path="..."
-repo_path="..."
```

---

### Bug 2 — `ncclCommInitRank` called unconditionally in MPI mode *(primary crash)*

**File:** `llmc/zero.cuh`, function `multi_gpu_config_init`

**Symptom:** The assertion `total_batch_size % tokens_per_fwdbwd == 0` failing on all
nodes, followed by a signal-6 (Abort). The assertion appears unrelated to batch size but
is actually triggered because `num_processes` is never correctly populated — the process
crashes earlier during NCCL/RCCL communicator setup.

**Root cause:** Even when `-pm mpi` is passed, the original code called
`ncclGetUniqueId()` on rank 0 and broadcast the result to all ranks via MPI, then called
`ncclCommInitRank()` on every rank. On a heterogeneous cluster:

1. Rank 0 (AMD node) calls `ncclGetUniqueId()` → generates an **RCCL**-format 128-byte
   opaque blob.
2. The blob is broadcast to CUDA nodes via `MPI_Bcast`.
3. CUDA nodes call `ncclCommInitRank()` using the RCCL blob → **NCCL cannot parse it** →
   crash/abort.

RCCL and NCCL are binary-incompatible collective runtimes. They cannot share a
communicator across nodes, regardless of protocol.

**Fix:** When `USE_MPI` is defined and the init method is `"mpi"`, skip all NCCL/RCCL
communicator setup entirely. All gradient collectives are already routed through
`MPI_Allreduce` in the `#ifdef USE_MPI` branch of `multi_gpu_async_reduce_gradient` and
do not touch `nccl_comm`.

```diff
-    if (result.process_rank == 0) {
-        ncclCheck(ncclGetUniqueId(&nccl_id));
-    }
-    mpiCheck(MPI_Bcast(&nccl_id, sizeof(nccl_id), MPI_BYTE, 0, MPI_COMM_WORLD));
+    // In pure-MPI mode, skip NCCL/RCCL entirely.
+    // Cross-vendor (NCCL vs RCCL) communicators are binary-incompatible and crash
+    // on heterogeneous clusters. All collectives go through MPI_Allreduce.
+    result.nccl_comm = nullptr;
```

```diff
-    ncclCheck(ncclCommDestroy(config->nccl_comm));
+    if (config->nccl_comm != nullptr) {
+        ncclCheck(ncclCommDestroy(config->nccl_comm));
+    }
```

> [!IMPORTANT]
> The `nccl_stream`, `compute_nccl_sync` event, and `unified_buffer` are still
> allocated because they are used for GPU-side synchronisation points even in MPI mode.
> Only the `nccl_comm` communicator object itself is omitted.

---

### Bug 3 — Stale incompatible binary left on remote nodes after failed builds

**Files:** Remote `/home/mpiuser/llm.c/train_gpt2cu` on nodes `.7`, `.8`

**Symptom:** `mpirun` launched a binary compiled for 2 processes on nodes that expected 4,
or vice versa. Because rsync excluded `train_gpt2cu` and earlier builds had failed, the
binary from April 13 (a single-node test build) remained in place.

**Fix:** Add `rm -f train_gpt2cu` before each remote `make` in the sync loop:

```bash
ssh $USER@$host \
    "export PATH=\$PATH:/usr/local/cuda/bin \
     && cd $repo_path \
     && rm -f train_gpt2cu \
     && make OPENMPI_DIR=/opt/openmpi PRECISION=FP32 train_gpt2cu"
```

---

### Bug 4 — Missing HIP→CUDA API bridge in shared headers

**Files:** `llmc/cuda_common.h`, `llmc/cublas_common.h`, `llmc/global_norm.cuh`

**Symptom:** CUDA-node compilation failed with errors such as:
```
fatal error: hip/hip_runtime_api.h: No such file or directory
fatal error: hipblas/hipblas.h: No such file or directory
error: identifier "hipMemset" is undefined
error: identifier "roctxRangePush" is undefined
error: identifier "hipDataType" is undefined
```

**Root cause:** The ROCm port of `llm.c` hardcoded HIP headers and HIP/RCCL API names
throughout the shared `llmc/` headers. The `cuda_common.h` abstraction layer existed but
was incomplete — it defined `hipMalloc`, `hipFree`, `hipMemcpy`, etc., but was missing
roughly 20 additional symbols used in `global_norm.cuh`, `matmul.cuh`, `layernorm.cuh`,
and `zero.cuh`.

**Symbols added to the `#else` (CUDA) branch of `cuda_common.h`:**
| HIP symbol | CUDA equivalent |
|------------|-----------------|
| `hipMemset` | `cudaMemset` |
| `hipMemsetAsync` | `cudaMemsetAsync` |
| `hipMemGetInfo` | `cudaMemGetInfo` |
| `hipFuncAttributeMaxDynamicSharedMemorySize` | `cudaFuncAttributeMaxDynamicSharedMemorySize` |
| `hipFuncSetAttribute` | `cudaFuncSetAttribute` |
| `hipStreamWaitEvent` | `cudaStreamWaitEvent` |
| `hipDataType` | `cudaDataType` |
| `roctxRangePush` | `nvtxRangePush` |
| `roctxRangePop` | `nvtxRangePop` |
| `hipHostMalloc` | `cudaMallocHost` *(note: not `cudaHostMalloc`)* |
| All `HIPBLAS_*` / `hipblas*` / `HIP_R_*` symbols | `CUBLAS_*` / `cublas*` / `CUDA_R_*` |

**`cublas_common.h` fix** — conditional header inclusion:
```c
#if defined(__HIP_PLATFORM_AMD__)
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#else
#include <cublas_v2.h>
#include <cublasLt.h>
#endif
```

**`global_norm.cuh` fix:**
```diff
-#include <hip/hip_runtime_api.h>
+#include "cuda_common.h"
```

---

### Bug 5 — Mismatched `prted` daemon binary on CUDA nodes
**Status:** ✅ Fixed

**Symptom:** `mpirun -np 4` with all four nodes caused a segfault in `mpirun` itself
(exit code 139) before any application code runs.

**Diagnosis:** The `prted` daemon (OpenMPI's runtime process) had a different checksum on
node `.8` compared to `.7`, and both were different from the ROCm nodes. Furthermore,
conflicting system `apt` OpenMPI 4.1.2 packages were causing `PATH` shadowing.

**Fix:**
1.  **Purge system MPI**: `sudo apt-get remove --purge openmpi-* libopenmpi-*` on `.7` and `.8`.
2.  **Clean Rebuild**: Rebuilt UCX 1.15.0 and OpenMPI 5.0.10 from source on both CUDA nodes
    using identical flags (`--with-cuda=/usr/local/cuda-11.8 --with-ucx=/opt/ucx`).
3.  **Result**: Nodes `.7` and `.8` now have identical `prted` binaries and pass 2-node tests.

---

### Bug 6 — Control Plane Network Interface Confusion

**Status:** ✅ Fixed

**Symptom:** `mpirun` between CUDA nodes would hang indefinitely after Bug 5 was fixed.

**Diagnosis:** Node `.8` has a secondary IP (`192.168.1.200`) on a WiFi interface.
While `-mca btl_tcp_if_include eth0` forces the data plane to Ethernet, the OpenMPI **OOB
(Out-Of-Band)** control plane was still trying to use all available interfaces, causing
communication timeouts between `prted` instances.

**Fix:** Added `--mca oob_tcp_if_include eth0` to the `mpirun` launch parameters to force the
entire stack (Control + Data) onto the Ethernet network.

---

### Bug 7 — GLIBC Mismatch in Heterogeneous Cluster

**Status:** ⚠️ Known Limitation

**Symptom:** Syncing the `prted` binary from the ROCm reference node (`.3`) to the CUDA
nodes (`.7`, `.8`) results in the following error:
```
/opt/openmpi/bin/prted: /lib/x86_64-linux-gnu/libc.so.6: version `GLIBC_2.38' not found
```

**Diagnosis:** The cluster has mixed OS versions:
- **node3/4-ROCM**: Ubuntu 24.04 (GLIBC 2.39)
- **node7/8-CUDA**: Ubuntu 22.04 (GLIBC 2.35)

OpenMPI's runtime daemon (`prted`) is dynamically linked against GLIBC. Binaries compiled
on Ubuntu 24.04 cannot run on 22.04. This prevents the "binary harmonization" approach
originally suggested in Bug 5 for complex heterogeneous setups.

**Fix:** Each OS-tier in the cluster must have its own compatible OpenMPI build. To ensure
wire-protocol compatibility, all nodes must use the **exact same OpenMPI version (5.0.10)**
and consistent major configure flags (especially PMIx and libevent versions).

---

### Bug 8 — 4-Node Segfault from NON-SYMMETRIC HWLOC Topology on Node .4
**Status:** ✅ Fixed

**Symptom:** While the cluster booted cleanly in pairs (2×ROCm, 2×CUDA, even 1×ROCm+1×CUDA),
launching all four nodes together crashed `mpirun` with `Segmentation fault (core dumped)` /
exit 139 *before* application code ran. Bisection showed the crash also occurred for the
3-node combo `.4 + .7 + .8` (any combo containing `.4` plus both CUDA nodes), but not for
combos that excluded `.4`.

**Diagnosis:** Verbose PRRTE output (`--mca prte_base_verbose 5 --mca plm_base_verbose 5`)
revealed that during daemon launch:
- `.7` and `.8` reported a clean topology signature: `Package:1 [NUMANode] L3Cache:1 L2Cache:4 L1dCache:1 Core:1 PU:2:x86_64:le`
- `.4` reported `NON-SYMMETRIC[1]:x86_64:le`

PRRTE's topology aggregator in OpenMPI 5.0.10 does not safely tolerate one node returning a
NON-SYMMETRIC signature while peers return symmetric ones — collation segfaults during the
final daemon-callback merge. Why `.4`'s topology is NON-SYMMETRIC was not investigated
(likely a hwloc quirk specific to its CPU/cache layout or a kernel reporting variation
versus `.3`); the fix below sidesteps the issue without requiring `.4` to be reconfigured.

**Fix:** Tell PRRTE explicitly that the cluster is heterogeneous and skip topology-based
binding. Add to the `mpirun` command:
```bash
--prtemca prte_hetero_nodes 1 \
--bind-to none \
--map-by :OVERSUBSCRIBE \
--mca oob_tcp_if_include eth0
```

`prte_hetero_nodes 1` tells PRRTE to expect non-uniform topologies and not attempt the
symmetric-merge path. `--bind-to none --map-by :OVERSUBSCRIBE` keeps mapping on the simple
slot-allocation branch instead of the topology-aware one. With these flags, 3/3 runs of
`mpirun -np 4 ... hostname` now succeed.

**What was ruled out along the way:**
- UCX cross-vendor handshake (disabling UCX with `--mca pml ob1 --mca btl tcp,self
  --mca pml_ucx_enable 0` did not help — crash happens earlier, in PRRTE/HWLOC).
- PMIx/libevent ABI drift between Ubuntu 22.04 and 24.04 (would not have been
  fixed by a launch-time flag).
- 1×ROCm + 1×CUDA (`.3 + .7`) and `.3 + .4 + .7` both worked → no fundamental
  cross-vendor wire-protocol issue.

---

## Build & Run Reference

### Local build (AMD node, rank 0)
```bash
make OPENMPI_DIR=/opt/openmpi PRECISION=FP32 train_gpt2cu
```

### Remote build (CUDA nodes)
```bash
ssh mpiuser@192.168.1.7 \
    "export PATH=\$PATH:/usr/local/cuda/bin \
     && cd /home/mpiuser/llm.c \
     && rm -f train_gpt2cu \
     && make OPENMPI_DIR=/opt/openmpi PRECISION=FP32 train_gpt2cu"
```

### Running 4-node training (once Bug 5 is resolved)
```bash
bash scripts/multi_node/run_gpt2_124M_mpi.sh
```

The script handles:
1. Local compile
2. rsync + remote compile on all 3 worker nodes
3. `mpirun -np 4` with appropriate NCCL/environment variables

### Key environment variables
```bash
NCCL_SOCKET_IFNAME=eth0          # Force NCCL over Ethernet, not WiFi/loopback
OMPI_MCA_btl_tcp_if_include=eth0 # Same for MPI TCP BTL
CUDA_VISIBLE_DEVICES=0           # CUDA nodes: use GPU 0
HIP_VISIBLE_DEVICES=0            # AMD nodes: use GPU 0
NCCL_P2P_DISABLE=1               # APU workaround: no PCIe P2P
NCCL_SHM_DISABLE=1               # APU workaround: no shared memory transport
```

### Confirmed working subsets

| Configuration | Result |
|---|---|
| 1× AMD, `-pm mpi` | ✅ Works |
| 2× AMD (`.3` + `.4`), `-pm mpi` | ✅ Works |
| 2× CUDA (`.7` + `.8`), `-pm mpi` | ✅ Works (with Bug 6 fix) |
| 1× AMD + 1× CUDA (`.3` + `.7`), `-pm mpi` | ✅ Works |
| 4× all nodes, `-pm mpi` | ✅ Works (with Bug 8 fix) |

---

## Architecture Notes

### Why MPI instead of NCCL/RCCL for cross-vendor training

NCCL (Nvidia) and RCCL (AMD) are **binary-incompatible** collective communication
libraries. They use different wire protocols, different memory handle formats, and
different daemon architectures. There is no supported path for a single communicator
group spanning both NCCL and RCCL processes.

The chosen approach — CPU-staged `MPI_Allreduce` — works as follows:

```
[GPU gradients] → hipMemcpy → [CPU buffer] → MPI_Allreduce → [CPU buffer] → hipMemcpy → [GPU]
```

This eliminates all GPU-direct network dependencies and works over any TCP/IP network
regardless of GPU vendor. The performance cost is one extra round-trip through system RAM
per gradient sync, which is acceptable on a slow-interconnect LAN cluster.

### Precision constraint

Training must use `PRECISION=FP32`. The `MPI_FLOATX` macro is defined as `MPI_FLOAT`
when `ENABLE_FP32` is set. BF16 MPI collective support is not yet implemented.
