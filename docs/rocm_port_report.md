# ROCm/HIP Porting Report for llm.c

This report describes the changes made in the `rocm-hip-port-perl` branch to successfully port the `llm.c` project from NVIDIA/CUDA to AMD/ROCm. The porting effort was split between an automated pass using `hipify-perl` and a series of manual adjustments to handle AMD-specific architecture differences, build configurations, and unsupported API features.

## 1. Automated Changes (`hipify-perl`)

The `hipify-perl` tool was run across the `.cu` and `.cuh` files to perform the baseline translation of NVIDIA APIs to their AMD HIP counterparts. 
These changes were highly mechanical and bulk-replaced:
*   **CUDA Runtime APIs**: Translated functions like `cudaMalloc`, `cudaMemcpy`, `cudaFree`, `cudaDeviceSynchronize` to `hipMalloc`, `hipMemcpy`, `hipFree`, and `hipDeviceSynchronize`.
*   **cuBLAS to hipBLAS**: Translated library calls like `cublasSgemm` to `hipblasSgemm` and `cublasLtMatmul` to `hipblasLtMatmul`.
*   **CUDA Types**: Changed types like `cudaStream_t` to `hipStream_t` and `cudaEvent_t` to `hipEvent_t`.
*   **Macros**: Transformed macros like `__CUDACC__` to `__HIPCC__`.

## 2. Manual C++/HIP Code Changes

While `hipify-perl` handled the 1-to-1 API mappings, it could not address architectural differences or unsupported inline PTX instructions. The following changes were implemented manually:

### A. Wavefront Size Adaptation (64-thread vs 32-thread)
AMD GPUs (like the target `gfx1150`) typically use a 64-thread wavefront, whereas NVIDIA uses a 32-thread warp. Hardcoded 32-bit lane masks were updated to 64-bit masks.
*   **Files Modified**: `llmc/cuda_utils.cuh`, `llmc/matmul.cuh`
*   **Change**: Modified the mask in `__shfl_xor_sync` and `__shfl_down_sync` from `0xFFFFFFFF` to `0xFFFFFFFFFFFFFFFFULL`.

### B. Removal of Unsupported Cache Streaming Hints
NVIDIA's PTX intrinsic cache hints for streaming (`__ldcs` for load cache-streaming, `__stcs` for store cache-streaming) do not have direct 1-to-1 HIP equivalents in this context and caused compilation failures.
*   **Files Modified**: `train_gpt2_fp32.cu`, `llmc/layernorm.cuh`, `llmc/attention.cuh`, `llmc/fused_classifier.cuh`, `llmc/cuda_utils.cuh`, `llmc/cuda_common.h`
*   **Change**: Stripped out `__ldcs` and `__stcs` wrappers, replacing them with standard array dereferences (e.g. `out[idx] = inp1[idx]`).

### C. Profiler and Instrumentation Replacements (NVTX to ROCTX)
The NVIDIA Tools Extension (NVTX) is not available on ROCm, so it was swapped for AMD's ROC-tracer (ROCTX).
*   **Files Modified**: `llmc/cuda_common.h`, `train_gpt2.cu`, `llmc/zero.cuh`
*   **Change**: 
    *   Replaced `#include <nvtx3/...>` with `#include <roctracer/roctx.h>`.
    *   Replaced `nvtxRangePush` / `nvtxRangePop` with `roctxRangePush` / `roctxRangePop`.
    *   Replaced `hipProfilerStart` / `hipProfilerStop` with `roctxRangePush` / `roctxRangePop`.
    *   Removed `nvtxNameCudaStreamA` and `nvtxNameCudaEventA` entirely as they have no direct ROCtx equivalents.

### D. NVML Stubbing
NVIDIA Management Library (NVML) is used to query GPU metrics but isn't available under ROCm.
*   **Files Modified**: `llmc/mfu.h`
*   **Change**: Forced `#define USE_NVML 0` and removed the `<nvml.h>` include to stub out NVML features.

### E. Type and API Fixes
Some types and API argument setups required manual fixes.
*   **bfloat16**: Changed `__float2bfloat16_rn` to `__float2bfloat16`, and corrected `hip_bfloat16` to `__hip_bfloat16` (`llmc/cuda_utils.cuh`).
*   **RCCL Setup**: Manually updated `#include <nccl.h>` to `#include <rccl/rccl.h>` (`llmc/zero.cuh`).
*   **hipBLASLt**: Commented out the `HIPBLASLT_MATMUL_DESC_SCALE_TYPE` attribute setter, because in `hipBLASLt` the scale type is controlled purely by the compute type (`llmc/matmul.cuh`).
*   **Events**: Fixed `hipEventCreate(..., hipEventDisableTiming)` to properly use `hipEventCreateWithFlags` (`llmc/zero.cuh`).
*   **Architecture Macros**: Changed `__CUDA_ARCH__` checks to check for `__HIP_DEVICE_COMPILE__` and specific AMD architectures like `__gfx908__`, `__gfx90a__`, `__gfx940__` (`llmc/cuda_common.h`).

## 3. Manual Build System Changes (`Makefile`)

The `Makefile` was heavily rewritten manually because `hipify-perl` does not process build scripts.
*   **Compiler Switch**: Replaced `nvcc` with AMD's `amdclang++` located at `/opt/rocm/bin/amdclang++`.
*   **Compiler Flags**: 
    *   Removed `nvcc` specific flags like `--use_fast_math` and `--generate-code`.
    *   Added HIP flags: `-x hip`, `--offload-arch=gfx1150`, and `-D__HIP_PLATFORM_AMD__`.
*   **Linking**: Replaced `-lcublas -lcublasLt` with AMD's library stack: `-lamdhip64 -lhipblas -lhipblaslt -lrocblas -lroctx64 -lroctracer64`.
*   **Multi-GPU/RCCL**: Updated the detection logic to search for `librccl.so` instead of `nccl`, linking `-lrccl` when found.
*   **cuDNN Drop**: Explicitly removed cuDNN targets/support since it is not used on ROCm here.

## 4. Miscellaneous Script/Arg Fixes

*   **Argument Parsing**: In `train_gpt2.cu`, changed the initialization method flag mapping from `-pi` to `-pm` to fix a conflict/bug in parameter loading.
