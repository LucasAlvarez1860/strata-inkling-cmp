# Fork-Specific Patches (NVIDIA CMP 30HX / TU116)

All file paths below are relative to the repository root and verified on disk:

1. **`STRATA_CMP_DP2A=1` (`prmt.b32 + dp2a` emulation for throttled hardware `__dp4a`)**
   - `engine/src/inkling2/cuda/CMakeLists.txt` (`option(STRATA_CMP_DP2A ...)`)
   - `engine/src/inkling2/cuda/itq_kernels.cu` (`itq_dp4a`)
   - `engine/src/inkling2/cuda/ink_cuda.cuh` (`ink_dp4a`)
   - `engine/src/inkling2/cuda/ink_kernels.cuh` (tiled INT8 DP2A GEMM for dense `Q8_ROW` projections)
   - `engine/src/inkling2/cuda/ink_moe_cuda.cuh` & `engine/src/inkling2/cuda/ink_runner.cuh`
   - Verified bit-identical against hardware `__dp4a` and CPU reference by `tests/dp2a/run.sh`.

2. **Dedicated expert-aligned `NB=4/3/2/1` prefill kernel (`engine/src/inkling2/cuda/itq_kernels.cu`)**
   - Adds `itq_moe_build_groups4_kernel` and `itq_moe_gemv_prefill4_kernel` to group up to 4 consecutive sorted rows per expert without crossing expert boundaries, leaving Decode (`itq_moe_gemv_all_kernel`) untouched (0-diff, +19% PP on CMP 30HX).

3. **TurboQuant 3-bit KV (`--kv tq3`) + FWHT rotation (`engine/src/inkling2/cuda/ink_attn.cuh`)**
   - Enables `110,848` tokens 100% in 6 GB VRAM (`--kv-offload off --chunk 128 --vram-reserve-mib 128`) with verified needle-in-a-haystack and reasoning accuracy on CMP 30HX.
