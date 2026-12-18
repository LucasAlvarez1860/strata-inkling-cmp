# Fork-Specific Patches (NVIDIA CMP 30HX / TU116)

1. **`STRATA_CMP_DP2A=1` (`engine/src/inkling2/cuda/CMakeLists.txt`, `itq_kernels.cu`, `ink_cuda.cuh`)**
   - Replaces hardware `__dp4a` (~0.59 TOPS on CMP 30HX) with bit-identical `prmt.b32 + dp2a` emulation (~10.3 TOPS, ~17.7x faster).
2. **Dedicated expert-aligned `NB=4/3/2/1` prefill kernel (`engine/src/inkling2/cuda/itq_kernels.cu`)**
   - Adds `itq_moe_build_groups4_kernel` and `itq_moe_gemv_prefill4_kernel` to group up to 4 consecutive sorted rows per expert without crossing expert boundaries, leaving Decode (`itq_moe_gemv_all_kernel`) untouched (0-diff, +19.5% PP).
3. **Recommended 6 GB VRAM profile (`--kv tq3 --kv-offload off --chunk 128 --vram-reserve-mib 128`)**
   - Delivers 110,848 tokens 100% in VRAM with verified needle-in-a-haystack and reasoning accuracy.
