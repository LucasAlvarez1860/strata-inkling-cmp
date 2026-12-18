# Changelog

## v0.1.0-cmp30hx (2026-12-18)
- Added dedicated expert-aligned `NB=4/3/2/1` prefill kernel (`itq_moe_gemv_prefill4_kernel`) for `kaiPTQ Q1_0_XS` (+19.5% PP on CMP 30HX, 0-diff).
- Verified `--kv tq3` (`110,848` tokens 100% in 6 GB VRAM) with needle-in-a-haystack and math tests.
- Added reproducible benchmark script (`benchmarks/bench_cmp30hx.py`) and clean fork documentation.
