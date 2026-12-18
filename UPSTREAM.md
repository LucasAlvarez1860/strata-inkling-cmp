# Upstream Attribution

`strata-inkling-cmp` is a specialized CUDA fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT License).

- **Upstream repository:** https://github.com/Niko1221/Strata
- **Upstream base commit SHA:** `209be8e612f987e3f1ccb76f74e2dd16368106eb` (`2026-12-05`, *"Merge Control 0.1.75.2 and the 0.1.75.1 engine update into main"*)
- **Inherited components:** Strata core engine, `strata-inkling` architecture, `server.py`, quant codecs, and TurboQuant KV formats.
- **Fork-specific modifications:** See [PATCHES.md](PATCHES.md).

## Verification Status Separation
- **Compiled (CI & local):** `strata_inkling_cuda` builds for `sm_75` with both `-DSTRATA_CMP_DP2A=ON` and `-DSTRATA_CMP_DP2A=OFF` (reference).
- **Software-tested:** `tests/dp2a/run.sh` (PTX/SASS inspection + 22.7M exhaustive/random inputs).
- **Hardware-tested (NVIDIA CMP 30HX 6 GB, PCIe Gen2 x4, Linux Debian):** `strata-inkling` with `Inkling-2-Mini-chimachima-kaiPTQ-Q1_0_XS.gguf`, `--kv tq3`, `--kv-offload off`, `110,848` context, needle-in-a-haystack + math, and `tests/dp2a/run.sh --bench`.
- **Reproduced by third parties:** Not yet.
