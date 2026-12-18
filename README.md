# strata-inkling-cmp

A specialized CUDA fork of [Strata](https://github.com/Niko1221/Strata) tailored for **NVIDIA CMP 30HX (6 GB, Turing TU116, `sm_75`)** running **Inkling-2-Mini (`kaiPTQ Q1_0_XS`)** 100% in VRAM.

## Why this fork?

NVIDIA CMP 30HX mining cards use TU116 silicon without physical Tensor Cores and with hardware INT8 `__dp4a` heavily throttled (~0.59 TOPS vs ~10.3 TOPS via `prmt.b32 + dp2a` emulation). Standard CUDA LLM engines hit severe prefill bottlenecks on this hardware.

This fork focuses specifically on `strata-inkling` for CMP 30HX:
- **`STRATA_CMP_DP2A=1`**: bit-identical `prmt.b32 + dp2a` replacement for hardware `__dp4a` (~17.7× faster on TU116).
- **Dedicated expert-aligned `NB=4/3/2/1` prefill kernel (`itq_moe_gemv_prefill4_kernel`)**: eliminates cross-expert boundary splits during MoE prefill while keeping the Decode kernel untouched (0-diff, zero extra VRAM).
- **TurboQuant 3-bit KV (`--kv tq3`)**: fits **110,848 tokens** 100% in 6 GB VRAM (`--kv-offload off`) with verified needle-in-a-haystack and reasoning accuracy.

## Benchmarks (NVIDIA CMP 30HX 6 GB · PCIe Gen2 x4 · `Inkling-2-Mini-chimachima-kaiPTQ-Q1_0_XS`)

| Configuration | VRAM Context | PP (2K) | PP (8K) | Decode (2K / 8K) |
| --- | --- | --- | --- | --- |
| Baseline (`NB=2`, `q4_0`, chunk 64) | `84,224` | `139.5 tok/s` | `130.5 tok/s` | `41.0 / 39.0 tok/s` |
| **Aligned `NB=4/3/2/1` + `q4_0` + chunk 128** | `83,968` | **`166.7 tok/s`** | **`155.0 tok/s`** | **`41.1 / 39.4 tok/s`** |
| **Aligned `NB=4/3/2/1` + `tq3` + chunk 128** | **`110,848`** | **`165.4 tok/s`** | **`153.0 tok/s`** | **`41.0 / 39.2 tok/s`** |

## Build (Linux · CUDA · `sm_75`)

```bash
cmake -S engine -B engine/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DSTRATA_CMP_DP2A=1
cmake --build engine/build --target strata-inkling -j4
```

## Recommended Run Configuration (`110K` 100% VRAM)

```bash
strata-inkling --serve \
  --native /path/to/Inkling-2-Mini-chimachima-kaiPTQ-Q1_0_XS.gguf \
  --parallel 1 --gpu 0 --gpus 1 \
  --kv tq3 --kv-offload off \
  --max-context 131072 \
  --chunk 128 --vram-reserve-mib 128
```

## Credits & License

Based on [Strata](https://github.com/Niko1221/Strata) (MIT License). See [LICENSE](LICENSE) for details.

