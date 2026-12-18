#!/usr/bin/env bash
# DP2A equivalence + instruction-presence test for sm_75.
#
#   tests/dp2a/run.sh [--compile-only] [--bench]
#
# Levels reported (never conflated):
#   COMPILED      : nvcc produced an sm_75 binary
#   SASS-CHECKED  : cuobjdump shows IDP.2A in the emulation kernel and no IDP.4A
#                   in it, and IDP.4A in the hardware reference kernel
#   RUN-ON-GPU    : numerical equivalence executed on a real GPU (only if one is
#                   visible and --compile-only was not given)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SRC="$HERE/test_dp2a_equiv.cu"
KERNELS="$ROOT/engine/src/inkling2/cuda/itq_kernels.cu"
OUT="${TMPDIR:-/tmp}/test_dp2a_equiv.$$"
COMPILE_ONLY=0
BENCH=""
for a in "$@"; do
    case "$a" in
    --compile-only) COMPILE_ONLY=1 ;;
    --bench) BENCH="--bench" ;;
    *)
        echo "unknown option: $a" >&2
        exit 64
        ;;
    esac
done

NVCC="${NVCC:-$(command -v nvcc || true)}"
CUOBJDUMP="${CUOBJDUMP:-$(command -v cuobjdump || true)}"
[ -n "$NVCC" ] || {
    echo "nvcc not found (set NVCC=...)" >&2
    exit 2
}

# 1. the emulation in the test must match the one in the engine source
extract() { grep -E '^\s*asm\("(prmt|dp2a)' "$1" | sed -E 's/^[[:space:]]+//; s/[[:space:]]+$//' | sort -u; }
if ! diff <(extract "$SRC") <(extract "$KERNELS") >/dev/null; then
    echo "FAIL: inline asm in $SRC differs from $KERNELS (emulation drifted)" >&2
    diff <(extract "$SRC") <(extract "$KERNELS") >&2 || true
    exit 1
fi
echo "OK   emulation asm identical to itq_kernels.cu"

# 2. compile
"$NVCC" -O3 -arch=sm_75 "$SRC" -o "$OUT"
echo "OK   COMPILED for sm_75 ($("$NVCC" --version | tail -n 1))"

# 3. SASS check
if [ -n "$CUOBJDUMP" ]; then
    emu_sass="$("$CUOBJDUMP" -sass -fun k_emu "$OUT")"
    hw_sass="$("$CUOBJDUMP" -sass -fun k_hw "$OUT")"
    n_emu_2a="$(grep -c 'IDP\.2A' <<<"$emu_sass" || true)"
    n_emu_4a="$(grep -c 'IDP\.4A' <<<"$emu_sass" || true)"
    n_hw_4a="$(grep -c 'IDP\.4A' <<<"$hw_sass" || true)"
    echo "SASS k_emu: IDP.2A=$n_emu_2a IDP.4A=$n_emu_4a | k_hw: IDP.4A=$n_hw_4a"
    if [ "$n_emu_2a" -lt 2 ] || [ "$n_emu_4a" -ne 0 ] || [ "$n_hw_4a" -lt 1 ]; then
        echo "FAIL: unexpected SASS (emulation must use IDP.2A only; reference must use IDP.4A)" >&2
        exit 1
    fi
    echo "OK   SASS-CHECKED"
else
    echo "SKIP SASS check (cuobjdump not found; set CUOBJDUMP=...)"
fi

# 4. run on GPU if available
if [ "$COMPILE_ONLY" -eq 1 ]; then
    echo "SKIP RUN-ON-GPU (--compile-only)"
elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    "$OUT" $BENCH
    echo "OK   RUN-ON-GPU"
else
    echo "SKIP RUN-ON-GPU (no GPU visible)"
fi
rm -f "$OUT"
