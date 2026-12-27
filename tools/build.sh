#!/usr/bin/env bash
# Build the pinned source in a fresh directory, without changing its Git checkout.
set -euo pipefail
export PATH="/usr/local/cuda/bin:$PATH"
recipe=$(cd "$(dirname "$0")/.." && pwd)
rev=9b2de976480a5f4feae3499ff2af390f2bf6d5c9
checkout=${1:-"$HOME/.cache/neutrino-2/pascal-$rev"}
out=${2:-"$HOME/.cache/neutrino-2/native"}
test "$(git -C "$checkout" rev-parse HEAD)" = "$rev"
mkdir -p "$out"
out=$(cd "$out" && pwd)
work=$(mktemp -d "$out/source.XXXXXX")
git -C "$checkout" archive "$rev" | tar -C "$work" -xf -
cd "$work"
for patch in "$recipe"/patches/*.patch; do git apply "$patch"; done
mkdir -p build
cp "$recipe/engine/batch.h" "$recipe/engine/packed_draft.h" "$recipe/engine/thinking_guard.h" \
    "$recipe/engine/prefix_plan.h" src/
for fragment in grouped batch projections experts dense pipeline slim draft \
                precise full16 shared tensor flash reduce reverse skinny blend sum_conv sink; do
    cat "$recipe/kernels/$fragment.cuh" >> src/n2_kernels.cu
done
# Use NVRTC with the upstream rounding rules. Assemble *only* for Blackwell GB10.
python3 -B - "${MAXREG:-0}" <<'PY'
import sys
from pathlib import Path
import struct
# The mixed-precision kernel needs all 16 centroids to be exactly FP16.
# Abort on an incompatible upstream table instead of rounding its weights.
table = Path("src/n2_kernels.cu").read_text().split("float c_NF4[16] = {", 1)[1].split("}", 1)[0]
values = [float(item.strip().rstrip("f")) for item in table.split(",") if item.strip()]
if len(values) != 16 or any(struct.unpack("<e", struct.pack("<e", x))[0] != x for x in values):
    raise SystemExit("unexpected NF4 table")
# Check both halves of the symmetric codebook against the PRMT literals.
import re
source = Path("src/n2_kernels.cu").read_text()
literals = re.findall(r"n2_pick_bytes\(0x([0-9a-f]{8})u,0x([0-9a-f]{8})u,", source)
lo, sign, hi = [struct.pack("<II", int(a, 16), int(b, 16)) for a, b in literals]
negative = b"".join(struct.pack("<e", v) for v in reversed(values[:8]))
if (values[8:] != [-v for v in reversed(values[:8])]
        or lo != negative[::2] or hi != negative[1::2] or sign != bytes([128])*8):
    raise SystemExit("NF4 byte lookup does not match the engine")
src = Path("tools/build.py")
code = src.read_text()
assert code.count('b"--gpu-architecture=compute_61"') == 1
assert code.count('"-arch=sm_61"') == 1
src.write_text(code.replace("compute_61", "compute_121").replace("sm_61", "sm_121"))
sys.path.insert(0, "tools")
from build import compile_cuda_kernels
compile_cuda_kernels(Path("src/n2_kernels.cu"), Path("build/gb10.ptx"),
                     Path("build/gb10.cubin"), maxreg=int(sys.argv[1]))
PY
# Avoid turning a multi-megabyte binary into millions of C++ literals.
cat > build/embedded_kernels.h <<'HEADER'
#pragma once
#include <cstddef>
extern "C" const unsigned char g_n2_cubin[];
extern "C" const size_t g_n2_cubin_len;
HEADER
cat > build/image.S <<'ASM'
.section .rodata
.balign 16
.global g_n2_cubin
g_n2_cubin:
.incbin "build/gb10.cubin"
.Lend:
.balign 8
.global g_n2_cubin_len
g_n2_cubin_len:
.quad .Lend - g_n2_cubin
.section .note.GNU-stack,"",%progbits
ASM
g++ -c build/image.S -o build/image.o
compile() {
    # Match the ARM host arithmetic of the unmodified upstream Linux build.
    g++ -std=c++20 -O2 -pthread -Isrc -Ibuild \
        "src/$1.cpp" build/image.o -ldl -o "build/$2"
}
compile test_parity test_parity &
testpid=$!
compile main neutrino2
wait "$testpid"
for exe in neutrino2 test_parity; do
    install -m755 "build/$exe" "$out/$exe"
done
# Diagnostics are optional and only built in the native checkout. The server
# image needs no model files at build time. Keep outputs outside the recipe.
if [[ ${N2_PROBES:-0} == 1 ]]; then
    for name in measure_prefill measure_step measure_gqa check_flash check_logits check_draft check_drift check_reasoning; do
        g++ -std=c++20 -O2 -pthread -Isrc -Ibuild \
            "$recipe/tools/$name.cpp" build/image.o -ldl -o "$out/$name"
    done
    nvcc -O3 -arch=sm_121 "$recipe/tools/compute_limits.cu" -o "$out/compute_limits"
    for name in test_chat_format test_sampler test_copy_draft test_tokenizer; do
        compile "$name" "$name"
        if [[ $name == test_tokenizer ]]; then
            "build/$name" "${MODEL_DIR:-$HOME/.cache/neutrino-2}/tokenizer.json"
        else
            "build/$name"
        fi
    done
fi
cp LICENSE MODEL_LICENSE.md NOTICE "$out/"
"$out/neutrino2" --version
