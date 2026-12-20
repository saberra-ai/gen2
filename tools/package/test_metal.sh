#!/bin/sh
set -eu
out=${1:?Pass the Apple sys crate OUT_DIR containing build/gen2-metal-device.m and lib}
base=$(cd "$(dirname "$0")" && pwd)
ggml="$base/../../vendor/llama-cpp-sys-2/llama.cpp/ggml"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cc -std=gnu11 -fblocks -DGGML_METAL_EMBED_LIBRARY -UNDEBUG \
    -I"$out/build" -I"$ggml/src" -I"$ggml/src/ggml-metal" -I"$ggml/include" \
    -c "$base/metal-startup.m" -o "$tmp/check.o"
c++ "$tmp/check.o" -L"$out/lib" -lggml -lggml-metal -lggml-cpu -lggml-base \
    -framework Metal -framework MetalKit -framework Foundation -framework Accelerate \
    -o "$tmp/check"
"$tmp/check"
