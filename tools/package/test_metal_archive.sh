#!/bin/sh
set -eu
out=${1:?Pass the Apple sys crate OUT_DIR containing lib}
model=${2:?Pass LFM3-1.7B-Q4_K_M.gguf}
base=$(cd "$(dirname "$0")" && pwd)
llama="$base/../../vendor/llama-cpp-sys-2/llama.cpp"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

c++ -std=c++17 -UNDEBUG -I"$llama/include" -I"$llama/ggml/include" \
    "$base/metal-archive.cpp" -L"$out/lib" -lllama -lggml -lggml-metal -lggml-cpu -lggml-base \
    -framework Metal -framework MetalKit -framework Foundation -framework Accelerate \
    -o "$tmp/check"

export GEN2_METAL_TRACE=1 GEN2_METAL_CACHE_DIR="$tmp/archive"
unset GEN2_METAL_PREPARE GEN2_PREFETCH_LAYERS LLAMA_GRAPH_REUSE_DISABLE
LLAMA_GRAPH_REUSE_DISABLE=1 "$tmp/check" "$model" >"$tmp/base" 2>"$tmp/plain"
grep -q '^graphs reused 0$' "$tmp/plain"
test ! -e "$tmp/archive"

GEN2_PREFETCH_LAYERS=2 "$base/prepare_metal.sh" "$tmp/archive" "$tmp/check" "$model" \
    >"$tmp/pair" 2>"$tmp/log" || { cat "$tmp/log" >&2; exit 1; }
cat "$tmp/base" "$tmp/base" >"$tmp/expect"
cmp "$tmp/expect" "$tmp/pair"
grep -Eq '^GEN2_METAL prefetch file=0 layers=2 tensors=[1-9]' "$tmp/log"
grep -Eq '^graphs reused [1-9]' "$tmp/log"

set -- "$tmp"/archive/*.metalar
test "$#" -eq 1
test -s "$1"
printf 'invalid archive' >"$1"
GEN2_PREFETCH_LAYERS=0 "$tmp/check" "$model" >"$tmp/recovered" 2>"$tmp/fallback"
cmp "$tmp/base" "$tmp/recovered"
grep -q '^GEN2_METAL prefetch file=0 layers=0 tensors=0$' "$tmp/fallback"
grep -q '^GEN2_METAL pipeline compile ' "$tmp/fallback"
grep -E '^GEN2_METAL (library|prefetch|saved)|^graphs reused' "$tmp/log"
echo "Metal archive, fallback, prefetch and graph reuse passed"
