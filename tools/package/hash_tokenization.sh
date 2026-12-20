#!/bin/sh
set -eu
if [ "$#" -lt 2 ]; then
    echo "Usage: $0 OUT_DIR MODEL.gguf [MODEL.gguf ...]" >&2
    exit 2
fi
lib=$1/lib
shift
base=$(cd "$(dirname "$0")" && pwd)
src="$base/../../vendor/llama-cpp-sys-2/llama.cpp"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

c++ -O2 -std=c++17 -I"$src/include" -I"$src/ggml/include" \
    "$base/tokenization.cpp" "$lib/libllama.a" "$lib/libggml.a" \
    "$lib/libggml-metal.a" "$lib/libggml-cpu.a" "$lib/libggml-base.a" \
    -framework Metal -framework MetalKit -framework Foundation -framework Accelerate \
    -o "$tmp/dump"

for model do
    "$tmp/dump" "$model" > "$tmp/tokens"
    digest=$(shasum -a 256 < "$tmp/tokens")
    printf '%s  %s\n' "${digest%% *}" "$model"
done
