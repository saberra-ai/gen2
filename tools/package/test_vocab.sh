#!/bin/sh
set -eu
out=${1:?Pass the macOS sys crate OUT_DIR containing build/gen2-vocab.cpp and lib}
base=$(cd "$(dirname "$0")" && pwd)
src="$base/../../vendor/llama-cpp-sys-2/llama.cpp"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
test -f "$out/build/gen2-vocab.cpp"
test -f "$out/build/gen2-gguf.cpp"
c++ -std=c++17 -UNDEBUG -I"$out/build" -I"$src/ggml/include" \
    "$base/macos-vocab.cpp" -L"$out/lib" -lggml-base \
    -framework Foundation -framework Accelerate -o "$tmp/check"
"$tmp/check"
