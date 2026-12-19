#!/usr/bin/env bash
# Use Gen2's pinned submodule. GEN2_BENCH_CUDA=1 selects CUDA.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SYS="$ROOT/vendor/llama-cpp-sys-2"
SRC="$SYS/llama.cpp"
OUT="$ROOT/target/llama-bench"
PIN="$ROOT/benches/results/llama-cpp-pin.txt"

log() { printf '%s\n' "build-llama-bench: $*" >&2; }
die() { log "error: $*"; exit 1; }

[ -e "$SRC/.git" ] || die "initialize vendor/llama-cpp-sys-2/llama.cpp with git submodule update --init"
VER=$(sed -n 's/^version = "\([^"]*\)"/\1/p' "$SYS/Cargo.toml" | head -1)
[ -n "$VER" ] || die "missing native wrapper version"
SHA=$(git -C "$SRC" rev-parse HEAD)
[ "$SHA" = "$(cat "$SYS/native-revision")" ] || die "unexpected llama.cpp revision"
[ -z "$(git -C "$SRC" status --porcelain)" ] || die "native source has local changes"
mkdir -p "$OUT"
log "building $VER at $SHA"

FLAGS=(
    -DCMAKE_BUILD_TYPE=Release
    -DLLAMA_BUILD_COMMIT="$SHA"
    -DGGML_NATIVE=OFF
    -DGGML_OPENMP=ON
    -DBUILD_SHARED_LIBS=OFF
    -DLLAMA_CURL=OFF
    -DLLAMA_BUILD_COMMON=ON
    -DLLAMA_BUILD_TOOLS=ON
    -DLLAMA_BUILD_EXAMPLES=OFF
    -DLLAMA_BUILD_TESTS=OFF
    -DLLAMA_BUILD_SERVER=OFF
    -DLLAMA_BUILD_APP=OFF
)
case "$(uname -s)" in
    Darwin) FLAGS+=(-DGGML_BLAS=OFF -DGGML_METAL=ON) ;;
esac
if [ "${GEN2_BENCH_CUDA:-0}" = "1" ]; then
    FLAGS+=(-DGGML_CUDA=ON -DGGML_CUDA_NCCL=OFF)
fi

log "configuring: ${FLAGS[*]}"
cmake -S "$SRC" -B "$OUT/build" "${FLAGS[@]}" >"$OUT/configure.log" 2>&1 \
    || { tail -40 "$OUT/configure.log" >&2; die "cmake configure failed (see $OUT/configure.log)"; }
log "building llama-bench"
cmake --build "$OUT/build" --target llama-bench --config Release --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}" >"$OUT/build.log" 2>&1 \
    || { tail -40 "$OUT/build.log" >&2; die "cmake build failed (see $OUT/build.log)"; }

BIN="$(find "$OUT/build/bin" -maxdepth 1 -type f -name 'llama-bench*' | head -1)"
[ -n "$BIN" ] || die "llama-bench binary not found under $OUT/build/bin"
cp -f "$BIN" "$OUT/llama-bench"

# 7. What the binary will report as build_commit: read it from the generated
#    build-info.cpp rather than trusting the checkout.
GEN="$(find "$OUT/build" -name build-info.cpp -path '*common*' | head -1)"
BUILD_COMMIT="$(sed -n 's/^char const \* LLAMA_COMMIT = "\(.*\)";/\1/p' "$GEN")"
BUILD_NUMBER="$(sed -n 's/^int LLAMA_BUILD_NUMBER = \(.*\);/\1/p' "$GEN")"
case "$SHA" in
    "$BUILD_COMMIT") ;;
    *) die "compiled build_commit '$BUILD_COMMIT' does not match $SHA" ;;
esac

{
    echo "llama_cpp_sys_2 = $VER"
    echo "llama_cpp_commit = $SHA"
    echo "build_commit = $BUILD_COMMIT"
    echo "build_number = $BUILD_NUMBER"
    echo "source = vendor/llama-cpp-sys-2/llama.cpp"
    echo "cmake_flags = ${FLAGS[*]}"
    echo "built_at = $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} >"$OUT/build-info.txt"

mkdir -p "$(dirname "$PIN")"
{
    echo "# Written by benches/build-llama-bench.sh. The harness refuses to run"
    echo "# and the table generator refuses to render when this disagrees with"
    echo "# the llama-cpp-sys-2 version in Cargo.toml."
    echo "llama_cpp_sys_2 = $VER"
    echo "llama_cpp_commit = $SHA"
    echo "build_number = $BUILD_NUMBER"
} >"$PIN"

log "done: $OUT/llama-bench"
echo "build_commit=$BUILD_COMMIT build_number=$BUILD_NUMBER llama_cpp_commit=$SHA"
