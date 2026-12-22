#!/bin/sh
set -eu
cd "$(dirname "$0")"
: "${PIO_TEST_MODEL:?Set PIO_TEST_MODEL to an absolute GGUF path}"
lib=${GEN2_FFI_LIB_DIR:-"$PWD/../../bindings/gen2-ffi/target/release"}
export DYLD_LIBRARY_PATH="$lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
dotnet build
exec "${GODOT:-godot}" "$@"
