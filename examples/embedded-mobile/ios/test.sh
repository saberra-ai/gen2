#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ffi=../../../bindings/gen2-ffi
lib=$(cd "$ffi/target/debug" && pwd)
xcrun swiftc -warnings-as-errors -parse-as-library -import-objc-header "$ffi/include/gen2.h" \
    Engine.swift DesktopSmoke.swift -L "$lib" -lgen2_ffi -Xlinker -rpath -Xlinker "$lib" \
    -o "$lib/desktop-smoke"
"$lib/desktop-smoke" "${PIO_TEST_MODEL:?set PIO_TEST_MODEL to a GGUF path}"
