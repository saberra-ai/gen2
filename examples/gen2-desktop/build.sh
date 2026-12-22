#!/bin/sh
set -eu
cd "$(dirname "$0")"
lib=${GEN2_FFI_LIB_DIR:-"$PWD/../../bindings/gen2-ffi/target/release"}
if [ ! -f "$lib/libgen2_ffi.dylib" ]; then
    if [ -n "${GEN2_FFI_LIB_DIR:-}" ]; then
        echo "No libgen2_ffi.dylib in $lib" >&2
        exit 1
    fi
    cargo build --locked --release --manifest-path ../../bindings/gen2-ffi/Cargo.toml
fi
swift build -c release -Xlinker "-L$lib" -Xlinker -rpath -Xlinker '@executable_path/../Frameworks'
app="$PWD/.build/Brook.app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Frameworks" "$app/Contents/Resources"
cp .build/release/Brook "$app/Contents/MacOS/"
cp "$lib/libgen2_ffi.dylib" "$app/Contents/Frameworks/"
cp Info.plist "$app/Contents/"
cp ../../LICENSE "$app/Contents/Resources/"
codesign --force --sign - "$app/Contents/Frameworks/libgen2_ffi.dylib"
codesign --force --sign - "$app"
codesign --verify --deep --strict "$app"
echo "$app"
