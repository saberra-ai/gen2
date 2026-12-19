#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ffi="$(cd ../../../bindings/gen2-ffi && pwd)"
target=aarch64-linux-android
out="${CARGO_TARGET_DIR:-$ffi/target/mobile}"
export CARGO_TARGET_DIR="$out"
bin="$ANDROID_HOME/build-tools/${BUILD_TOOLS_VERSION:-36.0.0}"
sdk="$ANDROID_HOME/platforms/android-36/android.jar"
export PATH="$JAVA_HOME/bin:$PATH"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/lib/arm64-v8a" "$tmp/classes" "$tmp/dex"
lib="$tmp/lib/arm64-v8a"
"$bin/aapt2" link -I "$sdk" --manifest AndroidManifest.xml -o "$tmp/base.apk"
javac --release 11 -classpath "$sdk" -d "$tmp/classes" Native.java TextActivity.java
"$bin/d8" --lib "$sdk" --min-api 28 --output "$tmp/dex" "$tmp/classes"/ai/saberra/gen2/text/*.class
"$CXX_aarch64_linux_android" -std=c++17 -fPIC -Wall -Wextra -Werror -I"$ffi/include" -c native.cpp -o "$tmp/native.o"
(cd "$ffi" && cargo build --locked --features gen2/android --target "$target")
cp "$out/$target/debug/libgen2_ffi.so" "$lib"
cp "$("$CXX_aarch64_linux_android" -print-file-name=libc++_shared.so)" "$lib"
"$CXX_aarch64_linux_android" -shared "$tmp/native.o" -L"$lib" -lgen2_ffi -Wl,-z,defs -o "$lib/libgen2_host.so"
llvm-strip --strip-unneeded "$lib"/*.so
llvm-readelf -d "$lib"/*.so | grep -E 'File:|NEEDED'
(cd "$tmp" && zip -q -j base.apk dex/classes.dex && zip -q -0 base.apk lib/arm64-v8a/*.so)
"$bin/zipalign" -f -P 16 4 "$tmp/base.apk" "$out/Gen2Text-unsigned.apk"
"$bin/zipalign" -c -P 16 4 "$out/Gen2Text-unsigned.apk"
"$bin/aapt2" dump badging "$out/Gen2Text-unsigned.apk" | grep -E 'package:|native-code:|launchable-activity:'
python3 ../check_device.py "$out/Gen2Text-unsigned.apk"
