#!/usr/bin/env bash
# Package the arm64 library. Optionally exercise the actual AAR on a connected device.
set -euo pipefail
library=${1:?usage: android.sh path/to/libgen2_ffi.so [--device]}
mode=${2:-}
[[ -z $mode || $mode == --device ]]
work=$(mktemp -d)
remote=
cleanup() {
    rm -rf "$work"
    if [[ -n "$remote" ]]; then
        adb shell "rm -rf '$remote' && test ! -e '$remote'"
    fi
}
trap cleanup EXIT
abi=arm64-v8a
lib=$work/jni/$abi
mkdir -p "$lib"
cp "$library" "$lib/libgen2_ffi.so"
cp "$("$CXX_aarch64_linux_android" -print-file-name=libc++_shared.so)" "$lib/"
llvm-strip --strip-unneeded "$lib"/*.so
llvm-readelf -h "$lib/libgen2_ffi.so" | grep AArch64
llvm-nm -D --defined-only "$lib/libgen2_ffi.so" | grep ' T gen2_v1_schema_version$'
cd "$(dirname "$0")/../../bindings/gen2-kotlin"
gradle --max-workers=2 -Pgen2JniDir="$work/jni" assembleRelease deviceDependencies
aar=build/outputs/aar/gen2-release.aar
unzip -p "$aar" classes.jar >"$work/gen2.jar"
for name in libgen2_ffi.so libc++_shared.so; do
    unzip -p "$aar" "jni/$abi/$name" >"$work/$name"
    test -s "$work/$name"
done
echo "Built $aar"
[[ $mode == --device ]] || exit 0
test -f "${PIO_TEST_MODEL:?Set PIO_TEST_MODEL to an absolute local GGUF path}"
deps=build/deviceDependencies
sdk=$ANDROID_HOME/platforms/android-36/android.jar
unzip -p "$deps"/jna-*.aar classes.jar >"$work/jna.jar"
unzip -p "$deps"/jna-*.aar "jni/$abi/libjnidispatch.so" >"$work/libjnidispatch.so"
javac --release 11 -cp "$sdk:$work/gen2.jar:$work/jna.jar" -d "$work" DeviceSmoke.java
"$ANDROID_HOME/build-tools/36.0.0/d8" --lib "$sdk" --min-api 28 --output "$work/probe.jar" \
    "$work/DeviceSmoke.class" "$work/gen2.jar" "$work/jna.jar" "$deps"/kotlin-stdlib-*.jar
test "$(adb shell getprop ro.product.cpu.abi)" = "$abi"
directory=$(adb shell mktemp -d /data/local/tmp/gen2.XXXXXXXX)
[[ "$directory" =~ ^/data/local/tmp/gen2\.[a-zA-Z0-9]+$ ]]
remote=$directory
adb push "$work/probe.jar" "$work"/*.so "$remote/"
adb push "$PIO_TEST_MODEL" "$remote/model.gguf"
thermal=$(adb shell dumpsys thermalservice | awk '/^Thermal Status:/ {print $3}')
saving=$(adb shell dumpsys power | awk -F= '/^ *mSettingBatterySaverEnabled=/ {print $2}')
[[ "$thermal" =~ ^[0-6]$ && "$saving" =~ ^(true|false)$ ]]
adb shell "cd '$remote' && chmod 444 probe.jar && CLASSPATH=$remote/probe.jar LD_LIBRARY_PATH=$remote app_process / DeviceSmoke $remote $thermal $saving" | tee "$work/output"
grep -q '^Gen2 device passed ' "$work/output"
