#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root/bindings/gen2-ffi"
export IPHONEOS_DEPLOYMENT_TARGET=${IPHONEOS_DEPLOYMENT_TARGET:-16.0}
target=aarch64-apple-ios
platform=iphoneos
arch="arm64-apple-ios$IPHONEOS_DEPLOYMENT_TARGET"
case "${1:-}" in
    --simulator) target+=-sim; platform=iphonesimulator; arch+=-simulator ;;
    "") ;;
    *) echo "usage: $0 [--simulator]" >&2; exit 2 ;;
esac
sdk=$(xcrun --sdk "$platform" --show-sdk-path)
export "BINDGEN_EXTRA_CLANG_ARGS_${target//-/_}=-isysroot \"$sdk\""
out=${CARGO_TARGET_DIR:-"$PWD/target"}
SDKROOT="$sdk" cargo rustc --locked --features gen2/ios --target "$target" --lib --crate-type staticlib
app="$out/$target/debug/Gen2Text.app"
mkdir -p "$app"
xcrun --sdk "$platform" swiftc -warnings-as-errors -Osize -Xlinker -dead_strip -parse-as-library -target "$arch" \
    -sdk "$sdk" -import-objc-header include/gen2.h \
    "$root/examples/embedded-mobile/ios/DesktopSmoke.swift" "$root/examples/embedded-mobile/ios/Engine.swift" "$root/examples/embedded-mobile/ios/Gen2Text.swift" "$out/$target/debug/libgen2_ffi.a" \
    -framework Metal -framework MetalKit -framework Accelerate -framework Foundation \
    -framework UIKit -framework SwiftUI -lc++ -liconv -o "$app/Gen2Text"
xcrun strip -x "$app/Gen2Text"
cp "$root/examples/embedded-mobile/ios/Info.plist" "$app/Info.plist"
plutil -replace MinimumOSVersion -string "$IPHONEOS_DEPLOYMENT_TARGET" "$app/Info.plist"
if [[ $platform == iphonesimulator ]]; then
    plutil -replace CFBundleSupportedPlatforms -json '["iPhoneSimulator"]' "$app/Info.plist"
fi
xcrun vtool -show-build "$app/Gen2Text"
otool -L "$app/Gen2Text"
python3 "$root/examples/embedded-mobile/check_device.py" "$app"
