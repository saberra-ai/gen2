#!/usr/bin/env bash
set -euo pipefail
model=${PIO_TEST_MODEL:?set PIO_TEST_MODEL to a GGUF path}
[[ -r "$model" ]] || { echo "Cannot read the model" >&2; exit 1; }
root=$(cd "$(dirname "$0")/../../.." && pwd)
"$root/examples/embedded-mobile/ios/build.sh" --simulator
out=${CARGO_TARGET_DIR:-target}
[[ $out == /* ]] || out="$root/bindings/gen2-ffi/$out"
app="$out/aarch64-apple-ios-sim/debug/Gen2Text.app"
bundle=ai.saberra.gen2.text
device=$(xcrun simctl create "Gen2 smoke $$" "${GEN2_DEVICE_TYPE:-com.apple.CoreSimulator.SimDeviceType.iPhone-16}" \
    "${GEN2_SIM_RUNTIME:-com.apple.CoreSimulator.SimRuntime.iOS-26-5}")
cleanup() {
    xcrun simctl shutdown "$device" || true
    xcrun simctl delete "$device"
}
trap cleanup EXIT
xcrun simctl bootstatus "$device" -b
xcrun simctl install "$device" "$app"
data=$(xcrun simctl get_app_container "$device" "$bundle" data)
cp "$model" "$data/Documents/model.gguf"
xcrun simctl launch "$device" "$bundle" --gen2-smoke
for ((seconds=0; seconds<180; seconds++)); do
    if [[ -f "$data/Documents/result" ]]; then
        result=$(cat "$data/Documents/result")
        echo "Swift simulator host $result"
        [[ $result == passed ]]
        exit
    fi
    sleep 1
done
echo "Timed out waiting for the simulator app" >&2
exit 1
