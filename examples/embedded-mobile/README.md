# Offline text on mobile

The SwiftUI and Android activities use [Gen2 ABI v1](../../bindings/gen2-ffi/README.md).
Each owns one local conversation. The examples request a 2,048 MiB resident
budget, 2,048 tokens of context and at most 128 new tokens. Install one
approved text GGUF as `model.gguf`. The examples never download a model.

To offer multiple approved files instead, pass the
[local catalog JSON](../../bindings/gen2-ffi/README.md#approve-a-local-catalog)
to `Engine(catalogJSON: json)` in Swift or
`Native.openCatalog(json.getBytes(StandardCharsets.UTF_8))` in Java.
Both use the same 2,048 MiB budget and 2,048-token context. A context
fallback needs a smaller reservation that covers the 128-token output
limit and the complete formatted history. The sample UIs use one file.

The app displays the plan while loading and the execution report on completion.
If loading fails, the app shows the planner's load report before releasing
the conversation. After a successful load, read that report with
`try await engine.loadReport()` in Swift or `Native.read(id, Native.LOAD_REPORT)`
in Java while the conversation is still open.

For the full execution analysis after a reply, call `try await engine.analysis()`
in Swift or `Native.read(id, Native.ANALYSIS)` in Java before the next turn.
Use the library built with the matching header. The smoke tests compare
the embedded report with the original and check for the load decision.
Both hosts poll from a worker, send power and thermal observations, and
interrupt the conversation when it leaves the foreground. A memory warning
releases the handle and delays reopening for ten seconds. The next message
after release starts a fresh conversation. The iOS cancel button closes the
handle. Android requests cancellation and drains the report, preserving the
session if the backend completes first.

## Test the adapters on macOS

Initialize the llama.cpp submodule. Install Xcode and a JDK with JNI headers.
The probes use the same Swift actor and Java native methods as the apps.
They run with a desktop library and exercise simulated lifecycle changes.

```sh
export PIO_TEST_MODEL=/absolute/path/to/Qwen3-0.6B-Q4_K_M.gguf
export JAVA_HOME=$(/usr/libexec/java_home -v 21)
(cd bindings/gen2-ffi && cargo build --locked)
examples/embedded-mobile/ios/test.sh
examples/embedded-mobile/android/test.sh
```

## Build the iOS device app

On macOS with the iPhoneOS SDK, CMake and libclang, install the Rust
`aarch64-apple-ios` target and run `examples/embedded-mobile/ios/build.sh`.
The script links the native implementation statically. The default output
is `bindings/gen2-ffi/target/aarch64-apple-ios/debug/Gen2Text.app`.
Sign with your development identity and provisioning profile before device use.
After installation, copy the model to the app's Documents directory via Files.

## Run the app in an iOS simulator

On Apple silicon install the Rust target `aarch64-apple-ios-sim`. With
`PIO_TEST_MODEL` set as above, run `examples/embedded-mobile/ios/simulator.sh`.
It builds an arm64 app, creates a temporary iPhone 16 with iOS 26.5, copies
the local GGUF to its Documents directory and launches the app in test mode.
The app exercises the Swift adapter, including an interrupted second turn.
The script reads the result and deletes that simulator on exit. Override
`GEN2_DEVICE_TYPE` and `GEN2_SIM_RUNTIME` with installed identifiers from
`xcrun simctl list` to select another combination. The script needs free
disk space for the simulator and a copy of the model.

## Build the Android device app

Use JDK 21, Android SDK platform 36, build tools 36.0.0, the arm64 Rust
target and the [Android NDK and Vulkan build environment](../../tools/package/README.md#cross-build-environment).
Set `ANDROID_HOME` and `JAVA_HOME`. The build uses the API 28 arm64
Clang drivers and packages both shared Gen2 libraries and the NDK C++ runtime.
Run `examples/embedded-mobile/android/build.sh`. The default output is
`bindings/gen2-ffi/target/mobile/Gen2Text-unsigned.apk`. Sign the APK before
installation. Launch once, then copy the model to the app's external files
directory using the path displayed when Send finds no file. The package ID
is `ai.saberra.gen2.text`.

## Device qualification

Record hardware, OS, backend, model digest, budget and battery mode. Run
offline, inspect the plan, send a prompt and check the report. Interrupt a
stream from the UI, background during generation and return to a fresh
conversation. Exercise memory warnings and changes to power and thermal
state. Check that input stays responsive and that new replies arrive after
recovery. Inspect native memory before load and after repeated closes. Record
each device and model pair separately. Desktop smoke tests and SDK links do
not qualify a physical device.
