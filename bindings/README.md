# Run a local Gen2 application

For hosted models and opt-in fallback, see the [Swift, Python and Node guide](../docs/cloud.md).

Build the matching [v1 library](gen2-ffi/README.md) first. All the new bindings
target this checkout and its full v1 extensions on 64-bit hosts. Keep
the library on the loader path. Use one consumer per session. Call the
blocking load and next methods on a worker thread. Stop a turn with its
invocation token, then drain through the finish event or close the session.
Close every session, including children that outlive the loaded parent.

```sh
cargo build --release --locked --manifest-path bindings/gen2-ffi/Cargo.toml
export GEN2_FFI_LIB_DIR="$PWD/bindings/gen2-ffi/target/release"
export DYLD_LIBRARY_PATH="$GEN2_FFI_LIB_DIR" # macOS
export LD_LIBRARY_PATH="$GEN2_FFI_LIB_DIR"   # Linux
export PIO_TEST_MODEL=/absolute/path/to/chat.gguf
python3 tools/bindings/parity.py cpp swift go dotnet dart
JNA_JAR=/absolute/path/to/jna-5.17.0.jar python3 tools/bindings/parity.py
```

With no language arguments the runner builds all six consumers, requires
a local model and compares greedy output and finish status. Each consumer
rejects a child before load, inspects the plan, loads once, creates a child,
closes its parent, streams a Unicode turn and reads the report and analysis.
The runner sends a host observation, prepares and withdraws a hint, and
checks load IDs, reports and event counts. Use a chat model that produces
visible text in eight tokens. Set two more variables to compare the six
clients on an image instead. Use a matching local model and projector.

```sh
export PIO_TEST_MODEL=/path/to/LFM3-Omni-2B-Q4_K_M.gguf
export GEN2_TEST_PROJECTOR=/path/to/mmproj-LFM3-Omni-2B-Q4_K_M.gguf
export GEN2_TEST_IMAGE=/path/to/red.png
JNA_JAR=/absolute/path/to/jna-5.17.0.jar python3 tools/bindings/parity.py
```

Keep the same model and projector to compare transcription and speech
synthesis. Supply raw mono 16 kHz PCM as little-endian float32 samples.

```sh
unset GEN2_TEST_IMAGE
export GEN2_TEST_PCM=/path/to/pineapple.f32le
JNA_JAR=/absolute/path/to/jna-5.17.0.jar python3 tools/bindings/parity.py
```

Each client transcribes the PCM without a prompt and synthesizes
“Good morning.” in a fresh session. The runner compares the exact transcript,
finish reasons, sample count and SHA-256 of the concatenated little-endian
float32 samples. It also checks that the 24 kHz speech stream contains
multiple chunks, finite values and some nonzero audio. This measures
agreement between clients on one host. It does not score recognition
accuracy or speech quality.

After changing [gen2.h](gen2-ffi/include/gen2.h), run
`python3 tools/bindings/generate.py` to regenerate C#, Kotlin and Dart
declarations. Use `--check` to check drift. Structure layouts and method
implementations need manual review. C++, Swift and Go import the header.

| Target | Integration | Runnable example |
| --- | --- | --- |
| C++17 | Use CMake `add_subdirectory(bindings/gen2-cpp)` and link `Gen2::Gen2`. | [Move-only session](gen2-cpp/parity.cpp) |
| Swift 5.9+ | Add the local package `bindings/gen2-swift`, product `Gen2`. Pass `-Xlinker -L$GEN2_FFI_LIB_DIR` to SwiftPM. | [Swift executable](gen2-swift/Sources/Parity/main.swift) |
| Go 1.20+ | Use the local module in a Go workspace. Enable cgo and set `CGO_LDFLAGS="-L$GEN2_FFI_LIB_DIR"`. | [Go command](gen2-go/cmd/parity/main.go) |
| .NET Standard 2.1 | Reference [Gen2.csproj](gen2-dotnet/Gen2.csproj). Use .NET 8 for the consumer. | [C# example](gen2-dotnet/Parity~/Program.cs) |
| Kotlin | Build the [arm64 Android AAR](#android-and-flutter) with Gradle and SDK 36. The desktop runner uses kotlinc and the JNA jar. | [JVM example](gen2-kotlin/Parity.kt) |
| Dart and Flutter | Add [gen2](gen2-dart/pubspec.yaml) as a path dependency. Supply the native library for each target. Open it in a background isolate. | [Dart example](gen2-dart/bin/parity.dart) |

## Android and Flutter

Use JDK 21, Gradle 9.9.2, Android SDK 36, build tools 36.0.0 and the
[Android NDK environment](../tools/package/README.md#cross-build-environment).
The scripts target arm64-v8a and API 28 or later. The CPU build below uses
the NDK toolchain without the optional Vulkan dependencies. Set
`PIO_TEST_MODEL` to an absolute local GGUF path and select a device with
`ANDROID_SERIAL` if needed.

```sh
cargo build --locked --manifest-path bindings/gen2-ffi/Cargo.toml \
    --target aarch64-linux-android --features android-compact
lib="${CARGO_TARGET_DIR:-$PWD/bindings/gen2-ffi/target}/aarch64-linux-android/debug/libgen2_ffi.so"
tools/bindings/android.sh "$lib" --device
aar=bindings/gen2-kotlin/build/outputs/aar/gen2-release.aar
python3 -B tools/package/plugins.py --aar "$aar" --out target/flutter
tools/bindings/flutter.sh target/flutter/gen2
```

The optional `android-compact` feature limits text runtimes to one active
session, four threads and a batch of 128. It preserves device memory limits.
Omit `--device` to build only. The device check runs a temporary DEX client
with the AAR classes, the bundled libraries and the local GGUF. It reads
the current thermal status and battery saver setting through adb, verifies
the native plan and streams one reply. On a separate plan it sends a simulated
critical temperature and power-saving sample to Gen2, leaving device settings
unchanged. It removes its temporary directory on exit. It requires a device reporting both observations through dumpsys.
A refused load prints the plan and fails the check.

On an Android 16 arm64 device, the CPU build ran SmolLM2 135M Q4_0 at
256 tokens of context. The plan admitted 350 MiB against 513 MiB available
and the child returned eight text events. The device reported nominal
temperature with battery saver off. The simulated critical sample checks
signal propagation only. The earlier larger-model runs exceeded the
process limit. The test GGUF SHA-256 was
`bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03`.

For Kotlin, add the AAR and `net.java.dev.jna:jna:5.17.0@aar` to the app.
The library includes the NDK C++ runtime. Avoid bundling a different
copy from another dependency. Send a complete observation from a worker
with `session.update(AndroidSignals.read(powerManager, memory, foreground))`.
Pass the memory level from gen2.h and resample after a lifecycle change.

For Flutter, add the staged `gen2` directory as a path dependency. Open
`DynamicLibrary.open('libgen2_ffi.so')` in a background isolate. The
Flutter check builds a temporary debug APK with the plug-in and verifies
both shared libraries. Set `ANDROID_NDK` to an installed NDK directory
to use that revision in the generated app. Otherwise Flutter uses its
template's NDK version. Run a separate app test for device behavior.

## Game engines

- With Godot 4.4.1 .NET and its NuGet sources configured, run
  `cd bindings/gen2-godot && dotnet build && godot --headless`.
  The [demo](gen2-godot/Demo.cs) consumes JSON signals on the main thread.
  To reuse the node, reference Gen2.csproj and add Gen2Chat.cs to your project.
- In Unity 2021.3 or newer, add [the local package](gen2-dotnet/package.json)
  in Package Manager. Add the corresponding native library under Assets/Plugins.
  Attach Gen2Chat, set ModelPath to a file path, and wire EventJson and Failed.
  Call Begin with the prompt. Stop cancels the current turn.
- For Unreal Engine 5 on Mac or Linux, copy [the plug-in](gen2-unreal)
  to Plugins/Gen2. Set GEN2_BINDINGS_DIR to the absolute bindings directory
  before launching the editor or building. Enable Gen2 and call the Generate
  Blueprint node with the GGUF path and prompt. Completed returns the reply.
  Failed returns the native error, which can include private paths.

To stage both desktop packages with a trusted host library on macOS
or Linux x86-64, choose a new directory. Use a local Qwen3 0.6B Q4_K_M
as `PIO_TEST_MODEL` for the Unity order check. Replace the library suffix
with `.so` on Linux.

```sh
python3 -B tools/package/plugins.py --library "$GEN2_FFI_LIB_DIR/libgen2_ffi.dylib" --out target/plugins
python3 -B tools/bindings/plugin_clients.py target/plugins
python3 -B tools/bindings/engines.py target/plugins --unity /path/to/Unity
python3 -B tools/bindings/engines.py target/plugins --unreal /path/to/Engine/Build/BatchFiles/RunUAT.sh
```

Copy `ai.saberra.gen2` into the Unity project's Packages directory or
`Gen2` into the Unreal project's Plugins directory. The staged Unreal
plug-in includes the SDK and requires no environment override.
The client check compiles and runs C# and C++ outside the editors.
The separate engine commands require installed SDKs. Unity loads the
model in the editor, builds a player and checks the streamed answer.
Unreal builds and checks for the packaged module. Test Blueprint
execution in a game project separately.
