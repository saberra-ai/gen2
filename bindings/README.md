# Run a local Gen2 application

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
The runner checks that load IDs, reports and event counts agree. Use a
chat model that produces visible text in eight tokens. This checks a
common path. It does not certify all optional extensions or target devices.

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
| Kotlin | Build the [Android library](gen2-kotlin/build.gradle.kts) with Gradle and SDK 35. Supply libgen2_ffi.so under src/main/jniLibs for each enabled ABI. The desktop runner uses kotlinc and the JNA jar. | [JVM example](gen2-kotlin/Parity.kt) |
| Dart and Flutter | Add [gen2](gen2-dart/pubspec.yaml) as a path dependency. Supply the native library for each target. Open it in a background isolate. | [Dart example](gen2-dart/bin/parity.dart) |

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

Native binaries, model files and engine SDKs are external dependencies.
The desktop tests do not build Unity, Unreal, Android or Flutter projects.
