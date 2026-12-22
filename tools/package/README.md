# Check the package a host consumes

## Build offline packages for the host

Use a source checkout with the pinned llama.cpp submodule, Rust, Python 3.12,
Node 22 with headers, npm, CMake, libclang and a C++ compiler. The build host
needs these tools. Applications installing a wheel or npm tarball need only a
compatible system, the corresponding language runtime and local weights.

On Apple silicon, run from the repository root. Choose an empty directory for
the native export. Each build produces a C SDK, a platform wheel, a platform
npm tarball and a checked set of static libraries for Rust builds.

```sh
export MACOSX_DEPLOYMENT_TARGET=14.0
export GEN2_LLAMA_EXPORT="$(mktemp -d)/native"
cargo build --locked --release --manifest-path bindings/gen2-ffi/Cargo.toml
lib="$PWD/bindings/gen2-ffi/target/release/libgen2_ffi.dylib"
python3 -B tools/package/test_bindings.py --library "$lib"
python3 -B tools/package/bindings.py --library "$lib" --target all \
    --native "$GEN2_LLAMA_EXPORT" --out target/distribution
(cd target/distribution && shasum -a 256 -c SHA256SUMS)
unset GEN2_LLAMA_EXPORT
```

On Linux use `libgen2_ffi.so`, omit both exports and omit `--native`.
Linux wheels target compatible local systems. Check libc and shared library
dependencies before deployment. Use a whole major macOS deployment target
for wheels, such as 14.0. CI checks both platforms with no model. To include
generation locally, set `PIO_TEST_MODEL` to Qwen3 0.6B Q4_K_M before running
the test. The test installs offline with an empty npm cache and a missing C
compiler, moves the SDK after linking and runs both C and C++ consumers.
With the fixture set, Python and Node each answer the order question twice
across a process restart. Add `--out target/verified` to save exactly the
tested archives in a new directory. The manual [release check](../../.github/workflows/binding-releases.yml)
runs this path for x86-64 and arm64 on Linux and macOS. It downloads a
digest-checked test fixture and leaves the verified packages on the ephemeral
runner. Independent first integrations need separate timing.

- Verify `SHA256SUMS` against a trusted copy before installation. The packages
  are local build products. They have no distributor signature or weights.
- Extract the SDK. Add its `include` and `lib` directories to the compiler and
  linker search paths, link `-lgen2_ffi` and set the runtime search path to the
  shipped library directory. See the [C ABI](../../bindings/gen2-ffi/README.md).
- Install the [Python wheel](../../bindings/gen2-python/README.md) or
  [Node tarball](../../bindings/gen2-node/README.md) directly from disk.
- Extract the `gen2-llama-*.tar.gz` archive and set `GEN2_LLAMA_PREBUILT` to the
  absolute directory containing `manifest.json` before building the Rust app.
  Use the same compiler, target, native revision, features and deployment target.
  The build checks these inputs and the hashes in the manifest.

## Verify Rust registry archives

Use a clean checkout with its initialized llama.cpp submodule. Gen2
depends on two exact-version forks. Cargo removes paths during packaging.
The package names keep Cargo from substituting stock wrappers that lack
the native audio API. The Rust imports are unchanged.

Run the coordinated check with stable Cargo and Python 3.12 or newer.
It targets the two bindings and runtime, leaving unrelated workspace
members out. No package is uploaded.

```bash
crates=(-p gen2-llama-cpp-sys-2 -p gen2-llama-cpp-2 -p gen2)
cargo package --list --locked "${crates[@]}"
# A unique staging path prevents Cargo from reusing a previous dry run
# of the same unpublished version. Keep the ordinary output in target/package.
stage=$(mktemp -d)
CARGO_TARGET_DIR="$stage" cargo publish --dry-run --locked "${crates[@]}"
cargo package --locked --offline --no-verify "${crates[@]}"
python3 -B tools/package/registry.py
```

The dry run compiles all three archives. Cargo can leave them in a
temporary staging directory. The offline packaging step writes the same
archives to the documented output directory without a second compilation.
The verifier reads the normalized manifests, including the Apple target
dependency. It checks the lockfile checksums against the exact archives,
the native revision against Git and the build inputs against the checkout.
It requires the default `target/package` directory. A dry run checks a
staged registry. It makes no claim about public availability or name ownership.

On Apple silicon with the build dependencies cached, run a standalone
consumer against the verified archives. Set `PIO_TEST_MODEL` to an absolute
GGUF path. Use a fresh directory for each run.

```sh
work=$(mktemp -d)
python3 -B tools/package/consumer.py local "$work/local" --archives
python3 -B tools/package/consumer.py default "$work/default" --archives
```

The consumer pins Gen2 by version and patches its three packages to the
unpacked archives. Cargo builds offline. The client runs a greedy reply,
then compiles the packaged Rust example and checks streaming and cancellation
reports in two processes. Each analysis must match its terminal report
and include the successful load and admission check. The generated feature tree and link map stay in
the host directory. The consumer checks the live entries for model load,
decode and MTMD audio in the linker map. It also checks the Metal,
MTMD and llguidance features and compares the compiled native revision
with the one Rust received from the build script.

## Build and reuse a local native package

These commands require an Apple silicon Mac, Python 3, Xcode command line
tools, an initialized source checkout and CMake 3.19 or newer for the source
build. Populate Cargo's cache first. Use the same deployment target and
toolchain for both builds. Choose a fresh directory for each export.

```sh
git submodule update --init --recursive
export PIO_TEST_MODEL=/absolute/path/to/Qwen3-0.6B-Q4_K_M.gguf
export MACOSX_DEPLOYMENT_TARGET=14.0
export CMAKE_BUILD_PARALLEL_LEVEL=2
work=$(mktemp -d)
GEN2_LLAMA_EXPORT="$work/native" python3 tools/package/consumer.py local "$work/source" > "$work/source.json"
python3 tools/package/test_native.py "$work/source" "$work/native"
GEN2_LLAMA_PREBUILT="$work/native" python3 tools/package/consumer.py local "$work/prebuilt" > "$work/prebuilt.json"
GEN2_LLAMA_PREBUILT="$work/native" python3 tools/package/consumer.py local "$work/unseeded" --fresh-lock > "$work/unseeded.json"
python3 - "$work" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
source, prebuilt, unseeded = [
    json.loads((root / f"{name}.json").read_text())
    for name in ("source", "prebuilt", "unseeded")
]
assert source["lock_seeded"] and prebuilt["lock_seeded"] and not unseeded["lock_seeded"]
assert source["reply"] == prebuilt["reply"] == unseeded["reply"]
print(source["reply"])
PY
```

### Optional Metal precompilation

Gen2 automatically includes a [precompiled Metal library](../../docs/metal-startup.md)
in Apple silicon macOS release builds with CMake 3.19+ and compatible
Metal tools. Debug builds default to source. Set `GEN2_PRECOMPILE_METAL=1`
to require precompilation or `GEN2_PRECOMPILE_METAL=0` for source only.
The native archive records the resolved choice. A consumer with an
explicit setting requires a matching package. Other consumers accept
either variant without installing the Metal compiler. Check the tools
on the build host with `xcrun -sdk macosx metal --version` and
`xcrun -sdk macosx --find metallib`.

The optional [short prompt kernel](../../docs/embedded-runtime.md#measure-short-metal-prompts)
also requires identical settings at export and import. Use
`GEN2_METAL_SHORT_PREFILL=1` on both builds or leave it unset on both.
It works with runtime compilation and the precompiled library. A changed
setting or shader source invalidates the package.

Set `GEN2_TEST_METAL_LIBRARY=precompiled` for the tests below on a
compatible Mac. Repeat with `GGML_METAL_BF16_DISABLE=1` and
`GEN2_TEST_METAL_LIBRARY=source` to exercise fallback. Omit the test
variable to check initialization without requiring a particular path.

Check the generated Metal source on a Mac with a real Metal device. From
the repository root, after the source build above, run the following with
the same deployment target. The test creates and frees an unused device,
simulates failure of both paths, checks source fallback, then races 16 callers through the initial
load and the retry path. They must share one library.

```sh
set -eu
device=$(find "$work/source/target/debug/build" -name gen2-metal-device.m -print -quit)
test -n "$device"
out=$(dirname "$(dirname "$device")")
sh tools/package/test_metal.sh "$out"
sh tools/package/test_vocab.sh "$out"
sh tools/package/test_repack.sh "$out"
cargo test --release --offline --locked --test metal_startup -- --ignored
```

The [runtime test](../../tests/metal_startup.rs) needs a fresh process and
the pinned Qwen file. It runs CPU and Metal twice in order and checks the
actual offload and kernel library initialization count. The [vocabulary test](macos-vocab.cpp) reads both ends of released mappings
at and above the threshold. It checks aligned bucket allocations, token
and merge lookups across blocks and release after both maps are destroyed.
It also checks small and large GGUF string arrays through metadata copying,
serialization and decoding. Two expected errors
come from truncated inputs. The package identity covers the CMake hook
and allocator header. Regenerate older native packages after updating the
wrappers.

The [CPU packing test](macos-repack.cpp) uses the generated source's
compile flags from `build/compile_commands.json`. It compiles the pinned
upstream and generated sources separately, compares packed output for
Q4_K, Q5_K and Q6_K tensors, and checks the original input and the bytes
surrounding the destination. See the [reload measurements](../../benches/results/embedded/soak/reloads/repack/README.md).

To compare vocabularies across macOS builds, run the same command with
each source build's output directory and the same local model paths.

```sh
tools/package/hash_tokenization.sh "$out" "$QWEN" "$LLAMA"
```

The [probe](tokenization.cpp) emits a native-width record for each token and
tokenizes groups of concatenated token texts with special parsing on and off.
Compare the digests on the same architecture. See the
[reference results](../../benches/results/embedded/soak/reloads/indexes/README.md).

Set `GEN2_LLAMA_PREBUILT` to the exported package directory in the host's Cargo
environment. Unset it to compile from source. A mismatch stops the build.
The package contains generated bindings, static archives with embedded Metal
shaders, notices, and a manifest with SHA-256 checksums. Use only trusted
local packages. A checksum detects accidental changes. It cannot establish
who produced the package. Keep source build flags at their defaults.
The package supports the default Apple silicon native features only.

## Measure a standalone host

Run `python3 tools/package/consumer.py PROFILE NEW_DIRECTORY` from the checkout.
Each new directory gets a separate workspace and target. The tool seeds
dependency resolution with the checkout lockfile and builds offline.
Use `--fresh-lock` in a new directory to resolve independently from the
offline cache. The report includes `lock_seeded` and the SHA-256 of the
resolved consumer lockfile. Keep that file and the feature tree alongside
the report. The available cache can affect which versions Cargo selects.
Use `--release` for optimized Rust or `--reuse` to reuse a directory for
incremental controls. Both profiles strip symbols. Use dedicated test
directories because reuse replaces the host source, manifest, and lockfile.

- `local` disables defaults and enables only `backend-llamacpp`.
- `hub`, `agent`, and `both` add Hub support, agents, or the external API
  individually to `local`. `default` uses Gen2 defaults.
- `remote` enables only the external API and uses a loopback SSE fixture.
- `ios` and `android` build device binaries for arm64 with the corresponding
  platform feature. Install the Rust targets and platform SDKs first.
  Configure the Android NDK linker and put its LLVM tools on PATH.
  Cross builds omit reply timings.

The JSON record includes elapsed build time, stripped file bytes, and
dynamic dependencies. Desktop reply time covers process startup, model
load, one complete short reply, and shutdown. The linker map attributes
live symbol bytes to the image crate and MTMD objects. This partial measure
excludes separate codecs and downstream generic instantiations. Media has
no independent disable switch. The feature tree and link map remain in
the consumer directory for inspection.

### Cross-build environment

The iOS profile resolves the device sysroot through `xcrun`. If you omit
`IPHONEOS_DEPLOYMENT_TARGET`, the host links against the SDK version
that CMake uses for native objects. Set the deployment target explicitly
before building any dependencies to test a different minimum OS version.

Android requires the NDK and separate Vulkan C++ and SPIRV header packages.
Set `ANDROID_NDK`, `CC_aarch64_linux_android`, `CXX_aarch64_linux_android`,
`AR_aarch64_linux_android`, and `CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER`.
Use the NDK arm64 Clang drivers and llvm-ar. Put the NDK LLVM tools and
`glslc` on PATH. Set `VULKAN_INCLUDE_DIR` to the directory containing
`vulkan/vulkan.hpp`, `SPIRV_HEADERS_DIR` to the installed directory containing
`SPIRV-HeadersConfig.cmake`, and `SPIRV_HEADERS_INCLUDE_DIR` to its include root.

## Observe a fresh integration

Use an existing Rust application and participants unfamiliar with Gen2. Before each trial confirm the toolchain, empty Gen2 cache and absence of installed weights. Give the participant the [public guide](../../docs/embedded-runtime.md) and access to the same approved model. An observer runs the timer on a separate terminal and records build time, model download time, available bandwidth, errors and any help. Use anonymous participant IDs. Keep the observations local and omit prompts, paths and credentials.

```sh
mkdir study
python3 tools/package/onboarding.py observe study/01.json dev01
# Repeat for the remaining participants, then include every attempt.
python3 tools/package/onboarding.py check study/*.json
```

Start when the guide opens. Include acquisition, dependency setup, native compilation and app changes. Disable networking and restart before accepting the first correct answer. Stop the timer on that answer or on abandonment. An incomplete or assisted attempt stays in the denominator. Keep prepared-bundle trials in a separate directory using `--protocol bundle`. Exit status 2 means the fresh-install claim is unqualified. The observer attests the conditions. The timer cannot establish participant independence or network isolation by itself.
