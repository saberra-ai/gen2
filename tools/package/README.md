# Check the package a host consumes

Use a Git checkout with its pinned submodule. A crates.io tarball of Gen2
drops both local wrapper paths. The published 0.1.156 wrappers lack the
fork's audio API, including `start_mtmd_audio_input`. Use Git or a path
dependency until matching wrappers and their native source ship on the
registry. The registry check in CI intentionally propagates verification
failures. Run it in a clean checkout with `cargo package --list` and
`cargo publish --dry-run`. Inspect `target/package/gen2-*/Cargo.toml`
and the package's Cargo.lock to see which wrappers Cargo selected.

## Build and reuse a local native package

These commands require an Apple silicon Mac, Python 3, Xcode command line
tools, and an initialized source checkout. Install CMake for the source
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
python3 - "$work" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
source, prebuilt = [json.loads((root / f"{name}.json").read_text()) for name in ("source", "prebuilt")]
assert source["reply"] == prebuilt["reply"]
print(source["reply"])
PY
```

Set `GEN2_LLAMA_PREBUILT` to that absolute directory in the host's Cargo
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
