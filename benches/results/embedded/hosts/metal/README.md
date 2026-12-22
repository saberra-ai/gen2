# Precompile the embedded Metal library

An optional macOS build can load Metal kernels from the binary on first GPU use. On a shared Apple M4 Pro, loading that library took a median **6.5 ms** in an isolated test. Compiling 36 fresh shader sources took **10.78 s**. With identical inputs on a second call the source compiler took **10.6 ms**. A warm driver cache can already make startup fast.

The original experiment used opt-in builds. [Current release builds](../../../../../docs/metal-startup.md) can enable precompilation automatically. The debug C library grew by 17.1 MiB, from 47,258,032 to 65,239,968 bytes. Precompilation covers the kernel library. The driver can still spend time preparing individual pipelines during the first prompt.

## What the experiment measured

The [library probe](../../../../hosts/metal_libraries.m) loaded the binary with Metal's data API. For each launch it appended a fresh UUID in a comment to each generated shader. It passed all 36 sources to the runtime compiler in parallel, then repeated the same inputs. The probe left the system cache alone. The source timing includes collecting public function names. The binary timer covers the load call. Each of the [three runs](isolated.jsonl) found the same set of 1,258 names on all paths. Compilation took 10.65–10.84 s for the changed inputs and 10.4–11.5 ms for the repeats. Binary loads took 6.3–6.6 ms.

This reproduces a delay on the scale of the [earlier first-context outlier](../prefill/README.md#timing-boundaries). It cannot identify the exact cause of that earlier delay. Matching names checks kernel availability. The model runs below check selected kernels in use.

## Fresh processes with ordinary driver caching

The [Python runner](../../../../hosts/metal_startup.py) launched one process per build, model and code. It alternated build order across six codes and used the installed Python package with debug native builds. Each process opened a verified Q4_K_M catalog with a 4,096 MiB budget, 2,048 context tokens, a 29-layer GPU request and the first_text preference. Both requests used the same input in separate empty sessions, greedy decoding, reasoning off and a 16-token cap.

| Model | Build | Setup | First context | First text | Slowest first text | Second session first text |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | Source | 467 ms | 31.8 ms | 65.1 ms | 85.0 ms | 45.1 ms |
| Qwen3 0.6B | Precompiled | 471 ms | 25.0 ms | 61.8 ms | 364.1 ms | 50.5 ms |
| Llama 3.2 3B | Source | 1,342 ms | 31.8 ms | 154.6 ms | 166.0 ms | 135.3 ms |
| Llama 3.2 3B | Precompiled | 1,356 ms | 25.5 ms | 150.4 ms | 298.7 ms | 133.7 ms |

Times are medians across six launches per row except for the slowest column. Setup covers opening and loading the catalog after the client loads the library. First text starts at turn submission and includes context creation. It ends on the first nonblank text seen by a caller polling at 1 ms intervals. Both sessions processed all prompt tokens. All [48 replies](pairs.jsonl) stopped naturally and returned the exact code after trimming. Builds and endurance runs shared the Mac. The driver cache state was uncontrolled. No launch here reproduced a ten-second delay. The ranges overlap and the slowest first text was worse on the precompiled build for both models.

The runner checks the library symbols and requested placement. The labels identify the build. A device can still fall back to source. On this host the [release test](../../../../../tests/metal_startup.rs) separately verified Metal offload, one precompiled initialization, no CPU initialization and source fallback with BF16 disabled. The [device test](../../../../../tools/package/metal-startup.m) rejected binary loading, retried from source and checked concurrent access.

## Reproduce

Replay the recorded host timings from the repository root without weights.

```sh
(cd benches && python3 -B -m hosts.metal_startup --replay results/embedded/hosts/metal/pairs.jsonl)
python3 -B -m unittest discover -s benches -p test_metal_startup.py
```

To collect new runs, use the [Python package](../../../../../bindings/gen2-python/README.md) and the [pinned models](../../../../fixtures/embedded/models.json) in `PIO_TEST_MODEL` and `PIO_TEST_SECOND_MODEL`. Use a macOS 14+ Metal device with BF16 and the tensor API disabled in llama.cpp. Check [build requirements and fallback](../../../../../tools/package/README.md#optional-metal-precompilation).

```sh
set -eu
work=$(mktemp -d)
ffi=bindings/gen2-ffi
for mode in 0 1; do
  GEN2_PRECOMPILE_METAL=$mode cargo build --locked --offline --manifest-path "$ffi/Cargo.toml"
  cp "$ffi/target/debug/libgen2_ffi.dylib" "$work/$mode.dylib"
done
export GEN2_PRECOMPILE_METAL=1
GEN2_TEST_METAL_LIBRARY=precompiled cargo test --release --offline --locked --test metal_startup -- --ignored
GGML_METAL_BF16_DISABLE=1 GEN2_TEST_METAL_LIBRARY=source cargo test --release --offline --locked --test metal_startup -- --ignored
lib=$(find "$ffi/target/debug/build" -name gen2.metallib -print -quit)
test -n "$lib"
out=$(dirname "$(dirname "$(dirname "$lib")")")
GEN2_TEST_METAL_LIBRARY=precompiled sh tools/package/test_metal.sh "$out"
xcrun --sdk macosx clang -Wall -Wextra -Werror -fobjc-arc -framework Metal -framework Foundation \
  benches/hosts/metal_libraries.m -o "$work/probe"
for i in 1 2 3; do
  "$work/probe" "$lib" "$out"/build/ggml/src/ggml-metal/autogenerated/*.metal
done
cd benches
python3 -B -m hosts.metal_startup --libraries "$work/0.dylib" "$work/1.dylib" > "$work/pairs.jsonl"
python3 -B -m hosts.metal_startup --replay "$work/pairs.jsonl"
```
