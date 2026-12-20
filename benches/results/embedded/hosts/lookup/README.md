# Copying a passage through the Python wheel

On a shared M4 Pro, prompt lookup cut the median time to finish a warm 22-token copy from 105 to 51 ms on Qwen and from 322 to 278 ms on Llama. Each comparison used the same greedy decoding settings with a 32-token cap. Both paths returned the exact requested text and the same stop reason in all 16 pairs.

| Q4_K_M model | Median first text, ms | Median finish, ms | Native decode calls | Faster pairs with lookup |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3 0.6B](qwen.jsonl) | 24.1 → 19.2 | 104.5 → 51.2 | 22 → 6 | 8/8 |
| [Llama 3.2 3B Instruct](llama.jsonl) | 76.6 → 76.0 | 321.9 → 277.7 | 22 → 16 | 7/8 |

Each arrow compares ordinary decoding with a 16 ms soft budget per lookup block. The target model checked the proposals. Qwen accepted 16 tokens across five blocks on every copy. Llama exceeded the budget twice on every copy, reduced the proposal limit and stopped proposing after accepting six tokens. Its slowest lookup copy took 345.4 ms against 317.0 ms for the paired control.

The [measurement script](../../../../hosts/lookup.py) opened a fresh handle for each arm, loaded the model and established the same conversation with a short greedy reply. It alternated arm order and required warm reuse. Time starts at submission of the copy request and includes Python polling. First text means the first nonblank fragment. Finish includes draining the stream. Model loading, the seed turn and reading the final report are outside the timed interval. There was no advance prompt preparation.

The first token follows ordinary decoding. A small difference in first-text medians on eight pairs cannot establish a first-token speedup. This single repeated passage tells us little about original writing, sustained load, cancellation or quality on other prompts. See the [native workload comparison](../../lookup/README.md) for edits and free writing.

## Reproduce

Use the [pinned models](../README.md) and install the [Python wheel](../../../../../bindings/gen2-python/README.md). Run once per GGUF with `PIO_TEST_MODEL` set to its path. The script stops on a copy mismatch.

```sh
cargo build --locked --offline --manifest-path bindings/gen2-ffi/Cargo.toml --features llama-prompt-lookup
export GEN2_LIBRARY="$PWD/bindings/gen2-ffi/target/debug/libgen2_ffi.dylib"
python3 -B benches/hosts/lookup.py > pairs.jsonl
```

The recorded runs used macOS 26.3 arm64, 64 GiB, Python 3.13.14, Rust 1.98.0, a debug library and llama.cpp `8642541`. The machine also ran other reliability probes. Automatic placement was enabled. Placement was not recorded per turn. The library SHA-256 was `f6aea1cf4111ef6e2993613d18c0a194c0508a7c5340bbb3157540034df76edc` and the wheel SHA-256 was `efbfe529147e2ac7f3b1ebd4da1eebd069a36bb6c6c7e66afd7ef8fafd795394`.
