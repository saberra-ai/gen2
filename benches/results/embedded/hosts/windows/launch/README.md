# Fresh process to checked answer

Opening a verified catalog with three unused files added about 590 ms to the median opening time for both fixed winners. Each of the 20 matched pairs produced identical text across catalog sizes. The [Qwen3.5 run](qwen35.jsonl) missed the accuracy floor. The [Llama control](llama.jsonl) missed the 1,500 ms launch deadline on every request.

| Fixed winner | Files | Open in ms | First text in ms | Checked answer in ms | Exact | Exact within deadline |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5 0.8B | 1 | 237 (233 to 258) | 896 | 933 (858 to 991) | 2/10 | 2/10 |
| Qwen3.5 0.8B | 4 | 825 (812 to 892) | 1,504 | 1,538 (1,446 to 1,593) | 2/10 | 1/10 |
| Llama 3.2 3B Instruct | 1 | 878 (874 to 905) | 2,635 | 2,690 (2,569 to 2,884) | 10/10 | 0/10 |
| Llama 3.2 3B Instruct | 4 | 1,468 (1,446 to 1,504) | 3,231 | 3,285 (3,219 to 3,340) | 10/10 | 0/10 |

Times are medians over all completed attempts, including incorrect answers. Parentheses give the range. The [host](../../../../../hosts/cold_launch.py) starts a monotonic clock before spawning Python. First text ends at the first nonblank fragment. Checked time ends after the host checks the stop reason and exact text. Open measures only catalog opening. No first launch was discarded. Filesystem and driver cache states are unknown. These are process launches with installed weights.

Each group used ten fresh processes on a shared M4 Pro running macOS 26.3, Python 3.14.7, and the release FFI library at source base `1c6b0fd5`. The records identify the binary by digest. Five endurance jobs were active. The installed client requested zero GPU layers, a 2,048-token context, an 8,192 MiB budget, greedy sampling, and a 16-token limit. Each pair alternated order. Six synthetic inputs recur. The planner received synthetic preference scores to keep the winner fixed. These scores cannot qualify a model.

The other entries were Granite 4.0 350M, MiniCPM5 1B, and Qwen3 0.6B. Registration verifies all files and reads another 1,321,757,152 bytes in this configuration. The timing includes other work during open. This comparison does not isolate digest computation or measure the proposed index. Use the [matrix](../../../../../fixtures/embedded/gamut.json) and [historical controls](../../../../../fixtures/embedded/models.json) to identify the files.

The [smoke records](smoke.jsonl) capture one installed launch each for Granite 350M, Qwen3.5 0.8B, MiniCPM5 1B, and LFM3 1.7B. All four generated text. All missed the exact spaced code. LFM3 returned the correct letters without spaces. An earlier attempt before the LFM3 download finished failed during registration. Collection now checks file presence before starting a series.

## Replay

From `benches`, run the following commands without models.

```sh
dir=results/embedded/hosts/windows/launch
python3 -B -m hosts.cold_launch qwen3.5-0.8b granite-4.0-350m-instruct minicpm5-1b qwen3-0.6b --replay "$dir/qwen35.jsonl"
python3 -B -m hosts.cold_launch llama-3.2-3b-instruct granite-4.0-350m-instruct minicpm5-1b qwen3-0.6b --replay "$dir/llama.jsonl"
```

For live collection, install the current Python wheel and build the FFI library with `cargo build --locked --release` from `bindings/gen2-ffi`. Set `GEN2_LIBRARY` to its absolute path and `GEN2_MODEL_DIR` to the directory of pinned filenames. Set `PIO_TEST_MODEL` and `PIO_TEST_SECOND_MODEL` to the historical Qwen and Llama files. Remove the replay option and its path. Redirect standard output to a fresh JSONL file. Replay that file and check the error count before interpreting results.
