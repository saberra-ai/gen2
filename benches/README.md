# Run a Gen2 benchmark

Run `./gen2 bench` at the repository root on macOS or Linux. Use Python 3.10
or later, the [Rust and llama.cpp build tools](../README.md), an initialized
native submodule, cached Cargo dependencies, and a local text GGUF. Cargo uses
`--release --locked --offline`. The CLI disables the Hugging Face feature.

Preview a suite without a model, build, or output directory.

```sh
./gen2 bench --suite cold --dry-run
```

For a smoke test, set the path to your installed weights. Use
`--model PATH` to override `PIO_TEST_MODEL` for a single run.

```sh
export PIO_TEST_MODEL="$HOME/models/qwen3-0.6b-gguf/Qwen3-0.6B-Q4_K_M.gguf"
./gen2 bench --suite cold
./gen2 bench --suite soak --duration smoke
```

Run the other suites individually. For parity, build the pinned reference
once with [build-llama-bench.sh](build-llama-bench.sh), or point
`GEN2_LLAMA_BENCH` at a matching executable.

```sh
./gen2 bench --suite cold --model "$HOME/models/gen2-qualification/LFM3-1.7B-Q4_K_M.gguf"
./gen2 bench --suite parity
./gen2 bench --suite contention
./gen2 bench --suite memory
./gen2 bench --suite cancellation
./gen2 bench --suite soak --duration 5m
```

## Choose a suite

| Suite | What the probe measures |
| --- | --- |
| [cold](../examples/embedded_runtime.rs) | One fresh process and session. `launch_to_first_text_us` runs from process launch to the first non-whitespace character of streamed text. It excludes the build. `turn_first_visible_us` uses the runtime's turn clock. `backend_first_token_us` starts at backend prefill. The OS file cache may be warm. |
| [parity](results/README.md) | Warm pp512 and tg128 throughput against the pinned llama-bench on the same file. The probe reports backend TTFT. The summary gives Gen2 throughput as a percentage of llama-bench. Check the summary’s `warnings` array before using the numbers. The suite fails if the comparison is missing or invalid. |
| [contention](../tests/fairness.rs) | Foreground time to visible text alone and with two active background turns. The probe checks peer progress over 20 measured pairs. It accepts only the [pinned Qwen3 and Llama files](fixtures/embedded/models.json). |
| [memory](soak/README.md) | Two measured load and eviction cycles under synthetic memory pressure. The checker verifies snapshot trims, cache readmission, owner counts, and teardown. Use a model with snapshot support. |
| [cancellation](../tests/responsiveness.rs) | Twenty cancellations in each of prefill and decode after warmup. The report separates cancellation submission, terminal response, and controller slot release. |
| [soak](soak/README.md) | Repeated load, cancel, recovery, restore, and eviction with turn analysis and resource audits. The runtime budget is 4,096 MiB. |

Only `soak` accepts `--duration`. The default `smoke` or `0` runs at least two
measured cycles after warmup. Use whole seconds or a suffix such as `30s`,
`5m`, or `24h`. The probe finishes the current cycle before stopping. The
checker applies its duration checks for `24h` and `72h`. Other durations use
the smoke checks and verify elapsed time.

## Inspect the evidence

Each run prints a fresh directory under `target/gen2-bench/`. Use
`--output PATH` to name a new directory. Read `run.json` for the plan and
`probe.log` for diagnostics. The CLI prints and saves `summary.json` only
after the probe and its checks succeed. A failed run exits nonzero.

Cold keeps the reply and session alongside the execution report in
`probe.log`. Parity keeps the comparison in `probe.log` and leaves tracked
results untouched. The other suites save `records.jsonl` for replay with
[responsiveness.py](responsiveness.py) or [soak/check.py](soak/check.py).

Run the CLI tests without model files.

```sh
python3 -B -m unittest discover -s benches -p test_suites.py
```
