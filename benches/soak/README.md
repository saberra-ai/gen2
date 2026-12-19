# Run a local text soak

Use a macOS or Linux host with Python 3, `ps`, and the local llama.cpp
toolchain. Set `PIO_TEST_MODEL` to a supported local GGUF. The smoke
fixture is Qwen3-0.6B-Q4_K_M. The runtime budget is 4096 MiB.

```sh
python3 -B -m unittest discover -s benches/soak
cargo run --example embedded_soak --no-default-features --features backend-llamacpp -- 0 > smoke.jsonl &&
  python3 benches/soak/check.py smoke.jsonl
```

The argument is the minimum active time in seconds. Zero runs two cycles.
For a pilot use 86400 seconds. For a release observation run the following
on an otherwise idle host and retain the log, device, compiler, model
digest, runtime revision and features together.

```sh
cargo run --release --example embedded_soak --no-default-features --features backend-llamacpp -- 259200 > soak.jsonl &&
  python3 benches/soak/check.py --require-72h soak.jsonl
```

One process owns one runtime. Each cycle reserves host memory, slows a
stream after its first delta, cancels it, verifies one terminal event,
removes the partial reply, and reuses the session. It releases the
reservation, evicts, reloads, and generates again. After another eviction
it confirms an over-budget reservation fails without losing an existing
reservation. It checks the public admission ledger and runtime counters
at each transition. Each idle record includes process RSS, lifetime peak
RSS, open descriptor count, and thread count. The final record follows
the drop of both the model and runtime.

Only use logs from a successful process exit. Never concatenate runs.
The checker rejects gaps over five minutes, incomplete cycles, a missing
teardown, residual runtime charges or sessions, and four strictly increasing
hourly idle minima for RSS, descriptors, or threads.
The last rule flags a trend for investigation. A smoke run cannot meet
the 72-hour threshold.

The ledger records predicted managed charges at checkpoints. RSS includes
process overhead and omits some device allocations. Review the teardown
and trends separately. This workload cannot certify native object counts,
GPU memory, internal reservation transitions between samples, or other
backends. A 72-hour result records duration and visible checks only.
