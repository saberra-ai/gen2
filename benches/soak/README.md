# Run a local text soak

Use a macOS or Linux host with Python 3, `ps`, and the local llama.cpp
toolchain. Set `PIO_TEST_MODEL` to a supported local GGUF. The smoke
fixture is Qwen3-0.6B-Q4_K_M. The runtime budget is 4096 MiB.

```sh
python3 -B -m unittest discover -s benches/soak
cargo run --example embedded_soak --no-default-features --features backend-llamacpp,resource-audit -- 0 > smoke.jsonl &&
  python3 benches/soak/check.py smoke.jsonl
```

Set `GEN2_SOAK_ANALYSIS=1` to exercise planned loads with a 2,048-token
context and two retained reports. Each cycle after the first obtains a new
planned handle for the same model. The probe checks the cancellation,
recovery and post-restore reports against their analyses, verifies that
they share a load ID, and checks that the third report displaces the first.
The next cycle must receive a new load ID. The checker verifies three
analyses per cycle and rejects a mid-run change of mode. Older logs count
as zero analyses. Without the variable the probe keeps the original load
path with diagnostics disabled. Compare memory only within the same mode.

Set `GEN2_SOAK_PRESSURE=1` to keep a 128 MiB scoped cache inside the same
4,096 MiB budget. Use a model that supports session snapshots. Each cycle
verifies that a snapshot exists, publishes a synthetic severe memory reading,
then trims the idle model and snapshots. It publishes a normal reading,
checks that immediate readmission fails and waits for cooldown. The next
cycle must reserve the cache again before reloading weights. This mode
works with or without `GEN2_SOAK_ANALYSIS=1`.

For a pressure run of N cycles the checker expects N trims and N − 1
readmissions. The initial reservation happens at construction. Each idle
sample records `kv_before_trim` in bytes, `kv_bytes` after trim and cumulative
`pressure_trims` and `cache_resumes`. The checker rejects skipped cycles,
empty trims and changes in mode. Older logs without pressure fields remain
valid in the original mode. These samples exercise host signals on demand.
They do not demonstrate how an OS delivers warnings or reclaims memory.

The argument is the minimum active time in seconds. Zero runs two cycles.
For a pilot use 86400 seconds and check the completed log with
`python3 benches/soak/check.py --require-24h pilot.jsonl`. The pilot and
release checks both require instrumented owners, continuous activity
and a clean teardown. They report `24h_observed` and `72h_observed`
respectively. The default smoke check makes no duration claim.

For a release observation run the following
on an otherwise idle host and retain the log, device, compiler, model
digest, runtime revision and features together.

```sh
cargo run --release --example embedded_soak --no-default-features --features backend-llamacpp,resource-audit -- 259200 > soak.jsonl &&
  python3 benches/soak/check.py --require-72h soak.jsonl
```

An instrumented process first runs one untimed warmup cycle and drops
the entire runtime. It samples the host five seconds later to establish
a baseline after native initialization. The timed cycles share a second
runtime in that same process. Each cycle reserves host memory, slows a
stream after its first delta, cancels it, verifies one terminal event,
removes the partial reply, and reuses the session. It releases the
reservation, evicts, reloads, and generates again. After another eviction
it confirms an over-budget reservation fails without losing an existing
reservation. It checks the public admission ledger and runtime counters
at each transition. Each idle record includes process RSS, lifetime peak
RSS, open descriptor count, and thread count. The final record follows
the drop of both the model and runtime.

Only use logs from a successful process exit. Never concatenate runs.
The `resource-audit` feature adds process-wide counters at Gen2 ownership
boundaries. Each idle checkpoint must leave one runtime, one loaded model
handle, one controller and one utility worker. Every cycle must create and release working
reservations, stream cores, llama.cpp model bundles, ordinary text contexts,
backend sessions and token pullers. Moving a context into the puller keeps
the same owner. At idle the KV cache must hold zero bytes. Teardown must
release all four remaining owners. After the same five-second wait,
descriptor and thread counts must be at or below the warmed baseline.
The checker verifies the same run ID
and cumulative counters throughout the file. An uninstrumented log is
accepted only for smoke tests and reports `owners_checked: false`.

The checker rejects gaps over five minutes, incomplete cycles, a missing
teardown, residual runtime charges or sessions, and four strictly increasing
hourly idle minima for RSS, descriptors, or threads.
The last rule flags a trend for investigation. A smoke run cannot meet
the 72-hour threshold.

The summary reports the minimum and maximum RSS across timed idle
checkpoints. The signed `teardown_rss_delta_kib` compares the process
after runtime shutdown with its warmed baseline. It is null when the
probe did not record a baseline. The peak includes warmup and teardown.
Check the order of individual samples in the log before inferring a trend.

The ledger records predicted managed charges at checkpoints. RSS includes
process overhead and omits some device allocations. Review the teardown
and trends separately. Balanced Rust owners cannot rule out
leaks inside native code. The probe does not cover GPU memory, internal
reservation transitions between samples, speculative contexts or other
backends. A 72-hour result records duration and visible checks only.
