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
planned handle for the same model. The probe requests cancellation as
soon as it receives the first text delta. It requires a single terminal
event and a final response that both report `Cancelled`. A turn that
finishes first fails the run. Check the cycle and controller timings on
that assertion if available. The probe checks the cancellation,
recovery and post-restore reports against their analyses, verifies that
they share a load ID, and checks that the first has left the two-entry
history by the end of the cycle.
The next cycle must receive a new load ID. The checker verifies three
analyses per cycle and rejects a mid-run change of mode. Older logs count
as zero analyses. Without the variable the probe keeps the original load
path with diagnostics disabled. Compare memory only within the same mode.

With `resource-audit`, each timed cycle records `Model::info().offload` after preload. The checker reports the layer count, backend and device and rejects a change across reloads. A zero GPU layer count identifies CPU placement. A null value or a missing field in older logs leaves placement unknown. For llama.cpp this is the loader’s report based on its configuration and detected devices. It cannot show which processor executed every operation.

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

## Check temporary requests before eviction

An idle sample after eviction can hide a stranded session. Set
`GEN2_SOAK_ONESHOT=1` with `resource-audit` to run three independent
requests while a conversation holds one of two slots. The first request
stops at one token. After the first visible text, the probe cancels the
second request and drops the third stream without draining it.

```sh
GEN2_SOAK_ONESHOT=1 GEN2_SOAK_ANALYSIS=1 GEN2_SOAK_PRESSURE=1 \
  cargo run --release --locked --example embedded_soak --no-default-features \
    --features backend-llamacpp,resource-audit -- 300 > mixed.jsonl &&
  python3 -B benches/soak/check.py --require-one-shot mixed.jsonl
```

The probe waits up to five seconds for cleanup at each checkpoint.
It verifies one active session, unchanged resident charges and one MiB
of working memory plus any cache reservation. It then continues the
original conversation. The warm append counter must increase by one,
and the skipped token count must increase. When history is enabled,
the turn report must agree. Omit the analysis and pressure variables
to test with diagnostics and snapshots disabled.

With reuse off, each cycle records cumulative owner counts under `one_shot.before`,
`capped`, `cancelled` and `dropped`. The checker requires each temporary
call to create and release one session, context, stream and token puller.
The model and reservation stay live. It reports three checks per cycle
and the shortest reused prefix across cycles. Use `--require-one-shot`
to reject logs without this evidence. The five-second bound checks
eventual cleanup. Measure [cancellation latency](../results/embedded/latency/README.md#cancellation)
separately.

## Check cleared contexts under pressure

`GEN2_SOAK_CONTEXT_REUSE=1` enables the temporary requests and opts into [cleared context reuse](../../docs/embedded-runtime.md#preview-an-independent-generation). The probe keeps a live conversation in one slot. Each temporary request occupies the other slot, with a fresh session and a fresh sampler.

```sh
GEN2_SOAK_CONTEXT_REUSE=1 GEN2_SOAK_ANALYSIS=1 GEN2_SOAK_PRESSURE=1 \
  cargo run --release --locked --example embedded_soak --features resource-audit -- 0 > reuse.jsonl &&
  python3 -B benches/soak/check.py --require-context-reuse reuse.jsonl
```

| Checkpoint | Contexts created since prior checkpoint | Live contexts | Expected result |
| --- | ---: | ---: | --- |
| `before` | | 1 | Original conversation stays resident |
| `capped` | 1 | 2 | One token completes and leaves a cleared allocation |
| `repeated` | 0 | 2 | A different prompt reuses and clears the same allocation |
| `cancelled` | 0 | 1 | Cancellation releases the borrowed allocation |
| `dropped` | 1 | 1 | Dropping the stream releases its newly allocated context |

The probe requires the planner to authorize each attempt. With analysis enabled it compares the dispatch schedule with the preview and checks the native operation counts and terminal outcome. The log records the owner snapshots. The checker rejects a missing or unexpected creation, a leaked allocation, a missing checkpoint or a mode change. `context_reuse_checks` counts complete sequences and `one_shot_checks` counts individual requests. Omit `GEN2_SOAK_ANALYSIS` to exercise the same ownership rules without recording history.

## Trace allocator regions on macOS

To investigate an idle RSS increase, set `GEN2_SOAK_REGIONS=1` on an instrumented run. The example samples after the warmed baseline, at the first idle checkpoint in each 15-minute window and at teardown. It calls `/usr/bin/vmmap -summary -pages` after reading RSS and stores only the page size and resident page counts for `MALLOC_LARGE (empty)` and `MALLOC_SMALL (empty)`. An absent size class contributes zero pages. A failed command or missing allocator summary stops the run.

```sh
GEN2_SOAK_ANALYSIS=1 GEN2_SOAK_PRESSURE=1 GEN2_SOAK_CONTEXT_REUSE=1 GEN2_SOAK_REGIONS=1 \
  cargo run --locked --release --example embedded_soak --features resource-audit -- 0 > regions.jsonl &&
  python3 -B benches/soak/check.py --require-regions --require-context-reuse regions.jsonl
```

`--require-regions` checks the cadence and a consistent page size. It reports `region_samples` and the change from baseline to teardown in `empty_region_delta_kib`. Sampling can perturb timing and allocation behavior. Keep the raw RSS checks in place. Do not subtract these pages from RSS or treat them alone as proof of a leak.

## Compare live heap and RSS at a known placement

Set `GEN2_SOAK_GPU_LAYERS=0` to pin model weights to the CPU or provide an exact GPU layer count for the selected model. This requires planned loading and `resource-audit`. The probe checks the loader report at both preloads in every cycle, including warmup. The checker rejects missing placement under `--require-gpu-layers N`. Leave the variable unset for automatic placement. Disabling Gen2’s default features alone does not establish placement.

On macOS, `GEN2_SOAK_HEAP=1` adds the process-wide block count, bytes in use and bytes allocated across malloc zones. Each sample uses `malloc_zone_statistics` after the RSS reading and before any region scan. The statistics include the checkpoint being serialized. Compare like checkpoints in the same process. These measurements exclude some native mappings and device allocations. The allocator can reserve more memory than the application uses.

```sh
cargo build --release --locked --example embedded_soak --features resource-audit
GEN2_SOAK_HEAP=1 GEN2_SOAK_REGIONS=1 GEN2_SOAK_GPU_LAYERS=0 \
  GEN2_SOAK_ANALYSIS=1 GEN2_SOAK_PRESSURE=1 GEN2_SOAK_CONTEXT_REUSE=1 \
  target/release/examples/embedded_soak 120 > cpu.jsonl &&
  python3 -B benches/soak/check.py --require-context-reuse --require-regions \
    --require-heap --require-gpu-layers 0 cpu.jsonl
```

With heap sampling enabled the checker requires the same fields throughout, including the warmed baseline and teardown. It reports the idle range of live bytes and signed changes in live bytes and blocks at teardown. `--require-heap` rejects logs without samples. Rising hourly minima for either live measure fail the run independently of RSS. Six consecutive idle samples with identical positive increases in both live bytes and block count also fail the run. This detects the historical token leak even in a short run. Reserved capacity alone does not trigger this check. A failure warrants investigation. See the [recorded growth and placement checks](../results/embedded/soak/heap/README.md).

## Isolate memory after repeated model loads

On macOS use the [reload probe](../../examples/embedded_soak/reload.rs) to compare four separate processes without generating text. Each process records a warm operation at cycle zero, the requested number of further operations, then teardown. Use a fresh directory per launch. Set `PIO_TEST_MODEL` to one local GGUF.

```sh
cargo build --release --locked --example embedded_soak --features resource-audit
out=$(mktemp -d)
for mode in inspect vocab native managed
do
  GEN2_SOAK_HEAP=1 nice -n 12 target/release/examples/embedded_soak \
    --reload-only "$mode" 8 > "$out/$mode.jsonl" || exit 1
done
python3 -B benches/soak/reloads.py "$out"/*.jsonl
```

The probe hashes the file before the first operation. It samples heap and allocator regions at every checkpoint. The `vocab` and `native` modes use llama.cpp directly with zero GPU layers and memory locking requested. The `managed` mode holds one Gen2 handle, preloads with a 2,048-token context, then evicts. The ledger must return to zero every time. Use `inspect` to measure the effect of repeated admission checks without loading a model.

Compare the last cycle and teardown separately with cycle zero. The [recordings](../results/embedded/soak/reloads/README.md) include reversed launch order. No inference occurs. These logs cannot qualify a duration or substitute for the pressure workload.

For the [macOS vocabulary comparison](../results/embedded/soak/reloads/mapped/README.md),
use the managed path with eight reloads. Compare the absolute idle RSS
after the eighth reload as well as its change from cycle zero. The mapped
tables are outside the malloc statistics while live. Check RSS and the
native release test separately. Keep the ordinary sustained growth checks
enabled.

For the [index comparison](../results/embedded/soak/reloads/indexes/README.md),
repeat the same managed test in both launch orders. Compare resident empty
small pages at the last idle checkpoint in addition to the change from cycle
zero. The two builds both map the large vectors. A low delta can hide
substantial idle RSS already present at cycle zero. Replay the mixed
pressure logs separately.

For [CPU repacking](../results/embedded/soak/reloads/repack/README.md),
record the full managed loop and the separate [reply probe](cpu_reply.rs).
The initial managed sample begins with a loaded model. Compare cycles
one through eight. Verify that a faster reload also helps a caller waiting
for a complete answer. Keep the preload and generation intervals separate.

## Record a pinned process

[qualify.py](qualify.py) runs one audited executable in a fresh directory.
Set `PIO_TEST_MODEL` to a [pinned local file](../fixtures/embedded/models.json).
Keep the executable and model unchanged until replay. Build once and use a
dedicated copy if other builds will replace it.

```sh
cargo build --release --locked --features resource-audit --example embedded_soak
dir=$(mktemp -d)
cp target/release/examples/embedded_soak "$dir/"
set -- "$dir/embedded_soak" "$dir/run" --duration smoke --model qwen3-0.6b --gpu-layers 0
python3 -B benches/soak/qualify.py "$@" &&
  python3 -B benches/soak/qualify.py "$@" --verify > "$dir/replay.json" &&
  cmp "$dir/run/summary.json" "$dir/replay.json"
```

For longer runs use a fresh directory with `--duration 24h` or `--duration 72h`.
From a second shell repeat the same arguments with `--progress` to check
complete records while the child runs. A partial final line can appear during
a write. The reader flags it and checks again on the next invocation. A
progress report always says `incomplete`. Check the PID in `process.json`
separately for liveness. An interrupted run cannot resume or qualify.

The runner enables turn analysis, pressure, context reuse and explicit GPU
placement. On macOS it also requires heap and region samples. The raw checker
accepts `--require-analysis` and `--require-pressure` to enforce three analyses
and one trim per timed cycle. Use `--require-context-reuse` and
`--require-gpu-layers 0` with these flags for the CPU profile.

The [smoke archive](../results/embedded/soak/heap/qualified-smoke/summary.json) shows the
record format. Replay checks the OS family, architecture, model and binary
hashes against the profile, a successful process exit, the log digest, elapsed
time on both clocks and all teardown checks. Keep stderr, hardware details,
source revision and build settings alongside the run. These local records
detect accidental changes. They do not authenticate a third-party machine.

## Duration and release checks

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
The checker reports the first four rising minima for each affected metric,
even if later samples fall. Hours start at zero. For example, hours 1–4
cover elapsed times from one hour up to five hours. Inspect the samples
and owner counts around that interval. A smoke run cannot meet the
72-hour threshold.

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

## Check token buffers at process exit on macOS

Use the same pinned Qwen file for the two-cycle smoke run below. The
`leaks` tool enables allocation tracking, which changes memory use and
timing. Keep this diagnostic separate from duration and latency runs.

```sh
cargo build --offline --locked --release --features resource-audit --example embedded_soak
GEN2_SOAK_ANALYSIS=1 GEN2_SOAK_CONTEXT_REUSE=1 GEN2_SOAK_PRESSURE=1 \
  leaks -q --noContent --atExit -- target/release/examples/embedded_soak 0 > exit.log 2>&1
rc=$?
grep 'leaks for' exit.log
grep '^{' exit.log > exit.jsonl
python3 -B benches/soak/check.py --require-context-reuse exit.jsonl
test "$rc" -eq 0
```

Require a successful probe, a complete smoke replay and zero reported leaks.
A balanced ownership log alone missed a leaked token buffer on the error
path. The probe creates seven sessions in warmup and seven per timed
cycle. If an allocation survives each session, use the stacks in
`exit.log` to locate it. Also test the raw byte decoder with each
[pinned model](../fixtures/embedded/models.json) through `PIO_TEST_MODEL`.

```sh
cargo test --offline --locked -p gen2-llama-cpp-2 --lib --features mtmd,llguidance \
  -- --ignored token_bytes_keep_nul_and_retry_long_pieces
```
