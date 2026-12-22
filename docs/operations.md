# Install, inspect and operate Gen2 offline

## First local answer

Use macOS or Linux with Python 3.10+ and a local text GGUF. From a source
checkout with [cached build dependencies](../tools/package/README.md), install
the command and the ABI library into `GEN2_HOME` (default `~/.gen2`).

```sh
./gen2 install
export PATH="${GEN2_HOME:-$HOME/.gen2}/bin:$PATH"
gen2 doctor
gen2 plan --model "$PIO_TEST_MODEL" --budget 4096 --what-if 2048
gen2 run --model "$PIO_TEST_MODEL" "Summarize what a database index does."
gen2 shell --model "$PIO_TEST_MODEL"
```

For a compiler-free install, extract the trusted C SDK, then use
`./gen2 install --from-sdk /absolute/path/to/extracted-sdk`. Verify the
distributor's checksums first. The installer copies the library and builds a
standalone Python zip application. The CLI reads `GEN2_LIBRARY` first, then
the installed copy, then the checkout's release library. Leave the override
unset to test an installation. Use `./gen2 bench` in the checkout for suites
that build Rust probes.

In the shell, type `plan`, `load`, `ask your question`, `metrics` or `quit`.
Diagnostics include device information, budgets and the host's candidate IDs.
Use non-sensitive IDs. Model files, installations and model paths are local.

## Approve, update and recover models

Discovery lists candidates without granting permission to run them.

```sh
gen2 models discover "$HOME/models"
gen2 models install approved.json /absolute/path/to/weights.gguf
gen2 models list
gen2 models verify
gen2 plan --output plan.json --what-if 1024 --what-if-context 512
gen2 replay plan.json
gen2 run "Give me a short greeting."
```

The approval file comes from a trusted host. Replace the sample values with
the approved byte length, SHA-256 and actual license.

```json
{"version":1,"id":"assistant","bytes":123,"sha256":"0000000000000000000000000000000000000000000000000000000000000000","license":"Host-approved terms"}
```

Only the explicit install command accepts an HTTPS source. It can continue an
interrupted transfer against a server supporting byte ranges. The installer
checks bytes, hash and GGUF magic before activation. It does not inspect the
license or qualify the backend. Use the plan and run commands to check fit
and actual loading. For an update, install a new digest under the same ID.
The active manifest switches atomically. `gen2 models rollback assistant`
rechecks and restores the previous version. The command retains old objects
on disk so existing handles can finish. Retire unused files only after old
readers exit. Keep the store private, on a single filesystem.

Use `--catalog installed.json` for the [indexed catalog](embedded-runtime.md#index-an-approved-local-catalog)
or host-provided quality scores and workload constraints. `replay` renders
the recorded decision offline. `--what-if` asks a fresh runtime to recompute
under a second budget. Use `--what-if-context` independently or together
with the budget. Available RAM can differ between snapshots. A missing
or incompatible library causes `doctor` to exit unsuccessfully.

## Run the runtime on a worker

The `inference-only` Cargo feature selects llama.cpp without the default Hub
and agent features. Use `default-features = false` in the dependency.
`Runtime::monitor_device(true)` starts a two-second sampling worker. Keep
its guard alive and drop it on a worker to join it. On macOS it samples
thermal state, low-power mode, power source and memory pressure. On iOS it
samples thermal state and low-power mode. Other platforms use process memory
pressure and the host's explicit signals. Passing true also suppresses
opportunistic work on battery. A restriction from either source wins.

```rust
use gen2::{Runtime, planning::DeviceStatus};
use std::time::{Duration, Instant};

let runtime = Runtime::builder().execution_history(32).build()?;
let monitor = runtime.monitor_device(true)?;
let status = DeviceStatus::read();
let job = runtime.load_with("model.gguf")
    .prewarm_model(Instant::now() + Duration::from_secs(10))?;
let model = job.wait()?;
let answer = model.generate("Say hello.").max_tokens(16).text()?;
drop(monitor);
```

Dropping a prewarm job requests cancellation. An in-flight native operation
may finish. Matching foreground requests can join the same reserved load.
Failed loads release the charge. Image restores also join, while initial
image loads remain separate. Native evictions can still hold admission.
Use `Runtime::builder().cost_based_eviction(true)` to consider measured reload
cost per MiB. The default remains least recently used. For explicit cache
preparation, see [session residency](session-residency.md).

## Retain measured decisions

Use `request.require(capabilities).classify()` to infer tools, extraction or
assistant from declared mechanisms. Explicit tasks take priority. Call
`DeviceProfile::open(private_directory, driver_build)` on a worker. Include a
host build ID and the accelerator driver version. The profile also binds the
OS family, architecture, hardware profile, runtime and native revision.
Change the supplied build ID after a driver update. Only one writer can open
a profile. A checksum failure opens an empty table and sets `recovered()`.

Use `profile.trial(&request, workload)` with a digest-approved request,
execution history, task and expected length. Follow the [verified trial
lifecycle](embedded-runtime.md#record-a-verified-trial), replacing
`trial.record(&mut table, ...)` with `profile.record(&mut trial, ...)`. Each
recorded outcome atomically saves the bounded table. Poll pending trials
after teardown. On a write failure retry `profile.save()`. Use
`profile.forecast(key)` to inspect reliability and measured length. The
qualified reply path `profile.plan(&request, workload, holdout, max_tokens)`
requires independent holdout evidence. It never schedules synthetic traffic.

## Compare a device with itself

```sh
gen2 matrix --model "$PIO_TEST_MODEL" --model "$GEN2_LFM3_MODEL" --rounds 10 --output current.json
gen2 compare reviewed.json current.json --limit 10
```

The runner starts a fresh process for each model, then measures a new
conversation sharing the same loaded weights. Order alternates each round.
Hashing weights before launch warms the filesystem cache. The cold timer
includes process startup and load. The warm timer starts just before the
turn. Both include polling and text delivery. Reports contain hashes, hardware,
counts and clocks. A partial run stays marked incomplete. The comparison
rejects changed hardware, OS build, Python version, model digest, workload,
incomplete records and mismatched completion lengths. A median increase over
the requested percentage exits nonzero. This threshold is an engineering
alert. Repeat on an idle device before accepting a performance claim.

The [performance workflow](../.github/workflows/embedded-performance.yml)
requires a trusted dedicated self-hosted runner labeled `gen2-bench`.
Provide the paths above, `GEN2_BASELINE`, `GEN2_LLAMA_BENCH`, cached build
inputs and a pinned Qwen or Llama control. Set repository variable
`GEN2_DEVICE_LAB=enabled` to run weekly comparisons on main. Set
`GEN2_WEEKLY_SOAK=enabled` for the sustained test. The runner needs more than
72 uninterrupted hours. Without a runner, the same [benchmark commands](../benches/README.md)
work locally. A two-cycle smoke run proves no long-duration guarantee.

## Qualify a dependency change

The [upgrade workflow](../.github/workflows/dependency-qualification.yml) refreshes
compatible Cargo dependencies in a disposable checkout. It checks the pinned
native revision, both runtime profiles and existing ABI clients, and saves
the candidate lockfile diff for review. It cannot change main. Treat a
native revision change as a separate review and repeat the device matrix
before adopting the upgrade. For an unpublished version, follow the
[isolated registry rehearsal](../tools/package/README.md#verify-rust-registry-archives).

## Compare two resident backends

For equivalent, approved local models in the same runtime, call
`runtime.select_resident(&[(&a, costs_a), (&b, costs_b)], required, length, power)`.
Use the selected handle for the next request. Inspect `alternatives` when no
model qualifies. A capability mismatch and a model needing restoration have
different outcomes. Inspection never starts a download, restores weights or
issues a synthetic prompt. Residency may change after the call. Check the
actual execution result.

Supply the expected number of output tokens and matching warm costs.
The planner adds the time to first visible text to the time for the remaining
tokens. With `Power::Saving` or a low-power signal, known whole-turn energy
costs take priority. Without any eligible energy measurements the planner
uses latency. Check `ranked_by_energy` before attributing a choice to energy.
The caller decides which models are interchangeable and supplies the energy
measurements.

Use [compare_resident](../examples/compare_resident.rs) to collect warm
latencies for a synthetic, eight-token task. Both models must fit together.
For two Qwen3 variants on Apple silicon, run the following.

```sh
cargo run --locked --release --features backend-mlx --example compare_resident -- \
  /path/to/Qwen3-0.6B-Q4_K_M.gguf /path/to/qwen3-0.6b-4bit
```

The example alternates the order, discards the first pair and uses the
median complete turn from the remaining five samples for each model.
It refuses early stops. One M4 Pro run under concurrent build load measured
57 ms total for the GGUF variant and 117 ms for MLX. First visible text
arrived at 33 ms and 23 ms respectively on those median turns. The planner
selected the GGUF handle for eight tokens. The formats, tokenizers and
templates can differ. Repeat on an idle device for deployment decisions.

After a serious or critical reading the device monitor keeps the effective
thermal policy at least serious for five seconds from the last such sample,
then at least fair for another five. Foreground work can continue during
recovery. This lets background generation resume before cache preparation.
`DeviceStatus::read()` reports raw sensors. `host_state()` shows the effective
policy and whether a recovery delay is active.

## Compare host builds

Use the [standalone consumer](../tools/package/README.md) with fresh target
directories. Match deployment target, Cargo jobs and native archive settings.
The following Apple silicon runs used the stripped debug consumer with the
Qwen3 0.6B text model and cached dependencies. Each executable returned text.

| Configuration | Build seconds | Executable bytes |
| --- | ---: | ---: |
| Default features with native archive, four Cargo jobs | 74.9 | 61,883,440 |
| Local inference with native archive, four Cargo jobs | 67.6 | 40,553,920 |
| Local inference from source, six Cargo jobs | 64.0 | 40,577,440 |
| Local inference with native archive, six Cargo jobs | 28.8 | 40,554,400 |

Concurrent work varied between runs. These observations establish the
packaging paths and size difference on one host. Time a series of clean
builds with a fixed job count before setting a regression threshold.

## Choose between local engines before loading

Use one `Runtime::local_router()` per workload. Register a `LocalVariant`
for each approved, interchangeable local path with a distinct opaque ID,
the actual backend name, available capabilities, memory requirement,
estimated startup duration and warm first-text and decode costs. Keep
the files and all contents of bundle directories immutable. For catalogs
that require a pinned digest, quality floors or a specific context, use
the verified `Runtime::auto()` flow. Router registration alone cannot
establish those guarantees.

Call `explain(required, expected_tokens, power)` on the router. Its
`RouteSnapshot` has no paths or prompt text. Change the available memory,
power-saving flag or token estimate on a copy and call `ranked()` to
simulate a different device state. Keep IDs free of personal information.
Only live requests can load a model. The router's text-only
`generate(prompt, expected_tokens, max_tokens, power)` checks the current
catalog and admission again. It may try another approved path after a
recoverable load error. Once generation begins it never replays the input.

The router tracks setup time by source and destination and learns
first-text and per-token costs separately for cold and resident requests
under each power policy. Supply an estimate for the expected length,
and a separate hard maximum. The first reply includes observed setup,
wall time and optional energy. Energy samples cover the whole process
during generation, including other threads. Only compare like workloads.
A router forgets observations when dropped. Use DeviceProfile for durable
calibration of verified configurations. The
[real routing tests](../tests/cold_router.rs) illustrate both engines.

Use `Candidate::descriptor()` for catalog fields and
`Model::descriptor()` for observed native placement. A pending digest
still needs verification. Sample `Runtime::metrics()` from a worker to
see the host signals, admission ledger and optional device counters.
RSS, physical footprint and device usage can overlap. Never sum them.

## Control retention and background work

A turn's priority handle can pause or resume an individual invocation.
Pausing takes effect at a scheduling boundary. Buffered events may
still arrive. Cancellation and start deadlines continue to apply.
`SessionStore::prewarm_next(priority)` predicts the next history from
repeated transitions in the current store epoch. It uses the bounded
hot tier and does not allocate a native context.

For repeated GGUF text prompts set `GEN2_TOKEN_CACHE_BYTES` before
loading the model. The default is zero. Each model retains at most
32 token rows and 1 MiB of token storage. Token IDs can recover user
text. Keep caching off for workloads that prohibit retention.
Call `stream.without_collected_speech()` before iterating if the consumer
plays each audio event immediately. The returned response omits subsequent
PCM. The C stream already selects this mode. The ordinary Rust stream
keeps the complete response.

See [measurements and reproduction](plans/matrix-verification.md) for
device-specific placement, resource and media checks.
