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
gen2 plan --output plan.json --what-if 1024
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
under a second budget, so available RAM can differ between snapshots.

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
