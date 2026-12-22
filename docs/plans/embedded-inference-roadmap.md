# Gen2 1.0 implementation plan

[Gen2 1.0 public API contract](gen2-1.0-api.md) covers the application interface, compatibility decisions and release tests.

[Implementation status, measurements and open qualification work](embedded-runtime-status.md)

[Current engineering matrix through difficulty 8](engineering-matrix.md) tracks implementation and remaining qualification. See the [earlier difficulty 5 pass](gen2-impact.md) for historical measurements.

**Gen2 is a general-purpose runtime for embedding local AI in software.** A developer should be able to add an offline feature to an existing application without learning how to manage models, GPU offload, memory, or inference queues.

The goal behind "SQLite for local AI" is a familiar integration experience. Add a library, describe the work and the application's limits, and get a result in process. The application owns its data and decides what the result means. Gen2 owns the inference lifecycle and can explain each decision.

**Build the execution planner first.** Start with a single installed model and capture the plan that describes what Gen2 already does. Use the same contract to choose among models, allocate resources, schedule work, reuse state, recover from failures, and learn from results.

[Architecture](#architecture) · [Cold starts](#cold-starts-and-planner-architecture) · [Model matrix](#model-qualification-matrix) · [1.0 targets](#gen2-10-targets) · [Delivery order](#delivery-order) · [First three pull requests](#first-three-pull-requests) · [Rollout](#verification-and-rollout)

Use [Gen2 at eddff569](https://github.com/saberra-ai/gen2/tree/eddff569028967fd9ea69c483751c99feb3b592c) as the implementation baseline. The inspected checkout was at `1bc9f5bb` with uncommitted decision and MLXcel work. Verify the difference with `git log --oneline 1bc9f5bb..eddff569`. Start implementation from a clean branch containing the baseline. Keep the local work separate.

## Architecture

The execution planner owns the choice of configuration and the permitted alternatives. The runtime commits those decisions. Resource checks, session identity checks, and backend validation remain authoritative at execution time.

```mermaid
flowchart TD
    App[Application] --> Runtime[Gen2 Runtime]
    Runtime --> Planner[Execution planner]
    Catalog[Approved local catalog] --> Planner
    Profile[Device performance profile] --> Planner
    Planner --> Plan[Execution plan]
    Plan --> Session[Session manager]
    Plan --> Resources[Resource manager]
    Plan --> Schedule[Scheduler]
    Session --> Exec[Runtime execution]
    Resources --> Exec
    Schedule --> Exec
    Exec --> Backend[Backend interface]
    Backend --> Engines[llama.cpp, MLX, LiteRT-LM, ONNX and plugins]
    Engines --> Device[Hardware]
    Device --> Profiler[Performance profiler]
    Exec --> Profiler
    Profiler --> Profile
    Exec -->|Result and analysis| App
    Exec -->|Eligible failure with fresh state| Planner
```

### Who owns each decision

These are responsibilities within the existing runtime. Introduce small Rust modules as each responsibility needs them. Keep native state on its controller thread.

| Component | Provides to the planner | Applies or records |
|---|---|---|
| Execution planner | Caller goals and a deterministic comparison of legal candidates | Selected configuration, predicted costs, reasons, permitted fallback order, or a typed refusal |
| Resource manager | Live limits, ledger, residency, evictable resources, and power signals | Admission, reservations, leases, eviction, compression budgets, and verified release |
| Session manager | History revision, valid reuse options, token counts, and restore cost | Exact continuation, independent forks, prefix checkpoints, and safe rebuild |
| Scheduler | Queue delay, available slots, device contention, and supported yield points | Priority, fairness, batching, cancellation, and compute permits |
| Performance profiler | Versioned device estimates with sample count and uncertainty | Predicted versus actual costs, failure counts, calibration, and reset |

The backend interface reports support and actual execution settings. Each adapter performs its native operations and returns structured failures. Adding an engine should require a capability adapter and qualification evidence. Keep backend-specific branches out of application code.

### One lifecycle for every entry point

1. **Normalize.** Convert a one-line call, a requirements builder, or an explicit configuration into the same request. Preserve the origin of each constraint. A default can change within policy. A pinned value cannot.
2. **Plan.** Read bounded snapshots of the catalog, capabilities, residency, session, queue, and profile. Filter incompatible candidates before ranking costs. Produce an immutable plan or a refusal with reasons. Preview has no side effects.
3. **Admit.** Validate the plan against current resource limits and model identity. Acquire the needed reservations before allocation. Release partial reservations on every failure. Replan only when policy permits.
4. **Prepare and execute.** At load time choose weights, backend, offload, context allocation, and any resident draft. At turn time specialize that plan for the actual prompt, cache state, scheduling class, and eligible decoding mode. Verify native settings before publishing output.
5. **Settle.** Reconcile history once, release compute and transient memory, and retain only admitted state. Produce one terminal result for the request, even when it took several attempts.
6. **Learn.** Compare the frozen prediction with observations from each attempt. Update the next profile snapshot off the critical path. A failed load can improve a compatibility estimate without counting as a slow decode.

An explicit `Model` keeps its identity through lazy restore. Automatic selection can choose a different approved handle before a new invocation. A replacement after an eligible failure starts a separate attempt from the same uncommitted inputs. Never change weights midway through an attempt. Keep the planner off the per-token path. The scheduler can yield within the approved plan.

Keep the [public API contract](../../api_spec.md). `Runtime` owns resources. The caller owns the `Session`. One `Turn` produces one result. The host controls tool execution, approvals, peer access, history compaction, acquisition policy, and any remote fallback. Gen2 can operate the download and recovery mechanisms within that policy.

## Gen2 1.0 targets

These are aspirational acceptance criteria. Publish results by device, model, quantization, backend, build, and workload. List untested combinations separately. Freeze fixtures before comparing implementations.

| Target | Qualification method |
|---|---|
| Cold completion within the host deadline | Use [the cold protocol](#cold-qualification-protocol). Count correct answers from launch under the approved resource budget. Report first useful output and completion together. |
| Raw decode overhead below 3% | Compute `100 × (1 − Gen2 tokens per second ÷ native tokens per second)` using paired median rates. Match native revision, model, sampling, context, output length, threads, and offload. Keep the existing llama-bench comparison alongside a native control with equivalent sampling. |
| Warm first visible token below 100 ms at p95 | Start at submission before planning. End at the first nonempty text delta. Use a resident model, a retained 2K-token history, and a 32-token user addition with reasoning off. Report rebuilt and contended sessions separately. |
| Cancellation below 20 ms at p95 | Time the cancel signal to compute release. Sample ordinary prefill and decode separately at randomized offsets. Also report time to terminal delivery and the longest native call. |
| Zero managed memory budget violations | Check charged bytes after every reservation, resize, commit, and release, including concurrent loads and retries. Track unaccounted allocations and measured process peaks separately. |
| 72 hours of continuous operation without leaks | Repeat mixed workloads in one process. At fixed idle checkpoints, reconcile all native objects, tasks, handles, reservations, and bounded caches. Investigate sustained memory growth. Require teardown to return owned resources to baseline. |
| Zero incorrect KV reuse | Compare replay with the correct reference after edits, forks, model changes, cancellation, and profile switches. Include deliberate identity mismatches. |
| Zero invalid strict successes | Validate every successful result independently against the frozen schema and completion rules. Report refusal rate and task quality too. |
| Warm planning below 1 ms at p95 | Measure snapshot acquisition, filtering, scoring, and decision construction with a resident catalog of 32 candidates. Report larger catalogs and cold probes independently. |
| Median execution time prediction error below 15% | Compute median absolute percentage error for positive completed durations on unseen requests. Freeze estimates before dispatch. Report each workload, estimate coverage, cancellations, and failures. |
| Automatic recovery for eligible failures | Inject every supported failure in M5. Require one valid result when an approved alternative succeeds. Otherwise require a typed terminal outcome and no duplicated output. |
| Offline integration in under ten minutes | Time a new developer adding a working feature to an existing app, including setup, build, and an offline reply. Use the M7 protocol. |

Start with local llama.cpp text on Apple silicon and Linux CPU. Use the M4 Pro as the first desktop host for the [qualification matrix](#model-qualification-matrix). Keep both historical controls for regression tests. Add a 16 GB laptop and an 8 GB phone for constrained tests. Qualify Windows, iOS, Android, and other backends separately. A build check alone earns no performance claim.

## Cold starts and planner architecture

Optimize for the fraction of submitted requests that return a correct result within the host's deadline and resource limits. Keep errors, timeouts, refusals, and failed validation in the denominator. Show cancellation and deliberate abstention separately. Require a correct abstention when the fixture calls for one.

The execution planner owns configuration selection, ranking, fallback order, and the frozen explanation. The runtime reserves resources and rechecks the selected configuration before commit. Backend adapters supply facts. The scheduler runs the approved work. Keep planner decisions off the token loop. Preserve explicit pins, offline operation, and host control of acquisition and tool effects.

### Implementation sequence

These changes extend M0 through M7 on the implementation branch. Keep the existing milestone gates. The original estimates cover the baseline scope only. Check each item after its live comparison and regression tests pass.

- [ ] **1. Measure the whole request (M0, M6, M7).** Join the host clock to catalog registration, planning, queueing, admission, backend initialization, weight loading, context allocation, prefill, first useful output, decode, validation, and terminal delivery. Extend `src/planner/report.rs` and the host probes. Keep overlapping and nested spans separate. Count shared startup once per launch. Preserve load-relative calibration for existing profiles. Inject a delay before planning and verify that only the host deadline shifts. Compare enabled and disabled tracing against the existing overhead gate.
- [ ] **2. Index verified installations (M2, M4).** After step 1, move discovery and artifact identity into the catalog. Persist metadata for immutable installations. Rank from metadata, bind the exact selected content before execution, and invalidate affected profiles on replacement. Preserve strict full verification for mutable or untrusted files. A timestamp alone cannot authorize reuse. Reject stale or corrupt artifacts before output. Test interrupted installation, rollback, and replacement between preview and commit. Compare strict and indexed registration with 1, 4, 8, and 16 entries and the same winner. Add a 100-entry stress case. Require zero reads of unselected weight payloads on the indexed path.
- [ ] **3. Reserve memory before expensive work (M2, M5).** After steps 1 and 2, consolidate working memory, speech, diarization, and decision reservations in the runtime admission ledger. Keep typed errors and zero-growth checks. Inspect immutable metadata outside the lock. Reserve atomically, coalesce identical loads, then perform safe native work outside the global lock. Retain necessary per-backend serialization. Recheck policy, identity, and footprint before publication. Release once on cancellation, denial, or failure. Race two requests for the last MiB and block one native load during an unrelated preview. Require progress, exact ledger recovery, and zero overspend or duplicate publication.
- [ ] **4. Share a model profile (M1, M2).** Use the index from step 2 to give the GGUF parser, request checks, and planner one interpretation of model identity, quantization, tokenizer, template, reasoning, and tools. Separate declarations, loaded capabilities, and measured task success. Preserve unknown values. Round-trip Bonsai Q1_0, check visible reasoning behavior, and use LFM2.5 1.2B as a negative tool control. Require actual handler dispatch, correct arguments, and correct abstention. Change the template and verify that affected qualifications expire.
- [ ] **5. Compare backends in one plan (M2, M7).** After steps 3 and 4, extract llama.cpp inspection and binding checks from `src/api/runtime/planning.rs`. Add MLX text on Apple silicon as the second adapter. Let adapters describe supported settings, memory, and observed load facts. Keep scoring and rejection reasons shared across automatic and explicit paths. Replay GGUF choices unchanged, reverse catalog order, disable MLX, and inject a context mismatch. Compare separately qualified GGUF and MLX variants under the same budget. Qualify ONNX and LiteRT-LM separately before enabling automatic selection.
- [ ] **6. Select one eligible session per tick (M3, M4).** After step 1, compare the current scheduler with a single pass over borrowed session state. Keep eligibility, tie-breaking, promotion, and accounting for actual starts together in `src/controller/scheduler.rs`. Preserve device arbitration. Replay 63 ms and 64 ms fairness cases with cancellation and host deferral. Sweep 1, 100, and 500 logical sessions with a fixed runnable subset. Record allocation count, p95 scheduling time, foreground latency, and maximum background wait. Require equivalent choices and no starvation before adopting a faster path.
- [ ] **7. Calibrate and qualify (M6, M7).** After steps 1 through 6, compare static and calibrated decisions on independent workloads. Learn separate costs for cold load, reload, resident execution, prefix reuse, and speculative execution. Include switching cost, expected response length, current residency, pressure, power, and thermal state. Preserve hard constraints and the static winner on insufficient evidence. Require reproducible improvement on held-out requests without a quality, memory, or deadline regression. Publish the selected and rejected alternatives with the actual execution report.

### Cold qualification protocol

Start the launch clock in the parent before process creation with installed weights. Report first useful text and time to a correct completed response separately. For structured work, time through validation or verified tool dispatch. Record hidden reasoning separately. Keep downloads and installation in a separate first-use measurement. Never discard the first launch.

| State | Required evidence |
|---|---|
| Fresh process | Empty runtime and new process ID. Record filesystem and driver cache states as observed or unknown. |
| Storage cold | Fresh process plus independent evidence of uncached weight reads. Leave this cell unqualified without that evidence. |
| Reload | Confirm eviction, then measure restoration in the existing runtime. |
| Resident | Separate fresh sessions, retained history, and prepared prompts. Charge preparation time to the full request when applicable. |

Use release builds for comparisons. Alternate order and follow M0 sample requirements. Report per-state counts, median, range, and p95 with adequate samples. Record bytes read, peak process and device memory without double counting shared pages, energy per correct result, decode throughput, and session concurrency. Keep wall time distinct from the sum of stage medians. Measure 2,048 and 8,192 token windows separately. Start with the existing 1,500 ms extraction deadline and 4,096 MiB and 8,192 MiB budgets. These are test conditions. A host can specify different limits.

## Model qualification matrix

Use the pinned inventory in `benches/fixtures/embedded/gamut.json` on the implementation branch. Keep the two historical controls in `benches/fixtures/embedded/models.json`. Start with the eight primary candidates. Use Q4_K_M GGUF for the text comparison where available. Pin the exact source revision, file, size, digest, template, reasoning mode, backend revision, and execution settings before collecting evidence. Evaluate direct answers first. Check whether each model actually suppresses reasoning. Score reasoning-enabled runs separately. Catalog membership alone grants no task qualification or distribution rights.

| Primary candidate | First comparison |
|---|---|
| Granite 4.0 350M Instruct | Minimum cold latency and classification accuracy |
| Qwen3.5 0.8B | Lightweight hybrid inference |
| MiniCPM5 1B | Dense alternative to Qwen3.5 0.8B |
| LFM3 1.7B | Edge latency, structured output, and reasoning control |
| Qwen3.5 2B | Short direct answers under tight budgets |
| Granite 4.2 3B | Extraction, tool dispatch, and abstention |
| Qwen3.5 4B | General assistant and code generation |
| Gemma 4 E2B IT | General assistant under a shared memory budget |

Keep LFM3 in the primary suite. Record the [LFM license](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE) and its commercial revenue threshold in deployment review. Keep runtime licensing separate from model redistribution.

| Extended configuration | Qualification purpose |
|---|---|
| Bonsai 8B Q1_0 | One-bit backend compatibility and API semantics |
| Phi-4 Mini Instruct | Dense efficiency reference |
| MiniCPM5 2B | Compact generalist comparison |
| Ministral 3 3B Instruct | Multilingual instruction following |
| Qwen3.5 9B | Desktop quality reference |
| Gemma 4 E4B IT | Larger edge configuration |
| Gemma 4 26B-A4B IT UD-Q4_K_M | Mixture of experts, residency, and pressure |
| Underdog-Saluki 27B IQ2-mix-MTP with Qwen3.8 27B DFlash2 Q8_0 | Compare the exact target with and without its draft. Measure crossover and switching cost. |

Retain Qwen3 0.6B and Llama 3.2 3B Instruct Q4_K_M as historical controls. Preserve their existing hashes and archived results. Keep the DFlash2 target and draft together as one configuration. Count unavailable artifacts and unsupported combinations explicitly.

Run classification and routing, validated JSON extraction, native tool dispatch, short conversation, long-context summarization, and code generation. Score each workload on held-out inputs. Check output content, stop conditions, and side effects. Only the host may approve tool actions. Publish per-device results and keep thresholds specific to the workload. Choose defaults from evidence after qualification.

## What applications should be able to do

Design the public API around operations that recur across applications. Keep domain rules in the host or an optional adapter. Add a core capability when it can be described, used, and tested without importing a particular application's concepts.

| Application need | What the host supplies | What Gen2 manages |
|---|---|---|
| Draft a reply or summarize a document offline | Input, approved models, and quality requirements | Model selection, admission, generation, and recovery |
| Extract structured information from a meeting | Evidence, output schema, and validation rules | Exact context checks, constrained generation, and completion status |
| Keep an interactive app responsive during background work | Priority, deadlines, and pressure signals | Scheduling, cancellation, and optional work |
| Resume many independent conversations | Opaque session keys, storage scope, and retention policy | Shared weights, bounded active contexts, and state restoration |
| Run on devices with different capabilities | Minimum capabilities and allowed fallbacks | Backend selection, memory planning, and device calibration |

## What we can reuse

Paths in this table refer to the pinned baseline. Some files exist only on the newer branch.

| Area | Existing implementation | Next change |
|---|---|---|
| Device and model selection | `src/hardware.rs` recommends Qwen configurations. `src/zoo.rs` selects platform bundles from `resources/models/zoo.json`. `src/api/fit.rs` reads GGUF headers. | Resolve a single set of installed, approved candidates and compare them against the actual request. |
| Admission | [Inspection and ledger](https://github.com/saberra-ai/gen2/blob/eddff569/src/api/runtime/admission.rs), `src/residency_policy.rs`, and `Runtime::load_local` already cover context, concurrent sessions, working memory, and draft costs. | Share the calculation across candidate inspection, load, and restore. Preserve the final admission check. |
| Load recovery | `load_fallback_rungs` in `src/controller/commands.rs` can retry without the projector and on CPU. `Runtime::load_with_projector` checks image support after loading. | Move permission to degrade into the plan. Avoid attempts that cannot meet a required capability. |
| Scheduling | `src/controller/scheduler.rs` orders primary chats before system tasks. `commands.rs` starts sessions synchronously. The llama.cpp text prefill loop processes every batch before returning. | Let the controller handle cancellation and switch work between batches. Coordinate separate model controllers. |
| Session reuse | `src/api/chat.rs` checks the active prefix. `Session` supports edits and forks. `src/kv` stores budgeted snapshots. `PIO_KV_KEEPWARM=1` enables disk persistence. | Give each runtime explicit cache ownership and measure exact reuse, including reconstructed sessions. |
| Structured output | [Exact context](https://github.com/saberra-ai/gen2/blob/eddff569/docs/strict-context.md) and [request schemas](https://github.com/saberra-ai/gen2/blob/eddff569/docs/request-schemas.md) already enforce a strict local text path. | Report support per request. Validate completed outputs and tool proposals before consumers use them. |
| Measurement | `GenerationStats`, `ExecutionStats`, controller metrics, `HookBus`, and [backend parity](../../benches/results/README.md) measure parts of a turn. | Join those observations to caller-visible events and actual resource release. |
| Delivery | `src/api/hf.rs` resolves cached files offline. Cargo has backend and platform features. CI checks builds, tests, first run, and packaging. | Verify an external consumer, offline bundles, binary size, and prebuilt native dependencies. |

Two historical measurements explain the priorities.

- The [parity table](../../README.md#benchmarks) reports 93% and 95% of llama-bench decode speed on two small models. Its first-token clock starts at prefill. It excludes time the host can spend waiting for dispatch and setup.
- The [27B DFlash2 experiment](dflash2-inprocess.md) improved median decode from 13.98 to 21.04 tokens per second. Visible first token rose from 650 to 977 ms and process peak RSS from 9.54 to 14.83 GB. The four samples per configuration ran under contention. Reproduce on the current native revision before setting defaults.

## Delivery order

Build the first plan in M0. Every subsequent milestone supplies a planner input, applies a decision, or verifies the outcome. Estimates cover one developer familiar with Gen2. Re-estimate after M0. Device acquisition, upstream changes, and review time are separate.

| Milestone | Depends on | Developer weeks | Exit condition |
|---|---|---:|---|
| [M0. Build the planner and measure the baseline](#m0-build-the-planner-and-measure-the-baseline) | Baseline | 2 to 3 | Explain and replay one pinned execution without changing its output |
| [M1. Check capabilities and results](#m1-check-capabilities-and-results) | M0 | 1 to 2 | Reject unsupported combinations and verify strict results |
| [M2. Plan and load a local model](#m2-plan-and-load-a-local-model) | M0, M1 | 3 to 4 | All three entry points use one evaluator and produce an inspectable plan |
| [M3. Schedule interruptible work](#m3-schedule-interruptible-work) | M0 | 3 to 5 | Execute scheduling decisions under contention and measure cancellation |
| [M4. Reuse session state](#m4-reuse-session-state) | M0, M3 | 3 to 5 | Choose among safe cache options by measured cost and scope |
| [M5. Manage pressure and recovery](#m5-manage-pressure-and-recovery) | M2, M3, M4 | 3 to 5 | Every approved degradation or retry has a bounded, tested path |
| [M6. Tune from device measurements](#m6-tune-from-device-measurements) | M2, M4, M5 | 2 to 4 | Predictions and decisions improve on held-out workloads |
| [M7. Ship and qualify integrations](#m7-ship-and-qualify-integrations) | Start after M0, finish after M6 | 3 to 5 | An independent app and the production hosts pass release checks |

The core estimate totals 20 to 33 developer weeks. It excludes optional bindings and application examples. Run the contention investigation alongside M1. Start the packaging audit after the first pinned plan. Keep new execution policies opt-in through qualification. Preserve an explicit source build if prebuilt packages are delayed.

## M0. Build the planner and measure the baseline

### 0.1 Define the plan and its evidence

Add a private `src/planner/` module and an adapter in `src/api/runtime/`. Start with an existing explicit GGUF load and one ordinary text turn. The first evaluator has exactly one candidate. Run it alongside the current path and compare proposed and actual settings. Give it no authority to mutate the runtime during this comparison. Start with the load and turn paths in `src/api/runtime.rs` and `src/api/turn.rs`. Keep the public entry points thin.

| Proposed type | Required contents |
|---|---|
| `ExecutionRequest` | Task, required capabilities, quality floor, context and output bounds, expected output length, goal, priority, explicit overrides, catalog scope, and degradation policy |
| `PlanningSnapshot` | Runtime and settings generation, catalog revision, model residency, admission report, queue, session revision, cache eligibility, power state, and profile version |
| `ExecutionCost` | Queue, load, restore, first visible output, and completion estimates, peak managed bytes, estimated process footprint, optional energy, task score, uncertainty, and evidence count |
| `ExecutionPlan` | Plan ID, parent load plan if applicable, selected configuration, cache and scheduling decisions, memory charges, cost, rejected alternatives, permitted recovery actions, and invalidation conditions |
| `ExecutionReport` | Request ID, plan and attempt IDs, effective settings, actual timings, resource charges, cache outcome, deviations, failure codes, recovery history, and terminal outcome |

Keep the evaluator deterministic given the same inputs. Put ID assignment, clock access, hardware probes, and file access in the adapter. Use integer units for time and bytes. Represent unavailable measurements explicitly. Keep native handles, host pointers, and secrets out of serializable reports. A serialized report is never authority to load or evict.

### 0.2 Ship EXPLAIN and EXPLAIN ANALYZE together

Generate human-readable text and versioned JSON from the same decision record. `explain()` previews a proposed load or turn without loading, downloading, evicting, reserving, staging messages, or changing calibration. Mark unresolved checks as pending. Return rejected candidates and reason codes even when no plan fits.

`EXPLAIN ANALYZE` uses the report attached to one real execution. Reading the report must never rerun inference. Include partial metrics on refusal, error, cancellation, or stream drop. For dropped receivers, retain a bounded summary when diagnostics are enabled. Expose the summary through a runtime lookup by request ID. Attribute replans to the triggering state change.

The following report illustrates the format. All values are examples.

```text
Request 82    Plan 14    Attempt 1    Assistant
Selected      Qwen3-4B Q4_K_M    llama.cpp    Metal
Context       8192 tokens        KV Q8       Warm append
Budget        4096 MiB           Managed estimate 3820 MiB
Alternatives  Qwen3-8B           MemoryLimit
              Qwen3-1.7B         BelowQualityFloor
              DFlash2            DraftExceedsBudget

Metric                        Predicted       Observed
First visible text               180 ms         167 ms
Decode rate                   42 tok/s       44 tok/s
Process peak RSS               3680 MiB       3512 MiB
Reused prompt tokens                85%            91%

Outcome       Stop    Profile update eligible
```

Use stable reason codes for unsupported features, quality, policy, unavailable artifacts, pressure, budget, deadlines, and cost tradeoffs. Store the relevant threshold and observed value where safe. Keep reasons free of prompt text, schema values, raw native errors, paths, and caller identifiers. Bound the list of rejected candidates and report the omitted count. Allow detailed rendering on demand outside the warm planning clock.

Add golden tests for a pinned load, a denied request, a pending capability check, and a stale snapshot. Assert that preview makes zero backend calls and causes no writes. Verify that predicted values remain unchanged after calibration. Replay sanitized snapshots through the evaluator in CI and compare decisions independently of IDs.

### 0.3 Establish comparable clocks

Add `benches/embedded.rs` as a separate Cargo benchmark. Keep `backend_parity` and its result format stable. Make the new runner use public `Runtime`, `Model`, `Session`, and streaming `Turn` calls. Use a monotonic clock and a request ID unique within the runtime.

Write each attempt as a versioned JSON record linked to its frozen plan and report, including refusals and cancellations. Split the following measurements.

| Measurement | Start and end |
|---|---|
| Cold start | Process launch to first nonempty visible text. Report weight load separately and label filesystem cache state. Exclude downloads and time them separately. |
| Warm visible latency | Immediately before dispatch to first nonempty `TextDelta`. Record first reasoning, first tool proposal, and first backend token separately. |
| Queue and prefill | Submission to first scheduled work, then cumulative time spent processing prompt batches. Count processed and reused tokens separately. |
| Decode and completion | Record inter-event gaps, native decode rate, and time to a complete usable reply. Use time to validated output for extraction. |
| Cancellation | Cancel signal to terminal event and to final release of the execution slot. Record the next request's start. |
| Memory and energy | Record estimated MiB, sampled resident memory, process high-water mark, device footprint where available, and energy per completed task and generated token. Label method, sampling interval, and uncertainty. |

Include build and native revisions, Cargo features, device class, OS, backend, artifact digest, effective settings, prompt and output lengths, cache outcome, and terminal reason. Exclude text, arguments, file paths, peer IDs, and audio. Record unsupported measurements as absent. A cancelled turn without text has no visible latency. Report its outcome separately.

Prototype a bounded, opt-in recorder using the local `pnola-memory-observations` commit `36789442` as a reference. Review its submodule change independently. Reuse its overflow count and native ownership observations where compatible. Keep callbacks and file writes outside engine locks. Skip probes when disabled. Derive the actual native revision at build time. The existing `examples/dflash2_bench.rs` labels its backend with a fixed revision.

### 0.4 Capture the workloads the hosts actually run

Keep synthetic fixtures and expected outcomes in `benches/fixtures/embedded/`. Record lengths after applying the chat template. Use small pinned fixtures for automation and a separate manifest for models that must be supplied locally.

| Case | Fixture and assertion |
|---|---|
| First run | Load a local GGUF, then run a 512-token prompt with a 128-token limit. Repeat after eviction, after a process restart, and with network access disabled. |
| Pio chat | Replay 20 turns with a stable system prompt, changing user messages, a tool result, and a mid-run tool change. Compare one retained session with rebuilding history each turn. |
| Long context | Run 2K, 8K, and 32K prompts where admitted. Edit an early message, branch twice, and return to the parent. Verify which tokens were processed. [Replay the fork and edit checks](../../benches/results/embedded/long-context/README.md). |
| Interactive host | Start background work, submit a foreground request, withdraw a prewarm hint, and simulate pressure. Measure deadline misses, wasted preparation, and progress in both queues. |
| Flock contention | Submit two compute-only peer jobs, then a local chat during prefill. Cancel one peer and drop the other receiver. Assert one terminal outcome per request and no tool execution. |
| Strict extraction | Use a bounded ID list, impossible and nullable domains, and exact capacity boundaries. Score schema validity and evidence selection separately. |
| Mixed models | Run chat beside transcription and diarization. Add an image job or a host working reservation. Force one denied load, then release memory and retry. |
| Speculation | Repeat plain and DFlash2 runs for 16, 128, and 512 output tokens. Separate cold load, resident use, and incompatible requests. Compare greedy outputs. |
| Soak | Alternate turns, cancellation, slow consumers, session edits, eviction, and reload. Run a short loop on changes and 24 hours before a pilot. Require 72 hours for 1.0. |

The inspected Pio worktree at `adfabed1` includes local edits. Its `native/pio-gen2/src/single_generation.rs` builds a session from each request. `native/pio-flock/src/inference.rs` limits peer service concurrency to two. Recheck both when pinning integration fixtures. Pio's Cargo dependency points to a sibling `pio-gen2` checkout. Record the resolved path and commit in integration reports to prove which engine ran.

### 0.5 Establish interim regression checks

Collect at least 100 measured attempts per warm case across three fresh processes. Alternate candidate and control order. For costly cold runs, report the median and range of at least ten launches. Keep thermal state, power source, and background load comparable. Report sample counts, failures, median, p95, and paired differences. Rerun noisy comparisons before promotion.

Use these interim checks while building toward the stricter [1.0 targets](#gen2-10-targets). Passing them alone cannot qualify a release. Freeze the exact model, quantization, settings, and device in the M0 report. Set separate budgets after measuring each phone.

- Keep median single-session decode at least 95% of the same-revision Gen2 control. Continue publishing the separate llama-bench ratio.
- Cut p95 visible latency by at least 30% for eligible repeated 8K turns. Report the retained and reconstructed cases independently.
- Keep p95 foreground visible latency under two peer jobs within 1.5 times the idle result. Target p95 cancellation to slot release below 100 ms during ordinary text prefill and decode.
- Keep the measured cost of disabled instrumentation below 2% on the same workload. If measurement noise exceeds the threshold, mark the result inconclusive.
- Require zero incorrect cache hits, invalid strict successes, duplicate terminal events, or lost reservations. Check live object counts after each soak cycle. Investigate sustained footprint growth after warmup.

Add a no-contention control for each peer run. Record time until the oldest pending peer makes progress so a scheduler cannot meet its foreground target by starving background work.

Keep wall-clock thresholds on controlled hardware. CI should reject broken result schemas, missing required cases, bad provenance, and correctness failures. Never count skipped live tests as a qualification pass.

## M1. Check capabilities and results

### 1.1 Give the planner a precise capability check

Keep the existing `Model::capabilities()` summary for compatibility. Fold the internal `supports_request_schema` backend check into the detailed capability check. In `src/api/model.rs` and `src/backend/traits.rs`, add a request check that distinguishes support, lack of support, and support that requires a loaded model. Give plugins a conservative default. Cache immutable probe results for the loaded model generation. Invalidate them on reload.

Cover exact text capacity, grammar, request-owned domains, native tools, required or named tool choice, media, snapshot restore, cooperative prefill, and speculation. Check combinations. For example, the current summary reports structured output for llama.cpp and ONNX. That alone cannot qualify `RequestSchema<T>` on ONNX.

Run the check against the effective prompt, tools, options, and backend before staging messages whenever the necessary facts are available. Return typed reasons through `src/api/error.rs`. Retain the native context and grammar checks at execution time. Exercise each row with `src/test_support/fake_backend.rs` and at least one real fixture before advertising support.

### 1.2 Separate validated completion from partial output

Add an opt-in typed result helper over `Turn::json_schema`, `Turn::request_schema`, and `Response`. Preserve the original finish reason and statistics on failure. For strict JSON, require a completed stop, the enforced context receipt, successful parsing, schema validation, and deserialization. Expose a host validator for business rules. Refuse unsupported schema constructs before generation.

Preserve `full_context()` as a cold, frozen, exact text path. Keep the positive output reservation and the ban on warm append, persistence, speculative decoding, media, and pause or resume. Keep request-owned schemas separate from offered tools. Audit the ordinary grammar construction fallback in `src/backend/llama/session.rs` so a failed matcher can never produce a validated success. Document existing convenience behavior separately. For greedy requests with narrow masks, [compact candidate evaluation](../../benches/results/embedded/grammar/README.md) retains native penalty and acceptance semantics. [Vocabulary preparation](../embedded-runtime.md#prepare-the-vocabulary-before-the-first-structured-request) can move the one-time factory build before the first strict request. Account for that interval separately and include it in total work. Continue checking complete output bytes, task accuracy, cancellation and latency by workload.

For strict greedy text, [check the final model pass](../../benches/results/embedded/grammar/terminal/README.md) against the ordinary decoder. Require the grammar to accept the answer and forbid every continuation before skipping the pass. Compare native work, output bytes, terminal status and independent validation. Test a valid prefix that can grow, cancellation and a valid answer at the exact output limit.

[Preview forced tokens](../embedded-runtime.md#preview-forced-tokens-in-a-strict-reply) only when the live matcher allows a single token ID. Keep the preview bounded. Compare a forced suffix against a prefix that leads to a real choice. Verify native submissions, sampler history, cancellation and length stops. Report preview work separately from sampling and compare the first visible event and validated completion on more than one tokenizer.

### 1.3 Verify tool proposals

Use `src/backend/common/tool_calls.rs`, `src/api/tool_defs.rs`, and `src/api/stream.rs`. Assemble streamed fragments once. Check call IDs, declared names, argument schemas, and the requested tool choice. For a validated required or named call, reject plain text and invalid arguments. Expose incomplete deltas as provisional. The host receives a validated proposal and decides whether to run it.

Extend `tests/request_schema.rs`, `tests/grammar_ownership.rs`, and `tests/live_inference.rs`. Inject grammar construction and masking failures, cancellation, length limits, malformed JSON, duplicate calls, escaped Unicode, and stale domains. Verify the next request has fresh constraints. Track refusal rate and task accuracy alongside structural success so rejecting every request cannot pass.

## M2. Plan and load a local model

### 2.1 Give all three entry points one plan

Keep `gen2::load(path)` and `runtime.load(path)` compatible. Reuse `resident_memory_budget_mb` and `max_active_sessions`. The following Rust sketches propose new APIs.

**One line.** Resolve the application's installed default catalog. Return an actionable missing-model error when it is empty. Never initiate a network request from this call.

```rust
let answer = gen2::generate("Summarize this document")?;
```

**Declare requirements.** Let the developer specify a task and limits without naming an artifact. A request budget can tighten the runtime limit. It cannot raise it.

```rust
let runtime = gen2::Runtime::builder()
	.resident_memory_budget_mb(4096)
	.max_active_sessions(2)
	.catalog(installed_models)
	.build()?;

let request = runtime.auto()
	.task(Task::Assistant)
	.quality(Quality::High)
	.power(Power::Balanced)
	.offline()
	.context_at_least(4096)
	.expected_output_tokens(128)
	.first_visible_target(Duration::from_millis(300));

let preview = request.explain()?;
let plan = request.plan()?;
let model = runtime.load_plan(&plan)?;
let reply = model.generate("Summarize this").max_tokens(128).run()?;
let analysis = reply.execution_report();
```

Let `request.load()` combine planning and admission. Bind `preview` and `plan` to the same immutable snapshot when comparing them. Never treat a preview as a reservation. For an automatic request that can select a smaller model on each invocation, provide `request.generate(input)`. A loaded handle pins the chosen model.

**Pin the configuration.** A fully pinned builder creates a single-candidate request. Reject any incompatible field and explain why.

```rust
let model = runtime.load_with("model.gguf")
	.backend(Backend::LlamaCpp)
	.context(8192)
	.gpu_layers(32)
	.kv_type(KvType::Q8)
	.speculation(Speculation::Off)
	.load()?;
```

Run equivalent requests through all three entry points and verify the same effective settings and admission charges. Keep a separate record of which choices were pinned. Expose `explain()` for the actual turn so exact prompt-dependent checks can refine a load preview.

An explicit model, backend, quantization, context, output limit, minimum quality, offline requirement, or memory ceiling is binding. A latency target guides ranking. If a caller requires a deadline, reject work that cannot start in time and report a deadline failure. Never promise a hard completion time for an uninterruptible native operation.

### 2.2 Share a single candidate evaluator

1. Extend the M0 evaluator in `src/planner/`. Feed it the hardware profile, a snapshot of the admission ledger, installed artifacts, required capabilities, and versioned performance data. Keep probes, disk access, downloads, and eviction outside the evaluator.
2. Adapt `ModelZoo`, local paths, and verified Hub cache entries to one candidate description. Include model and tokenizer identity, quantization, template, supported backends, context range, optional projector or draft, and task qualification. Require explicit acquisition outside preview for missing weights.
3. Enumerate a bounded set of supported configurations. Begin with llama.cpp CPU and Metal, available quantizations, context tiers, and ordinary versus qualified draft configurations. Add MLX, LiteRT-LM, ONNX, and other backends only after their real load and capability checks pass. Keep explicit backend plugins working.
4. Refactor `inspect_local_admission` and `load_local` to call the same settings-aware GGUF planner. Evaluate the candidate's actual settings, including concurrency, KV types, offload, and draft costs. Preserve the public inspection method's current local-text semantics. Label fits that would require eviction separately.
5. Eliminate candidates that violate hard requirements or lack the required quality evidence. For eligible candidates meeting the latency goal, prefer the strongest measured task quality, then the lowest predicted completion time for interactive work or energy for power-saving work. Break ties by memory and stable configuration ID. If all miss, prefer the smallest predicted miss within the quality floor. Expose uncertainty. Use a deterministic approved default when no latency estimate exists.

Check [completion targets](../embedded-runtime.md#choose-a-model-for-a-completion-target) separately from first visible text. When the caller supplies both, minimize first-text lateness first. Verify that the same measured completion p95 reaches the preview, the committed load and EXPLAIN ANALYZE. Exercise a tighter target, a relaxed target and an all-miss case. Use independent task validation after selection.

Test portability with the same application request on three catalogs. The desktop can select a larger approved model. The phone selects a smaller one only if it meets the same contract. The third device has no qualified model and must explain its refusal. No host code or prompt should depend on the selected backend.

Test the evaluator with synthetic headers in `src/test_support/local_gguf.rs` and ledger snapshots. Cover absent data, exact fits, equal scores, integer overflow, missing artifacts, and conflicting constraints. Shuffling candidates must produce the same decision.

### 2.3 Qualify model quality before ranking speed

Create a versioned task scorecard alongside the M0 fixtures. For chat, score retained facts after edits and following system instructions. For tools, score the expected tool, arguments, and correct abstention. For extraction, score field values and evidence IDs. Include difficult negatives. Keep a held-out set that never contributes to the ranking table.

Tie scores to the model digest, quantization, template, reasoning policy, and backend. The host sets the minimum acceptable task score or supplies an approved list. Exclude unknown variants when a measured floor is required. Compare success per submitted task, including errors and refusals. Require a review of any changed answer on the small critical fixture set before promoting a faster configuration.

Scope approval to the [exact configured context](../embedded-runtime.md#limit-task-scores-to-tested-context-windows) when quality depends on the window. For an open size, rank the approved windows that fit the minimum and budget. Recheck the score after an authorized reduction. Refuse unlisted sizes even for resident weights. The [selection tests](../../tests/context_quality.rs) cover a crossover, a constrained host, and a refusal. Preserve task-wide scores for hosts that explicitly approve every window.

When a host supplies a [versioned workload](../embedded-runtime.md#approve-a-specific-workload), require its own score and verified files. Separate cold and resident estimates, retain the task on retries and reject calibration from another workload. Run an independent [held-out check](../../benches/results/embedded/hosts/classify/routing/README.md) after the planner chooses a candidate. Keep the original scores fixed throughout the check.

Export a [reviewed candidate](../../bindings/gen2-python/README.md#review-a-selected-workload) with its original score, exact window and verified digest. Reopen it through the consuming client and compare decisions, replies, stop reasons and timings against the original catalog. Require the same quality floor on [independent consumer requests](../../benches/results/embedded/hosts/classify/routing/README.md#consumer-check) before distribution. Record verification time separately from load, preparation, first text and completion.

For an opt-in [review of a loaded configuration](../embedded-runtime.md#check-a-workload-against-held-out-cases), preserve the qualification score for ranking. Check held-out accuracy independently against the host floor. Reject a changed configuration until reviewed again. Compare [live planner decisions](../../benches/results/embedded/README.md#reviewed-workload-selection) with independently scored responses.

### 2.4 Commit the selected configuration safely

Have `Runtime::load_plan` verify the runtime identity, artifact version, and live budget under the existing admission protocol. Reject a stale selection with a fresh report before evicting anything when possible. Recheck after any authorized eviction. Store the effective settings on the loaded target for restoration. Confirm actual backend, offload, and context against the plan. Surface any deviation.

Keep an explicit model fixed across its turns and through lazy restore. If the caller approves a different model later, create a new handle and reopen the session through its existing history. Invalidate incompatible KV state. Never silently shrink explicit context, remove a required projector, weaken a schema, or send content to a remote endpoint.

Extend `tests/local_admission.rs`, `tests/fit.rs`, and `src/api/switching_tests.rs`. Race two loads and a host reservation against the same snapshot. Deny a stale plan without corrupting the resident handle. Inject a native allocation failure and verify accounting, reported evictions, and recovery on retry.

## M3. Schedule interruptible work

Consume the plan's workload class, deadline, device, and allowed batch range. Report actual queue delay, yield reasons, and permit duration to the profiler. Replan at admission or a safe boundary if the expected service time changes materially.

### 3.1 Make cancellation visible during prefill

Start with a deterministic regression test. Block a fake backend after its first prompt batch. Cancel through `Turn::canceller()` while the controller is occupied. Assert that no further batch starts after the stop is observed, exactly one terminal outcome is recorded, and a new turn succeeds.

Thread a request-scoped stop signal through `src/api/turn.rs`, `src/api/chat.rs`, the controller, and the llama.cpp session. Poll before each native batch and immediately after it returns. Cover cold prefill, warm append, truncation rebuild, restore, and decode. Preserve the stop command for cleanup. Match the invocation as well as the session so a late cancel cannot stop its successor.

Invalidate partially mutated KV state on interruption. Leave caller history consistent with existing pre-dispatch, partial-reply, and stream-drop semantics. Rebuild from acknowledged history on the next turn. Keep strict requests cancellable without exposing a resumable partial strict session. Report [time blocked in weight loading, tokenization, grammar setup and individual native calls](../embedded-runtime.md#explain-a-completed-turn) separately. Compare [native operations](../../tests/native_phases.rs) with controller time and the caller’s delivery clock. The [grammar contention test](../../benches/results/embedded/grammar/README.md#cancellation-during-vocabulary-preparation) checks slot release while the worker still holds the vocabulary lock and reuse by a waiting request after withdrawal.

For [CPU graph cancellation](../../benches/results/embedded/latency/cpu/README.md), verify native abort inside a decode call, callback removal on both return paths and exact recovery on the next turn after a repeated stop. Compare caller and release times against boundary checks on the same offsets. Recheck uninterrupted costs separately.

On retained sessions, signal after the backend publishes the reuse boundary. Compare [ordinary and interruptible batches](../../benches/results/embedded/latency/stops/README.md) on the 2,048-token history fixture. Count stops before any new submission separately. Report the cost to first text and completion on matched uninterrupted turns. Retain the default until both responsiveness and delivery meet their targets.

For [Metal graph checkpoints](../embedded-runtime.md#stop-inside-a-metal-prompt-batch), compare the same warm append and stop offsets in one native batch per policy. Prove that stopping inside a graph skips later work and a retry succeeds after detaching the callback. Verify the CPU and host fallbacks, next-turn reconstruction, first text and completion alongside the cancellation clock.

### 3.2 Let the controller yield between batches

Add an optional incremental preparation operation in `src/backend/traits.rs` and `src/backend/facade.rs`. Default other backends to their current synchronous behavior. Implement it first in `src/backend/llama/session.rs`. Store the token buffer, cursor, native context, and progress on the owning controller thread. Replace repeated front drains with indexed slices. Keep the last-token logits and position rules unchanged.

Teach `run_loop_with_engine`, `handle_chat_command`, and `tick_active_chats` about queued and preparing work. Treat pending preparation as runnable so the idle timeout adds no delay. Process a bounded number of commands between compute steps. Use the same termination path for stop, receiver drop, error, eviction, and shutdown. Preserve the backend's thread confinement.

Start with one native batch per step. Tune the batch token limit from measured duration, within backend bounds. Yield at decode token or verified draft-block boundaries. Keep strict jobs atomic at the public API. Qualify strict, media, and speculative paths separately before enabling incremental preparation for them.

#### Reduce the wait for the first useful answer

When no text is available, a host can request [the next turn's template opening](../embedded-runtime.md#prepare-the-opening-before-typing) on an idle conversation. Keep this optional. Count the tokens verified at submission and compare [worker time and foreground latency](../../benches/results/embedded/latency/resident/opening/README.md) with ordinary append before recommending it for any device.

Keep `Responsive` as the default. The [paired Metal runs](../../benches/results/embedded/latency/README.md#time-to-first-text) show where the opt-in `FirstText` policy helps. Longer prompts need fewer synchronization points. A short warm append already fits in one batch. For 33–48 new tokens, the [warm Metal trials](../../benches/results/embedded/latency/resident/tiles/README.md) compare one call with 32 tokens followed by a short tail. Keep the split behind measured qualification and a per-call budget. The cost of a larger batch is the time a new request or cancellation can spend waiting for it to finish.

Expose the same planner preference in the C, Python and Node catalogs. Compare [prompt batching in fresh sessions](../../benches/results/embedded/hosts/prefill/README.md) across policies and reversed launch order. Record startup separately. Require correct replies, actual native batch counts and cancellation through slot release. Verify that power saving can override a request for larger batches.

Calibrate CPU-only batches separately from Metal. A [one-word CPU comparison](../../benches/results/embedded/latency/cpu-prefill/README.md) brought Qwen median completion below 100 ms with a 250 ms step budget. Both models kept responsive sizing at 20 ms. Track first text, completion, release and cancellation independently. Measure longer outputs before predicting a decode gain.

For [independent generations](../../benches/results/embedded/latency/independent/README.md), distinguish creating a context from taking an empty spare. Both evaluate the full prompt. Require a matched allocation path in both arms and check the actual allocation before applying the measured batch size. Compare a held-out answer at the application’s step budget with the default schedule.

When the host already has permission to process the entire message, the [complete-message path](../embedded-runtime.md#prepare-a-complete-message) can finish prompt evaluation on the idle session. Require an exact rendered match before using the scores. Keep this opt-in and account for worker time separately. The [writing trials](../../benches/results/embedded/latency/resident/message/README.md) show why first text and time to a complete reply need separate gates.

1. Before dispatch, prepare only an authorized, stable prefix when the host signals likely use and the memory and power budgets allow it. At dispatch, compare actual rendered tokens and reuse the longest valid prefix within the same scope. Measure wasted preparation on withdrawn hints and edits. Never commit an unsubmitted turn. See the [worker API](../embedded-runtime.md#prepare-a-known-prompt-before-a-request), [preparation on a live session](../embedded-runtime.md#prepare-input-on-a-live-conversation), [incremental preparation for growing inputs](../embedded-runtime.md#prepare-text-while-the-input-grows) and [measured lead times](../../benches/results/embedded/latency/README.md#preparing-a-known-prompt). The [optional publication deadline](../embedded-runtime.md#decide-whether-a-hint-has-time-to-finish) lets the planner skip a likely late update before rewinding the live session or copying a shared checkpoint. It also screens shared checkpoints for available space. Check [growing drafts on one slot](../../benches/results/embedded/latency/resident/growing/README.md) against ordinary submission and rebuilding. Verify takeover during an update and report time after first text separately.
2. At each scheduling boundary, compare measured batch durations by device, model, context depth and remaining prompt size. Favor larger batches only when the application allows the measured delay. Unknown timings, live contention and pressure favor responsive sizing. Qualify on the full warm-history fixture, randomized cancellation and concurrent arrivals before enabling automatic selection. The [opt-in profile](../embedded-runtime.md#choose-a-batch-size-from-measured-turns) now checks an exact prompt and prefix length with a caller-supplied step budget. The [paired trials](../../benches/results/embedded/latency/README.md#measured-prefill) and [single-batch trials](../../benches/results/embedded/latency/README.md#short-prompts-in-one-batch) cover short decisions on one Mac. Compare the answers before promotion. A [controlled replay](../../benches/results/embedded/decode/README.md#replaying-prompt-batches) produced several different greedy replies from the same tokens.
3. After first text, optimize time to a usable reply separately. For copying and editing, compare the [per-request lookup budget](../../benches/results/embedded/lookup/stops/budget/README.md) with ordinary decoding and standard lookup. Require repeated gains within the scheduling target before automatic selection. Replay ordinary and compatible draft paths at several output lengths with the same quality checks. Include draft residency, setup, acceptance, inter-event gaps and completion time. Honor a first-visible target even when drafting would win on completion. Keep the crossover device-specific. The opt-in [prompt lookup path](../embedded-runtime.md#speed-up-copying-and-small-edits) verifies short continuations without another model. [Paired trials](../../benches/results/embedded/lookup/README.md) cover repeated text, copying, editing and free writing. On retained turns, [compare the same copy with and without prepared input](../../benches/results/embedded/lookup/turn/README.md). Verify that a subsequent ordinary turn sees the same history. The [decode cancellation probe](../../benches/results/embedded/lookup/stops/README.md) measures release on six additional passages and checks how proposals yield to competing work. Require broader held-out gains and bounded contention before automatic selection.

### 3.3 Bound contention and prevent starvation

Extend the existing `WorkloadKind` policy with a per-request priority hint. Default existing primary and system calls to their current classes. Let a host mark a peer job as background. Keep [priority, promotion and start deadlines](../embedded-runtime.md#change-the-priority-of-one-turn) consistent across one-shot generation and sessions. Give equal-priority jobs deterministic round-robin service. Age background work, cap queue length and bytes, and return a typed busy result on overflow. Reserve room for cancellation and shutdown commands.

Protect active foreground sessions in `pick_eviction_target` and runtime model eviction. Prefer idle victims. If all slots are occupied, queue or refuse new work. Yielding compute alone does not free a context slot. Expose queue delay separately from memory admission.

Each loaded model can own a separate controller. Add a runtime-wide permit for competing controllers on the same device. Use a nonblocking grant and wakeup protocol. Never hold admission or registry locks while waiting for compute. Leave native contexts on their owning thread. Begin with one shared GPU compute permit and compare against unrestricted concurrency before enabling the policy.

Extend `src/controller/tests/lifecycle.rs`, `src/controller/tests/soak.rs`, and `tests/live_inference.rs`. Cover two models, one available slot, dropped async streams, slow receivers, a flood of submissions, shutdown during preparation, and a new turn reusing the same session ID. Verify bounded queues, eventual background progress, and the M0 latency targets.

### 3.4 Respect the host application's resource needs

Accept optional deadlines, device pressure, pause, and priority updates through a bounded nonblocking channel. Give the planner a recent summary. When the host signals contention, stop optional preparation first, reduce new batch sizes, then defer background work. Record uninterruptible overruns. Keep inference and resource waits off the host's event loop.

Test with a fake clock, competing jobs, and a host that supplies no signals. Host adapters translate their own measurements into these inputs. Report which limits the backend can enforce. Reject unsupported hard caps.

Exercise [short host deferrals](../embedded-runtime.md#defer-background-work-until-a-deadline) during background prefill and decode. Keep the latest deadline across overlapping updates. Verify automatic eligibility at expiry, independent pressure recovery, foreground progress and start deadline refusal. Measure time inside an uninterruptible step separately from time yielded. Use [periodic synthetic requests](../../benches/results/embedded/latency/periodic/README.md) before testing a real host loop.

Compare [advance notice](../embedded-runtime.md#announce-the-next-busy-interval) with a pause issued at the deadline. Count both aggregate time and the fraction of accepted intervals spent inside backend calls. Measure the effect on a competing foreground request with a previously prepared message. Verify exact reuse, first text, completion, peer cancellation and unchanged output. Keep the background completion cost visible.

Exercise the [single-token overrun policy](../embedded-runtime.md#when-one-token-takes-too-long). Compare total overlap, release time and maximum call duration against the same host cadence without spacing. Check that waiting for a better gap leaves cancellation, foreground priority and smaller token caps intact. Include a prepared foreground request after a sequence of short pauses.

## M4. Reuse session state

### 4.1 Measure and expose the existing fast paths

Trace `Chat::begin_with_wire_tail`, `ContinueChat`, the delivered-message acknowledgement, and llama.cpp's append and restore operations. Report cold start, warm append, exact snapshot restore, shared prompt reuse, or a miss reason. Count the tokens actually skipped. Keep KV occupancy distinct from reuse.

Add an opt-in per-runtime cache policy with separate memory and disk limits, an app-owned directory, namespace, retention, clear, and disable operations. Preserve existing environment behavior for hosts that supply no policy. Make an explicit disable override the environment. Keep disk persistence off by default. Treat snapshots as sensitive conversation data.

Extend `src/kv/store.rs`, `codec.rs`, and `types.rs`. Version the format. Validate size before allocation, write atomically, and charge temporary copies to working memory. Enforce limits on failed writes and deletes. On corruption or incompatibility, discard the candidate and use cold prefill. Preserve existing explicit strict snapshot-load errors.

Verify [independent C and Python sessions](../../benches/results/embedded/hosts/sessions/README.md) on one approved model. Keep host pressure and the resident budget common to the group. Each handle must own its history, preparation, cancellation and diagnostics. Test concurrent turns, closing the original handle first and report retention after runtime history eviction. Measure setup separately and include it in the cost of a group of requests.

Distinguish [independent generations](../../benches/results/embedded/decode/README.md#one-shot-session-lifetime) from reusable conversations in the schedule. Release temporary sessions on completion, cancellation and timeout. Check that repeated independent calls with a free slot preserve a live conversation. Before forcing eviction, [check native owner counts](../../benches/soak/README.md#check-temporary-requests-before-eviction) after a capped response, explicit cancellation and reader disconnect. Verify warm reuse on the next turn. Check native call counts and exact capped output on both paths. Measure through slot release as well as caller return.

Allow a host to opt into [reusing a cleared native context](../../benches/results/embedded/decode/README.md#reuse-a-cleared-context) within the existing session limit. Keep the default off. [Preview the policy](../embedded-runtime.md#preview-an-independent-generation) without dispatch. Require explicit planner permission to try or retain a spare even with execution history disabled. The controller can veto reuse after dispatch. Require the same model allocation, compatible native parameters and an empty KV cache. Returning a used context to the spare slot also requires a clean terminal delivery. Refill every prompt. Verify exact output as inputs change, release on pressure and eviction, and unchanged active conversation state. Measure setup, first text, caller return and cleanup separately. Require device and workload evidence before enabling this automatically.

For [checked one-shot JSON](../embedded-runtime.md#check-an-independent-json-answer), keep the exact prompt budget and per-request validator independent of allocation reuse. Compare native prompt counts, output bytes, first text, checked completion and slot release across [alternating launches](../../benches/results/embedded/grammar/context/README.md). Test changed schemas, refused inputs, host vetoes and reuse across ordinary and checked requests. Never use ordinary text timings to predict a checked reply.

An eligible request can [prepare an empty context](../embedded-runtime.md#prepare-an-empty-context-before-the-first-request) on an idle resident model. Use the same spare slot, session allowance and planner permission. Leave active work undisturbed. Verify permission before and after native allocation, including a warning withdrawn while the call is running. [Report worker time and caller time separately](../../benches/results/embedded/generation/README.md#prepare-the-empty-context-before-submission). Include the worker cost when the application waits for it.

For GPU inference, let the planner bound an optional [synthetic prefill and decode](../embedded-runtime.md#warm-up-gpu-inference-before-an-independent-request) on that same allocation. Check for competing work between calls. Clear and verify KV before reuse. Compare fresh processes with no preparation, allocation only and compute preparation. Check that the real request submits the full prompt and produces the only execution report.

### 4.2 Make forks and reconstructed sessions cheaper

Use two distinct reuse rules.

1. For exact continuation, keep the existing sampled state. Check the full covered transcript, actual token count, model and tokenizer identity, template, effective system prompt, tools, reasoning mode, context, KV layout, native revision, and cache scope. Require an explicit host scope for a reconstructed session. Keep user profiles and peers isolated. A matching session ID alone proves nothing.
2. For shared prompts, capture an immutable checkpoint at a verified input-only token boundary before sampling. Compare the actual rendered token prefix and execution identity before reuse. Restore into an independent context and prefill the suffix. Do not infer sampled assistant tokens by rendering their text again. That loses the exact sequence the model produced.

Use `Session::fork` and `fork_at` without changing the append-only history contract. Share immutable snapshots when valid. Admit each new mutable context separately. If copying a snapshot costs more than prefill, skip it. Track snapshot bytes, copy time, hits, evictions, and avoided prompt work. Compare [input prefixes alone](../embedded-runtime.md#keep-shared-work-scoped) against keeping full continuations within the same reservation. Prefer discarded branches over live sessions when reclaiming an idle slot. Keep reuse within one host-defined namespace. Clear it on profile removal.

Test edits, tool and system changes, model switches, partial cancellation, truncation, two simultaneous forks, corrupted blobs, disk exhaustion, and restart. Compare exact resume against uninterrupted continuation. Compare prompt-only reuse against cold execution with identical input tokens. Require identical greedy results on the deterministic reference fixture. Check token boundaries and output validity independently on other devices. Record prompt batch sizes for both paths. The [Metal title replay](../../benches/results/embedded/energy/replies/independent/titles/partitions/README.md) shows why a greedy comparison can diverge even with identical prompt tokens.

Keep the current exclusions for strict text, microphone, and DFlash2 persistence. When a capability is absent, record a miss and run the supported path. Ship reconstructed-session reuse only if Pio's replay improves with isolation tests passing.

### 4.3 Support hundreds of logical sessions

Add an optional named session store over the existing serializable `Session`. Use a host-supplied namespace and opaque session key. Keep the meaning of each key private to the host. Store history and revision independently of evictable KV state. Keep a bounded hot set. Share one resident model across sessions. Keep the per-model active-context limit independent of the logical session count.

Let the session manager offer cold, prewarmed, and exact resume options to the planner with byte and time estimates. Prewarm only under a revocable permit. Save snapshots at a consistent revision and discard stale inference results on restore. Exercise 100 and 500 sessions, including namespace isolation, restart, concurrent writes, eviction, and resumption after hours offline.

## M5. Manage pressure and recovery

### 5.1 Add host signals to the existing governor

Extend `src/memory/memory_snapshot.rs`, `memory_pressure.rs`, and `memory_governor.rs`. Accept timestamped thermal state, battery or power-saving state, foreground status, and host pressure notifications. Permit a host to supply signals directly. Add platform adapters incrementally. Treat missing and stale readings as unknown. Use a fake clock and scripted samples for tests.

Refresh on admission, host lifecycle changes, and bounded intervals during active work. Use separate entry and recovery thresholds plus a cooldown. Record the reason and duration of policy changes. Thermal and battery settings can limit new work but cannot override the process limit or increase the memory budget.

| Existing pressure level | Proposed behavior |
|---|---|
| Normal | Admit work under current limits. Allow qualified cache fills and optional acceleration. |
| Constrained | Defer preloads and background cache writes. Trim idle snapshots. Prefer existing residency for new automatic requests. |
| Severe | Honor governor refusals. Stop admitting optional work, suspend eligible background work, and release idle resources. |
| Emergency | Reject new heavy work. Cancel disposable background jobs, release idle models, and notify the host if it must stop foreground work. |

Never change an active model, quantization, exact context, or sampling settings to recover memory. On recovery, recheck admission and resume eligible jobs gradually. Avoid cycles of unloading and reloading the same model.

For local text, verify [refusal and cancellation during a GPU wait](embedded-runtime-status.md#emergency-pressure-during-generation). Require a refused queue entry to release its charge before retry and withdraw its staged input. Stop disposable background work between steps, preserve partial replies and honor live promotion to foreground. Keep the dispatch decision frozen and report the later action separately. Check explicit remote work on a loopback server.

### 5.2 Audit every reservation and release

Use `Runtime::admission_ledger` as the shared accounting path. It includes resident text and image models, speech, decisions, diarization, and reserved host work. Audit embeddings, reranking, draft contexts, snapshot copies, active media buffers, and utility workers for gaps and double counting. Use `reserve_working_memory` for transient allocations outside an existing plan.

For [managed embedding and reranking](../embedded-runtime.md#budget-embedding-and-reranking), test one shared scratch charge per serial worker and one data charge per waiting or active call. Check exact capacity, rejection under pressure, failed native calls and recovery. Compare [per-model estimates with measured peaks](../../benches/results/embedded/utility/README.md#memory-admission) across input lengths and output widths. Track caller-owned results separately after return.

Pin active work until native cleanup acknowledges release. Distinguish a scheduling permit from a memory reservation. Do not credit an unload request before destruction. Compare predicted and measured peaks by configuration. Keep conservative margins when measurements are unavailable. Record process RSS and GPU allocations separately where the platform allows it.

Extend the runtime race tests and `tests/diarization_mixed_native.rs`. Inject pressure between preview and load, during prefill, while speech finalizes, and during eviction. Simulate failed cleanup, stale readings, rapid power changes, and an app entering the background. Verify a balanced ledger, bounded retries, recovery, and no unrequested foreground eviction.

For [continuation snapshots](../embedded-runtime.md#budget-for-saving-a-conversation), test the capture budget at the byte boundary, include compression staging, and require exact restoration after eviction. In pressure runs, compare resident memory with tracked native owners. On macOS, [sample empty allocator regions](../../benches/soak/README.md#trace-allocator-regions-on-macos) from warmup through teardown to investigate rising idle RSS without changing the growth check. [Pin the GPU layer count and track live heap bytes and blocks](../../benches/soak/README.md#compare-live-heap-and-rss-at-a-known-placement) to catch leaks even when process RSS stays flat.

When idle RSS rises, [isolate inspection, native vocabulary and model loading, and managed eviction](../../benches/soak/README.md#isolate-memory-after-repeated-model-loads) in separate processes. Compare live bytes and resident empty allocator pages after each release. On macOS, [verify large vocabulary releases](../../benches/results/embedded/soak/reloads/mapped/README.md) across the allocation threshold and compare actual eviction behavior on both pinned models. For [token and BPE indexes](../../benches/results/embedded/soak/reloads/indexes/README.md), compare idle and peak RSS, resident empty small pages and tokenization results before and after changing allocation. For [CPU weight repacking](../../benches/results/embedded/soak/reloads/repack/README.md), require upstream byte parity across both interleave widths. Measure preload through eviction and preload through a complete reply separately. Keep the original continuous-run checks in force even if a short probe reproduces part of the change.

For the mixed pilot and release runs, [record one pinned process](../../benches/soak/README.md#record-a-pinned-process). Require the intended model, executable and placement, pressure and analysis on every cycle, uninterrupted duration on both clocks, successful exit and checked teardown. Keep progress reports separate from completed evidence.

### 5.3 Plan graceful degradation before execution

Define an ordered `DegradationPolicy` with allowed actions, floors, attempt limit, and deadline. The default keeps explicit choices fixed. A host can permit trimming idle caches, skipping prewarm, disabling speculation, using a smaller context within a declared range, reducing offload, or choosing a smaller approved model. Compare the cost of changing residency with staying on the current configuration. Use [separate estimates for resident hits and loads](../embedded-runtime.md#price-a-load-separately-from-a-resident-hit) and include setup in each cold observation. Repeat the [mixed-residency checks](../../benches/results/embedded/energy/mixed/README.md) when changing how idle weights are managed.

For every alternative, recheck quality, required capabilities, output reservation, and the complete input. A smaller context is legal only if the request still fits or the host supplies an approved shorter projection. Never drop required evidence or change the history silently. Test lossless compression of cold snapshots with bounded decompression. Count scratch memory and skip compression when its cost exceeds the predicted benefit. Treat a different KV precision as a separately qualified configuration requiring a rebuild.

### 5.4 Centralize recovery decisions

For planned calls, make `attempt_load` execute a single authorized configuration. Translate the current `load_fallback_rungs` behavior into explicit alternatives. Keep legacy calls compatible during migration. Avoid nested controller and runtime retries. Preserve native error categories through the controller so the planner never matches error text.

| Condition | Permitted response |
|---|---|
| GPU allocation failed | Release partial state and recheck a lower offload or CPU configuration, including its extra host memory. Preserve required vision support. |
| Admission denied | Refuse that plan. Reconsider only after a verified release, a fresh signal, or a permitted cheaper configuration. |
| Corrupt optional KV state | Discard it, rebuild from acknowledged history, and report a miss. Honor explicit strict snapshot errors. |
| Thermal throttling | Reduce discretionary work and concurrency. Reconsider future automatic requests after cooldown. |
| Unsupported feature or insufficient context | Reject the candidate. Consider only qualified alternatives that meet every required constraint. |
| Recoverable backend error | Tear down the affected generation, invalidate dependent state, and retry initialization or another authorized backend. A native process crash requires host restart. |
| Interrupted download | Resume the authorized acquisition against the pinned artifact identity. Verify the complete file before atomic installation. Keep offline inference offline. |
| Cancellation, invalid request, or exhausted budget | Stop. Return the terminal reason, completed cleanup, and safe diagnostics. |

Start with at most one automatic retry per invocation. Charge every attempt against the original deadline. Exclude failed configurations unless recovery changed the relevant state. Retry only before any externally visible inference event or irreversible effect. After a text, reasoning, audio, or tool delta, preserve partial history and report interruption. Never replay a tool proposal automatically.

Inject every failure before and after first output. Verify one terminal outcome, one journal commit at most, no leaked reservations, and consistent attempt IDs. Test cancellation during retry, including a stale cancel from a previous attempt. The active request's cancellation must also stop its successor attempt.

## M6. Tune from device measurements

### 6.1 Learn costs locally

Start with a fixed, explainable policy. Add an optional bounded table of observations keyed by device class, backend and native revision, artifact identity, quantization, context and output length buckets, cache state, and power mode. Store counts, latency distributions, throughput, peak footprint, and energy when measured. Keep failed and cancelled attempts separate. Persist only with host consent and support reset.

Scope [task costs](../embedded-runtime.md#use-different-timings-for-each-window) to the approved context and residency state. Require fresh evidence for an unknown window. Check the selected estimate through preview, a smaller recovery window, the load commit and a [consumer replay](../../benches/results/embedded/hosts/windows/README.md).

Count [first-text and completion hits on the same turn](../embedded-runtime.md#check-two-latency-targets-together). Report how often the wait after first text alone exceeded the whole deadline.

Separate verified workloads by the runtime prefill default. For per-request overrides, bind execution costs and [one-shot forecasts](../embedded-runtime.md#forecast-independent-generations) to the dispatch policy. Test that a third unmeasured policy cannot borrow either forecast.

For [naturally stopping one-shot generations](../embedded-runtime.md#forecast-a-naturally-stopping-one-shot-reply), distinguish a newly allocated context from a cleared one. Derive the profile from actual backend work even if the expected allocation changes before dispatch. Verify [CPU and Metal trials](../../benches/results/embedded/energy/replies/independent/README.md) at a fixed output cap, then change the cap and require new evidence. Report whole-reply prediction error separately for each allocation and backend.

For [input-size predictions](../embedded-runtime.md#predict-completion-from-input-size), compare the ordinary median with the chosen point estimate on the same held-out calls. Keep failures, sparse neighborhoods and unstable calibration windows visible. Check how well the first training window predicts the second before applying any adjustment. Keep retrospective checks separate from [live validation](../../benches/results/embedded/energy/replies/independent/size/README.md). Report each backend and allocation path separately.

Compare [complete replies from two verified models](../embedded-runtime.md#choose-a-model-from-complete-replies) at a fixed output cap. Vary the natural answer length independently of the cap. Check the two energy and latency windows, the selection in the load report and the [held-out answers](../../benches/results/embedded/energy/replies/README.md). Keep one-shot generation and retained sessions separate.

Check [decoder builds](../../benches/results/embedded/grammar/terminal/lookahead/forecast/README.md) on the same verified model and host. Hold the prompt family and output length fixed. Freeze a forecast in each build, then import its table into the other. Reject both automatic reuse and a stale key supplied directly to a verified model. Score each build on a held-out answer.

Check [verified variant isolation](../../benches/results/embedded/generation/variants/README.md) after importing a full calibration table. Vary KV precision on the same weights, then change the weights while holding KV precision fixed. Require a matching loaded variant and context for one-shot, retained and prepared forecasts. A mismatch must allow ordinary execution without a prediction.

Cover both orders of admission. A verified catalog load can reuse the configuration that a direct file load already opened. Check the old and new handles after a resident hit and after a restore. Preserve the original schedule snapshot. [Explain missing forecasts](../embedded-runtime.md#forecast-independent-generations) without publishing fingerprints or changing ordinary execution.

Compare [F16 and Q8 cache allocations](../../benches/results/embedded/latency/resident/cache/README.md) on ordinary live appends. Confirm the planner reservation against both native buffers, verify the retained boundary and score a fresh process using only earlier launches. Require measured energy and independent task qualification before promoting a configuration.

When the host can predict an exact one-shot input, measure [background generation through checked completion](../../benches/results/embedded/generation/lead-time/README.md). Keep work before submission separate from the caller's wait. Compare exact matches, edits, abandoned requests and ordinary generation. Require the same approved model, settings, input and application state before returning a prepared answer. Account for discarded work, contention and energy before automating this choice.

For [independent generations](../embedded-runtime.md#forecast-independent-generations), separate native context creation and cleared allocation reuse from both conversation history and model residency. Bind each observation to the exact issued request. Preserve the base key for conversations and require native evidence before recording successful allocation costs.

Estimate time to usable output as queue delay plus load or restore cost, first visible latency after setup, and remaining decode time. Fit the terms from disjoint clock intervals in M0. For extraction, include validation time. For a visible latency goal, omit work after the first visible event. Compare predictions against held-out measurements and report error per workload. The [same-workload forecast](../embedded-runtime.md#forecast-a-complete-reply) measures the full interval through terminal delivery even when the first visible token is the entire answer. For a qualified pair in balanced mode, rank completion using the observed p95 for the matching output bucket after first-visible lateness and quality. Preserve linear estimates for other lengths and the static fallback when evidence is insufficient.

For [writing and reasoning](../embedded-runtime.md#measure-replies-with-merged-text-or-reasoning), preserve complete reply observations when text delivery boundaries differ from token boundaries. Require actual first visible text. Keep these timings out of length extrapolation and count rejected outputs. [Replay ordinary and prepared writing](../../benches/results/embedded/latency/resident/writing/README.md) on the same held-out topics, report preparation and backend time separately, and check forecast coverage before scoring errors.

For [retained conversations](../embedded-runtime.md#forecast-a-live-conversation), include the actual retained boundary, total prompt length, output limit and prefill policy in the profile. Verify the remaining input against native work. Forecast from dispatch on an already loaded model, retaining the full setup interval for load planning. Freeze estimates before submission and [score late withdrawals separately and in the overall result](../../benches/results/embedded/latency/resident/forecast/README.md). For [streamed estimates](../embedded-runtime.md#refresh-the-forecast-during-a-live-turn), use the same frozen measurements once the backend confirms reuse. Compare both estimates on each turn, count how often the caller obtained the update before first text and keep late reads in the scores.

For a [complete message](../embedded-runtime.md#forecast-from-a-complete-message), derive the expected count from the live hint. Require a matching loaded variant and reject withdrawn or stale hints. Preserve the distinction between a late withdrawal and an original miss. Check the history batch sizes as well as the foreground and background work. The [first held-out runs](../../benches/results/embedded/latency/resident/message/forecast/README.md) cover one family on two models. Repeat across distinct task families and devices before using the estimate to switch policies.

Use conservative defaults for unknown devices. Require enough matched observations and a material improvement before switching. Start with 30 successful observations and a 10% predicted benefit sustained across two evaluation windows. Tune these provisional thresholds on held-out workloads. Invalidate incompatible data after model, driver, backend, or runtime changes.

For [adaptive Metal prefill](../embedded-runtime.md#choose-a-batch-size-from-measured-turns), retain the complete visible turn and evaluate both time to first text and time to completion on the same pairs. Record the chosen objective in the schedule. Replay both p95 values and the energy totals for each window. Check that an earlier first token alone cannot qualify a batch that misses the completion and energy criteria.

For [prompt lookup trials](../embedded-runtime.md#compare-prompt-lookup-widths), compare ordinary decoding and both proposal widths against the same control. Freeze the recommendation before changing the input family. Include verification time, delivery gaps, cancellation and first visible latency in the release decision. Keep these profiles separate from paired-model drafting and ordinary generation forecasts. The [streaming comparison](../../benches/results/embedded/lookup/delivery/README.md) pairs every group with fresh interrupted requests. [Apply a measured width](../embedded-runtime.md#apply-a-measured-lookup-width) only on explicit opt-in for the same workload. Recheck actual context reuse and prompt batch sizes before proposing tokens. Keep ordinary decoding as the default until held-out quality and scheduling pass on the target device.

Keep the [measured block limit](../../benches/results/embedded/lookup/live/README.md) active after dispatch. If verification exceeds it, preserve the verified output and finish that request with ordinary decoding. Check the live counters, cancellation and the next request independently. Do not infer that a different proposal width qualified from the selected width's measurements.

For [lookup with natural stops](../embedded-runtime.md#calibrate-lookup-for-replies-that-stop-early), fit whole replies with one explicit cap. Require matching stop reasons, output counts and application checks across all three arms within a group. Test a different length distribution separately. Verify that changing the cap or mixing fixed and variable prefix profiles cannot apply a width. [Replay the held-out copy pairs](../../benches/results/embedded/lookup/replies/README.md) against the frozen streaming decision.

For [retained conversations](../embedded-runtime.md#measure-lookup-on-a-retained-conversation), measure each arm after the same committed history. Require a live append with the same number of reused tokens and the same remaining prompt batches. For [two independently measured prefix lengths](../embedded-runtime.md#choose-lookup-after-prefix-preparation), freeze both recommendations and select by actual reuse after prefill. Compare each against ordinary decoding on prepared, unprepared and withdrawn inputs. Verify that an unmeasured prefix, cold session or different prefill disables proposals before decoding. Keep cleared-context measurements separate.

Expose [each candidate's verdict](../embedded-runtime.md#explain-a-rejected-lookup-width) independently of dispatch and prefill vetoes. Freeze the choice on a new input. Pair each completed comparison with a [matched interruption](../../benches/results/embedded/lookup/cancellation/README.md) on the same profile. Record caller latency, terminal delivery, controller release, the longest instrumented native call and completion races. Verify the committed fragment and recovery from acknowledged history. Check latency, cost and cancellation together before considering promotion.

Include [fully prepared messages](../../benches/results/embedded/lookup/message/README.md) in retained lookup comparisons. Match the native position check and absence of foreground prefill. Verify that a partial prefix, a complete message and a withdrawal cannot exchange their width recommendations. Report unfinished verification work at cancellation separately from acceptance. Compare worker time and submission latency on the same requests.

### 6.2 Decide when to use DFlash2

Use the [historical 27B measurements](dflash2-inprocess.md) for a deterministic scoring test. With `N` output tokens, assume the first visible event contains one token and subsequent tokens arrive at a constant rate.

```text
ordinary seconds = 0.650 + (N − 1) / 13.98
drafted seconds  = 0.977 + (N − 1) / 21.04 + extra setup seconds
```

With zero extra setup, drafting wins starting at 15 tokens. With 500 ms of extra setup, it wins starting at 36. Assert the choices at 14, 15, 35, and 36 tokens. Set equal quality and no binding first-visible target for that test. Then make the draft fail admission or miss the first-visible goal and verify the reason changes.

These are illustrative crossovers. Estimate length from the task and observed output distribution. A maximum token limit is an upper bound. Include hidden reasoning and batched first events in measured profiles. For [variable-length resident trials](../embedded-runtime.md#plan-for-replies-that-can-stop-early), keep the cap independent of the observed length distribution. Compare whole-turn p95 through termination for matched arms and retain the visible latency and energy gates. Test the decision again when the cap changes. Account for queueing, residency changes, cache loss, energy, and contention with the host. Never count load or restore time twice.

Evaluate draft residency during model selection. Disabling speculative pulls does not release loaded draft weights. Admit the full target and draft cost through `plan_gguf`. Check the actual compiled feature, approved model pair, draft width, KV type, and batch settings.

Exclude draft-loaded bundles at planning time for strict requests. The current strict backend rejects the presence of a draft even when speculative pulls are off. If a later strict turn targets that handle, return an incompatibility and let the host select an ordinary handle.

At turn start, allow automatic drafting only for qualified greedy text without a grammar, strict context, or incompatible cache requirement. Respect explicit speculative settings. Compare expected completion time and first-visible latency with ordinary decoding. Use observed proposal acceptance, verified block time, and draft overhead. The [per-turn decode step limit](../embedded-runtime.md#bound-the-observed-cost-of-a-draft-step) checks whole backend calls on calibrated pairs. Keep [serial drafting experiments](../../benches/results/embedded/draft-pair/README.md) separate from DFlash2 qualification. Keep the ordinary path available for short replies and constrained memory.

Run `tests/dflash2_public.rs` plus [paired benchmark runs](../../benches/results/embedded/decode/README.md#reproduce) of `examples/dflash2_bench.rs` with and without the draft. Hold the output length, template, and target constant. Reject a candidate that changes the qualified output, overspends memory, or fails the visible latency target when the control meets it.

### 6.3 Promote only after replay and live comparison

First compute recommendations without applying them. Compare the proposed choice to every eligible configuration on a bounded offline matrix. Hold back entire prompt families and device profiles. Compare fixed defaults, static planning, and learned planning on task success, p95 latency, energy, memory, and decision overhead.

Use the [advisory catalog review](../embedded-runtime.md#preview-every-eligible-model-for-a-complete-reply) to compare each eligible option with the same frozen static winner. Verify each projected result against the explicit pair API. Record the [three-way comparison](../../benches/results/embedded/energy/replies/catalog/README.md) separately from automatic deployment.

For fresh replies, [qualify one proposed switch](../embedded-runtime.md#require-an-independent-check-before-switching-models) against a separate workload with the same device, variants and cap. Freeze the suggestion before evaluating the holdout. Keep a rejected decision in EXPLAIN and in the load trace. Replay both the [promotion and the veto](../../benches/results/embedded/energy/replies/qualification/README.md). When both timing targets are set, check [same-turn deadline hits](../embedded-runtime.md#protect-both-deadlines-when-switching-models) independently in each training and holdout window. Test a challenger with better p95s and the same pooled hit count that loses hits in one window. Check the projected pair, final model and veto reason through EXPLAIN and the load trace. Broader rollout still needs independent device profiles and representative application tasks.

Enable learning per qualified device and workload only after repeated live runs show improvement without a quality or reliability regression. Keep the fixed policy for sparse or inconclusive cases. Require either a 10% reduction in p95 time to usable output or a 10% reduction in measured energy per successful task on the held-out profile. Require the other measured cost to stay within 5% of control. Treat these thresholds as provisional until M0 establishes measurement noise. Never run hidden calibration generations during interactive use. Expose the applied settings, evidence count, reason for a rejected alternative, and any fallback in the report.

## M7. Ship and qualify integrations

### 7.1 Verify the package a host consumes

Audit `Cargo.toml`, `vendor/llama-cpp-2`, `vendor/llama-cpp-sys-2/build.rs`, and `.github/workflows/ci.yml`. Run `cargo package --list` and `cargo publish --dry-run` in a clean checkout. The root manifest specifies both local paths and registry versions for native wrappers. Verify which code an external consumer actually builds. Check the packaged manifest, native symbols, feature flags, and linked revision. Resolve any fork-only API mismatch before claiming registry support.

Create a clean external Rust consumer for the default build, minimal local text, external API only, and each supported mobile target. Record cold build time, stripped binary size, dynamic dependencies, and time to first reply. For the minimal local profile, disable defaults and enable only `backend-llamacpp`. Measure the contribution of Hub support, agents, media, and extra backends. Set per-target size budgets from these controls.

Build an optional precompiled native package for Apple silicon first. Include matching generated bindings, native libraries, required resources, licenses, checksums, and a manifest keyed by target, deployment version, native commit, wrapper revision, compiler ABI, and features. Accept an explicit local artifact directory. Verify identity and fail clearly on a mismatched explicit package. Preserve the existing source build. Test source and prebuilt outputs on the same fixtures before expanding the matrix.

For [optional Metal precompilation](../../benches/results/embedded/hosts/metal/README.md), verify that the compiled library exposes the same kernels as the embedded sources. Keep CPU-only turns free of library initialization. Test device eligibility, a rejected binary, concurrent initialization and a package setting mismatch. Measure fresh shader inputs separately from new host processes with an existing driver cache. Include the binary size change and first-use outliers.

Check that [host catalogs](../../bindings/gen2-ffi/README.md#rank-models-by-response-time) select the same model as Rust for first-text and completion targets. Compare the frozen preview with the load commit and the executed turn, including a retry at a smaller window.

For [per-turn lookup](../../bindings/gen2-ffi/README.md#copy-or-edit-text-on-one-turn), verify ordinary streaming against an older v1 library, rejection on a build without lookup, the scheduled decision, and completed verification blocks. Compare exact output, first text and completion through an installed client.

### 7.2 Deliver offline and mobile examples

Add an offline bundle example that prepares pinned weights, tokenizer, template, optional projector or draft, runtime libraries, and license metadata. Verify each artifact before use. Install atomically with a rollback path. Exercise a first launch with networking disabled, a missing artifact, checksum failure, interrupted install, and low disk space. Keep network acquisition an explicit host action.

Reuse the iOS and Android features and the packaging experience in `examples/laya-mobile`. Build a small local text host for each platform. Include the actual native libraries required by the chosen backend. Test on physical devices through foreground, background, interruption, memory warning, thermal pressure, and resume. Record supported device and model pairs. Keep simulated and physical results separate.

### 7.3 Integrate with Pio and Flock

Point an isolated Pio build at the candidate Gen2 commit. Verify Cargo resolution before running it. Add opt-in host settings for approved models, pressure signals, and cache namespaces. Compare rebuilt sessions with retained sessions keyed by profile and conversation revision. Keep reconstruction as the recovery path when history changes.

Map local chat and authorized peer work to separate priorities. Propagate peer disconnect and cancellation to the active turn. Keep peer authentication, service limits, and tool execution policy in the host. Test Pio chat, peer generation, and dictation together. Verify cancellation and error mapping through the host's actual stream, including partial replies.

Exercise [both upgrade orders](../../tools/hosts/README.md#check-loss-during-a-rolling-upgrade) on the same service. Check healthy delivery before terminating each endpoint during generation. A clean worker shutdown alone cannot establish native cancellation. Test a host policy that requires negotiated heartbeats separately. Verify that an unsupported call returns a specific denial before starting work and that two upgraded peers still deliver replies and detect loss. Keep refusal and successful cancellation as separate outcomes.

### 7.4 Time an independent developer integration

Give a developer unfamiliar with Gen2 an existing Rust app and the public guide. Start with the documented Rust toolchain, an empty Gen2 cache, and no installed model. Start the timer when the developer opens the guide. Include dependencies, any native prerequisites, approved model acquisition, compilation, and application changes. Disable the network and restart the app. Stop when its new feature returns a correct local result.

Record bandwidth, device, model, build time, download time, errors, and any human assistance. Repeat with at least five new developers. Report every time and the proportion under ten minutes. Require all five unassisted reference runs under ten minutes for the initial claim. Measure an air-gapped installation with a prepared bundle separately.

### 7.5 Make the runtime portable across hosts

Exercise [complete-message preparation](../embedded-runtime.md#prepare-a-complete-message) through the installed clients. Use the same session for the seed, hint and submission. Check that a rejected start preserves the hint, an edited message cannot reuse mismatched scores and a host veto prevents reuse. Verify that each accepted foreground request consumes its hint. Measure first delivered text, preparation and completion separately in the host. Preserve ordinary streaming with older ABI v1 libraries that lack this extension.

Keep the Rust crate as the reference implementation. Add one versioned C ABI over the same planner, scheduler, and session APIs. Use the handle and error patterns in `examples/laya-mobile/src/lib.rs` as a starting point. Define buffer ownership, cancellation, event polling, stale handles, deterministic shutdown, and thread rules. Test allocation failures, callback races, and compatibility from an external C consumer.

| Integration | Proposed packages | Qualification |
|---|---|---|
| Native Rust | `gen2` | Independent Rust app with offline setup, preview, streaming, cancellation, and a result report |
| Shared C ABI | `gen2-ffi` | C and C++ consumers, explicit ownership, and clean shutdown |
| Mobile | `gen2-swift`, `gen2-kotlin` | Physical iOS, macOS, and Android runs with lifecycle events and memory pressure |
| Desktop and prototyping | `gen2-node`, `gen2-python` | Nonblocking streams, cancellation, and equivalent plan reports |
| Optional game engine adapters | `gen2-godot`, `gen2-unity`, `gen2-unreal` | Host-specific timing signals and clean plugin unload |

Reuse the Rust implementation of catalog selection, degradation, and recovery in every binding. Publish a compatibility table with tested ABI versions, platforms, backends, and unsupported operations. Prioritize adapters by demonstrated developer demand. The core release can ship independently of these packages.

## Project scope

Use a small independent Rust application for the ten-minute integration test. Verify each core contract with portable fixtures. Use Pio, Flock, and Pnola as additional sources of real workloads for conversation, contention, speech, and extraction.

The [Godot village](godot-village.md) is one optional application example. It can use the same scheduling, persistence, and resource controls as any other host. Its development, benchmarks, and release are independent of Gen2 1.0.

Keep the runtime, planner, profiler, scheduler, caching, local diagnostics, and reference integrations open source under the project's [MIT license](../../LICENSE). Track third-party engine and model licenses separately. Publish reproducible local benchmarks. No remote telemetry or account should be required.

Treat paid tooling as a future product hypothesis. Evaluate Gen2 Bench for device compatibility and regression analysis, Gen2 Cloud for opt-in fleet profiling, and enterprise certification, custom optimization, and long-term support. Validate demand with external adopters before funding those products. Keep commercial work outside the 1.0 dependencies.

## Verification and rollout

Run the existing checks below from a clean baseline with its native submodule initialized. These commands describe the implementation workflow. The plan itself changes no executable code.

```sh
cargo test --locked --lib
cargo test --locked --test fit --test local_admission --test request_schema --test grammar_ownership
cargo test --locked --test dflash2_public
cargo test --locked --features llama-prompt-lookup --lib --test prompt_lookup
python3 -B -m unittest discover -s benches
cargo test --locked --no-default-features --features backend-external-api,tokio,agent
cargo test --locked --doc
cargo clippy --locked --all-targets -- -D warnings
cargo bench --bench bench_table --no-default-features -- --check --max-age-days 90
```

Run `cargo test --locked --test live_inference -- --test-threads=1` with the pinned model variables described in the [live test instructions](../../README.md#live-tests). Run ignored native fixtures separately with their documented inputs. Record which tests executed. Treat missing required assets, stale benchmark results, and unsupported devices as gaps in qualification.

Add the following checks as each milestone lands.

| Frequency | Required evidence |
|---|---|
| Every change | Unit and property tests, public API compatibility, fake backend races, feature combinations, fixture validation, and documentation examples |
| Controlled hardware run | Before-and-after JSON, model and native identities, output comparisons, thermal conditions, memory traces, and per-case latency distributions |
| Release candidate | External consumer logs, offline launch, platform package verification, Pio and Flock replay, physical mobile results for claimed targets, and a 72-hour soak for 1.0 |

Roll out in four stages. First collect diagnostics on opted-in hosts. Then compare plans without acting on them. Enable each policy independently for a small set of qualified host profiles. Expand only the combinations that pass the release checks. Keep a switch for scheduling, disk and shared cache reuse, automatic selection, and learned tuning. Disabling an optimization must preserve strict validation and memory admission.

If a correctness check fails, disable the affected path, invalidate its incompatible cache or tuning records, and replay the failing fixture on the fixed configuration. Preserve user history. If performance regresses, retain the last qualified policy and attach the paired measurements to the regression.

## First three pull requests

1. **Describe one real execution.** Add the private M0 planner types and a single-candidate evaluator. Adapt an existing local GGUF request in observation mode. Include deterministic fixtures for a pinned plan and a denial. Confirm unchanged output, settings, and admission behavior both with observation enabled and with it disabled.
2. **Explain the decision and the outcome.** Add read-only preview and versioned reports. Join one request to its attempts, measured timings, and resource release. Prove preview has no side effects and reading the report never invokes the model twice.
3. **Replay the first decisions.** Add `benches/embedded.rs` with retained and rebuilt sessions, two background jobs, and a foreground deadline. Include DFlash2 crossover fixtures and a blocked-prefill cancellation test. Save the manifest, invocation, and raw measurements under `benches/results/embedded/`. Exclude that schema from the parity table.

Use the evidence to select the first active policy. Enable a single approved local catalog behind an opt-in setting after M1, compare with fixed settings, and reject unexplained changes. In parallel, use the blocked-prefill case to implement M3.1. Publish the baseline before claiming any 1.0 result.
