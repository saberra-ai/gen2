# Gen2 1.0 public API contract

Keep the two-line Rust API. An application can replace a model path with a description of the work and keep the same code for inference, cancellation and conversation history. The execution planner chooses within the limits set by the host.

The [runtime guide](../embedded-runtime.md) covers the current 0.x implementation. This contract connects the [inference specification](../../api_spec.md) to the [roadmap](embedded-inference-roadmap.md). The new interfaces are additive. The major version controls the prompt and context defaults. See [verification](#verification-and-limits) for the scope tested.

[Start here](#start-here) · [Planner](#what-the-planner-can-change) · [Diagnostics](#what-happened-and-why) · [Sessions](#one-turn-one-outcome) · [Failures](#recovery-and-errors) · [Bindings](#one-contract-across-languages) · [Rollout](#migration-and-release-gates)

## Start here

### One installed model

```rust,no_run
fn main() -> gen2::Result<()> {
    let model = gen2::load("assistant.gguf")?;
    let answer = model.generate("Give this note a short title. The ferry leaves at noon.").text()?;
    println!("{answer}");
    Ok(())
}
```

Keep the model for subsequent requests. Each `gen2::load` creates a private runtime. Each `generate` on a model starts with independent history. Use `run()` when the application cares how generation ended. `text()` returns only visible text, which can be empty or partial.

### One application with several features

Create one runtime per **resource and trust boundary**. Two features can share a runtime and its loaded weights. Use a separate session for every independent conversation. Give private data a separate storage and cache namespace.

```rust,no_run
use gen2::{Model, Runtime, planning::{Candidate, Task}};
use std::time::Duration;

fn assistant(approved: Vec<Candidate>) -> gen2::Result<Model> {
    let runtime = Runtime::builder()
        .include_meta(false)
        .resident_memory_budget_mb(4096)
        .max_active_sessions(2)
        .catalog(approved)
        .build()?;

    let request = runtime.auto()
        .task(Task::Assistant)
        .context_at_least(4096)
        .expected_output_tokens(64)
        .first_visible_target(Duration::from_millis(200));

    eprintln!("{}", request.explain()?);
    request.load()
}
```

The model keeps its runtime alive. Keep a runtime handle too if other features need to load models or send host signals. The catalog contains installed variants approved by the host. Use `Candidate::verified_local(id, path, digest)` for a manifest with approved SHA-256 digests. Use `Candidate::local(id, path)` when the host verifies the file itself. A device can choose a smaller eligible variant without the caller changing its generation code. A quality floor requires the host's own scores for the task. Gen2 does not score answers on the request path.

| Application intent | Entry point | What stays fixed |
| --- | --- | --- |
| Run once using an installed default | `gen2::generate(input)` | Local GGUF from `GEN2_DEFAULT_MODEL`, private runtime |
| Keep a particular model | `runtime.load(path)` | Artifact, any required projector and explicit settings |
| Control a specific configuration | `runtime.load_with(path).context(8192).load()` | Artifact and exact context, or refusal |
| Let Gen2 choose once | `runtime.auto().task(task).load()` | Selected model identity for the handle's lifetime |
| Choose again for each independent call | `request.generate(input)` | Requirements, fresh observations each invocation |
| Continue a conversation | `model.turn(&mut session).user(input).run()` | Caller-owned history and selected model for this turn |

`Request::generate` executes immediately. `Model::generate` builds a generation. Use `request.load()?.generate(input).max_tokens(64).run()` to combine automatic selection and an explicit output cap. An expected length alone never caps generation.

### The public vocabulary

| Type | Owns | Lifetime and sharing |
| --- | --- | --- |
| `Runtime` | Catalog, ledger, scheduler, host signals and optional diagnostics | Clones share one set of limits. Creating two runtimes does not create a process-wide quota. |
| `planning::Request` | Selection requirements and a frozen observation once inspected | Reusable. Changing requirements invalidates the observation. |
| `planning::LoadPlan` | One selection tied to its originating runtime | Reusable while that runtime lives. Each admission checks current state. |
| `Model` | Logical model identity and access to shared weights | Cheap to clone. Eviction can release weights while handles remain valid. |
| `Session` | Transcript, projection, revision, system instructions and tool definitions | Caller-owned. One mutable turn at a time. Fork to branch. |
| `Generation` and `Turn` | Staged input and per-invocation options | Consumed by one terminal operation. Only a turn borrows caller history. |
| `EventStream` and `Response` | In-flight delivery and settled output respectively | One stream consumer. A response can outlive the runtime. |

A limit of two in `max_active_sessions(2)` controls warm conversations per model. It does not limit saved histories or guarantee two parallel decoders.

Keep supporting types in `model`, `planning`, `session`, `input`, `output` and `event`. Keep backend settings, native timing details and plugin integration under advanced APIs. Applications should never need a controller handle to cancel work, choose a model or diagnose a refusal.

## What the planner can change

Normalize every entry point into the same requirements, preserving which values came from the caller. At load, choose a legal configuration. At dispatch, use the actual rendered input, session revision, output contract and live host state. The scheduler may revise work at safe boundaries. Model identity and hard requirements hold throughout.

| Input | Rule |
| --- | --- |
| Local file, verified digest, explicit backend, projector or quantization | Preserve each pin. Validate artifact identity and required capabilities again before use. A projector failure cannot silently drop image input. |
| `resident_memory_budget_mb`, `memory_budget_mb` | Existing suffix means MiB. A request can tighten the runtime quota. Charge shared weights once and concurrent allocations individually. Expose measured RSS separately. |
| `context(n)`, `context_at_least(n)`, `max_tokens(n)` | Exact window, minimum window and output ceiling respectively. Check the full templated prompt, schema and required output reservation. Never silently discard messages to fit. |
| `require(...)`, `min_quality(n)` | Filter before ranking. Missing evidence cannot satisfy a floor. A backend capability check does not replace validating an individual request. |
| `expected_output_tokens`, first-visible and completion targets | Rank eligible choices. Include cold load, preparation and switching costs. A missing estimate stays unknown. |
| `start_before(Instant)` | Refuse an expired start. Running work needs cooperative cancellation. A start deadline gives no completion guarantee. |
| Host pressure, foreground status, thermal state and power | Recheck before admission and between batches. Revoke background preparation first. The foreground application supplies signals through `update_host_signals` and `defer_background_until`. |

For example, a short title can favor ordinary decoding when a draft would increase first-text latency. A long reply can favor an approved resident draft. Compare estimated time to finish using the expected length and matching device evidence. Avoid embedding a universal crossover length in the API. Keep the planner off the per-token path.

Local paths and automatic selection stay offline. Keep explicit `hf:` references and `load_hf` as acquisition requests when enabled. Hosted inference requires a separately configured remote model. Never upload a local prompt on failure. Preserve explicit plugin registration and report which backend claimed the file. A plugin is host-trusted code.

A 1.0 runtime starts without Pio identity, date or device text. In 0.x, call `include_meta(false)` after `settings` to opt out today. The [Pio adapter fixture](../../tools/hosts/pio.patch) explicitly requests `include_meta(true)`. The process override `PIO_DISABLE_META_PROMPT=1` takes precedence. Sampling defaults remain backend-specific. Request greedy decoding for deterministic tests.

In 0.x ordinary local conversations can shorten the model’s view of history. Inspect `Session::shed()` or use `Turn::full_context()` with a positive `max_tokens` to reserve the full output and refuse overflow. Starting with 1.0, the ordinary llama.cpp text path rejects an overfull rendered prompt before dropping older rounds. An output cap alone still sets a ceiling. Use `full_context()` for an exact reservation.

## What happened and why

An application should be able to answer four questions independently.

| Question | API | Authority |
| --- | --- | --- |
| Which configuration would win? | `request.explain()?` or `request.explain_detailed()?` | Frozen selection and rejected alternatives. `runtime.explain_load(path)?` is a fresh local admission preview. |
| What actually loaded? | `runtime.load_plan_report(&plan)` or `request.load_with_policy(&policy)` | Per-attempt decisions, releases, final admission and result, even on failure |
| How would this input run? | `turn.explain()`, `turn.explain_schedule()`, `generation.explain_for(delivery)` | Advisory. Recheck at dispatch and safe yield points. |
| What did this invocation cost? | `response.execution_report()` and `runtime.explain_analyze(report.request_id)` | Recorded delivery and controller observations. A later read can include release timing. |

Preview may inspect metadata. It must never load weights, reserve resources, change history, consume a prepared context or produce a token. A refusal can be a successful explanation with no selection. `plan()?` requires a selection. The plan stays bound to its runtime. Serialized explanations are for inspection only.

```rust,no_run
use gen2::{Runtime, Response, planning::Candidate};

fn inspect(approved: Vec<Candidate>, prompt: &str) -> gen2::Result<Response> {
    let rt = Runtime::builder().catalog(approved).execution_history(16).build()?;
    let request = rt.auto();
    let plan = request.plan()?;
    eprintln!("{}", plan.explanation());

    let load = rt.load_plan_report(&plan);
    for attempt in &load.attempts {
        eprintln!("Attempt {} ended with {:?}", attempt.attempt, attempt.status);
    }
    let model = load.result?;
    let reply = model.generate(prompt).max_tokens(128);
    let preview = reply.explain_for(gen2::planning::Delivery::Complete);
    eprintln!("Predicted prefill {:?}", preview.schedule().prefill_policy);
    let response = reply.run()?;
    if let Some(report) = response.execution_report() {
        eprintln!("{report}");
    }
    Ok(response)
}
```

### Inspect a model and a generation

Import `Delivery`, `GenerationPlan`, `GenerationForecast` and the calibration types from `gen2::planning`.

```text
Model::load_explanation(&self) -> Option<&Explanation>
Model::load_admission(&self) -> Option<&LoadPreview>
Generation::explain_for(&self, delivery: Delivery) -> GenerationPlan
GenerationPlan::schedule(&self) -> &SchedulePlan
GenerationPlan::forecast(&self, table: &Calibration, base: CalibrationKey) -> GenerationForecast
Generation::execution_receipt(&mut self) -> Option<ExecutionReceipt>
```

- **Selection and admission.** `load_explanation` is the frozen selection. `load_admission` is the final check for this handle, available without history. Both return `None` on routes outside this planner. Neither changes on later eviction. Loading the same plan twice can yield the same model ID and different `already_resident` values. Store both snapshots on the handle. Never mutate the explanation to agree with a later admission.
- **Delivery.** `Delivery::Complete` covers `run`, `text` and their async equivalents. `Delivery::Stream` covers both stream methods. The plan captures the effective scheduling policy, context prediction, token cap and eligible size bucket in one observation. Forecasts use that snapshot without reading the host again. Preserve the streaming meaning of existing `explain_schedule` and `explain_reply_forecast`. Route the blocking helper through `Complete`. A prepared schema keeps its own checked preview.
- **Receipts.** Match the existing `Turn::execution_receipt` contract. When history is enabled, obtain one receipt before dispatch to observe failures and cancellations as well as successes. Repeated reads cannot rerun inference. Retaining a receipt keeps that report through ring eviction. With history off, return `None` and avoid allocating a trace.

The [Metal delivery test](../../tests/delivery.rs) exercises sync and Tokio completion, streaming, host pressure and explicit overrides. Use `base.for_generation_delivery(context, delivery)` for a direct calibration lookup. The older `for_generation(context)` selects streaming. Collect new one-shot samples after upgrading. Gen2 excludes older profiles because they did not distinguish the two delivery modes.

### Clocks and privacy

Report model load, queue, backend first token, first visible text, completed delivery and compute release separately. Reasoning and tool fragments do not count as visible text. Absent times remain unknown. A host measuring cold launch starts its clock **before** runtime construction and includes loading and first-use work. Never present a warm decode rate as a launch estimate.

Bound history by capacity, default zero. Diagnostics omit prompts, outputs, raw errors, file paths and credentials. Require log-safe catalog IDs. Use typed runtime-local request and load IDs. Give exported records a schema version, units and explicit missing data. Keep prediction and actual samples distinct. Partition calibration by model, backend build, device, workload, delivery, power, effective prefill and residency. Unsupported or insufficient evidence returns a reason. Hosts control persistence, reset and export.

## One turn, one outcome

```rust,no_run
use gen2::{Event, Model, Response, Session};

fn reply(model: &Model, session: &mut Session, input: &str,
         mut show: impl FnMut(&str) -> bool) -> gen2::Result<Response> {
    let mut stream = model.turn(session).user(input).max_tokens(128).stream()?;
    let cancel = stream.canceller();
    for event in stream.by_ref() {
        if let Event::TextDelta(text) = event? {
            if !show(&text) {
                cancel.cancel();
                break;
            }
        }
    }
    stream.finish()
}
```

`finish()` drains the same invocation. It never submits a second request. The returned response separates visible text, reasoning, tool calls, usage, stats, finish reason and optional assistant message ID. A one-shot response has no persistent message ID.

| Boundary | Observable result | Session and retry rule |
| --- | --- | --- |
| Builder dropped, invalid input or refusal before dispatch | No output. A submitted refusal has a typed error. | Discard staged input. Previously committed edits remain. |
| Backend starts processing input | Zero or more ordered deltas | Commit staged input once. No transparent replay after start. |
| Normal completion, output cap or tool request | One terminal finish and one response | Append accepted assistant content once. Inspect `Stop`, `Length` or `ToolCall` before acting. |
| Cooperative cancellation | Completion can win. Otherwise `Cancelled` with any retained partial output | Cancel then drain to retain partial output. Inspect `message_id()` before editing the projection. |
| Consumer abandons stream or drops a future | No promise of a response. Request cleanup at a safe boundary. | Never assume rollback. Reconcile history before a new turn. |
| Generation fails after start | Terminal error. No fabricated successful finish. | Preserve the actual committed history. A retry is a new invocation. |
| Validation rejects a generated answer | `ValidationError::Rejected` retains the response | The session has already settled. No second append and no automatic retry. |

A backend failure while opening the native session can leave the submitted user message in history even when there was no delta. Check the session before resubmitting.

A canceller targets only its invocation. Repeated signals are harmless. Signal delivery, terminal notification and slot release are distinct events. An in-flight native batch may delay release. Keep streaming responsive by default. Allow larger idle batches for complete responses and honor explicit policy overrides.

### Persistence and preparation

A `Session` is portable history. Model-specific KV state is disposable. Use `SessionStore::open(root, namespace, limits)`, check out `store.session(key)?`, pass `session_mut()` to the model, then explicitly `save()?`. On a stale save, retain edits and report a conflict. Resolve or fork in the host. Never overwrite a newer revision on retry.

An editor can hold 500 saved threads with two warm slots per model. Opening a document may trigger a revocable preparation hint. Closing it withdraws the hint. Starting a turn always supplies the actual input. Match namespace, model configuration, template, tools, prefix and revision before reuse. A mismatch rebuilds from authoritative history. Changing models, editing a message or restoring after restart cannot depend on a native snapshot.

## Structured output, tools and other models

Use `model.capabilities()` for discovery. Use `model.check_request(required)?` for a combination of requirements. Treat a pending check as unresolved. Recheck the exact schema, modalities, rendered context and token budget before generation. If the host requires strict decoding, reject unavailable mechanisms before staging input. Do the same for a requested hard GPU ceiling or hard completion deadline that the backend cannot enforce.

The `validation` feature gives the application a checked result. For a routing decision, constrain the choice to the options actually available in this request.

```rust,no_run
use gen2::{Model, RequestSchema, Session};

fn route(model: &Model, session: &mut Session, note: &str)
    -> Result<String, Box<dyn std::error::Error>>
{
    let routes = RequestSchema::<String>::new()?
        .string_enum_at("", ["inbox", "calendar"])?;
    let answer = model.turn(session)
        .user(note)
        .max_tokens(32)
        .prepare_request(&routes)?
        .run()?;
    Ok(answer.into_parts().0)
}
```

- Use `structured()` for typed decoding when its backend-dependent guarantees suffice. For strict results use `validated_request`, `validated_tools` or a prepared turn. In a checked stream every delta is provisional. Only `finish()` can return `Validated<T>`.
- A parsed tool call is a proposal. The host validates arguments, checks permissions, performs the action and appends the result under the call ID. The inference API never executes a tool. An optional agent harness can coordinate those steps above it.
- Image, audio and video input travel as typed parts of `Input`. Keep visible text, reasoning, audio and tool events separate. A model that cannot consume a required part must fail explicitly.
- Embedding, reranking, transcription, diarization, image generation and typed decisions keep purpose-specific inputs, results and capability checks. Share admission and scheduling where supported. Publish support per operation and backend. A vector or timestamped transcript should never require a chat session.

## Recovery and errors

Rust’s `gen2::Error`, `ValidationError` and `SessionStoreError` retain their recovery data. Each exposes `failure_kind(&self) -> FailureKind`. Use `Error::code() -> Option<&str>` for more specific backend codes. Bindings use the stable names below. Treat unknown future values conservatively.

| Failure kind | Typical evidence | Safe host behavior |
| --- | --- | --- |
| `invalid_request` | Conflicting pins, malformed options or schema | Correct input before resubmitting |
| `unsupported` | Missing requested capability or no compatible approved artifact | Change an explicit requirement or install a compatible artifact |
| `resource_limit` | Typed admission reasons, requested and available MiB when known | Release idle work, wait for pressure to fall or choose an approved alternative |
| `busy` | No slot or queue capacity | Back off while the start deadline allows |
| `deadline_exceeded`, `load_cancelled` | Expired start or cancelled load | Return control to the host |
| `load_failed`, `backend_capacity` | Artifact or native allocation failure | Inspect the load report and any prior releases |
| `generation_failed` | Execution error, possibly after delivery | Reconcile session and delivered output before another invocation |
| `validation_rejected` | A terminal response and a failed check | Retain the response for review. Never act on a partial proposal |
| `conflict`, `storage_failed` | Stale revision or persistence failure | Retain unsaved history and resolve the write |
| `other` | Unclassified or future failure | Surface the diagnostic and avoid automatic retry |

Match `gen2::FailureKind` for recovery. Inspect a planning refusal with these accessors.

```text
Error::Admission(Box<planning::AdmissionRefusal>)
AdmissionRefusal::reasons(&self) -> &[Reason]
AdmissionRefusal::preview(&self) -> Option<&LoadPreview>
FailureKind::as_str(&self) -> &'static str
```

A refusal contains bounded metadata. Return a preview only when it refers to a single identified candidate. Preserve dedicated errors such as `ResourceLimit` for an allocation denied at commit. For a pure memory refusal, both map to `resource_limit`. For multiple reasons retain them all, classify invalid input before unsupported requirements and those before capacity. Never classify by parsing display strings.

### Retry boundary

1. Validate catalog IDs, artifact metadata, backend settings and limits at the public boundary. Reject duplicate IDs, overflow, conflicting constraints and malformed imported data. Planning reads a bounded snapshot and can explain rejections.
2. Under admission synchronization, recheck identity and live limits, find compatible weights and claim the reservation before allocation. Release partial claims on failure. Record any successful eviction even if the new load fails.
3. Allow at most one additional load attempt before generation. For ordinary pinned loads permit idle reclamation or CPU fallback with automatic placement. Explicit requests use only authorized policy actions. Never substitute an unapproved artifact, lower a hard floor or switch an active model.
4. Once generation starts, never retry it transparently. A request ID correlates observations. It provides no deduplication guarantee. Reusing a frozen plan may share weights. Repeating a turn can append a second message.

For external side effects, use a durable operation ID chosen by the application for one intent. Persist the intent before execution. Claim it atomically with a payload fingerprint, reject a changed payload and report in-flight duplicates as pending. On timeout reconcile with the external system before replay. Retain the record through the retry horizon. A regenerated tool-call ID cannot provide this guarantee.

## One contract across languages

The [C header](../../bindings/gen2-ffi/include/gen2.h) already defines a v1 ABI. Keep it as the portable boundary for the [Node](../../bindings/gen2-node/README.md) and [Python](../../bindings/gen2-python/README.md) packages and future native adapters. Use Rust as the authority for eligibility, recovery, history and reports.

| Rust operation | Existing C v1 operation | Binding obligation |
| --- | --- | --- |
| Select and inspect | `open` or `open_catalog`, then `explain` | Opening can read files. Explain and load share the frozen choice. |
| Admit and inspect attempts | `load`, `load_report` | Keep failed reports readable. Preserve stable status integers. |
| Share weights | `new_session` | Create independent empty history. Closing one handle leaves siblings usable. |
| Schedule work | `signals`, `prepare_message`, `withdraw` | Forward host state. A hint does not prove reuse. |
| Run a text turn | `start`, `poll`, optional `wait`, `cancel` | One consumer. Drain to done or failure. Guard late cancellation against a subsequent start. |
| Inspect and release | `report`, `explain_analyze`, `close` | Snapshot reads never generate. Close invalidates the handle and joins work off the UI thread. |

Names in the table omit `gen2_v1_`. Preserve caller-owned buffers and UTF-8. A short buffer returns the required size without consuming an event. Do not reinterpret existing JSON events to add tools or other modalities.

Check `gen2_v1_features()` and `gen2_v1_schema_version()` before opening a model. On older v1 libraries without discovery, use the legacy subset. Read `gen2_v1_error_details` on the calling thread. Capture `gen2_v1_invocation` after start and pass that token to `gen2_v1_cancel_invocation` for delayed cancellation. The legacy `cancel` targets the current turn. Node and Python negotiate support and reject unknown major schemas and unknown terminal statuses. Optional JSON fields can be ignored.

## Migration and release gates

| Order | Change | Test that must pass before default rollout |
| --- | --- | --- |
| 1 | Separate selection and admission on `Model`. Classify refusals at the source. | Load one frozen plan twice and concurrently. One charge, shared model ID, distinct observations. Zero quota returns typed memory reasons and leaves residency unchanged. |
| 2 | Unify previews, forecasts and dispatch by delivery. Add generation receipts. | On idle Metal, complete sync and async requests use the same eligible profile. Both stream paths stay responsive. Repeat under pressure and with explicit overrides. No sample crosses profiles. |
| 3 | Freeze session, validation and cancellation semantics. | Cancel before start, mid-prefill and after a delta. Race with completion and drop. Verify transcript revision, one terminal outcome, slot release and no tool execution on rejection. |
| 4 | Migrate host identity and compatibility defaults. | Compare Pio prompts with its existing fixtures. A standalone host gets no Pio text. A missing local model triggers no network activity. Reject a changed artifact between preview and commit. |
| 5 | Run common fixtures through Rust, C, Node and Python. | Compare selections, refusal codes, finish reasons and counts. Exercise small buffers, old clients, stale handles, sibling sessions, cancellation and shutdown. |
| 6 | Publish the support and performance matrix. | An independent developer runs a packaged offline example in under ten minutes. Report setup and model acquisition separately. Qualify cold, resident and contended runs against the [1.0 targets](embedded-inference-roadmap.md#gen2-10-targets). |

Preserve existing paths and signatures during 0.x. Add the replacement and migrate examples and first-party users before deprecating a helper. Keep `legacy::Engine` and the Pio compatibility shim until their consumers have a tested migration. Review public Rust types, feature combinations, the C header, report schemas and stored session fixtures separately. A private planner optimization can ship without exposing a new setting.

The release contract covers behavior. Batch size, exact ranking weights, backend internals and benchmark numbers can evolve. Changes to privacy defaults, finish semantics, error classifications, persisted history or caller-visible replay require explicit migration notes.

## Verification and limits

The development build uses Gen2 0.1.0 based on `49435c3b` with llama.cpp `7b923e60`. The local checks used Apple silicon, an M4 Pro with 64 GB on macOS 26.3. All model files came from local storage. These checks establish API behavior. A release needs a separate run from a clean revision.

| Path | Evidence | Scope |
| --- | --- | --- |
| Rust local, CPU and Metal | [Selection](../../tests/selection.rs), [delivery](../../tests/delivery.rs) and [lifecycle](../../tests/execution_planner.rs) | Shared admission, scheduling, receipts, cancellation, context refusal and release. The matched sync and Tokio delivery check requires Metal. |
| Prompt and context migration | [Version tests](../../tests/execution_planner.rs) and [prompt fixtures](../../src/session_rt/prompt.rs) | Compare default, opted-in and opted-out prompt token counts on local Qwen3. Verify a 2,000-token prompt with a four-token cap fits a 2,048-token window. Test cold and retained history at overflow. |
| LFM3 on llama.cpp | [Six local probes](../../tests/lfm3_variants.rs) | Text on CPU and Metal, VL image input, Audio transcription, Omni video with audio and Omni speech output. Each path returned streamed output after loading and again with resident weights. |
| Rust external API | `--no-default-features --features backend-external-api,validation,tokio` | Library, validation and session-store tests. No hosted provider credentials required. |
| Rust, C, Node and Python | [Run the same fixture](../../tools/hosts/README.md#compare-the-text-contract-across-languages) | Qwen3 0.6B Q4_K_M. All four returned `resource_limit` at 1 MiB. At 4,096 MiB all selected `installed`, counted 60 input and four output tokens and returned `Length` on this build. Token counts can change with template or prompt defaults. |
| C11, C++17, Node and Python | [C](../../bindings/gen2-ffi/tests/run.sh), [Node](../../bindings/gen2-node/tests/run.sh) and [Python](../../bindings/gen2-python/tests/test_gen2.py) | Text ABI v1, older clients, sibling sessions and optional extensions. Current adapter tests used Qwen3 and Llama 3.2 3B. Tool, audio and image event APIs remain outside this ABI. |
| Pio and Flock | [Detached host check](../../tools/hosts/README.md) | The detached consumer passed two wire tests and the local worker smoke test. The replay compared 20 retained and rebuilt steps. The worker also exercised dictation, cancellation, receiver drop, pressure and overflow. Production deployment is separate. |
| Packaged Rust consumer | [Package qualification](../../tools/package/README.md) | A local consumer built offline from the three unpacked development archives and exercised completion and cancellation. The registry verifier requires a clean release commit. |

### Fresh and resident functional checks

These are single observations in milliseconds from the shared M4 Pro during other builds. Each probe ran in a new process with a 4,096-token window. The first clock starts before building the runtime and includes load. The resident clock starts with the same loaded model and independent history. Both stop at the first nonblank text or first nonempty speech chunk. Filesystem cache state was uncontrolled. Use these results to check that both paths ran, with repeated isolated trials required for a performance comparison.

| LFM3 Q4_K_M path | Load including runtime setup | First output from fresh process | First output with resident weights |
| --- | ---: | ---: | ---: |
| 1.7B text, Metal | 787 | 980 | 133 |
| 1.7B text, CPU | 704 | 3,265 | 2,145 |
| VL 2B image, Metal | 711 | 1,077 | 181 |
| Audio 2B transcription, Metal | 716 | 955 | 72 |
| Omni 2B video and audio, Metal | 823 | 1,336 | 374 |
| Omni 2B speech, Metal | 431 | 694 | 125 |

To repeat, set `GEN2_LFM3_FIXTURES` to the directory layout in the [probe](../../tests/lfm3_variants.rs). Run each test in its own process.

```sh
for task in text cpu vision audio omni speech
do
  cargo test --release --locked --features resource-audit,validation,llama-prompt-lookup,tokio \
    --test lfm3_variants -- --ignored --exact "lfm3_$task" --nocapture || exit 1
done
```

### Release measurements

Keep these performance checks separate when assessing a candidate.

| Clock or limit | Evidence and qualification needed |
| --- | --- |
| Cold launch to first visible text | Start before runtime construction. Include selection, verification, load, queue and prefill. Follow the [cold protocol](embedded-inference-roadmap.md#cold-qualification-protocol) across fresh processes. |
| Resident first visible text and raw overhead | Record resident weights, session reuse and delivery separately. Compare to the [matching native backend](../../benches/results/README.md) using the same model, build and settings. |
| Contention and cancellation | Separate cancellation to terminal delivery from cancellation to slot release. Repeat [the host pressure and cancellation tests](../../benches/results/embedded/latency/README.md) on the candidate. |
| Memory and lifetime | Track ledger limits, RSS peaks and post-release resources independently. Run the [soak](../../benches/results/embedded/soak/) for the full 72 hours. |

The linked historical measurements use other revisions. They do not qualify this build against the [1.0 targets](embedded-inference-roadmap.md#gen2-10-targets). The independent ten-minute integration trial also remains a release gate.
