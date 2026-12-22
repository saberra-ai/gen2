# Embed offline text generation

Use a local checkout that includes the vendored llama.cpp submodule. The stock registry wrappers lack native calls this checkout needs. Install an approved text GGUF separately. A planner request uses local files only.

For a Rust app next to the Gen2 checkout, add this dependency.

```toml
[dependencies]
gen2 = { path = "../gen2", default-features = false, features = ["backend-llamacpp"] }
```

Start with the model file and a prompt. The execution planner runs automatically.

```rust,no_run
fn main() -> gen2::Result<()> {
    let model = gen2::load("model.gguf")?;
    let answer = model.generate("Name one river in Egypt.").text()?;
    println!("{answer}");
    Ok(())
}
```

For built-in llama.cpp loads, Gen2 pins the requested model, derives a memory budget from the host and sizes an unspecified context to fit. It can reclaim idle weights when the managed quota is tight or retry on CPU after a backend allocation failure with automatic placement. It preserves an explicit projector. Gen2 never retries a generation that has already started.

To override a single default, use `Runtime::builder()`. For example, `.resident_memory_budget_mb(2048)` sets a hard managed quota while leaving context and placement automatic. An explicit context that cannot fit fails at load. The estimate in `model.memory_plan()` covers managed allocations and can differ from measured peak RSS.

`runtime.explain_load(path)` previews admission. `model.load_explanation()` records the original choice. `model.load_admission()` records the final check for this handle. Committing the same cold plan twice can give you two handles with one model ID. Only the second admission reports `already_resident`. Both snapshots work with history off. Keep one runtime to share compatible weights across loads. Each call to `gen2::load` makes its own runtime.

For a single call, set `GEN2_DEFAULT_MODEL` to an installed GGUF. Each call creates a private runtime.

```rust
fn main() -> gen2::Result<()> {
    println!("{}", gen2::generate("Name one river in Egypt.")?.text());
    Ok(())
}
```

Use `model.generate(input)` for an independent answer. It owns a temporary conversation. The local controller releases that session at the end of the request, even with execution history disabled. The loaded model stays available. Use `model.turn(&mut session)` for follow-ups that should reuse earlier messages and cached state. A running generation still needs a session slot, so leave space for concurrent work.

For repeated calls, keep the runtime and model. Try the [streaming example](../examples/embedded_runtime.rs) twice with the same private directory. The example prints its load decision and execution report on stderr. It writes the conversation in plaintext. Choose a directory accessible only to the current user.

```sh
export GEN2_DEFAULT_MODEL="/absolute/path/to/model.gguf"
data=$(mktemp -d)
cargo run --locked --example embedded_runtime -- "$GEN2_DEFAULT_MODEL" "$data" "My preferred colour is red. Say OK."
cargo run --locked --example embedded_runtime -- "$GEN2_DEFAULT_MODEL" "$data" "What colour did I choose?"
GEN2_CANCEL_AFTER_TEXT=1 cargo run --locked --example embedded_runtime -- "$GEN2_DEFAULT_MODEL" "$data" "Count to 100."
```

## Reduce time to first text and completion

Run the [cold suite](../benches/README.md) to measure process launch. Use the [LFM3 startup trace](startup-tracing.md) to separate native operations.

Measure from submission to the first visible text and to the finished reply. A prepared prompt can make the first interval a few milliseconds while the rest of the reply still takes hundreds. Keep separate measurements for background preparation, cache misses and cancellations.

| What the app knows | What to try |
| --- | --- |
| A request is likely, but the input is unknown | Keep the approved model resident within budget. For a warm chat, [prepare the opening](#prepare-the-opening-before-typing). For an independent request, [prepare a cleared context](#prepare-an-empty-context-before-the-first-request). |
| The user is still editing | With permission, [prepare the stable prefix](#prepare-text-while-the-input-grows) when idle. Submit immediately on confirmation. |
| The exact message is ready before submission | [Prepare the complete message](#prepare-a-complete-message) and stream the real turn. Use the [live forecast](#refresh-the-forecast-during-a-live-turn) if the input changes. |
| The app can predict a read-only request | If policy permits, [start a background turn](#change-the-priority-of-one-turn) on spare capacity. Recheck the exact request and source revision before showing any output. Discard a mismatch. |
| The runtime reports visible text before the app displays it | [Compare client and runtime timestamps](../benches/results/embedded/hosts/wait/README.md). Python uses native readiness when available. C clients can call `gen2_v1_wait` on a worker after an empty poll. |
| Longer inputs usually take longer to answer | [Check the prediction against recent replies](#predict-completion-from-input-size). Compare the expected finish time with the deadline before starting work. |
| First text arrives quickly but the answer misses its deadline | Compare [time remaining after first text](../benches/results/embedded/energy/replies/independent/titles/partitions/README.md#would-faster-decoding-be-enough) with the remaining budget on each turn. [Compare approved models](#choose-a-model-from-complete-replies) using whole replies and the task quality floor. |
| Most output repeats the input | [Measure prompt lookup](#compare-prompt-lookup-widths) and check cancellation through slot release. |
| Embeddings and reranking compete with generation | [Compare GPU scheduling scopes](#inspect-shared-gpu-scheduling) and measure all three callers. |
| The app needs a longer original answer | [Compare ordinary and draft decoding](#choose-whether-to-draft-on-a-loaded-pair) on the device at the expected length. Include load time, memory and the first-text target in the decision. |

For [16-token writing on one M4 Pro](../benches/results/embedded/latency/resident/message/forecast/README.md), a prepared Qwen3 0.6B turn reached first text in 2.47 ms and completion in 72.9 ms at p95. Llama 3.2 3B took 1.58 ms and 230.2 ms. Preparation took 148 ms and 446 ms at p95 respectively. Those costs move off the submission path only when the app has enough lead time.

When background work is in progress, [announce an upcoming busy interval](#announce-the-next-busy-interval) if the host can predict it. On [prepared writing with a competing prompt](../benches/results/embedded/latency/periodic/advance/README.md), 16 ms of notice reduced first-text p95 from 17.5 to 6.8 ms on Qwen and from 22.5 to 15.3 ms on Llama. The 16-token continuations took 78.3 and 255.2 ms respectively at p95 after submission. The lead time here is for scheduling. The full message had already been prepared.

Check [`after_first_p95`](#forecast-a-complete-reply) before spending more time on prompt preparation. If it already exceeds the entire completion budget, focus on the remaining generation, delivery and validation. For a short action, measure the smallest useful response that still satisfies the app's contract. For open-ended writing, stream the answer and compare approved variants on the same task.

## Choose the application's prompt context

For local llama.cpp, use `Runtime::builder().include_meta(false).build()?` if the host supplies its own identity and context. This omits the built-in Pio Chat identity, device and date. Host instructions, personas and the model's own template remain in effect. When using advanced settings, call `include_meta` after `settings`. Gen2 0.x enables this prefix by default. Starting with 1.0, hosts that need the Pio prefix opt in with `include_meta(true)`. The legacy `PIO_DISABLE_META_PROMPT=1` process override still takes precedence.

Test your task with both settings. In a [small digit-copy comparison](../benches/results/embedded/latency/README.md#first-text-and-completion-for-one-token-replies), removing the built-in prompt shortened correct Llama turns but eliminated all correct answers on the unseen Qwen cases.

## Make the load decision explicit

`Runtime::builder().catalog(...)` takes host-approved local variants. Give each variant a unique, log-safe ID. Use `Candidate::quality(task, score)` for a host-supplied score between 0 and 100. A task plus `min_quality` rejects unscored variants. The host approves each artifact and supplies its expected SHA-256. Use `Candidate::verified_local(id, path, digest)` to hash the installed file once at registration. `Candidate::local` trusts the host's own verification. Both recheck file metadata between approval and use. Keep weights immutable in a trusted directory.

For a cache-only text model, select a bundled GGUF with `gen2::hf::HfModel::from_zoo(model_id, available_ram_mb)` or name an exact file with `HfModel::new(repo).file(file)`. Pass the reference to `Candidate::verified_hub(id, &reference, digest)`. The digest is a 32-byte array from an approved manifest. A missing file or attached projector stops registration. Use `without_mmproj()` only for a deliberately text-only entry. Acquisition is separate. The plan reports the verified digest without exposing a filesystem path.

```rust
use gen2::{Runtime, model::RequestCapabilities, planning::{Candidate, Task}};
use std::time::Duration;

fn choose(approved: Vec<Candidate>) -> gen2::Result<gen2::Model> {
    let rt = Runtime::builder()
        .resident_memory_budget_mb(4096)
        .catalog(approved)
        .execution_history(32)
        .build()?;
    let request = rt.auto()
        .task(Task::Extraction)
        .min_quality(90)
        .require(RequestCapabilities::REQUEST_SCHEMA)
        .context_at_least(2048)
        .expected_output_tokens(64)
        .first_visible_target(Duration::from_millis(200));
    eprintln!("{}", request.explain()?);
    request.load()
}
```

The first preview freezes the request's observations. Reusing that request for `plan()` or `load()` keeps the choice, then checks the file, available budget and backend again at admission. A preview reserves no capacity. A serialized explanation cannot authorize a load. `request.generate(input)` starts from a fresh observation each time. `runtime.load_with(path)` pins an explicit local candidate. Use `runtime.load(path)` for automatic planning and bounded recovery. Use `load_with` or `auto` for explicit requirements and recovery policies. A plugin that claims the file retains precedence.

Only the built-in llama.cpp text route is eligible for automatic selection. Host plugins and remote endpoints remain explicit. `require` constrains the selected backend. The turn must still supply the schema, tool choice, and output budget. Enable the `validation` feature for `validated_json`, `validated_request` and `validated_tools`. Treat streaming deltas as provisional. Only the application authorizes and executes actions.

For GGUF, `model.capabilities().tools` means the template mentions tools. A turn with `ToolChoice::Auto` checks `RequestCapabilities::TOOL_DECLARATIONS` when tools are offered. The model can reply with text. Request `RequestCapabilities::NATIVE_TOOLS` when the application needs a tool round trip. The planner and loaded-model check also look for `tool_calls` in the template. This excludes declaration-only templates such as the tested LFM2.5 1.2B file. It can exclude custom templates with different field names. A template match alone cannot guarantee the model will emit a parseable call. Verify your task with the chosen model and validate each proposal.

### Index an approved local catalog

Use `CatalogIndex` when startup time includes hashing several large files. During
installation, verify the files once and save the returned index digest with the
application's trusted manifest. At startup, reopen that index with the saved
digest and pass the resulting candidates to the same planner.

```rust
use gen2::{Runtime, planning::CatalogIndex};
use std::path::Path;

fn install(dir: &Path, models: &[(&Path, [u8; 32])]) -> gen2::Result<[u8; 32]> {
    CatalogIndex::install(dir, models.iter().copied())
}

fn open(dir: &Path, pin: [u8; 32], approved: &[(&str, &Path, [u8; 32])])
    -> gen2::Result<Runtime>
{
    let index = CatalogIndex::open(dir, pin)?;
    let candidates = approved.iter()
        .map(|&(id, path, sha)| index.candidate(id, path, sha))
        .collect::<gen2::Result<Vec<_>>>()?;
    Runtime::builder().catalog(candidates).build()
}
```

Each file supplies a SHA-256 from the host's allowlist. Gen2 stores only
digests, lengths and GGUF metadata. You can change model IDs, task scores
and placement policy independently. The versioned index accepts 1 to 256
inputs and at most 4 MiB. Duplicate digests share a header. Installation
writes a temporary file and atomically replaces the digest-named index.
Keep the previous pin until your manifest update succeeds.

A preview checks the index digest and model file metadata. A same-size
replacement can still appear eligible. The frozen preview leaves
`verified_sha256` empty until a new observation sees a verified candidate.
Before taking the admission lock, evicting a model or asking the backend to
load weights, Gen2 hashes the selected file. Clones of a candidate share a
successful check on Unix while its file identity stays valid. Other platforms
repeat the check at admission. Keep files immutable during use.

On a missing, changed or incompatible index, reinstall from the trusted
manifest or use `Candidate::verified_local` to check every file eagerly.
Never substitute an unverified local entry after a verification failure.
The [C, Python and Node example](../bindings/gen2-ffi/README.md#index-an-installed-catalog)
builds an indexed JSON catalog and checks it with a local model.

### Choose a model for a completion target

For a result the app must consume as a whole, set `completion_target` and the expected number of output tokens. A target guides the choice among eligible models. The request can still miss it. Use `first_visible_target` too if the user sees a stream.

```rust
use gen2::{Runtime, planning::Task};
use std::time::Duration;

fn choose(rt: &Runtime) -> gen2::Result<gen2::Model> {
    let request = rt.auto()
        .task(Task::Extraction)
        .min_quality(85)
        .expected_output_tokens(10)
        .completion_target(Duration::from_millis(600));
    let plan = request.plan()?;
    println!("{}", plan.explain_detailed());
    plan.load()
}
```

Supply an approved catalog with task scores and cold or resident costs. For measured ranking, attach a [verified calibration pair](#bind-a-comparison-to-approved-files) after setting the targets. Changing a target clears the attached comparison and the preview. Expected output length leaves context reservations and generation limits unchanged.

1. Gen2 rules out candidates that violate the explicit constraints, quality floor or live admission limits.
2. It minimizes lateness against the first-text target, then the completion target. A model that meets a target ties every other model meeting it. Among models that miss, the smallest miss wins. An unknown time ranks behind every known time for that target.
3. Ties go to higher task quality, then shorter completion in balanced mode or lower energy in power-saving mode. Existing residency, memory and stable ID rules break remaining ties.

`request.explain_detailed()?.completion` and `plan.explain_detailed().completion` show the target and the estimates for eligible candidates. The load commit in EXPLAIN ANALYZE retains the same comparison. Compact explanations report a duration loss as `Preference::Duration`. Use the detailed preview to distinguish a missed target from a tie broken on time.

| Estimate | What it includes |
| --- | --- |
| `MeasuredP95` | Whole replies from an applied comparison at this output length, including measured setup, queueing, generation and validation. This target check also applies in power-saving mode. |
| `Linear` | First visible time plus the remaining token intervals and validation. Include setup in cold catalog costs. |
| `Unknown` | Missing costs, absent or zero expected length, or arithmetic overflow. If all timings are unknown, the target cannot separate the candidates. |

The [C, Python and Node catalogs](../bindings/gen2-ffi/README.md#rank-models-by-response-time) accept both targets and cold estimates. Opening a catalog starts a runtime. C and Python hosts can [share the selected model](../bindings/gen2-ffi/README.md#share-a-loaded-model) across independent conversations.

Give each prompt template and length range a distinct workload label. A fresh template can take longer even with the same output schema. The two targets compare separate estimates. Use the [deadline report](#check-two-latency-targets-together) to count requests that actually met both. See the [CPU extraction experiment](../benches/results/embedded/energy/deadlines/README.md) for a complete selection and validation run.

### Offer multiple ways to run one model

Register a separate variant for each combination you have qualified. This example uses a model with 28 blocks and an output layer. Supply the two scores from your own assistant evaluation.

```rust
use gen2::planning::{Candidate, KvType, Task};
use std::path::Path;

fn variants(path: &Path, digest: [u8; 32], cpu_score: u8, gpu_score: u8)
    -> gen2::Result<[Candidate; 2]>
{
    Ok([
        Candidate::verified_local("cpu", path, digest)?
            .gpu_layers(0).kv_type(KvType::F16)
            .quality(Task::Assistant, cpu_score),
        Candidate::verified_local("gpu", path, digest)?
            .gpu_layers(29).kv_type(KvType::Q8)
            .quality(Task::Assistant, gpu_score),
    ])
}
```

Pass the array to `Runtime::builder().catalog(...)` once at startup. Each registration verifies the file. Use `auto().task(Task::Assistant).min_quality(90)` to enforce a floor, then inspect `explain()`. For a latency target, supply measured costs or [calibrate the variants](#bind-a-comparison-to-approved-files). A score alone says nothing about speed.

Zero GPU layers selects CPU. A positive count pins the exact offload. A CPU-only hardware profile excludes positive counts. The profile reflects compiled backend support, so load still verifies the actual device and layer count. A request pin filters conflicting declarations before scoring. Undeclared settings inherit the request or runtime defaults. The planner keeps separate residency and calibration identities for different configurations. Budget for both if you keep both loaded.

Q8 changes the target's key and value cache. The planner rounds context up to the native 256-token allocation and charges Q8 on recognized, block-aligned Llama, Qwen2 and Qwen3 layouts. On these dense architectures, a known key or value head width that is not divisible by 32 excludes Q8. Unqualified layouts retain the F16 estimate pending native checks. Draft memory is separate. Explicitly disabling flash attention excludes Q8 because native quantized values require it. The default lets llama.cpp choose attention automatically. When the host disables it, EXPLAIN reports both `InvalidSettings` and `Q8RequiresFlashAttention`. A catalog with an eligible F16 entry can still serve the request. An explicit Q8 request stays pinned.

The [warm cache comparison](../benches/results/embedded/latency/resident/cache/README.md) checks the native allocation alongside first text and completion. Use task scores for the exact configuration before choosing a smaller cache.

### Approve a specific workload

Use `Task::Workload` when two application features need independent quality floors. Give each prompt contract a stable non-nil UUID. Reuse it across approved models and application restarts. Issue a new ID when the prompt template, response format, reasoning policy, sampler or evaluator changes. The ID appears in EXPLAIN and load attempts. Keep user and device identifiers out of it.

```rust
use gen2::{Runtime, planning::{Candidate, Costs, Task}};
use std::path::Path;

fn choose_classifier(path: &Path, sha256: [u8; 32], score: u8, cold: Costs, warm: Costs)
    -> gen2::Result<gen2::Model>
{
    let task = Task::Workload("87bf35dc-3988-44d6-ae90-e6bf4668fe4c".parse().unwrap());
    let model = Candidate::verified_local("classifier", path, sha256)?
        .quality_by_context(task, [(2048, score)])?
        .task_costs(task, Some(cold), Some(warm));
    let runtime = Runtime::builder().catalog([model]).build()?;
    runtime.auto().task(task).context(2048).min_quality(80)
        .expected_output_tokens(1).load()
}
```

Use `quality_by_context` again with another workload on the same candidate to approve another feature. A workload always needs a score, even without `min_quality`. `MissingEvidence` means the candidate has no score for that ID. `UnverifiedWorkload` means that a supplied score lacks a verified target or draft. A reduced window must have its own approval when using context-specific scores. Use separate candidates for different placement or KV settings.

`task_costs` replaces both estimates for that task. Pass `None` for an unknown state. Workload IDs never inherit general costs. Built-in tasks keep the general estimates unless the host supplies a task override. Verified calibration keys also include the task, even with the same calibration scope. Host code remains responsible for running the approved prompt and checking the answer. The [held-out ticket experiment](../benches/results/embedded/hosts/classify/routing/README.md) illustrates why the selection score alone cannot certify task accuracy.

### Check a workload against held-out cases

For local llama.cpp models, `reviewed_workload` ties a score to the configuration that ran the cases. Run two disjoint sets on the same verified model. Give each case a unique integer ID and report whether the answer passed the application check. Count a failed, interrupted or invalid response as false. The [live example](../src/planner/quality/reviewed.rs) compares the output with an expected value.

```rust
use gen2::{Runtime, planning::{Candidate, Task}};

fn review(runtime: &Runtime, candidate: Candidate,
          evaluate: impl FnOnce(&gen2::Model) -> (Vec<(u64, bool)>, Vec<(u64, bool)>))
    -> gen2::Result<Candidate>
{
    let id = "87bf35dc-3988-44d6-ae90-e6bf4668fe4c".parse().unwrap();
    let candidate = candidate.gpu_layers(0);
    let model = runtime.auto().candidates([candidate.clone()]).context(2048).load()?;
    let (qualification, holdout) = evaluate(&model);
    let reviewed = candidate.reviewed_workload(id, &model, &qualification, &holdout)?;
    let plan = runtime.auto().candidates([reviewed.clone()])
        .task(Task::Workload(id)).min_quality(80).explain()?;
    println!("{plan}");
    Ok(reviewed)
}
```

Only the qualification percentage ranks candidates. Set `min_quality` to require both percentages to pass. For example, a model scoring 90 on qualification and 70 on holdout still shows 90 in EXPLAIN, with `HoldoutBelowQualityFloor` at a floor of 80. Omitting the floor removes that veto. Both sets must be nonempty, with at most 65,536 cases combined. Gen2 retains whole percentages rounded down and a configuration fingerprint. The host keeps the cases and reviews changed answers before promotion.

Start with `verified_local` and pin GPU layers explicitly (zero selects CPU). Use the same KV setting at registration and load. Drafts are unsupported for this check. A different window needs its own review. A changed placement, KV type, session limit, prefill policy or runtime prompt, sampling or stopping defaults can produce `UnqualifiedVariant`. Gen2 cannot check the host's verdicts or predict per-turn overrides. Use a new workload UUID when the device, prompt contract, reasoning overrides, validation or scoring changes.

The first review replaces any ordinary scores for that UUID. Subsequent reviews add or replace individual windows, up to 16. Calling `quality` or `quality_by_context` replaces the review with a host assertion for that task. Use the reviewed candidate in the runtime catalog or pass it to each selection and keep the floor on production requests.

Repeat critical cases even with `greedy()`. Temperature zero and a fixed seed cannot guarantee identical model scores across parallel executions. A [macOS CPU fix](../benches/results/embedded/README.md#arm-prompt-batch-parity) restored repeatability across tested prompt splits on two models. Recheck results on the target build after changing thread settings, native kernels or model files.

### Limit task scores to tested context windows

Use `quality_by_context` when results depend on the configured context size. A short answer in a 2,048-token window provides no evidence for a 32,768-token window. The key is the configured token capacity, including room for output. It does not describe the current prompt length or the padded allocation.

```rust
use gen2::{Runtime, planning::{Candidate, Task}};

fn choose_window(model: Candidate, short_score: u8, long_score: u8)
    -> gen2::Result<gen2::Model>
{
    let model = model.quality_by_context(Task::Assistant, [
        (2048, short_score), (8192, long_score),
    ])?;
    let runtime = Runtime::builder().catalog([model]).build()?;
    let request = runtime.auto().task(Task::Assistant)
        .context_at_least(1500).min_quality(80);
    println!("{}", request.explain()?);
    request.load()
}
```

With no fixed size, Gen2 compares the approved windows that meet the minimum. It applies admission and the normal ranking rules to each window, keeping one alternative per catalog ID in EXPLAIN. An exact tie goes to the smaller window. Supply a minimum large enough for the rendered prompt and maximum output across candidate tokenizers. An explicit request size or inherited runtime size fixes the window. Only a declared `context_window` reservation with authorized `ReduceContext` permits a smaller retry. The retry must pass its own quality check.

Supply 1 to 16 distinct positive window sizes per task and scores from 0 to 100. An unlisted size yields `UnqualifiedContext` even without a floor. The table applies only when the request names that task. A quality floor also excludes candidates with no task evidence. The last setter for a task replaces the previous one. Use `quality` only when approving a single score across all sizes.

Bind the scores to the verified weights and settings used to measure them. The host still controls the template, sampling, reasoning and validation policy. See the [qualification test](../tests/context_quality.rs) for two verified models.

### Use different timings for each window

`task_costs_by_context` binds estimates to the configured window. For example,
measure a short and a long configuration on the same file. If only the short
configuration has a resident measurement, leave the other one unknown.

```rust
use gen2::planning::{Candidate, Costs, Task};

fn price_windows(model: Candidate, task: Task, short: Costs, warm: Costs, long: Costs)
    -> gen2::Result<Candidate>
{
    model.task_costs_by_context(task, [
        (2048, Some(short), Some(warm)),
        (8192, Some(long), None),
    ])
}
```

Supply 1–16 distinct positive windows with at least one estimate each.
`task_costs` and `task_costs_by_context` replace each other for the same task.
The latter keeps unmeasured windows and missing states unknown even if the
candidate has general estimates. A cost row never approves an additional window.
Use `quality_by_context` for that decision.

The planner considers the matching cold or resident estimate for each approved
window before choosing among them. A retry at a smaller window uses that
window's estimates. The [workload tests](../tests/workload_quality.rs) cover
fixed and open windows, an exact resident hit and a retry with a smaller budget.

### Account for Metal startup

On Apple platforms with the embedded Metal build and CMake 3.19 or newer,
an explicit `gpu_layers(0)` keeps auxiliary operations on the CPU. Device
discovery still runs. The first Metal context compiles the shared kernel
library. A later GPU request can use the same process. Leave placement
automatic or request GPU layers when you want Metal.

Include first-use compilation in cold measurements and distinguish it from
later launches with a populated driver cache. A CPU warmup leaves that cost
for the first GPU request. The [startup experiment](../benches/results/embedded/hosts/windows/startup/README.md)
separates verification, model load and generation. The planner uses separate
calibration identities for eager and deferred Metal builds.

### Price a load separately from a resident hit

When only the warm measurement is known, attach it with `Candidate::resident_costs`. A fresh request will leave that configuration's estimate unknown after eviction. Use `cold_costs` when the model needs loading. Include the load in the cold first-visible time and energy. Both estimates should cover the same task, device and configuration.

```rust
use gen2::planning::{Candidate, Costs};

fn with_measurements(model: Candidate, loaded: Costs, load_and_run: Costs) -> Candidate {
    model.resident_costs(loaded).cold_costs(load_and_run)
}
```

The existing `costs` setter writes both estimates. The last setter for each state wins. When first-visible lateness and quality tie, an unknown cost ranks behind a known one. When both are unknown, residency, memory and stable ID break the tie. A fresh EXPLAIN reports the state for each inspected configuration. A frozen plan keeps its original choice through commit. Start a new request to reconsider after an eviction.

See [one resident model and one reload](../benches/results/embedded/energy/mixed/README.md) for an example where applying a warm estimate to every request picked the slower configuration.

## Stream a checked result

Enable the `validation` feature. The [offline example](../examples/validated_stream.rs) plans an extraction, restricts the result to three order references and checks the selected reference against the message. It writes provisional text and diagnostics to stderr. Only the accepted reference reaches stdout.

```sh
cargo run --offline --locked --features validation --example validated_stream -- "$PIO_TEST_MODEL"
```

Prepare the contract once, after setting the turn options. Preparing a turn compiles the local validator without starting inference. The prepared turn owns the contract. The normal runtime and native capability checks still run at dispatch.

| Operation | What Gen2 checks at completion |
| --- | --- |
| `prepare_json::<T>()?` | The strict schema derived from `T`, the exact-context receipt and typed deserialization |
| `prepare_request(&schema)?` | The same checks with the supplied request-specific domains |
| `prepare_tools()?` | The effective tool definitions, choice, call IDs and assembled arguments |

For JSON, set a positive output limit and use a backend that supports request schemas and exact context. To inspect the turn before dispatch, use `prepared.explain()`. To run without reading deltas, use `prepared.run()` or the existing `validated_json`, `validated_request` and `validated_tools` helpers.

```rust
let choices = gen2::RequestSchema::<String>::new()?
    .string_enum_at("", ["billing", "delivery"])?;
let mut stream = model.turn(&mut session)
    .user("Choose the department for a missing invoice.")
    .max_tokens(32)
    .prepare_request(&choices)?
    .stream()?;
for event in stream.by_ref() {
    if let gen2::Event::TextDelta(delta) = event? {
        eprint!("{delta}");
    }
}
let department = stream.finish()?;
println!("{}", department.value());
```

All events from a prepared stream are provisional, including `ToolCallEnd`. The iterator withholds the raw `Finished` event. Always call `finish()`, even after the iterator ends. It drains remaining events and checks the assembled response once. Use `Validated::check` for application rules. Only the host authorizes or executes a tool.

With the `tokio` feature, use `prepared.stream_async().await?`, `futures::StreamExt::next` and `stream.finish().await`, or `prepared.run_async().await`. Preparation is synchronous. Tokio runs the terminal check on a blocking worker.

Cancellation followed by `finish` preserves the partial response in `ValidationError::Rejected`. A generation error can leave no response. Rejection keeps any messages the generation already appended. Inspect `error.response()` and its message ID before deciding how to continue the session.

With execution history enabled, `runtime.explain_analyze(id)` shows the generation outcome and a separate `validation` field. A normal stop can still fail a required tool check. Reading a finished generation before validation shows `Pending`. Dropping the stream without finishing or a generation error leaves `Skipped`. Read the analysis again after finishing to see `Accepted` or `Rejected(reason)`. Later host rules and manual response checks leave this record unchanged. It contains no schema, argument values or text.

For repeated classification, keep the model loaded and pass the allowed labels for each request. By default the first constrained turn builds a parser factory for the loaded vocabulary. Later turns reuse the factory and get fresh parsers, even when their allowed labels differ. Eviction drops the model’s reference. A schema can prevent a value outside the list, but a valid choice can still be wrong. The [checked label benchmark](../benches/results/embedded/latency/README.md#checked-labels) checks both the returned value and the time until the caller can use it.

Strict greedy text requests on llama.cpp can skip the last model pass when the grammar accepts the answer and allows no continuation. The next pull still checks cancellation and the output limit. Leave room for a normal stop and call `finish()` to validate the answer. In [paired label and identifier tests](../benches/results/embedded/grammar/terminal/README.md), every eligible answer used one fewer native decode call. The gain comes at the end of the reply.

### Preview forced tokens in a strict reply

For repeated identifiers and other short constrained responses, try the experimental Cargo feature `llama-grammar-lookahead` with `validation`. The application can keep using `turn.greedy().prepare_request(&schema)?.run()?`. The feature applies to strict greedy text with a plain llama.cpp context. Sampling at a positive temperature, an active architecture token ban, or a model with a multimodal projector keeps the ordinary path. The single final pass optimization works independently of this feature.

Gen2 asks the grammar which token IDs can come next. When exactly one is legal it can prepare that token and repeat, up to 16 positions ahead. If multiple ways of tokenizing the same string are legal, the model must choose among them. Until the grammar has proved that no extension is possible, Gen2 still feeds each emitted token to the model to preserve the context for later choices. Once the remaining sequence is fixed and terminal, it can skip those model calls. The stream still delivers the original tokens in order, checks cancellation and the output cap, applies stop patterns and validates the completed output.

Use this feature only with a model and penalty settings that produce finite scores for allowed tokens. Native greedy selection can behave differently on a row containing only invalid scores. Preview skips the score computation for a forced choice. It also moves some mask work earlier in the stream. Test the effect on both first text and completion with the intended schema and tokenizer.

With execution history enabled, `runtime.explain_analyze(id)` reports `grammar_preview` for preview attempts and `forced_token` for queued tokens accepted by the sampler. The latter measures acceptance time. Preview time includes computing the masks. Compare `sampling` calls and `decode` submitted tokens to see how much native work remained. The [paired measurements](../benches/results/embedded/grammar/terminal/lookahead/README.md) show how the same identifier can require different work on two tokenizers.

### Limit the fields in a structured reply

If the application accepts exactly one field, include that constraint in the type used to build the schema. By default, a derived schema can permit additional fields. A successful typed decode can then hide work spent generating fields the application discards.

```rust
#[derive(serde::Deserialize, gen2::schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct Product {
    value: String,
}

let schema = gen2::RequestSchema::<Product>::new()?
    .string_enum_at("/properties/value", ["garden hose", "desk fan"])?;
```

Use a separate workload label for a different output contract. In the [packing-list comparison](../benches/results/embedded/energy/deadlines/README.md#limit-the-output-fields), constraining the object reduced generated tokens on the same Llama model. Keep an open schema when additional fields are part of the contract. Check the actual value in either case.

### Prepare the vocabulary before the first structured request

When the app knows it will request JSON or a grammar, it can prepare the resident llama.cpp model on an idle worker. The schema and prompt can arrive later.

```rust
fn prepare_if_idle(model: &gen2::Model) -> gen2::Result<()> {
    match model.prepare_grammar() {
        Ok(_) | Err(gen2::Error::Busy | gen2::Error::ModelNotLoaded
            | gen2::Error::Unsupported(_)) => Ok(()),
        Err(error) => Err(error),
    }
}
```

The call is synchronous. It returns `Ok(true)` after building the vocabulary and `Ok(false)` on a cache hit. Gen2 checks for active work and consults the planner’s prewarm policy. A deferred hint can be skipped. The normal request still prepares anything missing. The hint never restores evicted weights, starts a session, creates a matcher or generates text. It does hold a residency pin until the worker returns.

Gen2 checks host signals while reading tokens and around the parser factory build. The factory build itself runs to completion. A concurrent constrained turn can wait for that work. The turn checks for cancellation between timed lock attempts, each requesting up to 1 ms. This interval cannot bound scheduler or cleanup time.

If the host withdraws prewarm permission, the worker returns `Error::Busy`. A request already waiting can claim the built vocabulary. If all waiters cancel before claiming it, Gen2 releases it. A later request may need to build again. Each request still gets its own grammar, context checks and validator. Eviction releases the cache. Use a distinct calibration workload label for a prepared vocabulary when comparing first requests. Weight residency alone does not identify that state.

In [12 paired launches per model](../benches/results/embedded/grammar/README.md#first-checked-answer-after-load), Qwen’s median wait fell from 322 to 82 ms when preparation had completed. Counting preparation brought the median to 315 ms before model load costs. A short label can still require hundreds of milliseconds on a larger model.

## Preview an independent generation

For one-shot generation, use `explain_for(Delivery::Complete)` before `run()` or `text()` and `explain_for(Delivery::Stream)` before `stream()`. The same distinction applies to the async methods. A preview snapshots the host state without loading weights, tokenizing input, reserving a request ID or consuming a spare. It works with history off. Use the plan’s `schedule()` and `forecast(table, base)` to inspect the same observation. The runtime checks host state again at dispatch.

For a schedule alone, `explain_blocking_schedule()` selects complete delivery. `explain_schedule()` and `explain_reply_forecast()` select streaming. With execution history enabled, call `execution_receipt()` on the mutable generation before submitting it. The receipt retains this invocation’s report even after newer reports replace it in the runtime history.

```rust
let request = model.generate("Name a river in Egypt.").greedy().max_tokens(8);
let plan = request.explain_for(gen2::planning::Delivery::Complete);
let preview = plan.schedule();
eprintln!("Policy {:?}   Expected allocation {:?}",
    preview.context_policy, preview.expected_context);
let answer = request.run()?;
```

| `context_policy` | What the planner decided |
| --- | --- |
| `Some(TryReuse)` | The controller may try a cleared allocation. A miss creates a context. |
| `Some(Disabled)` | The runtime has left reuse off. |
| `Some(Incompatible)` | The request or model cannot reuse a cleared allocation, or the build lacks llama.cpp. |
| `Some(NonGreedy)` | The planner could not establish greedy sampling. |
| `Some(Host)` | Current host conditions disallow prewarming. |
| `None` | This is a turn on a reusable conversation. |

With `TryReuse`, the planner can see whether a cleared context is available now. For ordinary text, the [forecast](#forecast-independent-generations) uses that snapshot to choose a measured cost profile. The planner checks again at dispatch. A thermal warning can change `TryReuse` to `Host`. A later `structured` call supplies its schema at dispatch and gets its own decision. With execution history enabled, compare the preview with `analysis.schedule.context_policy`, then check the [native operations](#explain-a-completed-turn) to see what ran. A late host veto, cache conflict or backend limitation can still prevent reuse.

Ordinary text GGUF loads through `gen2::load` and `runtime.load` automatically enable cleared context reuse for eligible greedy requests. Set `Runtime::builder().reuse_one_shot_contexts(false)` to disable it. Explicit `load_with` and `auto` requests opt in with `reuse_one_shot_contexts(true)`. Each llama.cpp controller can keep one [cleared native allocation](../benches/results/embedded/decode/README.md#reuse-a-cleared-context) after a successful greedy text request. This uses memory within the resident session allowance even while `active_sessions` is zero. The next compatible call gets a new sampler and prefills the entire input. Ordinary text reports `Cold` for KV reuse. Keep using a `Session` for follow-up questions that can reuse actual conversation history.

The first call pays for construction. The controller synchronizes and clears KV buffers before handing the allocation to another call. This can delay the next request after the caller has received its answer. Clearing KV provides no guarantee of secure erasure of all native working memory. A host veto on prewarming, observed memory pressure, model eviction or an incompatible session can discard the spare. Conversation turns, sampled requests, speculative decoding, tools and legacy structured generation bypass this path. A cancelled or disconnected request cannot donate a spare while the controller sees cancellation or fails terminal delivery.

### Check an independent JSON answer

With the `validation` feature, use `Generation::validated_request` for an independent task with a fixed output domain. This example assumes a resident model and a runtime built with `reuse_one_shot_contexts(true)`.

```rust
fn classify(model: &gen2::Model, text: &str) -> Result<String, Box<dyn std::error::Error>> {
    let labels = gen2::RequestSchema::<String>::new()?
        .string_enum_at("", ["delivery", "billing", "other"])?;
    let job = model.generate(format!("Classify this support ticket as a JSON string. {text}"))
        .greedy()
        .max_tokens(16);
    let plan = job.explain_checked_schedule();
    eprintln!("Allocation policy {:?}", plan.context_policy);
    let answer = job.validated_request(&labels)?;
    Ok(answer.into_parts().0)
}
```

The preview reports allocation eligibility. Submission checks the schema, requires a positive output limit and verifies that the entire prompt and output budget fit the native context. A different allowed set can be supplied each time. The model still has to pick the right label. For follow-up turns, streaming or direct cancellation control, use [a prepared turn](#stream-a-checked-result).

An eligible greedy request can use the same cleared allocation as ordinary text. The controller always prefills every prompt token. A strict request reports KV reuse as unsupported even when `analysis.generation_context()` reports `Reused`. Check `analysis.schedule` for `checked_json`. An ordinary generation forecast on this schedule returns `ForecastMiss::CheckedJson`. A checked task has different costs.

The controller can clear a context after delivering a normal terminal event, even if validation later rejects the answer for reaching its token limit. A request submitted during cleanup may observe a different context from the preview. The [paired measurements](../benches/results/embedded/grammar/context/README.md) include both time to a checked answer and time to slot release.

### Prepare an empty context before the first request

Use `Generation::prepare_context()` when a short independent request is likely, the model is resident and the app has time to do work before submission. Enable `reuse_one_shot_contexts(true)` on the runtime. The call is synchronous. Run it on a worker during the idle window. The request builder remains usable.

```rust
fn prepare_generation_if_idle(reply: &gen2::model::Generation<'_>) -> gen2::Result<()> {
    use gen2::Error;
    match reply.prepare_context() {
        Ok(_) | Err(Error::Busy | Error::ModelNotLoaded | Error::Unsupported(_)) => Ok(()),
        Err(error) => Err(error),
    }
}
```

A result of `Ok(true)` means Gen2 created an empty native context. `Ok(false)` means a spare was already available. Either outcome leaves the spare available to the next compatible request on that model. The call never tokenizes input, starts a session, samples an answer or consumes a request ID. The real generation still processes the whole prompt with cold KV. For a known long input, consider [preparing the prefix](#prepare-a-known-prompt-before-a-request) instead.

Only a request with `TryReuse` can prepare. The controller also checks for a compatible local model, conflicting shared prompts, a free session slot, other work, memory pressure and host permission. When the shared GPU permit is enabled, native allocation on GPU needs an immediate background grant. The controller never removes a live session to make space. A thermal veto during allocation discards the result. A native allocation already in progress can delay foreground work until it returns.

On a shared M4 Pro, [204 paired four-token requests](../benches/results/embedded/generation/README.md#prepare-the-empty-context-before-submission) saved about 31 ms of median caller wait on each of two models when preparation had finished before submission. Counting the worker time removed that advantage. Skip preparation if the user is already waiting.

After an idle period, call `explain_schedule()` again to see whether a spare is still available. Another request can take it. Eviction, cancellation of the consuming request and pressure can leave the next request needing a fresh allocation. Dropping the builder alone leaves the model’s empty spare available. To release the model and its spare explicitly, call `runtime.evict(&model)` when idle.

### Warm up GPU inference before an independent request

If a resident GPU model is about to handle its first independent request, an idle worker can call `reply.prepare_inference()` in place of `reply.prepare_context()`. Treat compute warmup as experimental. Start with empty preparation and [compare both options on your device](../benches/results/embedded/generation/warm/README.md). Skip warmup when the user is already waiting. When the exact input is available on a live conversation, [prepare the complete message](#prepare-a-complete-message) with the user's permission.

This uses the same opt-in, spare and error handling as empty preparation. CPU-only execution returns `Unsupported`. Inspect `reply.explain_schedule().preparation_tokens()` for the requested synthetic batch size. The planner normally selects 8 tokens for responsive prefill, up to 4 for interruptible prefill and up to 64 for first text. Native batch and context limits can reduce the count.

The worker submits a batch of token zero and a single decode. It synchronizes, clears KV and verifies the context is empty. It processes no user text and creates no request, answer or execution report. The call returns `Ok(true)` after preparation or `Ok(false)` if the spare already completed the same size of warmup. An existing empty spare can be warmed in place.

The controller checks for competing work and host restrictions before prefill, between native calls and before returning the spare. It can discard a partial result. A running GPU call can still delay other work. A generation consumes the spare and clears its warmup marker on return. Avoid repeating warmup on every request.

## Explain a completed turn

Enable `execution_history(n)` with a positive capacity. Run the streaming example with `GEN2_EXPLAIN_ANALYZE=1` to print the analysis alongside the original report. Use `GEN2_EXPLAIN_ANALYZE=json` for a second JSON record. Save the turn ID before dispatch to investigate a refusal or a dropped stream.

```rust
let turn = model.turn(&mut session).user("Name a river in Egypt.");
let id = turn.request_id();
let result = turn.run();
if let Some(analysis) = id.and_then(|id| runtime.explain_analyze(id)) {
    eprintln!("{analysis}");
    let json = serde_json::to_string(&analysis)?;
}
let reply = result?;
```

When several sessions share a runtime, later completions can evict a report before you read it. Call `turn.execution_receipt()` on a mutable turn before dispatch to retain its diagnostics independently of the history limit. It returns `None` when history is disabled. After the turn ends, use `receipt.report()` or `receipt.explain_analyze()`. Drop receipts when you finish inspecting them. Each retained receipt keeps a report and its timing and load data alive.

The version 1 analysis joins a turn report with controller timing, scheduling waits, prompt batches, decode timing, cache decisions and any draft decision. Compare `draft_at_dispatch` with `draft` to see a later veto. A failure code identifies the category without copying a backend message. A read runs no inference and returns an owned snapshot. After a stream ends, a later read can include the controller's release time. An unfinished or evicted request has no entry.

For a local text turn, `analysis.emergency_action` records what Gen2 did under host emergency memory pressure. The frozen schedule still describes dispatch. For example, a turn accepted at normal pressure can report `RefusedInQueue` if pressure rises before it gets the GPU. JSON omits the field when Gen2 took no emergency action.

| Emergency action | Result | Session effect |
| --- | --- | --- |
| `RefusedAtSubmission` | `Error::Busy` before queue admission | No new messages |
| `RefusedInQueue` | `Error::Busy` before controller start | The pending input is withdrawn |
| `CancelledBackground` | `FinishReason::Cancelled` for an active background turn | Any partial reply is preserved |

After `controller.slot_released_us` is available, `analysis.decode` reports the number of backend calls during generation, their combined wall time and the durations of the first and longest calls. The field is absent when no call ran. A call can return buffered data, process multiple tokens, fail or report the end of the stream. Use completion token counts and delivery clocks for throughput. The call durations include host-side sampling and any native waits inside the call. They exclude time spent waiting for the scheduler and sending events to the caller. The first call can include the wait for outstanding prompt work. These measurements do not force a GPU synchronization.

For ordinary llama.cpp text, `decode.first_sample` splits the first successful sampling step into two intervals. `sample_us` includes waiting for the prompt logits, applying any grammar and choosing a token. `advance_us` measures the native call that adds the chosen token to the context. An end token needs no advance. For a [capped one-shot reply](../benches/results/embedded/decode/README.md#one-shot-session-lifetime), the ordinary llama.cpp text path can also omit the final advance. If the cap is one, `advance_us` is absent. A turn on a reusable session still advances its context. Both intervals are already part of `decode.total_us`. A filter can hold text or release multiple events, so use the caller's first text delta for visible latency.

Look for `analysis.schedule` with `one_shot` set to true. This identifies the session lifetime. To verify the optimization, compare native sampling and decode call counts on an ordinary length-limited text reply. The answer can arrive before final cleanup. Check `controller.slot_released_us` for the controller clock.

For llama.cpp, `analysis.native` groups instrumented operations by `gen2::planning::NativePhase`. Each entry reports `calls`, `total_us` and `max_us`. The JSON and text formats use the same labels as the `gen2::llama::blocking` debug events. History works without a tracing subscriber. Empty maps are omitted from JSON. Read again after slot release for final counts when a stream ends early.

* [Context creation](../benches/results/embedded/decode/README.md#cost-of-creating-a-native-context) appears as `context_create`. A target and its draft count as one construction. An exact snapshot restore can include both context creation and a separate `restore` call. Reusing a live context skips construction.
* With one-shot reuse enabled, `context_reset` records the previous request’s cleanup and `context_reuse` records acquisition on the new request. A sub-microsecond acquisition can record one call and zero microseconds.
* Look at `tokenization`, `grammar_setup`, `restore`, `prefill` and `prefill_wait` for work before the first token. Grammar setup includes waiting for another thread to prepare the shared vocabulary. A worker's independent preparation is outside the turn.
* During generation, `sampling` includes the wait for logits, grammar masking, token selection and sampler updates. `decode` times submissions to the native context. Metal can return from a submission with work pending. A long sampling interval alone cannot identify a slow sampler. The controller's `analysis.decode` covers both operations along with other work.
* Use `load.commits[i].native` for weight loading during the corresponding admission attempt. A resident hit has no weight load. An automatic reload during a later invocation belongs to that turn's `native` map. Explicit `load_with_policy` reports include commit measurements even on a failed load.

For llama.cpp text, `prefill.submitted_tokens` and `decode.submitted_tokens` count positions sent to the target across all batches. Read them under `analysis.native`. The fields are absent for unmeasured operations. A failed submission still counts. A verification batch includes the anchor and each proposed position, even if sampling later rejects a proposal. Use the completion count to measure emitted tokens.

For a successful ordinary text turn with a retained prefix, add the retained count in `KvReuse` to the submitted prefill count and compare the sum with the reported prompt length. Also check `Session::shed()` and the expected input length. A shortened prompt can satisfy the sum. The [long-context experiment](../benches/results/embedded/long-context/README.md) checks both conditions.

The counters include operations that return errors. Their wall times overlap the enclosing load, prefill, generation or draft clocks. Adding these intervals to the turn time would double count work. Absent phases mean no instrumented call was observed. These clocks never force a GPU synchronization.

For completed DFlash2 blocks, `decode.draft` reports proposals before the output cap, the number sent for verification after clipping, and accepted proposals. Divide `accepted` by `verified` to check acceptance among submitted tokens when the denominator is positive. The proposal clock includes cleanup of the temporary draft state. Verification includes batch construction, target evaluation, sampling and rollback. Both are inside the backend call clock. Adding them to the call total would double count work. A selected pair can have no completed blocks, for example when only the initial token fits. Compare [paired runs](../benches/results/embedded/decode/README.md) before enabling a faster policy.

For `auto()` and `load_with(path)`, `load.id` identifies a successful load within the runtime. Clones keep that ID. New loads can share the same resident model while retaining different previews. Join `load.attempts` to `load.commits` by `attempt` to compare the frozen alternatives with the budget and residency seen under the admission lock. A preview-only denial has no commit. Commit times include lock waits and native loading, separately from turn latency. For a failed load with no turn, inspect `load_with_policy` directly. Legacy `runtime.load(path)` handles have no parent trace.

Use non-sensitive catalog IDs. Analyses include these IDs, estimates and any verified artifact digests. While history is enabled, each planned handle and its retained turns share the corresponding load trace. The capacity bounds the number of terminal reports. A handle can outlive its reports.

### Budget for a complete reply

Measure first visible text and completion separately. For one token per delivery at a steady rate, estimate the time to the last token in milliseconds as `first_ms + 1000 × (tokens − 1) / tokens_per_second`. Add any remaining validation and teardown time. Hidden reasoning, buffered events and bursty delivery require an end-to-end measurement.

For example, the [64-token Qwen control](../benches/results/embedded/decode/README.md#larger-64-token-sample) took a median 67 ms to first text and delivered about 254 tokens/s. A 100 ms budget leaves room for roughly nine visible tokens before teardown. A 64-token reply at the same first-text latency would need about 1,909 tokens/s. These figures combine medians to estimate capacity. Check actual completion percentiles on the target device.

In a [paired generation test](../benches/results/embedded/decode/README.md#where-generation-waits), even the fastest 64-token Qwen delivery took 258 ms from first to last text. Preparing the prompt can shorten the initial wait. Hitting a 100 ms deadline for the full reply would also require faster generation or fewer tokens.

A [short generation test](../benches/results/embedded/decode/README.md#how-often-did-inference-finish-under-100-ms) measured a resident Qwen3 0.6B model on an M4 Pro. All 60 four-token calls returned in under 100 ms. At 16 tokens, all 60 reached first text within that time, but only five returned. These calls repeated a word. Measure accepted results on your own workload.

In the [independent four-token test](../benches/results/embedded/generation/README.md#measured-latency-for-four-tokens), all 75 Llama 3.2 3B calls that reused a cleared allocation delivered text within 100 ms. None finished within 100 ms. If the application waits for the last token, check the completion forecast and allow for a fresh allocation when reuse is uncertain.

For a short decision, request just the answer and validate it. A tight output cap can cut off a valid reply. On a [checked recall task](../benches/results/embedded/latency/README.md#preparing-a-known-prompt), Qwen returned eight tokens with a 64-token cap. With the known prefix prepared in advance, median completion was 98.1 ms and p95 was 116.3 ms. Only 14 of 20 replies finished within 100 ms. For longer answers, [stream the first text](#favor-earlier-text-on-a-quiet-device) and measure the gaps between deliveries.

### Speed up copying and small edits

The [C ABI](../bindings/gen2-ffi/README.md#copy-or-edit-text-on-one-turn), [Python wheel](../bindings/gen2-python/README.md#copy-or-edit-text) and [Node package](../bindings/gen2-node/README.md#copy-or-edit-text-with-greedy-decoding) can request greedy decoding with a soft lookup budget per turn.

When most of the answer already appears in the prompt, build with the experimental Cargo feature `llama-prompt-lookup` and opt in on that request. For a loaded model, try a short edit.

```rust
let reply = model
    .generate("Copy this, changing north to south. Return only the sentence.\nThe old bridge crosses the river just north of the market.")
    .greedy()
    .max_tokens(32)
    .prompt_lookup();
let plan = reply.explain_blocking_schedule();
let response = reply.run()?;
```

`plan.prompt_lookup` explains the decision. `TryLookup` allows the controller to try. `Host`, `Incompatible`, `NonGreedy` and `OutputLimit` leave the existing execution path in place. Use a local llama.cpp model, greedy text and an explicit limit of 4 through 4,096 tokens. Leave tools, grammar, media and other speculation settings unset. The native path checks for a compatible Llama or Qwen3 model, a complete plain prompt and enough batch capacity. The build reserves an additional 9 MiB per planned concurrent session for unpaired Llama and Qwen3 models, even for requests that skip lookup. This is an admission estimate.

The first token follows the ordinary path. After that, Gen2 looks for a matching suffix in the last 4,096 prompt tokens and the accepted output. It can check up to four proposed tokens in one target evaluation. The target samples each position, discards the suffix at the first miss and supplies the correction. No additional model is loaded. New proposals pause under host pressure or competing work. Tokens that already passed verification can still arrive together.

For a soft time budget, replace `.prompt_lookup()` with `.prompt_lookup_with_block_limit(std::time::Duration::from_millis(16))`. The last lookup setting wins. `plan.lookup_block_budget_us` shows the requested limit in whole microseconds. A value below one microsecond yields `StepBudget` on an otherwise eligible request.

Gen2 times proposal and verification together, even with history off. If a block with three or four proposals exceeds the budget, the next blocks can propose at most two tokens each. If a block with one or two proposals exceeds the budget, Gen2 drains the verified tokens and continues ordinary decoding for the rest of this request. The limit cannot interrupt an in-flight block or guarantee a cancellation time. The [16 ms comparison](../benches/results/embedded/lookup/stops/budget/README.md) shows the cost in completion time.

Check `explain_analyze` after controller release. With history enabled, `decode.draft` reports completed blocks. Its `lookup` field records the number of overruns and the final proposal limit for a time-limited request. A trial can finish with no blocks. Completed replies also expose `response.stats().execution().spec_accepted`. An interrupted stream may end before it receives final counters. Lookup requests stay out of ordinary generation forecasts and calibration even when no block runs.

The [paired measurements](../benches/results/embedded/lookup/README.md) show shorter completion times on copying and edits, longer gaps between updates and little benefit for free writing. The [cancellation comparison](../benches/results/embedded/lookup/stops/README.md) found higher p95 time to release on both models. Changes in batch shape can change greedy answers. Check answer quality, gaps and cancellation on the target device before enabling lookup.

### Speed up a copy inside a conversation

On a conversation, opt in again for each copy or edit. The planner checks the request without starting inference. Inspect the actual verified work after the turn. The following example assumes a loaded model and an existing mutable conversation.

```rust
use gen2::model::ThinkingMode;

let edit = model.turn(&mut chat)
    .user("Copy exactly, replacing April with May. Return just the sentence.\nThe next meeting is on April 21 at the library.")
    .greedy()
    .reasoning(ThinkingMode::Off)
    .max_tokens(32)
    .prompt_lookup();
let plan = edit.explain_schedule();
let response = edit.run()?;
println!("{:?}, {} tokens accepted", plan.prompt_lookup, response.stats().execution().spec_accepted);
```

A normal completion can keep the live conversation warm. The next turn compares the actual token prefix as usual. If the receiver disconnects during decoding, Gen2 releases the abandoned session. Submit the next request against the committed messages. A dropped stream does not commit a partial assistant message. Use explicit cancellation and collect the result to keep a partial reply.

You can combine lookup with [preparing a draft](#prepare-input-on-a-live-conversation) if the user has authorized local processing before submission. Submit immediately when the user is ready. See the [four-way comparison](../benches/results/embedded/lookup/turn/README.md) for the separate costs of preparing input and verifying output. Use a [conversation profile](#measure-lookup-on-a-retained-conversation) to choose the proposal width from measured turns.

### Compare prompt lookup widths

Use the `llama-prompt-lookup` feature for a local comparison. The [three-arm probe](../tests/prompt_lookup/matrix.rs) shows the complete setup. Keep a model resident, enable `reuse_one_shot_contexts(true)` and retain at least three execution reports. Prepare a cleared context before measuring. Use one `LookupCalibration::new(&model, 16)?` per task, model and fixed reply length.

Run the same greedy generation three times with a 16-token cap. Rotate the run order. Use ordinary decoding once and call `.prompt_lookup_trial(LookupWidth::Two)` and `.prompt_lookup_trial(LookupWidth::Four)` on the other two requests. Each trial replaces earlier lookup settings. Inspect `explain_schedule().lookup_trial` for the requested width and `prompt_lookup` for eligibility. A trial still yields to competing work.

Wait for each controller slot to be released. Pass request IDs and process energy readings in **ordinary, two, four** order. Pass `accepted = true` only after checking that inputs and settings match, all three answers are correct and equivalent, and memory stayed within budget. Gen2 retains no prompt or output text for this comparison.

```rust
use gen2::planning::{LookupCalibration, LookupReview, RequestId};
use std::time::Duration;

fn record_group(
    trials: &mut LookupCalibration,
    ids: [RequestId; 3],
    accepted: bool,
    energy_microjoules: Option<[u64; 3]>,
) -> gen2::Result<LookupReview> {
    trials.record_trials(ids, accepted, energy_microjoules)?;
    Ok(trials.review(Duration::from_millis(100), Duration::from_millis(20)))
}
```

Each group must use a fresh set of IDs from the same runtime. The planner checks allocation reuse, prompt batch sizes, host state, residency generation and output length. The fixed-length comparison requires hitting the cap with one text event per token. A rejected group clears the evidence. `reset()` also discards the measurements. Both keep the latest consumed ID so old turns cannot be reused.

The review uses two successive windows of 30 groups. Each width must improve completion p95 or mean energy by at least 10% in both windows, with at most 5% regression on the other metric. Missing energy prevents qualification. Each window needs accepted proposals and must meet the first-visible target. The longest completed block must fit the block limit. If both widths qualify, the planner prefers the lower of their worst-window completion p95 values, then two proposals on a tie.

`preferred` is a recommendation. It starts no generations and changes no settings. Check `comparisons` for the costs and vetoes, then try the choice on held-out inputs. A fast reply can still have a long pause between text updates. The [recorded comparison](../benches/results/embedded/lookup/matrix/README.md) shows how this affected both models.

### Calibrate lookup for replies that stop early

For copying and small edits, the answer can end naturally. Use `LookupCalibration::for_replies(&model, 24)?` for independent calls with a 24-token cap, or `LookupCalibration::for_turn_replies(&model, 24)?` for live conversations. Set `.max_tokens(24)` on every trial and measured request. Keep the same prompt batch sizes and retained length.

Use the same three arms and [streaming checks](#apply-a-measured-lookup-width). Within each group the answers must agree on their token count and stop reason. A normal stop can occur anywhere up to the cap. A length stop must reach the cap. The comparison still needs one text event per token and a measurable delivery gap. A group with mismatched lengths or stop reasons clears prior evidence. Reject incorrect answers even if counts and stop reasons match.

Choose a representative mix of lengths in both windows. The planner compares complete reply times and energy over that mix. It makes no extrapolation to a different cap. Check `reply_cap` in the review and schedule selection. Fixed-length profiles omit this field. Both profiles in a prepared-prefix comparison must use the same kind and cap. See the [variable-length copy runs](../benches/results/embedded/lookup/replies/README.md).

### Apply a measured lookup width

For a streaming feature, measure interruption as well as completion. After each `record_trials`, run three fresh requests and cancel them at matching points. Wait for release, check the visible prefixes and call `trials.record_cancellations(ids, accepted)?` in ordinary, two, four order. A completion that wins a cancellation race cannot supply a release measurement. Repeat that interrupted triple. Passing `false` rejects the profile.

Use `stream_review(first_visible, block, gap, cancellation)` to see the results. Each of the 60 complete groups needs its own interrupted group. For each width, both windows must meet the p95 limit on the longest gap between text updates. Both p95 cancellation-to-release times must fall strictly below the limit. The [recorded trials](../benches/results/embedded/lookup/delivery/README.md) show why a tighter gap limit can change the decision.

Once you have checked held-out answers, opt in for one request with the same task and settings. This example uses the limits from the copy probe.

```rust
use gen2::{Model, model::ThinkingMode, planning::{LookupCalibration, LookupLimits}};
use std::time::Duration;

fn copy(model: &Model, trials: &LookupCalibration, prompt: &str) -> gen2::Result<String> {
    let limits = LookupLimits {
        first_visible: Duration::from_millis(100),
        block: Duration::from_millis(20),
        gap: Duration::from_millis(20),
        cancellation: Duration::from_millis(20),
    };
    let request = model.generate(prompt)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(16)
        .calibrated_prompt_lookup(trials, limits);
    let selection = request.explain_blocking_schedule().lookup_selection;
    eprintln!("{selection:?}");
    request.text()
}
```

The call snapshots the comparison. It starts no hidden trials and leaves the next request unchanged. A later lookup setter replaces it. Gen2 rechecks the runtime, model, residency, host state, foreground priority, output cap, prefill policy and expected cleared context at dispatch. Inspect `lookup_selection` for the group counts, chosen width or fallback. After prefill, a missing reused context or different prompt batch sizes disable lookup. Read `analysis.prefill` for that late `lookup_fallback` and `analysis.decode` for actual accepted tokens. New proposals yield to contention, a change in host state or a priority demotion.

The planner also carries `limits.block` into decoding. Inspect `lookup_block_budget_us` in the schedule. If a completed block exceeds that limit, Gen2 delivers the tokens it has already verified and makes no more proposals for that request. A smaller width needs its own qualifying measurements. Check `decode.draft.lookup` after release for one overrun and a zero proposal limit. A new request starts from its own plan. This limit cannot interrupt a running block. The manual `prompt_lookup_with_block_limit` setting still narrows a slow four-proposal block to two before stopping.

These limits filter measurements. They cannot interrupt a running native call or guarantee a deadline. The application still decides whether another prompt belongs to the measured task. Use fresh evidence after a workload change. A request using the calibrated choice cannot count as a new comparison arm.

### Explain a rejected lookup width

Read `two_proposals` and `four_proposals` on each `LookupSelection`. These are the frozen results of the streaming review. For example, `DeliveryGapLimit` means an interval between visible text updates exceeded the permitted p95 in at least one window. `BlockLimit` means an individual verification block exceeded its limit. `MissingCancellations` means the window lacks paired interruptions. For a cost decision, inspect the corresponding comparison in `stream_review` for the two windows.

If both candidates qualify, the planner prefers the lower worst-window completion p95 and breaks ties toward two proposals. A dispatch veto such as a host change clears the selection's `width` while preserving both verdicts. A late mismatch during prefill appears separately in `analysis.prefill`. The [held-out interruption check](../benches/results/embedded/lookup/cancellation/README.md) follows both verdicts through release and a new turn.

### Measure lookup on a retained conversation

Use `LookupCalibration::for_turns(&model, 16)?` for a fixed 16-token task on a warm session. Enable `llama-prompt-lookup` and keep enough execution history for all three requests in each group. The [native trial](../tests/prompt_lookup/retained.rs) keeps six reports because it starts each arm with a separate seed turn.

Repeat the [width comparison](#compare-prompt-lookup-widths) and [interruption checks](#apply-a-measured-lookup-width) using `model.turn(&mut chat)`. Build equivalent live conversations before each arm. Run one ordinary turn and one `.prompt_lookup_trial(width)` for each width. A successful group needs three correct replies that stop at the cap. Record the IDs before the next group evicts their reports. Check a held-out answer before applying the recommendation.

```rust
use gen2::{Model, Session, model::ThinkingMode, planning::{LookupCalibration, LookupLimits}};

fn copy_turn(model: &Model, chat: &mut Session, input: &str,
             profile: &LookupCalibration, limits: LookupLimits) -> gen2::Result<String> {
    let request = model.turn(chat).user(input)
        .greedy().reasoning(ThinkingMode::Off).max_tokens(16)
        .calibrated_prompt_lookup(profile, limits);
    eprintln!("{:?}", request.explain_schedule().lookup_selection);
    request.run().map(|reply| reply.text())
}
```

The first group fixes the retained token count and the sizes of the batches that processed the remaining input. A separate profile is needed for a different count, including a longer prefix prepared before submission. Independent generations and retained turns cannot borrow each other's trials. No prompt text goes into the profile. The caller still checks task identity and answer quality.

In `lookup_selection`, compare `expected_retained_tokens` with the final report's `kv_reuse`. A cold start, restore or changed prefix length can invalidate a selected width after dispatch. Different batches can do the same. Gen2 keeps the prepared prompt, uses ordinary decoding and records the reason in `analysis.prefill.lookup_fallback`. See the [measured examples](../benches/results/embedded/lookup/retained/README.md).

### Choose lookup after prefix preparation

An editor can submit a draft with preparation still in flight, completed or withdrawn. To cover both the ordinary and fully prepared paths, collect two independent `LookupCalibration::for_turns` profiles for the same fixed-length copy task. Use the same committed history on every arm. For the second profile, prepare the same input before **every** complete and cancelled request. Keep the hint alive through dispatch.

```rust
use gen2::{Model, Session, model::ThinkingMode, planning::{LookupCalibration, LookupLimits}};

fn copy_with_preparation(
    model: &Model, chat: &mut Session, input: &str,
    ordinary: &LookupCalibration, prepared: &LookupCalibration, limits: LookupLimits,
) -> gen2::Result<String> {
    let turn = model.turn(chat).user(input)
        .greedy().reasoning(ThinkingMode::Off).max_tokens(16)
        .calibrated_prompt_lookup_with_preparation(ordinary, prepared, limits)?;
    let plan = turn.explain_schedule();
    eprintln!("{:?} {:?}", plan.lookup_selection, plan.lookup_prepared);
    turn.run().map(|reply| reply.text())
}
```

The builder freezes both reviews. Pass the shorter prefix first. Each profile needs at least one recorded group to establish its shape. Gen2 rejects incompatible pairs, including different total prompt lengths, host observations, prefill policies, output caps or model residencies. If only one shape is known, use `calibrated_prompt_lookup`. The application still confirms the task is equivalent.

Gen2 checks the live prefix and remaining native batches after prefill. A withdrawal can match the ordinary profile. A partial match, cold start or changed batch falls back to ordinary decoding. A profile with too few samples or no qualified width never inherits the other profile's recommendation. Check `analysis.prefill` for `lookup_width` and `lookup_fallback`, and `analysis.decode` for the proposals actually verified. Host pressure and contention can still suppress individual blocks. See the [paired measurements](../benches/results/embedded/lookup/prefixes/README.md).

### Finish a prepared copy faster

If the complete message is available before submission, collect the second profile with [`prepare_user_message`](#prepare-a-complete-message). Use the same reasoning settings, output cap and committed history in the ordinary and prepared groups. Keep the live hint until dispatch. The identical `calibrated_prompt_lookup_with_preparation` call above can now use a profile with no foreground prompt batches.

Gen2 checks that the backend reused the entire rendered message on its original session, verified the native position once and performed no additional prefill. Even a warm append with the same retained count cannot borrow this profile. The report can show `prefill.steps == 0` alongside a matched width or a live veto. A submitted message may still need ordinary decoding when neither width meets the host's limits.

To inspect a cancellation, read `analysis.unfinished_lookup_proposals()` after slot release. The count covers proposal positions submitted to the target in a block that did not finish. The completed block totals in `analysis.decode` already include rejected proposals. Missing evidence returns `None`. The [paired copy runs](../benches/results/embedded/lookup/message/README.md) show how to compare preparation cost, response time and cancellation independently.

## Handle resource changes

- Use `.priority(Priority::Background)` on a turn or one-shot generation for disposable work. A full queue returns a retryable busy error. A start deadline limits waiting to begin work. Native calls can delay cancellation.
- Report complete device observations with `Runtime::update_host_signals`. Older readings, future timestamps and readings older than 30 seconds are ignored. Memory pressure can tighten admission. Allow five seconds for a pressure spike to subside. Call [`trim_idle`](#release-snapshot-memory-under-pressure) on a worker to release idle resources.
- Keep the logical history in `SessionStore`. The session limit on the runtime bounds active contexts per model. Namespace the history and KV cache separately for each user. The KV memory limit is a standing reservation in bytes rounded up to MiB. Disk caching requires an explicit private directory. `KvCachePolicy::disabled()` overrides legacy environment-based persistence.
- `execution_history(n)` retains at most n content-free execution reports. Use `Turn::request_id` before dispatch to look up a failed or dropped turn. Reading a report never starts inference. Reported charges are estimates. Monitor actual process and device memory separately.

### Defer background work until a deadline

When the host needs time for interactive work, give Gen2 a monotonic deadline. Make this call before the busy interval when possible. The update uses a nonblocking lock and keeps just one deadline for the runtime.

```rust
use std::time::{Duration, Instant};

fn request_time(runtime: &gen2::Runtime) -> bool {
    runtime.defer_background_until(Instant::now() + Duration::from_millis(8))
}
```

A successful call extends any shorter deferral. It never shortens a longer one. A past deadline, one more than 30 seconds away, or contention on the signal lock returns `false` without changing the schedule. A fresh host sample leaves the deadline intact. Expiry needs no callback or resume command. A separate pause, battery setting or memory restriction can keep work deferred.

During this interval `runtime.host_state().paused` is true. A new background text request returns `Error::Busy`. Already queued work keeps its start deadline. Running background turns yield at the next cooperative boundary and keep their slots. Foreground text can still run with smaller adaptive batches. The same policy inhibits optional preparation. Cancellation and priority changes remain available.

Use `turn.explain_schedule()` for the current decision. With execution history enabled, inspect the following fields of `runtime.explain_analyze(id)` after slot release.

| Field | Interpretation |
| --- | --- |
| `schedule.background_deferred` | A timed deferral was active at dispatch. The JSON omits this flag when false. A later update leaves this snapshot unchanged. |
| `yields.host_us` | Wall time waiting because of host policy, including other host restrictions. |
| `prefill.deferral_overlap_us` and `decode.deferral_overlap_us` | Time in background prompt calls or decoder pulls inside the union of timed intervals. Each call contributes whole microseconds. Zero is omitted. |

An in-flight call can span the entire interval. The overlap counters include controller-side call overhead and any time that thread spent descheduled. They exclude foreground work, queued requests and backend setup outside those calls. They cannot establish GPU occupancy or guarantee a frame deadline. See the [periodic host measurements](../benches/results/embedded/latency/periodic/README.md).

### Announce the next busy interval

When the host knows when it will need the device, it can announce one interval ahead. Call this from the host loop. The times use the same monotonic clock as the runtime.

```rust
use std::time::{Duration, Instant};

fn reserve_time(runtime: &gen2::Runtime, start: Instant) -> bool {
    runtime.defer_background_between(start, start + Duration::from_millis(8))
}
```

Gen2 keeps one active and one future interval. Overlapping or touching intervals merge. A past start applies from publication. A second disjoint future interval, an empty or expired interval, an end more than 30 seconds away or lock contention returns `false`. The host can send the next interval once the previous one starts. Check the return value.

Before the start, `schedule.background_window_us` gives the time left at the snapshot. With less than 16 ms left, the planner declines new optional preparation. In the final 16 ms each generation controller can start at most one more background step. For adaptive prefill it starts with at most eight tokens and sizes subsequent batches from that prompt’s last timed step. It preserves smaller limits, including the four-token interruptible policy. A decoder pull, a fixed batch or even one prompt token can exceed the time available. The limit applies independently to each controller.

A timed pause stops optional work at cooperative boundaries. A complete message or prefix **already prepared on the same live session** remains available for the foreground turn. Keep the hint alive. Gen2 checks the actual input and session state at submission. Dropping the hint, clearing the cache or applying a restrictive host sample still invalidates it. Start a fresh hint for subsequent preparation after a pause.

Use advance notice when foreground latency matters more than the background job’s completion time. Check [the paired measurements](../benches/results/embedded/latency/periodic/advance/README.md) before sending repeated deadlines. A lower fraction of busy time can coincide with more total overlap if the background job takes much longer.

### When one token takes too long

After two consecutive single-token batches miss the announced start, the planner compares each new gap against the faster of those two measurements. If the gap is still too short, that prompt yields. Once the next announced start is at least 64 ms beyond the last one it used, it can try a batch of up to eight tokens. Smaller caps still apply. This gives a long-running job a chance to finish even when no gap can fit a single token. A probe can still overrun an entire pause.

A wider gap allows adaptive sizing again. A successful probe or eight spaced probes end the backoff. An ordinary step outside the final window or a foreground step clears this history. The measurements belong to one prompt. A waiting prompt can be cancelled or promoted, and it does not need a GPU permit to wait.

With execution history enabled, check `prefill.spaced_steps` after slot release. It counts adaptive batches sent under this policy, and is omitted from JSON when zero. Compare `yields.host_us`, `prefill.deferral_overlap_us` and total completion. On [a repeated 8 ms pause](../benches/results/embedded/latency/periodic/spacing/README.md), median background release fell from 17.25 to 8.59 seconds on Llama. Qwen showed no clear gain. If the host needs every interval free, wait for a longer idle period before submitting background work.

### Release snapshot memory under pressure

`update_host_signals` publishes a reading without waiting for native cleanup. While the host schedule defers background work, Gen2 skips optional scoped snapshot saves and shared prompt captures. Check `runtime.kv_cache_stats().skipped_saves` to see how often this happened. An in-progress capture can finish copying. Gen2 rechecks the schedule before retaining the result. A disk write already underway can finish. Existing entries remain available until trim.

When the schedule defers prewarming, text and image preloads that need to reload weights return `Error::Busy`. A resident model can still be used subject to normal admission. Call `runtime.trim_idle()?` from a worker after reporting pressure. The runtime uses the higher of host and governor pressure.

| Pressure at trim | Effect |
| --- | --- |
| Normal | Keep current reservations. |
| Constrained | Suspend the scoped KV cache. Keep model weights. |
| Severe or emergency | Suspend the cache and unload eligible idle weights. Active models stay pinned. |

The return value counts unloaded models. Zero can still mean a cache release. Check `runtime.kv_cache_stats().suspended` and `runtime.working_memory_reserved_mb()` for the cache state and total working charge. Suspension removes idle memory copies and stops new scoped snapshot saves, restores and prewarming. An interrupted disk reader retains its staging charge until it exits. Existing sessions, live inference contexts and files on disk survive. A clear still deletes scoped files while suspended.

When conditions improve, call `runtime.resume_kv_cache()` on a worker. It reserves the original limit without evicting models or restoring any files. The next eligible turn can reuse a matching disk snapshot.

| Result | Meaning |
| --- | --- |
| `Ok(true)` | The cache resumed. |
| `Ok(false)` | No suspended cache, a reader is still draining, or host conditions defer background work. |
| `Err(Error::ResourceLimit { .. })` | Capacity is in use or a live limit prevents readmission. The cache stays suspended. |

After a deferral or refusal, reconsider on a later pressure or capacity change. Avoid retry loops. `disable_kv_cache()` is permanent for this runtime, including when the cache was already suspended. This policy applies to explicit `KvCachePolicy::memory` reservations. It does not manage environment-based legacy files.

### Inspect shared GPU scheduling

Set `Runtime::builder().shared_gpu_permit(true)` to serialize turn dispatch and inference steps across participating GPU controllers in one runtime. Model loads, native checkpoints and unrelated GPU work are outside this policy. This policy is opt-in. CPU-only controllers can run independently.

To include managed embeddings and reranking, select the wider scope explicitly.

```rust
use gen2::{Runtime, planning::GpuPermitScope};

let runtime = Runtime::builder()
    .gpu_permit_scope(GpuPermitScope::GenerationAndRetrieval)
    .build()?;
```

`runtime.gpu_permit_scope()` returns the last setting. The default is `Off`. The boolean setter selects `Generation` for true and `Off` for false. Compare [first text, completion and retrieval latency](../benches/results/embedded/latency/retrieval/README.md) before choosing a scope. Sharing increased first-text p95 on the measured workload.

Each participating retrieval worker requests background priority for one embedding batch or one reranking document. The worker releases the permit after reading the output. Single-sequence retries request their own grants. The worker can wait while its controller handles commands. Input preparation, context creation and final sorting run independently. Gen2 uses the backend's available GPU and requested offload layers to decide participation. This estimate cannot locate individual kernels.

After a foreground step, queued retrieval workers allow up to 64 µs for the next foreground step. Each waiter's original 64 ms aging deadline caps these intervals. This controls eligibility between native calls. It cannot interrupt a call, bound elapsed wait time or pause an accepted retrieval request on a host signal.

Each controller requests the permit at the highest priority of its ready work. A controller with foreground work goes ahead of background-only controllers until they have waited 64 ms. At that point they join the foreground class with their original queue positions. Within a class, the earliest waiter goes first. A new background request can run immediately on an idle device.

When a foreground turn delivers end of sequence, background controllers already waiting for the GPU get a single 64 µs window for the host to react. Gen2 keeps the GPU free during this interval. The wait ends at the original 64 ms aging deadline if that comes first. Another reply cannot extend it. A foreground promotion can bypass it. This only affects controllers using the shared permit. The timer controls eligibility and OS scheduling can delay the next poll.

Priority changes take effect when a controller polls again. The controller still schedules its own turns after it receives a grant. An active native step can run past the aging threshold. The [two-model measurements](../benches/results/embedded/latency/README.md#priority-across-two-models) show the effect on both foreground latency and background progress.

When a turn's `start_before` expires in the pending queue, the waiting controller can return `Error::DeadlineExceeded` even while another controller holds the permit. The execution report records a refusal with queue time. A missed start deadline, queue overflow or lack of an available session slot leaves staged turn input out of the session log, so a retry can supply the same input once. A full queue can return `Busy` from `stream()`. Session slots are checked later, so also handle `Busy` while reading events or calling `finish()`. Dropping a queued stream also frees capacity when the controller next processes it. A controller already inside a native call must return to its scheduling loop to process a deadline.

```rust
if let Some(stats) = runtime.gpu_permit_stats() {
    println!("{} grants, {} after waiting", stats.grants, stats.contended_grants);
    println!("{} of those grants went to retrieval", stats.retrieval_grants);
    println!("{} waiting now, peak {}", stats.waiters, stats.peak_waiters);
    println!("longest hold {} µs", stats.max_held_us);
}
```

The counters span the runtime's lifetime. `None` means the permit policy is disabled. A controller can acquire the permit many times per turn. A grant may cover both dispatch and a compute step. The measured hold covers wall time in the permit scope, including host-side work. It cannot establish device utilization or enforce a GPU percentage.

- `busy` shows whether a controller currently holds the permit. `held_us` and `max_held_us` count released permits.
- `wait_us` and `max_wait_us` cover waits from the first denied poll to a successful grant. Repeated polls count as one wait.
- `withdrawals` and `withdrawn_wait_us` count waits that ended without a grant. Waiters are controllers, so cancelling one of several queued requests need not withdraw a waiter.

Use the execution report for an individual request's queue delay. It can overlap permit waits. Adding these durations would double-count time.

### Measure cancellation through release

With execution history enabled, read `turn.canceller().controller_timing()` during execution and `runtime.controller_timing(request_id)` after the terminal report. The latter is available until the history evicts the report. Timestamps start at dispatch. A cooperative step measures a backend prompt preparation call. The sum excludes time spent waiting between batches. Other backends may report zero steps.

The caller can observe a terminal event while the controller is still releasing work. Check `slot_released_us` for that boundary. A queued or refused request that never started has no release timestamp. `cancel_to_release_us` measures time since the first explicit cancellation. It stays absent when a turn completed before cancellation. An idle retained conversation can keep its resources after the scheduler stops running the turn.

For responsive cancellation, keep a `Canceller` on the UI side and let a worker own the stream. On stop, call `cancel()` and ignore any more output from that invocation. The worker can drain the stream and call `finish()` to settle partial history. Check the terminal outcome because completion can race with cancellation. Wait for the worker before reusing the session. If capacity matters, inspect `controller_timing().cancel_to_release_us` with execution history enabled. Returning from `cancel()` only confirms the local signal.

On llama.cpp with zero GPU layers, ordinary text generation also checks the request’s stop signal between CPU graph operations during prefill and decode. A long operation or cleanup can still delay release. A native trace may show decode return code 2 for this stop. Use the turn’s terminal outcome to distinguish cancellation from failure. Gen2 detaches the callback before returning and discards the interrupted state. The [four-thread trials](../benches/results/embedded/latency/cpu/README.md) cover early cancellation on Qwen and Llama. DFlash2 keeps its existing checks. Ordinary Metal text can opt into [checks inside the prompt batch](#stop-inside-a-metal-prompt-batch).

On Metal, ordinary adaptive text prefill waits for outstanding work between unfinished batches. The debug target `gen2::llama::blocking` reports native submission as `prefill` and synchronization as `prefill_wait`. If a batch fails or stops, `prefill_cleanup` measures destruction of its state, which can include waiting for submitted GPU work. A running GPU call can still outlast a cancellation deadline. See the [cancellation measurements](../benches/results/embedded/latency/README.md#cancellation-at-foreground-completion).

### Inspect scheduling under host pressure

Use `turn.explain_schedule()` to preview the current host policy. With execution history enabled, `runtime.schedule_plan(id)` returns the sample used at dispatch. The controller checks the latest policy again before choosing work, including after a potentially slow start. A later signal can affect the next batch. It cannot interrupt a running native call.

| Current signal | Optional preload and snapshot preparation | Adaptive text prefill | Background work |
| --- | --- | --- | --- |
| No recent restriction | Allowed | Backend sizing | Allowed |
| Fair thermal state | Deferred | Up to eight tokens on llama.cpp | Allowed |
| Serious or critical thermal state, constrained or higher memory pressure, power saving, pause or app in background | Deferred | Up to eight tokens on llama.cpp | Deferred |

The eight-token suggestion matches the initial probe used for long prompts. Shortening a batch can increase time to first text and can affect numerical results. Fixed batches, aligned prefix copies and synchronous backends retain their existing behavior. The 16 ms target is advisory.

Use `runtime.host_state().allows_local_start()` to preview the emergency pressure check shared by local text turns and [Bark transcription](../tools/bark/README.md). This checks the latest host signal, including the five-second recovery hold. Memory admission and queue limits apply separately.

Emergency pressure refuses queued and new local text turns with `Error::Busy`. At the next cooperative boundary Gen2 stops active local background generation and releases its slot. A foreground turn already running can finish, including a preview promoted before that boundary. An explicitly connected remote model stays on its chosen route. Pressure never redirects a local request to a remote service.

Bark returns `SpeechError::ResourceLimit` for a new recording during emergency pressure. A queued recording checks again when the worker takes it. If it cannot start, the worker returns the error and discards the recording. A running transcription can finish. The host can still cancel it. Wait for `shutdown()` on a worker if you need to reclaim the speech reservation before starting another model.

A loaded Laya decision worker and a NeMo diarizer check the same emergency policy at submission and again when taking a job. A refused job returns `DecisionError::ResourceLimit` or `DiarizationError::ResourceLimit`. A decision or diarization stream already in progress can finish. The host can cancel it. When stopping Laya, wait for `shutdown()` to finish before reusing its memory allowance. The worker releases queued inputs before returning its reservation.

A loaded Whisper handle also checks pressure before starting native inference. During emergency pressure and recovery, nonzero audio returns `SpeechError::ResourceLimit` after input, cancellation and deadline checks. Exact digital silence needs no model call. A refusal leaves the handle usable after recovery. Dropping the handle releases its reservation. If finalizing durable output after `close_native()`, keep the returned guard until cleanup finishes.

After slot release, `runtime.prefill_stats(id)` summarizes cooperative calls for a retained request. It returns `None` if none ran. Compare `limited_requests` (steps requesting a ceiling) with `limited_steps` (adaptive batches reporting counts under that request) and `max_limited_tokens` (largest reported count). `over_target_steps` and `max_step_us` measure controller wall time including backend waits. A missing token count cannot establish that the backend honored a limit.

Use `gen2::model::RequestCapabilities::ADAPTIVE_PREFILL` with `require` during model selection or `model.check_request(...)` after loading. This checks backend support for eligible text turns. The capability conflicts with exact context, media and speculative decoding. The built-in local backend rejects requirements for `HARD_GPU_UTILIZATION_LIMIT` and `HARD_COMPLETION_DEADLINE`. A start deadline only limits how long work can wait to begin.

### Favor earlier text on a quiet device

For independent, blocking text generation on macOS, Gen2 requests `PrefillPolicy::Throughput` when the app leaves prefill selection automatic. The llama.cpp backend can process up to 512 tokens at once on idle Metal, within native capacity. This also applies to blocking `Engine::infer` calls. Competing work, constrained host state or unsupported execution paths restore responsive sizing. The controller rechecks between batches. A newly arriving request can wait hundreds of milliseconds for a batch already in progress. Batch shape can change the generated tokens even under greedy sampling.

Use `Runtime::builder().prefill_policy(PrefillPolicy::Responsive)` to keep smaller batches for blocking requests too. An explicit per-request preference takes precedence. When comparing forecast profiles, choose the same explicit policy for collecting measurements, previewing and running the request. Streaming and conversation turns still default to `Responsive`, which adapts long prompt batches to the step target. A short warm request can still go to the GPU in one batch. For an app that can tolerate longer waits during prefill, opt into `FirstText` when building the runtime.

```rust
use gen2::{Runtime, planning::PrefillPolicy};

fn interactive_runtime() -> gen2::Result<Runtime> {
    Runtime::builder()
        .prefill_policy(PrefillPolicy::FirstText)
        .execution_history(16)
        .build()
}
```

On llama.cpp Metal, a lone foreground text turn can process up to 64 prompt tokens per adaptive batch. The controller checks for queued work, other active turns, shared GPU waiters, host pressure and priority changes at each boundary. It can return to responsive sizing on the next batch. Other runtimes using the device are outside this check. The 16 ms step target still counts overruns. A running Metal batch can delay cancellation well beyond 20 ms.

A fixed FirstText preference leaves CPU batch sizing unchanged. To try larger CPU batches use [measured turns](#choose-a-batch-size-from-measured-turns). Fixed and aligned batches keep their existing sizing. The planner excludes grammar, active tools, media, microphone, full-context requirements and explicit draft or resume planning. Bigger batches may affect numerical results. This policy does not change the decode algorithm.

Check `turn.explain_schedule().prefill_policy` for the preview. The recorded schedule captures dispatch advice. After slot release, compare `runtime.prefill_stats(id)` counters `first_text_requests`, `steps` and `max_adaptive_tokens` to distinguish requests from actual batch sizes. See the [paired measurements](../benches/results/embedded/latency/README.md#time-to-first-text) for the cancellation cost.

### Stop a short warm request sooner

When a request is likely to be interrupted, set `PrefillPolicy::Interruptible` on that turn. Both `model.turn()` and `model.generate()` can override the runtime default. The last prefill builder on a turn wins. Run this on a worker. The host can call `cancel()` on the registered handle from another thread.

```rust
use gen2::{Model, Session, event::Canceller, planning::PrefillPolicy};

pub fn answer(
    model: &Model,
    chat: &mut Session,
    register_stop: impl FnOnce(Canceller),
) -> gen2::Result<String> {
    let stream = model.turn(chat)
        .user("Which document mentions the lighthouse?")
        .prefill_policy(PrefillPolicy::Interruptible)
        .stream()?;
    register_stop(stream.canceller());
    Ok(stream.finish()?.text())
}
```

For eligible ordinary text this asks the adaptive backend for at most four prompt tokens per batch. The limit stays in effect under contention, demotion or pressure. On a live Metal append Gen2 waits for outstanding context work and checks cancellation before the next submission. Fixed and aligned batches retain their original boundaries. Neither a GPU call nor decoding has a time guarantee. A different batch split can change a greedy reply.

Inspect `adaptive_prefill_limit` at dispatch. After release, check `limited_requests`, `limited_steps` and `max_limited_tokens`. A cancelled native call can count as a request without returning a batch size. Compare `controller.cancel_to_release_us` with first visible text on successful controls. The [paired warm stops](../benches/results/embedded/latency/stops/README.md) show what smaller batches cost. The two-arm `prefill_trial` comparison accepts only Responsive and FirstText.

### Stop inside a Metal prompt batch

On a quiet Mac, try `.prefill_policy(PrefillPolicy::GraphCheckpoints)` on an ordinary foreground text turn when a user might interrupt a warm append. It keeps the responsive token batch size. The embedded Metal backend runs sections of up to 96 graph nodes, waits for each section and checks the request's stop signal before submitting another. The controller retains the GPU permit throughout the batch. A stop can interrupt prefill, while another turn still has to wait for the controller to yield. Decode behavior stays unchanged.

This option needs the Gen2 embedded macOS Metal build with CMake 3.19 or later. Check `schedule.prefill_policy` and `schedule.prefill_fallback` at dispatch. After release, check `prefill.fallback` for a live change. Unsupported devices, incompatible batches, contention or a host restriction can keep the responsive path. After a live veto, the rest of that prefill stays responsive. Use `Interruptible` for a small adaptive token limit even under contention.

The native `prefill` time includes the waits inside a checkpointed batch. The separate `prefill_wait` field covers additional waits between batches. A single section can exceed a deadline. Compare [cancellation through slot release and uninterrupted first text](../benches/results/embedded/latency/stops/graph/README.md) on the intended device before opting in.

### Measure short Metal prompts

On Apple silicon macOS, build with `GEN2_METAL_SHORT_PREFILL=1` to test an experimental kernel for batches of 33 through 48 tokens. The count includes the chat template and excludes reused input. Look at `prefill.batch_tokens` in execution analysis. Check the [paired writing results](../benches/results/embedded/latency/short/README.md) before deciding whether to enable it.

The default is off. The build requires embedded Metal and CMake 3.19 or newer. It handles a subset of dense Q4_K and Q6_K matrix products with F32 activations. Other products and tensor mode keep their usual kernels. The planner still controls batch size, priority and cancellation. This kernel does no work on single-token decode steps. Changing this setting separates KV snapshot identities and calibration variants. Match the setting when [importing native packages](../tools/package/README.md).

### Measure warm inference before tuning

Keep a model loaded and use the same session for successive turns. Check `kv_reuse` in the execution report. Measure from submission to first visible text, then separately to the completed answer. In the [2,048-token history test](../benches/results/embedded/latency/README.md#time-inside-the-first-token), reusing state brought Llama first text from 5.74 seconds to 105 ms at p95 with automatic attention. The remaining 42 tokens already fit in one prompt batch. Increasing the batch limit cannot reduce that count of batches.

For a hard response deadline, measure the full output at the required length. The [decode benchmark](../benches/results/embedded/decode/README.md) uses a separate prompt and measures 16 and 64 tokens. Use a smaller approved variant only if it meets your task's quality floor. Where the application already knows the input, [prepare the prefix](#prepare-a-known-prompt-before-a-request) and include abandoned work in the cost.

### Choose a batch size from measured turns

A 64-token batch can shorten the wait for text and delay cancellation. With a measured profile, the planner can decline that tradeoff on a slow device. This option applies to ordinary foreground llama.cpp text on Metal and CPU-only placements. Keep the default scheduling policy for other workloads.

A delivery can contain text from several tokens. Both arms still need matching completion counts and stop reasons. The planner compares the actual first visible text and terminal times. Reasoning and tool calls remain outside this prefill comparison.

1. Enable execution history with room for both reports. Create `PrefillCalibration::new(&model)?` after loading the model. Keep one profile per task, input shape, power mode and sampling configuration.
2. On a separate evaluation workload, run matched turns with `prefill_trial(PrefillPolicy::Responsive)` and `prefill_trial(PrefillPolicy::FirstText)`. Alternate which runs first. Use identical initial histories, input and explicit output caps. Both arms synchronize Metal through the last prompt batch. Wait for each controller slot to be released.
3. Call `profile.record_pair(responsive_id, first_text_id, accepted, energy)?` before the reports expire. Check output quality, equivalence and memory use in the host. Pass `false` if either trial fails those checks. This clears previous observations. For energy, supply `Some([responsive_uj, first_text_uj])` for the two complete turns, or `None` for observation only.
4. Choose what the user waits for. The default is `PrefillObjective::FirstText`. For an app that waits for a whole answer, call `profile.set_objective(gen2::planning::PrefillObjective::Completion)`. Both use the same observations. You can switch objectives without repeating inference.
5. After evaluation, pass the profile and the longest batch delay the app can tolerate. The caller remains responsible for matching task and sampling settings. Gen2 stores counts and timings without the prompt.

```rust
use gen2::{Model, Session, model::ThinkingMode, planning::PrefillCalibration};
use std::time::Duration;

fn identify(model: &Model, session: &mut Session, profile: &PrefillCalibration,
            prompt: &str) -> gen2::Result<String> {
    let turn = model.turn(session)
        .user(prompt)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(4)
        .calibrated_prefill(profile, Duration::from_millis(20));
    let plan = turn.explain_schedule();
    eprintln!("{:?}", plan.prefill_fallback);
    Ok(turn.run()?.text())
}
```

For independent calls, start both trials and subsequent requests with `model.generate(prompt).greedy()` in place of `model.turn(session).user(prompt).greedy()`. Use a separate profile for each of the following.

- A conversation turn, including a fresh conversation.
- A generation that allocates a new context (`Created`).
- A generation that takes a cleared allocation (`Reused`). The prompt still runs from the beginning.

Check `analysis.generation_context()` and `profile.review().generation_context`. A conversation has no generation context. The planner checks the expected allocation at dispatch and verifies the actual allocation before the first measured batch. If another request takes the spare, the waiting request uses Responsive and reports `Incompatible`. Measured generations require greedy plain text. For both turns and generations, requesting prompt lookup makes measured prefill ineligible. Keep trials and calibrated calls out of ordinary calibration tables and lookup comparisons. Independent forecasts return `MeasuredPrefill` for these requests when no earlier exclusion applies. See the [independent generation measurements](../benches/results/embedded/latency/independent/README.md).

Gen2 checks two consecutive windows of 30 valid pairs. In each window the same metric must improve by at least 10%, with the other at most 5% worse. Gen2 compares mean energy per successful turn with the selected p95 latency. FirstText measures through the first visible text event. Completion uses the execution report's elapsed time, including queueing and all subsequent decode work. Neither includes later slot cleanup.

`profile.evidence()` returns the measured windows or the reason they are unavailable. Inspect `first_visible_p95_us` and `completion_p95_us` for each arm. Use `first_visible_recommendation()` and `recommendation()` on that evidence to compare the two decisions. Picking Completion can trade a slower start for an earlier finish. A qualifying energy reduction can also justify a small latency increase. The turn freezes the selected objective and recommendation when you call `calibrated_prefill`. Inspect both in the schedule's `prefill_review`.

This choice controls [prompt batching](../benches/results/embedded/latency/README.md#choosing-prompt-batches-for-complete-replies) only. The longest measured candidate batch must fit the supplied budget. A different load, power mode or output cap can veto the recommendation. Create a new profile after a reload.

At each boundary the controller checks the actual prefix depth and remaining tokens, contention and pressure. An unexpected shape or a measured overrun makes subsequent batches responsive for the rest of that turn. A running native call can still exceed the budget. Fixed and aligned batches keep their existing behavior. A fresh 33–64 token prompt can qualify if Responsive used multiple batches and FirstText used one full batch. See the [short prompt measurements](../benches/results/embedded/latency/README.md#short-prompts-in-one-batch).

On CPU, only an explicit FirstText trial or an accepted calibration can request the larger batch. Check `measured_on_cpu` in the profile review and prefill statistics. The planner rejects mixed CPU and Metal evidence. CPU trials use the same single-batch comparison for fresh and warm 33–64 token inputs. A stop can interrupt CPU graph work while another waiting request still needs a scheduling boundary. Set the step budget according to how long other work can wait. See the [CPU results](../benches/results/embedded/latency/cpu-prefill/README.md).

For a warm Metal turn with 33–48 new tokens **after** template rendering and prefix reuse, a FirstText trial tests 32 tokens followed by the remainder. The Responsive trial must process the whole append in one batch. Check `prefill.batch_tokens()` in execution analysis. Gen2 rejects a pair if either shape differs or a step lacks timing. Only a qualified profile can select this split on a subsequent turn. Fixed FirstText and ordinary turns keep their previous batch sizes. See the [paired warm measurements](../benches/results/embedded/latency/resident/tiles/README.md).

Check the actual answer before accepting a trial. Even with greedy sampling, [different batch boundaries can change the reply](../benches/results/embedded/decode/README.md#replaying-prompt-batches). Equal token counts alone cannot establish equivalence. The planner keeps timing evidence only for pairs the host accepts.

Inspect the dispatch decision in `runtime.schedule_plan(id)`. After slot release, `runtime.prefill_stats(id)` reports synchronized steps, measured tokens and the first live fallback. Call `stats.batch_tokens()` on those statistics to inspect up to eight adaptive batch sizes in execution order. If `stats.adaptive_steps` exceeds the slice length, the recorded sequence is incomplete. Fixed batches and failed calls may have no size. The [Metal probe](../tests/prefill_calibration.rs) shows both arms, warm appends and missing energy. See the [measurements](../benches/results/embedded/latency/README.md#measured-prefill) for hardware and limits.

### Inspect the last prompt batch

After slot release, call `last_batch_tokens()` on the statistics from `runtime.prefill_stats(id)`. The method returns the most recent adaptive batch size the backend reported, or `None` if it reported no sizes. A later call that fails or omits its count leaves that value unchanged.

For example, an interruptible 59-token prompt took fourteen batches of four and a final batch of three. The first eight entries of `batch_tokens()` were all four. The last reported size was three. When the history overflows, EXPLAIN ANALYZE shows this last size and JSON includes `last_batch_tokens`.

Check batch sizes when two greedy replies differ. In a [controlled Metal comparison](../benches/results/embedded/energy/replies/independent/titles/partitions/README.md), changing the prompt split changed the winning second token. The opt-in `FirstText` policy can reduce time to first text by allowing larger batches. Pressure or contention can still change the split.

### Change the priority of one turn

Use the same controls on `model.generate(...)` and `model.turn(...)`. Take a handle before starting work. A host can clone it for another thread and update it without waiting on the model.

For example, begin a preview in the background. If the user opens the document, promote that same generation. The half-second limit applies to starting the request. It leaves a running generation alone.

```rust
use gen2::Priority;
use std::time::{Duration, Instant};

let preview = model.generate("Give this note a title. The meeting moved to noon.")
    .priority(Priority::Background)
    .start_before(Instant::now() + Duration::from_millis(500));
let priority = preview.priority_handle();
let stream = preview.stream()?;
if document_open {
    priority.set(Priority::Foreground);
}
let title = stream.finish()?.text();
```

For a predictable, read-only operation, the host can run `stream.finish()` on a worker while the user is still deciding. Keep the result private. At submission check the exact input, model, settings, permissions and source revision. Promote a match and validate the final output. On any change, cancel through `stream.canceller()` captured before moving the stream, discard even a completed answer and run the actual request. Keep tools and side effects out of speculative work. Limit it to spare capacity and cancel abandoned previews.

The [lead-time experiment](../benches/results/embedded/generation/lead-time/README.md) measures this on a short copy task. The host supplies the prediction. Gen2 schedules the request. A model that takes hundreds of milliseconds can have the answer ready by submission, but it still consumes that compute time. If only part of the input is stable, [prepare the opening](#prepare-the-opening-before-typing) instead.

Calling `.options(...)` changes sampling and output settings while keeping the priority, handle and deadline. A separate call to `prepare_context()` only prepares an empty allocation. A deadline on the builder applies to the later generation.

For a conversation, keep the session between requests.

```rust
use gen2::Priority;

let turn = model.turn(&mut session).user("Summarize the document.")
    .priority(Priority::Background);
let priority = turn.priority_handle();
let stream = turn.stream()?;
priority.set(Priority::Foreground);
let response = stream.finish()?;
```

The local controller reads the latest value while queued and between compute steps. Multiple updates can coalesce. A newly submitted background turn can be refused if the host is already paused. The handle cannot restart a refused turn or change a later turn in the same session. The execution report keeps the priority at dispatch. Priority updates also work with execution history disabled.

While foreground work stays ready, the local controller lets aged background
turns share one promotion every 64 ms. The eligible turn served least
recently gets the first opportunity. When no foreground work is ready,
background turns can proceed immediately and reset the shared timer.
Native calls, host pauses, full output buffers and device waits
can delay service. See the [paired measurements](../benches/results/embedded/latency/README.md#foreground-latency-and-background-progress)
for both foreground latency and background progress.

Dropping an unfinished stream releases its local decoder at a scheduling boundary even while background work is paused. To retain a partial answer, cancel the turn explicitly and finish reading its stream.

### Queue limits for chat and retrieval

`Runtime::builder().queue_limits(32, 8 * 1024 * 1024)` allows each controller up to 32 pending jobs and 8 MiB of queued payloads. The defaults are 512 jobs and 64 MiB per controller. An embedding or reranking request holds its place until the utility worker takes it. The byte count includes the command, the input vector's allocated storage, each string's capacity and any ranking query. A full queue returns `Error::Busy`. Split oversized batches before retrying. Cancellation and shutdown can still reach the controller.

The llama.cpp embedder requests at most 2,048 tokens across a batch of up to eight documents. Longer documents reduce how many fit together. Each input still uses up to the lesser of 2,048 tokens and the model's training context.

### Budget embedding and reranking

Handles from `Runtime::load_embedder` and `Runtime::load_reranker` keep the weights charged until the last clone drops. Preview the estimated peak for a batch on an idle worker without reserving space.

```rust
pub fn index(
    runtime: &gen2::Runtime,
    path: &std::path::Path,
    docs: &[String],
) -> gen2::Result<Vec<Vec<f32>>> {
    let model = runtime.load_embedder(path)?;
    let plan = model.memory_plan(docs);
    eprintln!("Estimated peak including weights is {} MiB", plan.peak_mb);
    model.embed(docs)
}
```

Use `reranker.memory_plan(query, docs)` for ranking. The peak includes `resident_mb` for the model, `scratch_mb` for the native context and workspace, and `request_mb` for inputs, tokens and results. Overlapping calls to clones share one worker's scratch charge. Each pays for its own request. Empty batches need only the resident model.

Gen2 reserves space for the input vector before allocating it. As the iterator yields strings, Gen2 charges their allocated capacity before retaining them. A memory refusal returns `Error::ResourceLimit` and stops iteration. The runtime checks pressure again and reserves the remaining token and result space before submission. It holds the reservation through the worker's reply. An owned input with spare capacity can change the charge compared with the preview.

Budget for storage inside the application's iterator, the item currently being converted and results retained after return. A call may consume part of an iterator before it fails. See the [single-worker measurements](../benches/results/embedded/utility/README.md#memory-admission) and [concurrent measurements](../benches/results/embedded/utility/README.md#concurrent-embedding-and-reranking) for process and device observations.

### Slow stream readers

If an application stops reading a local stream, Gen2 pauses that turn after 512 queued data events by default. Text fragments, tool calls, speech chunks and media boundaries each occupy one entry. Four more entries cover a context notice, acceptance, final statistics and termination. This limits the number of events. The bytes in each event vary. Tokio also buffers up to 64 events in the async bridge.

The paused turn keeps its session and counts toward the active session limit. It releases the shared GPU permit, so other admitted turns can continue. Reading frees room to resume. When only readers are blocking progress, the controller checks again every 2 ms and can wake sooner for a command. The generation timeout still applies. If the application no longer needs the answer, drop the stream or cancel and drain it. A checked response still requires successful final validation.

This contract covers the local blocking and Tokio turn APIs. A client that supplies its own raw controller channel remains responsible for draining it promptly. A full raw channel can lose events.

### Explain where an admitted turn waited

For a retained request, read `runtime.yield_stats(id)` after `slot_released_us` is present. The controller attributes each interval to the last scheduling decision until work resumes, the reason changes or the slot is released.

| Field | Reason |
| --- | --- |
| `consumer_us` | The local output queue was full. |
| `host_us` | The host deferred this background turn. |
| `gpu_permit_us` | An eligible turn waited for the optional shared GPU permit. |
| `other_turn_us` | The controller dispatched or stepped another job. |

These intervals are mutually exclusive within a turn. A full queue takes precedence over host deferral. Otherwise a deferred background turn accrues host time even when another job runs. The counters include time until the controller notices a change. They exclude initial queue delay and the turn's own compute. An admitted turn with no waits returns zeros. A request that never started has no slot and returns `None`.

Wall-clock latency already includes these waits. Keep contended samples separate when training an idle-device profile. Subtracting one aggregate from first visible time can erase time actually spent waiting during decode.

### Keep shared work scoped

For ordinary llama.cpp text, the current turn’s resolved output cap determines the reserve used for history truncation. Without a cap the default is one quarter of the window with a 64-token minimum. An explicit four-token reply reserves four tokens. Both policies cap the reserve at half the window. In 0.x, inspect `Session::shed()` to see how much history fell outside the model’s view. In 1.0, an oversized text prompt returns `context_overflow` before dropping older rounds. Use `full_context()` with a positive output cap when the entire requested output must fit too.

A retained text turn renders the full new transcript and compares token IDs against the actual prefill and sampled IDs. A template can rewrite the end of the previous turn. `KvReuse::WarmAppend(n)` and `KvReuse::ExactRestore(n)` count only tokens retained. The backend trims an incompatible tail or rebuilds if it cannot confirm the native position. Both paths evaluate at least the last token for logits. A [complete message](#prepare-a-complete-message) can instead use the scores already on that live context. Its report records `KvReuse::PreparedMessage(n)`.

Keep a live `Session` for each conversation you want to revisit. When a new chat needs a slot, Gen2 first considers idle contexts whose owning session has been dropped. Within each group it evicts the least recently used idle context. A live handle gives a preference, never a reservation. Persist the conversation separately if you need it after a restart.

Version 4 snapshots bind sampled tokens to the transcript with a digest. Older blobs become misses during automatic reuse. Keep the logical conversation separately so it can rebuild. A manual `load_cache` requires current logits at the matching position with the same input and sampled tokens. Strict loading returns an error on mismatch. Lenient loading reports an incompatible live prefix without changing it. Both modes can return a decode error for unreadable or obsolete files.

Choose what to save inside the snapshot budget.

| Policy | Verified input prefixes | Full continuation after an eligible turn |
| --- | --- | --- |
| `KvCachePolicy::memory("profile-1", bytes)` | No | Yes |
| `KvCachePolicy::memory("profile-1", bytes).with_shared_prompts()` | Yes | Yes |
| `KvCachePolicy::prompts_only("profile-1", bytes)` | Yes | No |

Use `prompts_only` for disposable branches that share a document or long instruction prefix. A live parent can still append. After eviction, Gen2 must rebuild from the transcript and any matching prefix. This policy skips the final continuation copy and leaves more room for prefixes. It still charges the full configured memory reservation. Combining it with `with_disk` fails at runtime construction. Use a continuation policy if the exact sampled state must survive eviction.

Each fork gets its own mutable context. Eligible requests use aligned batches of at most 32 tokens. On the CPU fixture, changing the shape of prefill batches could change greedy output. Measure your workload before enabling this optimization. Exact continuation takes priority. Strict requests, tools, media, speculation and truncated inputs bypass shared prompts. Use a separate runtime and private namespace for each trust boundary.

A pause holds running background turns at cooperative boundaries while allowing cancellation and foreground work. Submit a fresh complete observation when the application resumes. Host observations expire after 30 seconds. A host that needs a longer pause should refresh the signal. Neither a thermal sample nor a scheduler priority sets a hard device utilization limit.

`Runtime::admission_ledger()` reports managed charges. Embeddings and rerankers reserve working memory through their last handle. The ledger counts a cloned handle once. Use a separate process memory measurement to detect underestimated native allocations.

### Prepare a known prompt before a request

Use this when a host can predict which local text context a user will need. Opening a document is one example. The app can prepare the stable conversation while the user reads. The actual question can arrive later.

For llama.cpp, configure `Runtime::builder().kv_cache(KvCachePolicy::memory("profile-1", 128 * 1024 * 1024).with_shared_prompts())` with a private namespace. The example reserves 128 MiB of cache capacity. Give preparation an idle context slot. A hint cannot wake an evicted model, displace an idle session, or consume another namespace's bytes. A runtime can retain one speculative checkpoint at a time, shared with [disk preparation](#prepare-a-saved-conversation-on-a-worker).

```rust
use gen2::{Model, Session, model::ThinkingMode, planning::{PromptHint, PromptStatus}};

fn on_document_open(model: &Model, history: &Session) -> Option<PromptHint> {
    let hint = model.prompt_hint().reasoning(ThinkingMode::Off);
    if hint.explain(history) != PromptStatus::Eligible {
        return None;
    }
    let report = hint.prepare(history);
    (report.status == PromptStatus::Prepared).then_some(hint)
}

fn on_question(model: &Model, history: &mut Session, question: &str,
               hint: Option<PromptHint>) -> gen2::Result<String> {
    let reply = model.turn(history).user(question)
        .reasoning(ThinkingMode::Off).run()?;
    drop(hint);
    Ok(reply.text())
}
```

Run both callbacks off the UI thread. `prepare` blocks its caller until the controller releases the temporary session. If the user submits a question early, dispatch the real turn immediately using an independent copy of the committed history. The queued or active hint can yield to real work. A running native batch can still take time to finish. Hold the hint through consumption and drop it if the prediction changes. An `Arc<PromptHint>` also allows another thread to call `revoke()`. Repeating preparation on the same hint returns its original report, or `Busy` while work is in progress. Create a fresh hint for new history.

The controller renders the history with and without the assistant generation suffix. It evaluates the common tokens through the last whole batch, reserving the last input token for logits. No token is sampled. No message is appended and no cache file is written by preparation. A changed transcript, template or execution configuration can make a candidate unusable. The real turn checks the actual rendered token IDs and the native restore position. An exact continuation takes priority. Strict requests, tools, media and draft model execution are excluded.

`Prepared` reports a publication, with the prefix length and byte count at that time. It cannot guarantee a future hit. Check `hint.timing()` for the preparation work and `KvReuse::SharedPrompt(n)` on the real turn for actual reuse. `runtime.kv_cache_stats().prompt` distinguishes offers, successful restores and discarded tokens. A host restriction, cache clear, expiry or withdrawal invalidates an unused hint. Published checkpoints share the cache budget with ordinary entries. A hint cannot evict a live entry to make room.

Measure time from hint creation to completed preparation, the interval until the real request, and time from request to first text. Count abandoned predictions too. Only use hints when work can finish in spare time. See [measured lead time and unused work](../benches/results/embedded/latency/README.md#preparing-a-known-prompt).

### Prepare input on a live conversation

Use `resident_prompt_hint()` when the user has already finished a text turn and the same llama.cpp session is still warm. The app must have permission to process the draft locally before submission. Gen2 borrows that session's idle context. It works with one slot and the snapshot cache disabled.

`start_user_prefix` queues work and returns a handle that borrows only the hint. Submit the complete input as soon as it arrives, even if the worker is still running. Here the host waits for a submission on a worker thread. A streaming app can start its usual stream at the same point.

```rust
use gen2::{Model, Session, model::ThinkingMode};

pub fn reply(model: &Model, chat: &mut Session, draft: &str,
             on_submit: impl FnOnce() -> String) -> gen2::Result<String> {
    let hint = model.resident_prompt_hint().reasoning(ThinkingMode::Off);
    let work = hint.start_user_prefix(chat, draft);
    let submitted = on_submit();
    let answer = model.turn(chat).user(submitted)
        .reasoning(ThinkingMode::Off).run()?;
    let preparation = work.wait();
    eprintln!("prefix {:?}, worker {:?}", preparation.status, hint.timing());
    Ok(answer.text())
}
```

Use the same reasoning mode on the previous turn, hint and submission. `explain_user_prefix` checks eligibility. The controller checks the live owner, available slot and rendered input. A fork, evicted session, dropped history, media, tools or draft model can make the hint ineligible. Send the real request normally in every case.

- Keep both handles until the turn starts, or collect the result earlier with `work.try_finish()` and keep the hint. An uncollected handle keeps the model pinned. Collect it promptly or drop it to withdraw the work. Call `hint.revoke()` if the prediction changes. Start a fresh hint after withdrawal. For a longer draft, keep the last completed hint alive and call [`extend()`](#prepare-text-while-the-input-grows).
- A foreground request can interrupt resident preparation between batches. Adaptive workers normally process up to eight tokens at a time. Setting `Runtime::builder().prefill_policy(PrefillPolicy::Interruptible)` lowers this limit to four on the worker and on ordinary adaptive turns. Changing just the submitted turn leaves any earlier worker unchanged. The planner keeps separate deadline measurements for the two worker limits. The worker can return `Busy`. A native call already in progress may delay takeover. Use [`ready_by`](#decide-whether-a-hint-has-time-to-finish) to set a publication cutoff and let the planner skip a likely late update before it changes the live context.
- `Prepared` means Gen2 evaluated a candidate prefix without sampling a reply. Its byte count is zero because Gen2 copied no snapshot. The context still occupies memory. A staged context cannot be saved as a KV snapshot until a real turn reconciles it. The saved conversation contains only committed messages.
- The next append compares actual token IDs and reuses only the matching prefix. Check `KvReuse::WarmAppend(n)` on the turn. The first hint's `restored_tokens()` gives the committed boundary. Each successful extension reports the previous hint's prepared boundary. An edit can preserve part of the gain. A withdrawal, cache clear or host veto prevents use of the draft. Continuing without any new user message restores the previous input and sampled tokens.

Compare `hint.prefill_stats()` after release with the time available before submission. The [paired Metal trials](../benches/results/embedded/latency/resident/README.md) include waiting for preparation, hiding it behind user input, editing, withdrawing and interrupting the worker. If the user has already submitted, start the real turn directly.

### Prepare the opening before typing

An app can signal that a user has returned to a warm chat without sharing any keystrokes. With permission to do idle work, use the same session and reasoning mode as the last turn.

```rust
use gen2::{Model, Session, model::ThinkingMode};

pub fn resume(model: &Model, chat: &mut Session,
              on_submit: impl FnOnce() -> String) -> gen2::Result<String> {
    let hint = model.resident_prompt_hint().reasoning(ThinkingMode::Off);
    let pending = hint.start_user_opening(chat);
    let submitted = on_submit();
    let answer = model.turn(chat).user(submitted)
        .reasoning(ThinkingMode::Off).run()?;
    let _ = pending.wait();
    Ok(answer.text())
}
```

`explain_user_opening(chat)` checks eligibility. The template may have no stable opening. Gen2 stages only a candidate prefix and checks the actual rendered tokens on submission. Look for `KvReuse::WarmAppend(n)` in the report. The opening alone cannot supply the scores for the first reply token.

Use `hint.queue_user_opening(chat)` if the host needs one movable handle. The same [withdrawal and deadline rules](#prepare-input-on-a-live-conversation) apply. In Rust, once the opening is prepared, keep the hint alive and call `hint.extend()` to prepare an authorized prefix or complete message. An empty string passed to the ordinary text methods is still ineligible.

The [paired measurements](../benches/results/embedded/latency/resident/opening/README.md) moved only five or six tokens into idle time. Skip this step when the user has already submitted.

### Prepare a complete message

Hosts that store work between calls can use `let mut pending = hint.queue_user_message(chat, text)`. It returns a `QueuedMessage` that owns the hint. Poll `pending.try_finish()` for the receipt and keep the object alive through submission. Dropping it withdraws the unused work. The [C ABI](../bindings/gen2-ffi/README.md#prepare-the-next-message), [Python client](../bindings/gen2-python/README.md#prepare-input-before-confirmation) and [Node client](../bindings/gen2-node/README.md#prepare-input-before-confirmation) manage that lifetime for one hint per conversation.

When a local app already knows the full text and has permission to process it, call `hint.start_user_message(chat, text)` in place of `start_user_prefix` in the [live conversation example](#prepare-input-on-a-live-conversation). For example, the app may be waiting for the user to confirm a dictated message. Start streaming the real turn as soon as the user submits. Waiting for preparation on the submit path adds its cost to the user's wait.

- Preview with `explain_user_message`. This needs the same live, idle session. Shared checkpoints cannot carry the scores.
- To finalize a prepared prefix, use `let final_hint = prefix.extend();` and then `final_hint.start_user_message(chat, text)`. The text may be unchanged. Keep the parent alive through successful preparation and the final hint through submission. A complete message cannot be extended.
- Gen2 evaluates the entire rendered prompt, including the assistant marker. It samples nothing and commits no message until the actual request. The normal output allowance still applies.
- Check the execution report for `KvReuse::PreparedMessage(n)`. The live owner, rendered tokens and native position must match. On an edit Gen2 can keep a shorter matching prefix. Withdrawal, cache clearing or host pressure can invalidate the prepared work. A preparation receipt alone cannot predict which path ran.

In [paired writing trials](../benches/results/embedded/latency/resident/message/README.md) the exact path displayed text within 3.6 ms at p95 in each launch. Preparation itself took 83–304 ms at p95. A full reply still takes multiple decode steps. Use a prefix while input is changing and measure both first text and completion on the destination device.

Use [the completed hint](#forecast-from-a-complete-message) to preview latency. Different prompt batch sizes can produce different text even with greedy decoding. Applications that depend on exact output should validate it and qualify the batching policy on their own workloads.

### Prepare text while the input grows

An editor can prepare the stable part of an authorized draft on a worker. Send the entire known input with each update. Keep the previous hint alive until the update succeeds. Submit the complete message immediately when the user is ready, even during an update.

Use `resident_prompt_hint()` on a warm conversation with one slot. For a shared checkpoint, use `prompt_hint()` instead in `first_draft` and supply a private cache and a spare slot. These functions block their worker until preparation finishes. Use `start_user_prefix` and poll `try_finish` for an event loop.

```rust
use gen2::{Model, Session, model::ThinkingMode, planning::{PromptHint, PromptStatus}};

fn first_draft(model: &Model, chat: &Session, text: &str) -> Option<PromptHint> {
    let hint = model.resident_prompt_hint().reasoning(ThinkingMode::Off);
    let result = hint.prepare_user_prefix(chat, text);
    (result.status == PromptStatus::Prepared).then_some(hint)
}

fn longer_draft(hint: &mut PromptHint, chat: &Session, text: &str) -> PromptStatus {
    let next = hint.extend();
    let result = next.prepare_user_prefix(chat, text);
    if result.status == PromptStatus::Prepared {
        *hint = next;
    }
    result.status
}
```

For a live session, coalesce edits until the input grows in bytes. The planner checks the actual rendered tokens, live owner and new boundary before queuing more tokens. An edit within the prepared prefix or no advance can return `Ineligible`. Revoke an obsolete hint and start fresh if needed. The worker only evaluates the new suffix. The committed history stays intact. A foreground request that interrupts an extension can reuse the last completed prefix if still authorized and matching. A successful update transfers ownership to the new hint. Revoking that hint discards the entire draft.

On the [16-token writing workload](../benches/results/embedded/latency/resident/growing/README.md), both models needed 23 new tokens per update. The first hint and each extension still take time. Start them during idle time and use a fresh `ready_by` deadline per update. If the message is already complete, submit it directly.

#### Shared checkpoints

With `prompt_hint()`, an empty conversation is fine. Use `explain_user_prefix` to check eligibility before scheduling the worker. Tokenization, available slots and final checkpoint size are checked during preparation. A small edit may leave the last whole batch unchanged and return `Resident`. Coalesce edits before starting more work.

The worker renders the message with an additional character to find a candidate boundary before the template closes the user message. Only tokens from the original input enter the native context. An extension must match the saved token prefix, execution configuration and owner, then advance by at least one whole batch. An edit inside that prefix cannot reuse the checkpoint. Revoke an obsolete hint and start a fresh one when appropriate. Neither step appends messages or generates a reply.

The original hint stays usable while the worker extends it. Both checkpoint buffers must fit in the cache during publication. A rejected update leaves the prior hint available unless it expired, was revoked or was consumed. A successful update replaces it. An old sibling cannot replace the new checkpoint. Revoking the previous hint after publication leaves the new one intact.

Submit immediately if the user is ready. A foreground turn can interrupt the worker and use the prior checkpoint when its actual tokens match. A retained live conversation can already take a faster exact continuation path. Check the real turn's `KvReuse` report for what happened.

- `hint.restored_tokens()` counts parent tokens restored by this worker, even if the update subsequently failed.
- `runtime.kv_cache_stats().prompt.extended` and `extended_tokens` count published extensions and their inherited tokens. Subtract `extended_tokens` from `prepared_tokens` to count the newly processed tokens in published checkpoints. This excludes failed attempts.
- `skipped_tokens` counts tokens reused by foreground turns. An unused hint that was revoked contributes to `discarded` and `unused_tokens`.

In the [growing message benchmark](../benches/results/embedded/latency/README.md#preparing-a-growing-input), extending an existing hint saved a median 94.7 ms of worker time on Qwen and 396.5 ms on Llama over restarting. The final checkpoint gave a similar wait after submission either way. If the input is already complete and the user is waiting, submit the turn directly.

### Decide whether a hint has time to finish

If an application can estimate when the input will be submitted, give the worker that deadline. Keep submission independent of the worker. The checkpoint example below requires a private cache and spare slot. For an authorized draft on an idle live conversation, replace `model.prompt_hint()` with `model.resident_prompt_hint()`.

```rust
use gen2::{Model, Session, model::ThinkingMode, planning::{PromptHint, PromptStatus}};
use std::time::Instant;

fn prepare_edit(
    model: &Model,
    chat: &Session,
    text: &str,
    submit_at: Instant,
) -> Option<PromptHint> {
    let hint = model.prompt_hint().reasoning(ThinkingMode::Off).ready_by(submit_at);
    let report = hint.prepare_user_prefix(chat, text);
    if let Some(plan) = hint.plan() {
        eprintln!("plan {plan:?}, measured work in µs {:?}", hint.measured_work_us());
    }
    (report.status == PromptStatus::Prepared).then_some(hint)
}
```

For shared checkpoints, the deadline also works with `prepare` for known history. Set a new deadline on each `hint.extend().ready_by(next_submit_at)`. Keep the previous hint if an extension fails. Untimed calls neither consult nor train this forecast.

The controller checks the clock between batches and before publication. A running native call can overrun the deadline. `DeadlineExceeded` means time ran out. An already expired request can return before dispatch. The optional plan appears only after setup, rendering and token checks. Its `Eligible` status still requires the final report to confirm publication.

- `PredictedLate` skips the checkpoint copy or live context rewind and all prompt batches if both recent 30-attempt windows have a p95 more than 10% above the time left.
- `PredictedBudget` applies to shared checkpoints when the largest measured checkpoint would exceed spare cache space. The parent stays charged. Gen2 checks actual bytes on publication.
- `measured_work_us()` measures time from the decision through successful publication with an unchanged host profile. It excludes work before the decision and final cleanup. See the [worker measurements](../benches/results/embedded/latency/README.md#forecasting-the-time-left-for-input-preparation).

For a live session, `plan.rewind_tokens` gives the number of positions the worker would remove before evaluating the new prefix. A first draft and an edit can have the same input length and different rewind costs. The planner measures each rewind length separately. It never uses checkpoint timings for live work. A qualified resident plan reports zero checkpoint bytes. In the [live deadline test](../benches/results/embedded/latency/resident/deadline/README.md), two successive refusals left the next turn’s retained prefix and answer unchanged.

Gen2 keeps the last 60 admitted attempts for up to 32 combinations of resident model generation, execution settings, preparation method, host state and exact token counts. Shared checkpoint keys include cache scope. An incomplete attempt occupies a slot and prevents predictions until both windows contain successful measurements. Repeated short deadlines can prevent the planner from ever learning a forecast. The clock checks still apply. Skipped work contributes no samples. Timing history is local to the cache, contains no prompt text, expires with its retention policy and resets on clear or suspension. Without a configured snapshot policy, resident samples expire after one hour.

### Prepare a saved conversation on a worker

When a host expects a conversation to reopen, it can stage an existing disk snapshot. Configure a private namespace with `KvCachePolicy::memory(...).with_disk(...)` and load the same model. Reopen the logical history first. The handle captures the session ID without borrowing the conversation.

```rust
use gen2::planning::PrewarmStatus;

let hint = model.prewarm(&session);
if hint.explain().status == PrewarmStatus::Eligible {
    let report = hint.prepare();
    println!("{report:?}");
}
let reply = model.turn(&mut session).user("Continue").run()?;
drop(hint);
```

Keep the hint until the turn starts. If the host loses interest, call `hint.revoke()` or drop it. A second thread can withdraw an in-flight hint through an `Arc`. Revocation signals immediately. When a restore owns the cache lock, reclamation waits for a subsequent sweep or statistics read. A read checks for interruption between 256 KiB chunks, before expanding a compressed snapshot and before publication. A blocking filesystem call or decompression already underway must return before that worker can stop.

`explain()` reads cache and host state without opening a file. It reports available bytes and the last successful read's size and elapsed time for this namespace, model and session. The specific file can still be absent, expired or too large. `prepare()` runs synchronously and rechecks admission. A runtime allows one speculative snapshot from spare cache space. A foreground allocation can evict it. Pause, power saving, thermal or pressure signals that suspend background work invalidate the prepared copy. Clearing or disabling the cache also invalidates older hints.

`Prepared` means validated snapshot bytes are available in memory. The next eligible turn still checks the transcript, execution settings and token prefix, and may rebuild. Use the execution report for the actual count. A hint neither starts generation nor loads weights. It cannot compute a missing prefix.

If a foreground turn looks up the same snapshot while the worker is reading, Gen2 revokes the read. A new save for that conversation also revokes it. A different conversation can restore independently. The worker keeps its memory charge until it releases its buffers. The foreground lookup proceeds against the remaining budget. It may read a second copy or rebuild from history.

Inspect `runtime.kv_cache_stats().prewarm` to see whether preparing snapshots is worth the work. These counters accumulate over the runtime's lifetime.

| Counter | What it counts |
| --- | --- |
| `started` | Reads admitted to the single worker slot. A busy or disabled refusal occupies no slot. |
| `aborted` | Admitted attempts that ended before publication, including revoked, missing and invalid reads. |
| `prepared` | Snapshots published to the cache. |
| `offered` | Published snapshots passed to the backend. Check `ExecutionReport::kv_reuse` for actual reuse. |
| `discarded` | Published snapshots removed before the backend saw them. |
| `read_bytes` | Completed input chunks from finished attempts, measured before decompression. |
| `unused_bytes` | Bytes from aborted reads and discarded snapshots. Backend rejections are excluded. |

Compare counter differences before and after a workload, once the workers have finished and any remaining hints have been consumed or revoked. For example, a high fraction of unused bytes can indicate that the host starts work too early.

### Choose a reconstruction path

Use `hint.plan_resume(costs, lead_us)` to compare cold prefill, on-demand restore and preparing the disk snapshot early. Supply microsecond measurements for the same prefix length, model, settings and device. Compare cold prefill to restore from memory over the same interval. Keep the file read, validation and decompression separate. Common suffix and generation costs cancel when comparing the two paths.

```rust
use gen2::planning::ResumeCosts;

let costs = ResumeCosts {
    cold_prefill_us: measured_cold,
    restore_us: measured_restore_from_memory,
    prepare_us: None,
};
let hint = model.prewarm(&session);
let preview = hint.plan_resume(costs, lead_us);
println!("{preview:?}");
let preparation = hint.prepare_if_faster(costs, lead_us);
let reply = model.turn(&mut session).user("Continue").resume_costs(costs).run()?;
drop(hint);
if let Some(report) = reply.execution_report() {
    println!("{:?} -> {:?}", runtime.resume_plan(report.request_id), report.kv_reuse);
}
```

Run preparation on a worker. Pass the remaining lead time when the worker starts. A known disk snapshot needs room for the full read and enough time to finish before the request. A successful read replaces the optional host estimate for that snapshot. The runtime retains up to 512 scoped size and timing observations in memory, separate from snapshot payload bytes. A save replaces the previous measurement. Trimming disk entries can discard observations. A fresh runtime has none. `Probe` leaves the lookup to the foreground turn. The explicit `prepare()` method can still stage a file whose cost is unknown.

The preview reserves nothing. `prepare_if_faster` rechecks the decision and returns `None` when it skips work. A report describes the actual attempt. The controller rechecks a turn with `resume_costs` under the cache lock when rebuilding. A foreground restore can reclaim idle entries. If the known read peak still exceeds the limit, the turn skips the read. Ties favor cold prefill. Omit `resume_costs` to keep the existing restore behavior. Live appends and verified shared prompts remain independent. Enable execution history to inspect the dispatch decision with `Runtime::resume_plan`.

### Budget for saving a conversation

The llama.cpp backend asks for the native state size and adds 32 bytes for the sampled token digest. Let that sum be `n`. For automatic continuation snapshots the cache checks the following temporary byte requirement before it asks the backend to copy anything.

| Payload | Capture budget |
| --- | ---: |
| Unix, at least 1 MiB | `n + 65_536` |
| Smaller payloads and other platforms | `2 × n + 65_536` |

The 64 KiB allowance bounds the frame header. For large Unix captures, the native writer fills a private anonymous mapping directly. Gen2 places the header immediately before the written bytes. The last owner releases the mapping. An allocation failure skips the automatic save. The heap path holds the native payload and a framed copy.

After capture the cache counts the serialized length. `memory_bytes` describes cached data and staged reads. It excludes page rounding and unused virtual address space. The runtime still reserves the full configured cache capacity. [Compression](#compress-cold-snapshots) has a separate scratch check after a successful replacement releases the previous entry. The file format, restore checks and prompt hint budgets are unchanged.

### Compress cold snapshots

Enable the optional `snapshot-compression` feature and use `KvCachePolicy::with_disk(...).with_compression(costs)`. Supply `gen2::advanced::runtime::KvCompression` from measurements on the target device. Use combined encode and decode time in microseconds per uncompressed MiB, combined read and write time in the same units and the estimated percentage of bytes saved. Gen2 skips encoding unless the expected I/O savings exceed the codec time. It also checks the actual compressed length before writing.

The cache budget covers the uncompressed snapshot, encoded buffer and LZ4 dictionary. Restore admits both buffers together before decoding, checks the resulting length and verifies the ordinary snapshot checksums. A shortage of decode scratch leaves the file available for a later attempt. A smaller disk quota can evict it. A corrupt snapshot falls back to history. Keep sensitive snapshots in a private directory. Compression provides no confidentiality.

Use `costs.explain(original_bytes, available_scratch_bytes)` to check a candidate before encoding. Both sizes are in bytes. Subtract the original, other entries and any in-flight disk read from the cache allowance before passing the remaining scratch budget. Gen2 repeats this check under the cache lock. The combined cache allowance already participates in the runtime admission ledger.

The latest disk save decision appears in `runtime.kv_cache_stats().last_compression`. It includes the input size, available scratch, the upper bound for the output buffer and dictionary, and the encoded length and time when attempted. A representation choice alone cannot confirm a successful write. Check storage misses and `compressed_bytes_saved` too.

| Decision | Meaning |
| --- | --- |
| `UnsupportedSize` | The source is empty or exceeds the block size limit. |
| `PredictedCost` | The estimate is invalid or the expected savings do not cover the codec. |
| `InsufficientMemory` | Encoding would exceed available scratch. |
| `TryEncoding` | The preview has enough memory and predicted savings to try. |
| `EncodingFailed` | Allocation or encoding failed. Gen2 keeps the original. |
| `KeepOriginal` | The actual length failed the savings check after encoding. |
| `UseCompressed` | The encoded length passed both checks. |

For a specific turn, enable recording and inspect `response.execution_report().and_then(|r| r.kv_reuse)`. A cold fallback can report `Miss(Budget)`, `Miss(Expired)`, `Miss(Corrupt)` or `Miss(Storage)`. An absent entry starts cold. Successful shared prompt reuse reports the actual prefix length even if the disk lookup missed.

### Authorize a single fallback

`request.load()` commits only the selected configuration. To handle a lost admission race, pass a policy to the frozen request. A policy only acts during model loading. It cannot replay partial output, issue tools or change a running conversation.

```rust
use gen2::planning::{Degradation, DegradationPolicy, Request};
use std::time::{Duration, Instant};

fn load(request: &Request) -> gen2::Result<gen2::Model> {
    let policy = DegradationPolicy::new([
        Degradation::DisableSpeculation,
        Degradation::SmallerModel,
    ]).start_before(Instant::now() + Duration::from_secs(2));
    let report = request.load_with_policy(&policy);
    for attempt in report.attempts {
        eprintln!("{} {:?} {:?}", attempt.attempt, attempt.action, attempt.status);
    }
    report.result
}
```

A fresh preview already considers every approved model. Recovery can follow a failed admission at commit or a typed backend allocation failure. It rechecks requirements and starts at most one more load. Explicit model pins prevent a smaller-model substitution. The `start_before` deadline applies to the start of both attempts. A native load that has started may finish after the deadline.

Read `report.attempts` to distinguish admission from allocation failures. A refused memory charge produces `LoadStatus::Denied`. A backend that explicitly reports an out-of-memory error produces `LoadStatus::AllocationFailed`. An ambiguous llama.cpp load failure produces `LoadStatus::Failed` and stops recovery. Gen2 never infers an allocation failure from the message text.

Pass an `Arc<AtomicBool>` to `cancel_when` and set it to true to cancel the whole invocation, including its retry. Use a fresh flag for the next invocation. The loader waits for native work to return. If it observes cancellation before publishing the model, it discards new weights or unloads the handle it just restored. An existing resident handle stays available to other callers. The report retains completed releases and returns `Error::LoadCancelled`. Setting the flag after publication leaves the returned handle intact.

`context(n)` fixes the context. To allow a smaller window, use `context_window(preferred, full_prompt_tokens, reserved_output_tokens)` and include `Degradation::ReduceContext` in the policy. For example, `context_window(8192, 1536, 512).context_at_least(4096)` permits 4096 tokens after a memory refusal. Both counts must be positive. Supply safe upper bounds across all eligible tokenizers, including the template, tools, reasoning and control tokens. The planner cannot infer these from a load request. It never trims the conversation. Use `request.recovery_plan(&policy)` to inspect a smaller window after the initial preview refused admission. The preview makes no reservation.

### Make room without changing the model

Use `Degradation::SuspendSnapshots` to let a planned load release the runtime's scoped KV reservation. This is an explicit permission affecting all models in this runtime. For example, the following policy tries to preserve both the selected weights and the full context by releasing idle snapshots first.

```rust
use gen2::planning::{Degradation, DegradationPolicy, Request};

fn load(request: &Request) -> gen2::Result<gen2::Model> {
    let policy = DegradationPolicy::new([
        Degradation::SuspendSnapshots,
        Degradation::EvictIdle,
    ]);
    let report = request.load_with_policy(&policy);
    for attempt in &report.attempts {
        if let Some(release) = attempt.snapshot_release {
            eprintln!("Released {} MiB of snapshot capacity", release.charge_mb);
        }
    }
    report.result
}
```

The first action that can make the load fit gets the single retry. Gen2 never combines these actions in one retry. Only a managed quota refusal can authorize suspension. EXPLAIN shows the proposed `snapshot_release` on the candidate. The attempt's own `snapshot_release` records what actually happened. If another operation frees the needed capacity, the cache stays active. Clearing the cache invalidates a prior release proposal. If the load fails after suspension, the cache stays suspended until [readmission](#release-snapshot-memory-under-pressure).

Use `Degradation::EvictIdle` to let the planner unload **other idle local text and image models**. This is a runtime-wide permission. Omit it if the host wants to keep all idle weights resident. Order it before `ReduceContext` to prefer the original window. The first viable action gets the single retry.

```rust
use gen2::planning::{Degradation, DegradationPolicy};

let policy = DegradationPolicy::new([Degradation::EvictIdle]);
let request = runtime.load_with(&path).context(4096).memory_budget_mb(3072);
if let Some(plan) = request.recovery_plan(&policy)? {
    println!("{}", plan.explanation());
    let report = runtime.load_plan_report(&plan);
    println!("{report}");
    let model = report.result?;
}
```

This example handles an initial admission refusal. If the primary plan fits, `recovery_plan` returns `None`. To handle both the initial decision and a later admission race automatically, use `request.load_with_policy(&policy)`. That method computes a fresh alternative when it needs one. To commit only the recovery preview you inspected, pass that plan to `runtime.load_plan_report`.

Eviction applies when the managed quota is the only failing check. Gen2 keeps the selected model and considers the least recently used idle models first. EXPLAIN shows the proposed `idle_releases` and the admission snapshot **after those projected releases**. Preview does not unload anything. A ledger charge cannot be used as a prediction of how much process memory the OS will release.

At commit, Gen2 rechecks the files, budget, pressure and proposed models. It may release fewer models if space has become available. It cannot substitute a different victim or silently shrink the context. Each unload keeps its charge until teardown completes. Before another unload, Gen2 checks live admission and the original cancellation flag and start deadline. If cancellation or failure stops the operation, already completed unloads stay in effect. An evicted handle can restore on its next use if it fits.

### Inspect a load that never reached generation

`load_with_policy` and `load_plan_report` return a versioned `LoadReport` even with execution history disabled. Use `report.result` for the model or the original error. Print the report or serialize it with `serde_json::to_string(&report)` before moving the result. The display and JSON expose the failure code and exclude the raw error and model handle. Catalog IDs must still be safe to log. Unrecognized quantization filters appear as `unknown` and cannot match a candidate.

Each report has a runtime-local load ID. Join `attempts` to `commits` by the one-based attempt number. An expired deadline can stop work before any attempt. Preview denials and failures before the final admission check have no commit. Each attempt records completed unloads in `released`, including partial cleanup during cancellation. A successful load with execution history enabled carries the same ID and measurements into `explain_analyze`. Reading either report performs no new work.

## Register an ordinary model and a draft pair

Build with `llama-dflash2` to run an approved DFlash2 pair. Register the ordinary model separately so the planner can choose it under pressure, for an exact-context request or for a short response. An automatic catalog entry uses only its own draft. An explicit `load_with` retains the runtime’s configured draft unless the request sets `Speculation::Off`.

```rust
use gen2::planning::Candidate;

let ordinary = Candidate::verified_local("ordinary", &target, target_sha256)?;
let pair = Candidate::verified_local("paired", &target, target_sha256)?
    .verified_dflash2(&draft, 5, draft_sha256)?;
let request = runtime.auto()
    .candidates([ordinary.costs(ordinary_costs), pair.costs(pair_costs)])
    .context(2048)
    .expected_output_tokens(estimated_length);
let decision = request.explain()?;
```

Use trusted SHA-256 values for both files. Keep the files immutable after registration. A verified digest establishes file identity. Qualify compatibility, task quality and timing separately. Include setup in the first-visible cost once. The draft consumes memory for weights, contexts and working buffers whenever loaded, even if a later turn skips speculative pulls.

### Choose whether to draft on a loaded pair

Use separate measurements for greedy calls on the same loaded pair with and without speculative pulls. Disabling pulls still leaves the draft allocated and can incur feature extraction. Measure that path directly. Supplying a profile opts one turn into the comparison. Other turns keep the backend’s configured behavior.

```rust
use gen2::planning::DraftCosts;

let turn = model.turn(&mut session).user(prompt).greedy().max_tokens(128)
    .draft_costs(DraftCosts {
        ordinary: pulls_off,
        drafted: pulls_on,
        expected_output_tokens: estimated_length,
        first_visible_target: None,
    });
let preview = turn.explain_draft();
let id = turn.request_id();
let reply = turn.run()?;
let dispatched = id.and_then(|id| runtime.draft_plan(id));
let proposals = reply.stats.execution().spec_drafted;
```

The output cap bounds the forecast. The planner counts the first visible delivery once. When one path misses the first-visible target by less, it wins even in power-saving mode. Otherwise Gen2 prefers the faster completion or, in power-saving mode, lower measured energy for the same task. A tie, an unknown output length or a missing required measurement keeps proposals off. The host must qualify the model pair and the workload.

The planner resolves temperature and output limits from the turn and runtime defaults. It checks host signals at dispatch and can disable proposals again as the controller dequeues the request. Pressure, serious thermal load, a paused or background host, sampling, media, offered tools, grammar, exact context and explicit resume costs can disable proposals. A draft-loaded handle can still refuse an incompatible turn. Choose the ordinary model up front when you need exact context or snapshots. Enable execution history to retrieve the dispatch decision. Inspect `spec_drafted` and `spec_accepted` to see how many proposals actually ran and were accepted.

### Qualify a fixed-length workload on a resident pair

If you already run matched evaluations, Gen2 can use the measurements from those turns. Enable `execution_history` with space for both reports and any intervening requests. Keep one `DraftCalibration` per model handle, workload and power mode. The profile holds at most 60 pairs in memory. It never generates a trial or saves data to disk.

Run the same prompt on fresh sessions with identical settings, alternating which arm goes first. Request one evaluation turn with `draft_trial(Speculation::Off)` and one with `draft_trial(Speculation::DFlash2)`. Each trial goes through the planner. Check the final choice because host pressure can still disable proposals. Wait for both controller slots to be released. The host checks output equivalence, task quality and memory use. Record each pair once, in request order, before either report expires.

```rust
use gen2::planning::DraftCalibration;
use std::time::Duration;

let mut profile = DraftCalibration::new(&model, 64)?;
for trial in held_out_trials {
    profile.record_pair(
        trial.ordinary_id,
        trial.drafted_id,
        trial.accepted,
        trial.energy_microjoules, // Some([ordinary, drafted]) or None
    )?;
}
let evidence = profile.review();
let turn = model.turn(&mut session).user(prompt).greedy().max_tokens(64)
    .calibrated_draft(&profile, Some(Duration::from_millis(100)));
let decision = turn.explain_draft();
let reply = turn.run()?;
```

This comparison covers visible text with one token per delivery. Both arms must actually produce the specified length, with matching prompt token counts and KV reuse. Keep the same workload when applying the result. Gen2 cannot verify prompt identity or task success from content-free reports. Rejecting a fresh matched pair clears the evidence. Use `reset()` when the workload changes.

Each window of 30 pairs must include accepted draft tokens. The same metric must improve by at least 10% in both windows, with the other no more than 5% worse. The metrics are p95 completion time and mean energy per task. Missing energy prevents promotion. Proposal and verification times already contribute to completion time.

`calibrated_draft` snapshots the review for one turn. A missing qualification, different model or power mode, required reload, changed cap, or drafted p95 time to first text above the target keeps proposals off. The planner still checks ordinary completion cost, power preference and host pressure. The last draft policy set on the turn wins. Inspect `DraftPlan.review` for the evidence behind the choice and `explain_analyze` for the work the backend performed. The [resident comparison test](../tests/dflash2_public.rs) shows how to collect a pair and inspect its block counters.

### Plan for replies that can stop early

Use `DraftCalibration::for_replies` for a task where the output length varies. Keep the same explicit maximum on the trials and the next turn. Follow the [paired trial procedure](#qualify-a-fixed-length-workload-on-a-resident-pair) with a separate profile for each task, prompt shape, reasoning setting and device. Include short replies as well as long ones.

```rust
use gen2::planning::DraftCalibration;
use std::time::Duration;

let mut profile = DraftCalibration::for_replies(&model, 128)?;
for pair in held_out_trials {
    profile.record_pair(
        pair.ordinary_id,
        pair.drafted_id,
        pair.accepted,
        pair.energy_microjoules,
    )?;
}
let turn = model.turn(&mut session).user(prompt).greedy().max_tokens(128)
    .calibrated_draft(&profile, Some(Duration::from_millis(100)));
let plan = turn.explain_draft();
let reply = turn.run()?;
```

Both arms must deliver text, agree on the stop reason and actual token count, and match the prompt length and KV reuse. A normal stop can finish below the cap. A length stop must reach the cap. Check the text, task success and memory use before accepting a pair. Include a rejection when the outputs differ. The profile cannot verify content.

The first visible clock includes time spent reasoning before the first text. Completion includes the wait for termination. These clocks also work when a single delivery contains multiple tokens. Gen2 uses the reported completion count to estimate length and leaves the linear per-token rate unset at zero.

After 30 pairs, `DraftPlan.output_tokens` estimates the lower median token count, and `review.reply_cap` preserves the limit. `review.completion_p95` gives ordinary and drafted p95 times in that order. The plan uses these measured durations only at the matching cap. A one-token median can coexist with a much slower p95. Changing the cap invalidates the forecast for that turn.

The same two 30-pair windows, energy checks, first-text target, step limit and host vetoes apply. Inspect `profile.evidence()` for each window's first-visible p95, completion p95 and energy totals. `profile.review()` also checks whether the draft contributed any accepted tokens in both windows. A qualified turn in balanced mode prefers the faster completion p95. In power-saving mode it compares mean energy. Missing evidence or a tie keeps drafting off.

A profile [reuses its forecast](../benches/results/embedded/draft-decisions/README.md) until you record another pair or reset it. Calling `review()` after recording the last pair computes that forecast before the next interactive request. Applying it still checks the model and live constraints. A turn already configured keeps its own snapshot.

### Bound the observed cost of a draft step

For a host that must return control frequently, use the longest recorded backend call as an additional condition. This example allows a 100 ms first-visible target and up to 16 ms for any measured decode step.

```rust
let turn = model.turn(&mut session).user(prompt).greedy().max_tokens(64)
    .calibrated_draft_with_step_limit(
        &profile,
        Some(Duration::from_millis(100)),
        Duration::from_millis(16),
    );
let plan = turn.explain_draft();
let reply = turn.run()?;
```

The planner checks `review.longest_drafted_pull` against `review.decode_step_limit`. Equality is allowed. If an otherwise qualified draft exceeds the limit, `DraftReason::DecodeStepLimit` keeps that turn on ordinary decoding. The loaded draft remains charged. An earlier refusal such as host pressure still takes precedence.

Each observation spans a complete backend call, including sampling and any verification or correction inside it. This can exceed the time inside a single draft block. The maximum rolls forward with the retained pairs. The turn freezes its evidence when configured. Calling `calibrated_draft` leaves the step check disabled.

This is a historical check. It excludes prompt processing, scheduling waits and delivery to the caller. Either path may exceed the budget on new inputs. Measure actual cancellation under contention.

## Estimate reply length for planning

For ordinary text where each delivery contains one token, `Calibration::expected_visible_tokens` returns the lower median length after at least 30 successful observations for the exact profile. A failed or cancelled observation cannot supply a length. Keep separate profiles for distinct tasks, devices, model variants and power settings. Hidden reasoning, multi-token deliveries and tools require separate measurements.

```rust
let mut request = runtime.auto().context_window(2048, 512, 64);
if let Some(tokens) = table.expected_visible_tokens(profile) {
    request = request.expected_output_tokens(tokens.min(64));
}
let decision = request.explain()?;
```

The reservation still covers up to 64 output tokens. The forecast changes how Gen2 ranks candidates with known costs. EXPLAIN shows the assumed length and each available completion estimate. A length observation alone cannot authorize a draft model or promote a calibrated variant. The [frozen reply forecasts](../tests/latency_forecast.rs) use this same estimator.

### Forecast a complete reply

For another turn with the same input profile, `reply_forecast` reports first text, time after first text and completion. It uses the most recent 60 attempts and requires at least 30 successful measurements. Each completion includes setup, queueing, the wait for first output, all remaining generation work and any measured validation. Failures and cancellations have separate counts.

`after_first_p50` and `after_first_p95` measure the remaining wait on each successful request through terminal delivery and validation. Even a one-token answer can have a measurable wait for the stream to close. Subtracting first-text p95 from completion p95 can combine times from different requests. The [writing replay](../benches/results/embedded/latency/resident/message/forecast/README.md#what-remains-after-first-text) shows the difference.

```rust
use gen2::planning::{Calibration, CalibrationKey};

fn show_timings(table: &Calibration, key: CalibrationKey) {
    if let Some(times) = table.reply_forecast(key) {
        println!("First text p95 {:?}, after first p95 {:?}, completion p95 {:?}, {} failures",
            times.first_visible_p95, times.after_first_p95, times.completion_p95, times.failures);
    }
}
```

Use `table.estimate(key).and_then(|e| e.expected_duration(tokens))` to extrapolate to a different length. That linear model multiplies the per-token cost by the number of intervals after first text. At one token it drops the wait for a natural stop. In the [digit experiment](../benches/results/embedded/latency/README.md#first-text-and-completion-for-one-token-replies), timing errors fell when estimates included this wait. Historical p95 is a ranking signal. In one Llama run only 14 of the next 34 correct replies finished by that time. Check task success separately. A forecast can exist for a model that fails half the examples.

If the model is already loaded, use `table.turn_forecast(key)` for the wait from dispatch. Gen2 removes setup from each observation before ranking first text and completion. This preserves the association between queueing, prompt work and decoding on the same request.

### Check two latency targets together

Call `deadline_report` to count requests that met both deadlines. Two p95 values can hide misses on different requests. For instance, 29 of 30 replies might start on time and 29 finish on time, while only 28 do both.

```rust
use gen2::planning::{Calibration, CalibrationKey};
use std::time::Duration;

fn check(table: &Calibration, key: CalibrationKey) {
    if let Some(r) = table.deadline_report(
        key, Duration::from_millis(10), Duration::from_millis(100),
    ) {
        println!("{} of {} successful turns met both deadlines from dispatch",
                 r.from_dispatch.both, r.successes);
        println!("{} ran over 100 ms after first text", r.after_first_over_budget);
    }
}
```

Both clocks include queueing. Use `with_setup` to charge recorded setup too. Account for background preparation separately if the profile excludes it. The targets are inclusive. Counts require at least 30 successes in the latest 60 attempts for this key. Failures and cancellations are separate counts and never earn hits. The query leaves the planner's selection unchanged.

In the [16-token writing replay](../benches/results/embedded/latency/resident/message/forecast/README.md#what-remains-after-first-text) both models met the first deadline on all 30 prepared turns. Qwen met both deadlines on every turn. Llama spent over 100 ms after first text on every turn. Faster prompt processing alone cannot close that gap.

### Measure replies with merged text or reasoning

A tokenizer can split a character across several tokens. A model can also spend time reasoning before it emits visible text. Use `trial.reply_turn(&mut session)?` for these workloads. Set an explicit positive output limit, finish the turn and [record the task verdict](#record-a-verified-trial). Keep reasoning settings, template and input family fixed in the workload label.

```rust
use gen2::planning::{Calibration, CalibrationTrial, ReplyForecast};

fn measured_wait(trial: &CalibrationTrial, table: &Calibration) -> Option<ReplyForecast> {
    table.turn_forecast(trial.recorded_key()?)
}
```

First text includes any wait for reasoning. A visible answer is required. A tool proposal, raw grammar or validated request cannot supply a successful observation here. The stored zero interval count means the token rate is unknown. Both `estimate` and `expected_visible_tokens` return `None` for this profile. The ordinary `turn` trial retains its one-token-per-delivery requirement.

Gen2 separates the actual output cap and prefill policy. A live append also needs [verified reuse](#forecast-a-live-conversation). For its next preview, pass `trial.key().for_reply(cap)` to `turn.retained_forecast` or `turn.prepared_message_forecast`. Gen2 adds the retained boundary to that key. After recording, use `recorded_key()` directly for either table forecast. An archive containing these observations uses version 3. The reader still accepts versions 1 and 2.

The [writing trials](../benches/results/embedded/latency/resident/writing/README.md) measure first text, backend work and completion on both paths. Compare the total including preparation when the application cannot start early.

## Evaluate the policy

[The embedded benchmark](../benches/results/embedded/README.md) records paired attempts. [The synthetic scorecard](../benches/fixtures/quality/v1.jsonl) separates qualification from held-out tasks. Run `python3 benches/quality.py run.json --baseline previous-score.json` to require review of changed answers. Each run supplies a `variant` with `sha256`, `template_sha256`, `quantization`, `backend`, `reasoning`, and `native_revision`. Supply one `answers` entry per case ID with a status and the completed value. Valid statuses are `completed`, `refused`, `invalid`, `cancelled` and `failed`. A completed null tool proposal means the model correctly abstained when no action was warranted.

`planning::Calibration` keeps bounded observations in memory. Hosts choose whether to persist the exported table. Compare only matched profiles on held-out inputs. A recommendation requires two windows of 30 successful observations with measured energy. In both windows, the same metric must improve by at least 10% and the other can increase by at most 5%. Gen2 compares p95 completion time and total energy over equal numbers of successful tasks. The displayed mean energy rounds up to whole microjoules. By default recommendations remain advisory.

Use an application check when scoring outcomes. In the [paired trial](../benches/results/embedded/README.md#check-a-structured-answer-on-the-same-phrases), four Qwen responses passed a string schema but failed the host’s exact-value check. Record those as failed tasks. Keep qualification, calibration and final evaluation cases separate.

For strict JSON, call `Measurement::validated_json(&analysis, task_accepted, setup_us, peak_bytes, energy_microjoules)`. It adds schema preparation to the supplied setup and records terminal validation separately. Include only setup outside the turn and preparation. Pass zero for a turn-only sample with a resident model. Use a separate workload scope for each schema, cache state and relevant configuration.

The helper records host or structural rejection as failure and cancellation separately. It returns no success sample for an unfinished check, a tool proposal, reasoning events or unequal text-event and completion-token counts. This timing model assumes one token per delivery. Equal totals alone cannot verify that assumption. For backends that split or batch tokens, measure delivery timing directly. The timing covers Gen2’s checks. Measure application rules, idle time before calling `finish` and async worker scheduling separately if they affect the time to a usable answer.

### Record a verified trial

Use `request.calibration_trial(scope)` when you want one clean observation from a real turn. Enable execution history and register a digest-verified local model. Give the request a task and expected output length. The planner checks eligibility and commits the selected load. It starts no background generation. The trial owns the handle. Choose `trial.turn(&mut session)?` for a conversation or `trial.generate(input)?` for an independent answer. Each trial issues exactly one request and accepts only that request’s report. Dropping the builder consumes the opportunity.

Try the [invoice example](../examples/validated_stream.rs) with the SHA-256 digest from your approved model manifest. The second argument enables trial collection. With just the path, the example still reports turn timing. The 13-token expectation comes from one Qwen fixture. Set your own expectation from prior observations.

```sh
cargo run --offline --locked --features validation --example validated_stream -- \
  "$PIO_TEST_MODEL" "$APPROVED_SHA256"
```

Use a new request for each trial. After consuming the response, call `trial.record(&mut table, accepted, energy_microjoules, peaks)?`. Pass the application's verdict even when JSON validation succeeded. Supply `None` for unmeasured energy and `MemoryPeaks::default()` for unmeasured memory. The example keeps its table in memory for this invocation only.

| Result | What to do |
| --- | --- |
| `Recorded(Measurement::Success(cost))` | Use `table.reply_forecast(trial.recorded_key().unwrap())` for the recorded profile. Setup includes the committed load and any measured schema preparation. The sample counts validation once. |
| `Recorded(Measurement::Failed)` or `Recorded(Measurement::Cancelled)` | The dispatched outcome counts toward reliability. It contributes no latency or energy observation. |
| `Pending` | Retain the trial and poll again with the same inputs after controller teardown or validation. |
| `Skipped(reason)` | The table is unchanged. Inspect the reason and use a fresh trial. |

Recording or skipping closes the trial. A pre-dispatch cancellation, missing history or disabled table cannot add an observation. A successful turn with a changed host observation, different residency, a restore or a measured scheduling wait cannot train this profile. For example, `TrialSkip::Consumer` identifies a full output queue. Subtracting such a wait from total time would still leave the first-token and decode split uncertain.

Use the conversation path for ordinary visible text and checked JSON with one token per delivery. Raw grammars, speculative pairs and tool proposals require other measurements. Label overrides, cache use and workload in the scope. A slow reader can still affect wall time without filling the queue. Host comparisons at planning, dispatch and recording cannot detect every transient change. For intentionally contended workloads, keep a separate profile and use the explicit measurement helpers above.

### Forecast a live conversation

Choose `trial.retained_turn` for a foreground text append to an existing conversation. Gen2 separates ordinary and prepared turns by the input the model actually processed. It checks the full rendered prompt length, retained prefix, native input count, output cap and prefill policy. A new context, restored snapshot or mismatched token count cannot train a successful live append.

Keep the previous `RetainedInput` for a comparable request. For example, an editor can keep one observation for immediate submissions and one for drafts whose preparation finished. These observations contain counts and a policy. They carry no text and confer no right to reuse state. The application still supplies a verified workload key for the model, task, sampling settings and operating conditions.

```rust
use gen2::{Session, model::ThinkingMode, planning::{
    Calibration, CalibrationTrial, RetainedInput, ReplyForecast,
}};

fn submit(
    trial: &mut CalibrationTrial,
    chat: &mut Session,
    text: &str,
    previous: Option<RetainedInput>,
    table: &Calibration,
) -> gen2::Result<(Option<ReplyForecast>, gen2::Response)> {
    let base = trial.key();
    let turn = trial.retained_turn(chat)?.user(text)
        .greedy().reasoning(ThinkingMode::Off).max_tokens(16);
    let forecast = previous.and_then(|input| turn.retained_forecast(table, base, input));
    Ok((forecast, turn.run()?))
}
```

Call `trial.record` as above. After release, obtain the observed input from `runtime.explain_analyze(id).and_then(|a| a.retained_input())`. Keep the profile for the actual result even when it differs from the prediction. A late edit or withdrawal can change the number of tokens reused. If the host withdraws its hint before dispatch, call `retained_forecast` again with the input from an ordinary append of the same shape. If the expected shape is unknown, leave the estimate absent. Failed and cancelled requests without an identifiable boundary have a separate key. `trial.recorded_key()` gives the exact key written to the table.

The forecast requires 30 successful observations of a matching shape. It includes the queue, input processing and generation from dispatch. The host already paid for the load and any draft preparation. No work is reserved and the preview does not tokenize the new text. See the [held-out writing comparison](../benches/results/embedded/latency/resident/forecast/README.md) for the cost of a stale prediction.

### Forecast from a complete message

For a completed resident message, pass the live hint to `Turn::prepared_message_forecast`. Gen2 gets the rendered length from the worker. The app can discard earlier token counts. Supply the original calibration key for this verified model and workload. Keep the hint alive through submission.

```rust
use gen2::{Model, Session, model::ThinkingMode, planning::{
    Calibration, CalibrationKey, PromptHint, ReplyForecast,
}};

pub fn submit_prepared(
    model: &Model,
    chat: &mut Session,
    text: &str,
    hint: &PromptHint,
    table: &Calibration,
    base: CalibrationKey,
) -> gen2::Result<(Option<ReplyForecast>, gen2::Response)> {
    let turn = model.turn(chat).user(text).greedy()
        .reasoning(ThinkingMode::Off).max_tokens(16);
    let preview = turn.prepared_message_forecast(table, base, hint);
    Ok((preview, turn.run()?))
}
```

The preview compares the model variant, session owner, conversation fingerprint and a digest of the single user message. It checks the output reserve and the existing calibration table. The digest stays on the hint and is used only for prediction. The backend still checks rendered tokens and the native context for reuse. The host supplies device, sampling and task labels and decides when to invalidate its stored measurements.

An unfinished task, revoked or consumed hint, edit, extra message, incompatible model or insufficient evidence returns `None`. Submit promptly even if no estimate is available. If the hint changes after a preview, [refresh the forecast on the stream](#refresh-the-forecast-during-a-live-turn). The [held-out comparison](../benches/results/embedded/latency/resident/message/forecast/README.md) scores both estimates on the same requests.

The preview checks the loaded model's verified fingerprint and context size. Switching weight files or KV precision can invalidate a forecast even when the rendered token count stays the same. The [variant test](../benches/results/embedded/generation/variants/README.md) exercises this check before submission and again when attaching a live observer.

### Refresh the forecast during a live turn

Use `stream_with_retained_forecast` when an edit or withdrawal can invalidate the preview. With execution history enabled, the controller publishes the retained and full prompt counts before it queues the first batch or starts sampling. Equal counts indicate a verified complete message with zero prompt tokens left to process. A withdrawn hint cannot use the forecast for that full match. The caller can look up a forecast without guessing those counts or blocking generation.

```rust
use gen2::{EventStream, Session, model::ThinkingMode, planning::{
    Calibration, CalibrationTrial, RetainedForecast,
}};

fn start<'s, 't>(
    trial: &'s mut CalibrationTrial,
    chat: &'s mut Session,
    text: &str,
    table: &'t Calibration,
) -> gen2::Result<(EventStream<'s>, Option<RetainedForecast<'t>>)> {
    let base = trial.key();
    trial.retained_turn(chat)?.user(text)
        .greedy().reasoning(ThinkingMode::Off).max_tokens(16)
        .stream_with_retained_forecast(table, base)
}
```

Consume the stream immediately. On a UI update, call `watch.as_ref().and_then(|w| w.get())` on the optional handle. The returned times run from dispatch and include time already spent. Cache the first estimate for this turn. Finish using the handle before recording a new sample into the same table.

The host still supplies a verified key for a comparable workload. An ineligible turn can run without a handle. A handle can stay empty if the backend starts cold or the request is cancelled before prefill. A published `boundary()` with no estimate can mean an edit produced a new input size with fewer than 30 matching observations. Keep streaming in all three cases. After release, inspect `ExecutionAnalysis::retained_boundary` for the observed counts and time. The [live comparison](../benches/results/embedded/latency/resident/forecast/live/README.md) measures both the application read and the actual inference time.

### Forecast independent generations

Use the key for the model that will answer. With a verified ordinary load, the schedule checks the artifact and execution settings, including KV precision and context size. A fully trained profile for a different variant returns `None`. This leaves the request runnable. The host still supplies the device, workload, length and residency information. For loads without a verified fingerprint the host must also ensure variant compatibility. A direct table lookup has no loaded model to check.

If a direct load already owns the weights, a successful verified load of the same configuration attaches the fingerprint to that shared model. This also works when the model needs restoring. Take a new schedule preview after the verified load. Earlier previews keep their original evidence.

Two requests can both have resident weights and cold KV, yet only one pays to create a native context. A verified generation records which path it took. The [paired forecast experiment](../benches/results/embedded/generation/README.md) shows how pooling the paths affected short-response estimates.

```rust
use gen2::model::ThinkingMode;
use gen2::planning::{GenerationContext, MemoryPeaks, TrialOutcome};

let mut trial = request.calibration_trial(scope)?;
let base = trial.key();
let reply = trial.generate("Name the capital of Japan in one word.")?
    .greedy()
    .reasoning(ThinkingMode::Off)
    .max_tokens(8);
let plan = reply.explain_blocking_schedule();
if let Some(forecast) = plan.generation_forecast(&table, base) {
    eprintln!("Expected {:?}   First text {:?}   Complete {:?}",
        plan.expected_context, forecast.first_visible_p50, forecast.completion_p50);
}
let answer = reply.run()?;
let accepted = answer.text().trim() == "Tokyo";
let outcome = trial.record(&mut table, accepted, None, MemoryPeaks::default())?;
if let TrialOutcome::Recorded(_) = outcome {
    let key = trial.recorded_key().unwrap();
    let observed = table.reply_forecast(key);
    let fresh = table.reply_forecast(base.for_generation_delivery(GenerationContext::Created, gen2::planning::Delivery::Complete));
    let reused = table.reply_forecast(base.for_generation_delivery(GenerationContext::Reused, gen2::planning::Delivery::Complete));
    eprintln!("Observed {observed:?}   Fresh {fresh:?}   Reused {reused:?}");
}
```

Handle `Pending` and `Skipped` as [above](#record-a-verified-trial). Always derive a generation key from the **base** key. `trial.key()` stays unchanged. `trial.recorded_key()` is available only after a write. It equals the base for an ordinary conversation that uses the runtime prefill default. An override that changes the dispatch policy selects a separate workload. Use the returned key for observations and `plan.generation_forecast(&table, base)` for a preview. For the default prefill policy, query `base.for_generation_delivery(context, delivery)`. The older `base.for_generation(context)` selects streaming. Collect fresh one-shot samples after upgrading. Older profiles lack a delivery label and cannot safely predict either path. Give the table room for each distinct profile, including cold and resident model loads. Each forecast needs 30 successful observations for that exact key.

For one-shot trials use ordinary visible text. `analysis.generation_context()` reports `Created`, `Reused` or `Unobserved` for an independent request. It returns `None` on a conversation or absent schedule. Use the final analysis after controller release. A successful cost needs an unambiguous native operation and cold KV. Ambiguous failures or cancellations can be counted separately under `Unobserved`. Grammar and validation measurements need the conversation path.

Enable `Runtime::builder().reuse_one_shot_contexts(true)` to preview allocation for eligible greedy text requests. When `context_policy` is `TryReuse`, `expected_context` reports `Reused` if the controller has published a cleared context for the current generation. Otherwise it reports `Created`. Other policies leave the field empty. Pass the matching trial’s base key to `generation_forecast`. The method returns `None` if the indicated profile lacks evidence. It never substitutes timing from the other path.

To diagnose a missing estimate, call `explain_generation_forecast` with the same table and base key. The returned snapshot has a text display and a versioned JSON representation. It omits the fingerprints. Reading it does not start a request or update the table.

```rust
use gen2::planning::{Calibration, CalibrationKey, ForecastMiss, SchedulePlan};

fn inspect(plan: &SchedulePlan, costs: &Calibration, key: CalibrationKey) {
    let detail = plan.explain_generation_forecast(costs, key);
    println!("{detail}");
    if let Err(ForecastMiss::InsufficientEvidence { successes, required }) = detail.outcome {
        println!("{successes} of {required} matching successes");
    }
}
```

`verified_load` says whether the schedule carries the loaded model's fingerprint. `VariantMismatch` can mean the key describes a different model, offload or KV precision. `ContextMismatch` concerns the configured window. `ResidencyMismatch` means a cold key cannot describe reuse of a cleared allocation. `PowerMismatch` means the host reported a different power mode. `NoContextPlan`, `CheckedJson`, `PromptLookup` and `MeasuredPrefill` identify schedules outside this comparison. The request can run in all of these cases.

A preview reserves nothing. Another caller can take the spare and a host signal can revoke it. Dispatch samples availability again. Compare the dispatched schedule in `explain_analyze` with `generation_context()` after release. The trial trains on the observed operation. Keep both estimates for decisions where a miss is costly. The runtime does not promote a placement from a predicted hit. Keep the same device, model, workload and effective sampling and batching settings when comparing these estimates.

### Forecast a naturally stopping one-shot reply

If an independent request can end early or deliver several tokens together, measure the elapsed time to the finished answer. Enable `reuse_one_shot_contexts(true)` and execution history on the runtime. Start a [verified trial](#record-a-verified-trial) with a task and expected length. Use a workload label that identifies the prompt family, decoding settings and acceptance check.

```rust
use gen2::{Response, model::ThinkingMode,
           planning::{Calibration, CalibrationTrial, GenerationForecast}};

fn independent_reply(
    trial: &mut CalibrationTrial,
    table: &Calibration,
    input: &str,
) -> gen2::Result<(GenerationForecast, Response)> {
    let base = trial.key();
    let reply = trial.generate_reply(input)?
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(32);
    let forecast = reply.explain_for(gen2::planning::Delivery::Complete)
        .forecast(table, base);
    Ok((forecast, reply.run()?))
}
```

After checking the answer, call `trial.record` and handle `Pending` and `Skipped` as for other verified trials. For normal traffic, use `model.generate(input)` with the same options and call `explain_for(Delivery::Complete).forecast(table, base)` with the base key from the matching verified request. A forecast includes the sampled load commit and queue time. For dispatch-only timing, use `table.turn_forecast` with the recorded key.

- `max_tokens` is the explicit cap. Missing or zero limits give `OutputLimit`. Changing the cap requires separate observations. Successful whole replies never supply a token rate.
- The forecast uses the schedule's expected context. Eligible greedy text with `TryReuse` can predict either creation or reuse. Without that prediction, the default runtime reports `NoContextPlan`. The reply can still run.
- Recording follows the actual allocation. If pressure withdraws the spare between preview and dispatch, the earlier preview stays unchanged and the new sample goes to the creation profile. Both paths evaluate the full prompt with cold KV.
- Each profile needs 30 successes. Use `trial.recorded_key()` to include the observed allocation, prefill override and cap. Keep training separate from the requests used to evaluate forecasts.

The [CPU and Metal comparison](../benches/results/embedded/energy/replies/independent/README.md) includes both fast completions and prediction misses after a change in answer lengths.

### Predict completion from input size

For a workload such as copying or editing, the length of the input can help predict the time to a complete answer. Start with the [one-shot setup](#forecast-a-naturally-stopping-one-shot-reply). Keep the task, output limit, settings and acceptance rule consistent. Collect a new trial for each independent request.

```rust
use gen2::{Response, model::ThinkingMode,
           planning::{Calibration, CalibrationTrial}};
use std::time::Duration;

fn predict(
    trial: &mut CalibrationTrial,
    table: &Calibration,
    input: &str,
) -> gen2::Result<(Option<Duration>, Response)> {
    let base = trial.key();
    let generation = trial.generate_reply_with_input_size(input)?
        .max_tokens(32)
        .greedy()
        .reasoning(ThinkingMode::Off);
    let preview = generation.explain_for(gen2::planning::Delivery::Complete)
        .forecast(table, base);
    if let Some(size) = preview.size_estimate {
        eprintln!("Used size {}   Forward error in basis points {:?}",
                  size.applied, size.forward_error_bps);
    }
    Ok((preview.estimated_completion(), generation.run()?))
}
```

After the reply, record the task verdict through `trial.record` as in [verified trials](#record-a-verified-trial). To make a prediction without collecting a new measurement, call `explain_for(Delivery::Complete).forecast(table, base)` on an ordinary `model.generate(input)` with the same options and matching base key.

The opt-in trial records the size of the user text rounded up to the next 16-byte range. It excludes system text and template overhead. Empty inputs or schedules without an expected allocation contribute no size. Use a single text part. Keep other input types and decoding configurations in separate workloads. A size can reveal something about the input. Keep the table local and obtain consent before persisting it. Ordinary trials omit this field.

Gen2 keeps the observed p50 and p95 unchanged. For a point prediction, `estimated_completion()` returns the following.

- Without a forecast, it returns `None`. The caller can still generate an answer.
- With a forecast, it starts with the measured completion median including load commit and queue time.
- A size estimate can replace that median only for a matching profile whose last 60 records are successful replies with sizes. A failure, cancellation or older record without a size disables the adjustment until it leaves the history.

Gen2 uses the smallest neighborhood with at least ten measurements. It tries the same size range, then includes both adjacent ranges. It takes the lower median of all matching times. If the neighborhood is too sparse it keeps the ordinary estimate.

Gen2 evaluates the two most recent groups of 30 separately. Within each group it predicts every observation from the other 29. Median absolute percentage error must improve by at least 10% relative to the ordinary median in both groups. The older group must also predict all 30 newer observations with median error below 15%. This last check can catch a change in device load between groups. A later change can still make either estimate inaccurate.

Inspect `size_estimate` for the candidate time, number of matching measurements, errors in basis points and whether the adjustment was applied. One hundred basis points is one percent. When the older group cannot cover every newer request, `forward_error_bps` is absent and the adjustment is declined. This is timing advice only. It cannot select a model, change the token budget or trigger generation. Compare [sentence copying](../benches/results/embedded/energy/replies/independent/size/README.md) with [title writing](../benches/results/embedded/energy/replies/independent/titles/README.md). On titles, size increased prediction error in two of eight profiles. Check it against the ordinary median on unseen inputs from your application.

### Bind a comparison to approved files

Register both models with `Candidate::verified_local` or `verified_hub`. Use `verified_dflash2` for each paired draft. Give both candidates task scores from a separate qualification set. Use the same scope for collection and comparison.

```rust
use gen2::planning::{CalibrationScope, Task};

let scope = CalibrationScope {
    device: "M4 Pro, macOS 26.3, driver A, application build 42",
    workload: "short replies v3, fresh sessions, greedy, thinking off",
};
let request = runtime.auto()
    .task(Task::Assistant)
    .min_quality(85)
    .context(2048)
    .expected_output_tokens(24);

let control = request.calibration_key(scope, "control")?;
let trial = request.calibration_key(scope, "trial")?;
let recommendation = table.compare(control, trial);
let planned = request.calibrate_verified_pair(&table, scope, "control", "trial")?;
let decision = planned.explain()?;
```

`calibration_key` uses the EXPLAIN snapshot. Gen2 includes the native revision, target and draft digests, draft width, placement, KV and batch settings, concurrency, context, residency, expected length, power mode and runtime sampling defaults. Catalog aliases with identical bytes and settings can share evidence. A replacement file under the same ID gets a different profile. An unverified file, missing task or length, empty scope label or conflicting host power signal returns an error.

Verified profiles distinguish builds with `llama-grammar-lookahead` and `llama-direct-greedy`. Gen2 includes both flags in the environment used to compare candidates and in the variant checked by the loaded model. The planner makes this distinction even when a particular turn uses neither shortcut. The workload still includes the runtime prefill policy and effective built-in prompt setting.

**Recollect verified timings after upgrading.** Older tables remain readable, but their keys cannot identify the decoder. A fresh verified request will miss those entries. An eligible one-shot forecast on a verified model reports `VariantMismatch` for an old key with the same context size. Raw table lookups by the original key still work. This change leaves KV snapshots alone.

The host supplies non-sensitive labels for information outside the plan. Update them for changes to the OS, driver, application and runtime builds, system prompt version, cache regime, workload, per-turn overrides and validation. Use a fresh request for each observation. Check the actual load commit and turn before recording a sample. If admission races with eviction or another load, discard a sample whose residency differs from the preview. Count setup once for the invocation that incurred it. Later turns on the same handle share its load trace.

`compare` gives advice. Call `calibrate_verified_pair` last to opt into ranking with matched evidence. The planner checks the static winner, two eligible variants, quality floor, context, length, residency and power. EXPLAIN shows the comparison and evidence counts. Changing the request drops the comparison. Neither call generates text. Hosts that manage their own fingerprints can still call `calibrate_pair` directly.

Use `Calibration::compare_placement` to preview evidence when one variant is resident and the other requires a load. `calibrate_verified_pair` checks the actual residency of each configuration independently when evaluating the request. Each cold observation in a mixed comparison must include a nonzero setup interval. Use verified trials to include the load commit. For manually recorded observations the host is responsible for timing the load accurately. The normal quality, timing, energy, memory and two-window checks still apply. A measured overrun can exclude a matching configuration even when the other cannot be compared.

The lower-level `compare` and `calibrate_pair` calls still require both profiles to have the same residency. A review of `KeepControl` leaves the catalog policy in effect. It can occur even if the alternative is faster, for example when its process energy exceeds the allowed increase.

### Choose a model from complete replies

When two models take different numbers of tokens to do the same job, compare their time to a finished answer. For each model, use `CalibrationTrial::reply_turn` with a fresh session, the same workload label, output limit and settings. Record whether each answer passed the task check, along with measured energy. Keep the same expected length on the trial and the request. It identifies the workload. Gen2 never multiplies it by a token rate for these replies.

The following request assumes two verified catalog entries with task scores. Use the catalog's ordinary winner as the control. Set the same limit on the turn that you used during calibration.

```rust
use gen2::{Runtime, Session, model::ThinkingMode};
use gen2::planning::{Calibration, CalibrationScope, Task};
use std::time::Duration;

fn answer(
    runtime: &Runtime,
    table: &Calibration,
    scope: CalibrationScope<'_>,
    input: &str,
) -> gen2::Result<gen2::Response> {
    let cap = 32;
    let request = runtime.auto()
        .task(Task::Assistant)
        .context(2048)
        .min_quality(90)
        .expected_output_tokens(12)
        .completion_target(Duration::from_millis(100))
        .calibrate_verified_replies(table, scope, "control", "trial", cap)?;
    let model = request.load()?;
    model.turn(&mut Session::new())
        .user(input)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(cap)
        .run()
}
```

The [two-window gate](#evaluate-the-policy) still applies. When the comparison qualifies, `RankByReply` reports the output limit, successful trials per model, first-text and completion p95 over all 60 observations, and total energy. A first-text target takes precedence over a completion target. Power saving compares energy over equal numbers of replies. A score below the application floor or a measured memory overrun can still exclude a model.

Changing the cap requires fresh evidence. A retained conversation, a prompt batch override, or a one-shot `Request::generate` uses a separate path. The loaded model can serve other turns, so keep the deployed settings and session state consistent with the workload you measured. See the [paired CPU check](../benches/results/embedded/energy/replies/README.md).

### Preview every eligible model for a complete reply

Use `review_verified_replies` when the app has an approved catalog and wants advice before a policy change. Set a task, a quality floor, expected visible length and the output cap used for the trials. This example assumes the runtime owns the catalog. Use the same device and workload scope as the measurements.

```rust
use gen2::{Runtime, planning::{Calibration, CalibrationScope, ReplyCatalogReview, Task}};
use std::time::Duration;

fn compare(
    runtime: &Runtime,
    table: &Calibration,
    scope: CalibrationScope<'_>,
) -> gen2::Result<ReplyCatalogReview> {
    runtime.auto()
        .task(Task::Assistant)
        .min_quality(90)
        .context(2048)
        .expected_output_tokens(12)
        .completion_target(Duration::from_millis(100))
        .review_verified_replies(table, scope, 32)
}
```

- `baseline` contains the frozen EXPLAIN, including rejected models. The static winner must have a verified identity. Run the review before attaching a pair.
- `comparisons` has one entry per eligible challenger. Each entry shows the two cost windows when available, the planner's verdict and the projected winner of that pair. An unverified challenger has an incompatible verdict. A missing observation for one model leaves other comparisons available.
- `suggested_challenger` identifies the highest ranked alternative that passed the two-window gate and beat the control. A first-text deadline takes precedence over completion. Quality breaks ties before balanced time or power-saving energy. Check measured memory refusals even when there is no suggestion.

The review loads no model and changes no dispatch settings. An applied comparison used measured costs inside that projection only. Test every option on held-out tasks before enabling any measured policy. The [three-configuration CPU comparison](../benches/results/embedded/energy/replies/catalog/README.md) illustrates why the median and p95 can favor different cache formats.

### Require an independent check before switching models

Use `plan_qualified_replies` for one fresh-session reply when you can supply trusted measurements for both the training workload and a separate workload on the same device. Keep separate policies for features with different acceptance criteria. The [CPU example](../benches/results/embedded/energy/replies/qualification/README.md) lets the faster model copy a sentence and keeps the static model for extracting a field.

```rust
use gen2::{Response, Runtime, Session, model::ThinkingMode,
           planning::{Calibration, CalibrationScope, Task}};
use std::time::Duration;

fn copy_sentence(
    runtime: &Runtime,
    table: &Calibration,
    training: CalibrationScope<'_>,
    holdout_workload: &str,
    sentence: &str,
) -> gen2::Result<Response> {
    let cap = 32;
    let plan = runtime.auto()
        .task(Task::Assistant)
        .min_quality(90)
        .context(2048)
        .gpu_layers(0)
        .expected_output_tokens(12)
        .completion_target(Duration::from_millis(100))
        .plan_qualified_replies(table, training, holdout_workload, cap)?;

    println!("{}", plan.explain_detailed());
    let model = runtime.load_plan_report(&plan).result?;
    model.turn(&mut Session::new())
        .user(format!("Repeat exactly this sentence and nothing else: {sentence}"))
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(cap)
        .run()
}
```

Use the same approved catalog and request settings as the calibration trials. Collect two windows of 30 completed, accepted tasks for each participating variant under each label. Record failures, cancellations, sampled memory and measured energy. Keep the table large enough for both workloads. A different label alone cannot establish independence. The host supplies distinct test inputs, verifies task success and decides when old profiles no longer apply.

1. Gen2 compares the eligible options with the frozen static winner. Only the training suggestion can advance. The holdout never chooses a replacement candidate.
2. On the holdout, that suggestion must pass the same cost and reliability checks and outrank the same control. A win binds the training pair and its estimates to the load plan. Missing or failed checks keep the original static plan. A measured memory violation for the control on either profile returns an error, even for a single model.
3. Inspect `plan.explain_detailed().reply_qualification` for the comparisons, holdout and outcome. A successful commit records the same decision in `LoadCommit`. With history enabled, retrieve it through `explain_analyze` on the reply. Commit still checks admission and artifact identity.

Planning runs no inference. It binds a model for this request. The caller must use the measured turn settings, a fresh session and the same cap, and still check each answer. Ordinary `plan`, `load` and `generate` calls keep their existing policy.

### Protect both deadlines when switching models

For a feature that streams text and also needs the complete answer quickly, set both targets on the same request before calling `review_verified_replies` or `plan_qualified_replies`.

```rust
let request = runtime.auto()
    .task(Task::Assistant)
    .min_quality(90)
    .context(2048)
    .expected_output_tokens(12)
    .first_visible_target(Duration::from_millis(80))
    .completion_target(Duration::from_millis(100));
let plan = request.plan_qualified_replies(table, training, holdout_workload, 32)?;
println!("{}", plan.explain_detailed());
```

Count a hit when **one reply** meets both limits, including setup and queue time. The completion clock includes any recorded validation. A reply exactly at a limit counts. If both models meet each limit on 24 of 30 calls, one could meet both on 24 calls while the other meets both on only 18. Compare the `both` counts in `ReplyComparison::deadline_windows` to see the difference.

Gen2 checks the same two 30-reply windows as the cost comparison, oldest first. A drop in either window excludes that challenger from the training suggestion. On the independent workload, a drop vetoes the switch and retains the static winner. Missing or unreliable measurements cannot qualify a switch. The `selected` field still shows which model won the projected pair. Use `deadline_regressed()` to check for a drop and the final plan to see what will load.

Equal counts pass this check, even when both models missed every deadline. Check absolute counts before promising a response time. The [CPU comparison](../benches/results/embedded/energy/replies/qualification/deadlines/README.md) illustrates that case. With one target or neither, existing cost and reliability checks still apply. Explicit pair comparisons retain their original ranking.

### Inspect a calibration decision

Call `explain_detailed` on the calibrated request to inspect the same frozen preview as `explain`. Each window shows the control and challenger in that order. Both windows must show `MeetsGain` for the same metric. An `ExceedsLimit` on either metric in either window vetoes promotion. `WithinLimit` means the cost stayed within tolerance but missed the required gain.

```rust
let detail = planned.explain_detailed()?;
println!("{detail}");
let load = planned.plan()?;
assert_eq!(load.calibration_evidence(), detail.calibration_evidence.as_deref());
```

The [mixed-residency replay](../benches/results/embedded/energy/mixed/README.md#when-both-states-have-verified-observations) shows a faster challenger that used too much process energy. The comparison uses exact totals across 30 successes per variant. JSON encodes each energy sum as a decimal string because a sum can exceed 64 bits. Completion p95 is in microseconds. Use `Calibration::placement_evidence` to inspect a pair offline.

A cost recommendation can still lose on the first-visible target, completion target or quality. Read `detail.plan.selected()` for the final choice. The windows are absent when the comparison is unavailable, incompatible or superseded by a memory limit. With execution history enabled, `explain_analyze` includes the frozen comparison on the corresponding load commit. No raw samples or profile fingerprints travel with it.


Set `first_visible_target` **before** attaching the comparison. Once the pair qualifies, `RankByFirstVisible` shows the requested time and each variant's p95 time to first text over the retained trials. Each trial includes setup and queue time once. A variant that misses the target ranks behind one that meets it. If both miss, the smaller miss wins. Equal misses and two on-time variants use the normal quality and cost ranking. Validation time affects completion only.

For a qualified pair in balanced mode, Gen2 breaks ties on latency targets and quality using the observed p95 through completion. This applies to every expected output length. Each observation counts setup, queueing, first text, remaining decode and terminal validation once. Qualification checks two 30-observation windows separately. Ranking pools the 60 observations from the same output bucket. Inspect `decision.ranked_completion_p95(id)` or, when the review is applied in balanced mode, its `p95_us` in JSON.

The bucket describes the expected workload. Individual outputs can vary in length. A change to `expected_output_tokens` requires a matching profile. For extrapolation to an arbitrary length, `Alternative::expected_duration` still combines median first text, average cost per remaining token and median validation. It can miss slow turns. Power saving compares energy after any latency targets and task quality. Without a qualified comparison the planner keeps the static cost model.

See the [warm placement comparison](../benches/results/embedded/energy/placement.md) for a measured example that includes catalog selection and execution.

For example, suppose the baseline reaches first text at 100 ms p95 and the alternative at 110 ms p95. The baseline wins at a 100 ms target even if the alternative usually finishes faster. At a 110 ms target both qualify on latency, so the planner can choose the faster reply at equal quality. Without matched evidence, the planner keeps the existing static estimates. A target guides selection and cannot guarantee a delivery deadline.

### Keep measured memory within the request budget

Use `Calibration::record_with_memory` for a successful task with known memory scope. Keep failures and cancellations in the same window using `record`. The table retains the highest managed charge and highest process footprint independently over each profile’s last 60 observations. Include the host workload and process baseline in the profile fingerprint. A busy host can raise either value.

`compare` evaluates timing, energy and task outcomes. An opt-in comparison also checks the recorded peaks against its current limits before ranking. Even one matching overrun can exclude either variant, including the only one that would otherwise fit. The managed total may equal the effective quota. The process footprint must stay below the process ceiling. EXPLAIN shows `MeasuredMemoryLimit` on each excluded candidate and `Recommendation::MemoryLimit` with the observations and limits. Gen2 still checks live admission separately. It never adds these absolute totals to a model’s charge.

For a warm, ordinary text trial, create a fresh accumulator after loading the model. Call `sample` at the boundaries you care about. It reads the ledger and the process’s current resident bytes or Windows working set. The reads happen at different instants. The ledger also reads registries and reservations separately. Concurrent changes can produce a total that never existed at a single instant. Isolate trials when a precise comparison matters. A missing live process reading leaves that maximum unchanged. The sampler has no background thread and may miss spikes between calls.

```rust
use gen2::planning::{Measurement, MemoryPeaks};

let mut peaks = MemoryPeaks::default();
peaks.sample(&runtime)?;
// Run the task here. Sample again at first delivery if streaming.
peaks.sample(&runtime)?;
match Measurement::visible_text(report, accepted, 0, 0, energy_microjoules) {
    Some(Measurement::Success(cost)) => table.record_with_memory(profile, cost, peaks)?,
    Some(outcome) => table.record(profile, outcome)?,
    None => {} // This report needs a different timing model.
}
```

`accepted` comes from the host’s task check. Use this conversion only when setup and validation add no time and each delivery represents one token. For cold loads or validation, record disjoint intervals in a `CostSample`. See the [runnable trial](../tests/latency_forecast.rs) for a complete example.

The legacy `CostSample::peak_bytes` field has no defined scope and cannot reject a model. The archive version follows the newest kind of observation still present. Version 1 stores legacy observations, version 2 adds scoped memory peaks, version 3 adds whole replies and version 4 adds opt-in user input sizes. Gen2 imports all four formats. Older runtimes may reject version 4. Use ordinary trials if an older reader needs the table. A request holds its original evidence until you reconfigure it or build another request.
