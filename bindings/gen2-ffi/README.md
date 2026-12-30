# Gen2 C ABI v1

Build in this directory. The default library uses llama.cpp. Set
`PIO_TEST_MODEL` to a local chat GGUF to exercise inference in both consumers.

```sh
cargo build --locked
PIO_TEST_MODEL=/path/to/chat.gguf tests/run.sh
```

To exercise rejection and handle ownership without a native model, run
`cargo build --locked --no-default-features --features external-api`
and then `tests/run.sh` without `PIO_TEST_MODEL`. Local open functions accept local paths only. Enable `external-api` for
[explicit hosted connections and one-shot fallback](../../docs/cloud.md).
The optional `GEN2_FEATURE_CLOUD` extension is available to Swift, Python and Node.

See [gen2.h](include/gen2.h) for status codes and thread rules.
Check `gen2_abi_version()` before opening a handle. Call
`gen2_v1_explain` before `gen2_v1_load` to inspect the frozen plan.
Close and reopen to refresh it. Use one handle per conversation. The
Rust session retains conversation history, including partial output
after cooperative cancellation. A bounded queue holds up to 16
events including a pending read. Poll until completion or close to discard
the queue and join the worker. Shutdown can wait for the backend.

A consumer on a background thread can call `gen2_v1_wait(handle, timeout_ms)`
after poll returns `GEN2_PENDING`. On `GEN2_OK`, retry poll to get the event
or worker error. A timeout returns `GEN2_PENDING`. Zero checks immediately.
Wait leaves the event available even after a short read. Cancellation and
close can proceed while the consumer sleeps. If you support older v1
libraries, check for the symbol at runtime or keep using poll alone.

After `gen2_v1_load` returns `GEN2_OK` or `GEN2_ERROR`, use
`gen2_v1_load_report` to inspect the [load report](../../docs/embedded-runtime.md#inspect-a-load-that-never-reached-generation).
Query its size with a null buffer and zero capacity, then read the JSON
into a buffer of that size. A failed load still records the refusal.
The report excludes the path and raw error. Treat `gen2_v1_error` as
private because it may include either.

Before load this call returns `GEN2_IDLE`. A new attempt replaces the
report. Repeated loads on a loaded handle and starting a turn leave it
unchanged. The load ID matches `load.id` in execution analysis. There
is one approved model per handle for the single-path API. Catalog handles can opt into the fallback policy below.

Call `gen2_v1_signals` with a complete host observation when lifecycle,
memory pressure, thermal state or power mode changes. Refresh it within
30 seconds while it remains current. Submit the latest state on resume.
Use `gen2_v1_cancel` to interrupt an active foreground turn. A pause signal
alone controls background admission.

After draining the last event, read `gen2_v1_report` for that turn's
execution report. It follows the same size query convention as
`gen2_v1_explain` and remains available until another turn starts or the
handle closes. The report excludes prompt and response text.

Use `gen2_v1_explain_analyze` after draining to inspect the same turn with
its planned load, final admission check, scheduling decisions and available
controller timings. The version 1 JSON embeds the original report under
`report`. A short read pins the serialized bytes until a successful copy,
a new turn or close. A fresh query after a complete read may include later
slot-release timings. Use a matching library and header. Older v1
libraries may lack `gen2_v1_open_catalog`, `gen2_v1_load_report` or
`gen2_v1_explain_analyze`.

The caller owns all output buffers. If allocation fails after a size
query, retry the read later or close. Fallible registry reservation and
worker creation report `GEN2_RESOURCE`. Rust allocator exhaustion and
native aborts remain process fatal.

## Share a loaded model

After a successful load, call `gen2_v1_new_session(handle)`. On `GEN2_OK`,
`value` holds a new handle ready for its first turn. Before load the
call returns `GEN2_IDLE`. Check for this optional symbol on older v1 libraries.

Each handle starts with empty history and owns its stream, cancellation,
preparation and latest turn report. You can create another session while a
turn is active. Close each handle once, in any order. Closing the original
leaves the others usable.

The handles share one runtime, frozen selection, loaded model and original
load report. Send host signals through any handle in that group. Pressure
and the resident memory budget apply to the group. A session handle reserves
no dedicated inference slot. The scheduler admits work when submitted.

## Choose a prompt processing policy

Set the optional top-level `prefill_policy` string in a local catalog.
The [execution planner](../../docs/embedded-runtime.md#favor-earlier-text-on-a-quiet-device)
uses it across sessions on this runtime. Omit it for the default.
Older libraries that lack the field reject the catalog at open.

| Value | Use |
| --- | --- |
| `responsive` | Default. Adapt prompt batches to the scheduler's step target. |
| `first_text` | Allow up to 64 tokens per adaptive batch on a quiet Metal device. A running batch can delay cancellation. CPU batch sizing stays unchanged. |
| `interruptible` | Ask for at most four tokens per adaptive batch when the user is likely to interrupt. This can delay first text. |
| `graph_checkpoints` | [Check for cancellation inside a Metal prompt batch](../../docs/embedded-runtime.md#stop-inside-a-metal-prompt-batch) on a quiet Mac. This adds synchronization. |

Read `schedule.prefill_policy` in `gen2_v1_explain_analyze` for the dispatch
decision. Power saving can change `FirstText` or `GraphCheckpoints` to
`Responsive`. For graph checkpoints, check `schedule.prefill_fallback`
at dispatch and `prefill.fallback` after release for a live veto. Check
`prefill.max_adaptive_tokens` after slot release for actual batch sizes.
Fixed batches can keep their existing sizes. The preference sets no time
guarantee. Check answer quality when changing batch sizes.

## Copy or edit text on one turn

Call `gen2_v1_start_greedy(handle, prompt, tokens, 0)` for ordinary greedy
decoding. For an experimental speedup on copies or small edits, build with
`--features llama-prompt-lookup` and pass a positive soft budget in
microseconds per verification block. Use the same polling, cancellation
and shutdown calls as for `gen2_v1_start`. A prepared message can still
transfer to the worker.

```c
gen2_result started = gen2_v1_start_greedy(handle, prompt, 32, 16000);
```

The default build rejects a positive budget with `GEN2_INVALID` before
starting a worker. Older v1 libraries may lack this symbol. The feature
adds a planned 9 MiB per concurrent session on eligible Llama and Qwen3
models. It applies even to ordinary turns in that build.

Read `schedule.prompt_lookup` in `gen2_v1_explain_analyze`. A cap outside
4 through 4,096 tokens yields `OutputLimit`. A decision of `TryLookup`
allows the backend to try. After slot release, read `decode.draft` if
present for completed blocks, accepted tokens and `lookup.overruns`.
Slow blocks can reduce or stop further proposals. In-flight blocks
can delay cancellation. The budget cannot guarantee a response time.
Verify output quality for your workload. See the [warm copy comparison](../../benches/results/embedded/hosts/lookup/README.md)
and [native lookup guide](../../docs/embedded-runtime.md#speed-up-copying-and-small-edits).

Run `GEN2_TEST_LOOKUP=1 sh tests/run.sh` with `PIO_TEST_MODEL` and
the lookup build to exercise shutdown during a greedy turn. Use
`GEN2_TEST_LOOKUP=0` with the default build to check rejection.

## Prepare the next message

After a successful text turn, use this optional ABI v1 extension when the
application already has permission to process the next message. For example,
a dictation client can use the time before the user confirms a transcript.

```c
gen2_result queued = gen2_v1_prepare_message(handle, transcript);
/* On confirmation, submit the final text even if it changed. */
gen2_result started = gen2_v1_start(handle, confirmed_text, 64);
```

Check both return codes. `GEN2_OK` on preparation means Gen2 took the
hint. It queues background work without sampling or changing the chat.
Before the first committed turn, the planner returns an `Ineligible`
receipt. A turn or hint already in progress returns `GEN2_BUSY`. Use
`gen2_v1_withdraw` to discard a hint before sending another. A running
native batch may still need to finish.

While the user is deciding, `gen2_v1_preparation` returns `GEN2_PENDING`
or a stable JSON receipt using the normal size query. A successful example
is `{"status":"Prepared","tokens":85,"bytes":0}`. Zero bytes means the
session reused its resident context without copying a snapshot. Reading
the receipt releases the worker's residency pin. Submit immediately once
the user decides. Waiting on the receipt then would add preparation time.

The previous execution report stays available until a successful start.
A rejected start keeps the hint. On success, `value` is 1 if the turn took a
hint and 0 otherwise. A hint can be pending, ineligible or stale at this
point. An accepted start consumes it, so reading
or withdrawing it returns `GEN2_IDLE`. Once the turn drains, look for
`kv_reuse.PreparedMessage` in its report. Edits, eviction or a host veto
can invalidate the prepared scores. `gen2_v1_cancel` applies to the real
turn. Closing releases both kinds of work.

When the next message is unknown, call `gen2_v1_prepare_opening(handle)`
on the idle chat. It takes no input and uses the same hint slot, receipt
and withdrawal operation. Submit the real text immediately when ready.
Check `kv_reuse.WarmAppend` for the number of matching tokens, including
the retained history.

Use a matching header and library. Some v1 libraries support message
preparation alone. Earlier builds lack both preparation methods.
The default build includes the `llama` feature. External-only
builds retain the ABI and return `GEN2_IDLE` for this extension.

## Approve a local catalog

Use `gen2_v1_open(path, budget_mb, context)` for a single installed file
with no degradation. To choose from several approved local GGUFs, pass
a trusted JSON string to `gen2_v1_open_catalog(json, budget_mb, context)`.
Both calls return one conversation handle. The runtime budget covers
that handle and any sessions created from it. The first EXPLAIN or load freezes the primary plan.
Read `selected` for its catalog ID or JSON null on refusal.

For example, a host calling `gen2_v1_open_catalog(json, 4096, 8192)`
can pass the following catalog. The scores are examples.

```json
{
  "models": [
    {"id": "compact", "path": "/models/compact.gguf", "quality": 80},
    {"id": "full", "path": "/models/full.gguf", "quality": 92}
  ],
  "min_quality": 80,
  "fallback": [
    "smaller_model",
    {"reduce_context": {"prompt_tokens": 1536, "output_tokens": 512}},
    "cpu"
  ]
}
```

The host authorizes file access. Keep catalog JSON out of untrusted model
output. Supply 1 to 256 entries, at most 1 MiB of UTF-8 in total. Unknown
fields and unsupported actions are invalid. Each entry needs a distinct
log-safe ID of 1 to 96 ASCII letters, digits, dots, underscores or hyphens
and a local path. To verify a file at open, add a `sha256` string of 64 hex
digits to that entry. Failure to verify rejects the entire open. Without
a digest a missing file becomes an ineligible candidate. Use immutable
storage. Gen2 rechecks the file metadata before loading.

The host supplies assistant-task scores from 0 to 100. A single `quality`
applies to every context. To approve only specific windows, omit `quality`
and supply a `quality_by_context` array with 1 to 16 entries.

```json
{"id":"compact","path":"/models/compact.gguf","quality_by_context":[
  {"context":2048,"score":90},
  {"context":1024,"score":75}
]}
```

Use distinct positive context sizes in tokens. Invalid rows or conflicting
quality fields fail at open. An unlisted window gets `UnqualifiedContext`
even without a floor. Each attempt uses the score for its exact window.
With `min_quality` set to 80, this example passes the quality check at 2048
tokens and fails it on a retry at 1024. The floor also rejects missing scores.
Rust validates IDs and scalar scores at the first preview or load.
Omit `gpu_layers` for automatic placement or set it to zero to require CPU execution.

The initial selection already considers all eligible models. The optional
`fallback` array authorizes at most one retry per load call, before generation.
The first viable action wins. No retry changes the quality floor.

- `smaller_model` permits a different approved file with a lower estimated
  charge when the primary load loses admission or encounters a capacity error.
- `reduce_context` also works after an initial memory refusal. Supply
  positive upper bounds for the entire formatted prompt and generated
  output across all variants. Their sum must be smaller than the requested
  context. Only one such reservation is allowed. In the example, the
  smaller window is 2,048 tokens. The host must keep the full input within
  its bound on every turn. Starts above 512 output tokens are invalid
  even if the primary window fits.
- `cpu` permits retrying the same model on CPU after a live admission or
  capacity failure if placement was automatic.

Read `gen2_v1_load_report` for the actual attempts. Each attempt includes
the action, status and explanation with its own `selected` field. An
authorized recovery can differ from the primary preview. The binding
never retries a generation or downloads a missing model.

### Index an installed catalog

To defer full-file checks until selection, add a trusted `sha256` to every
model and use absolute paths. From the repository root, run the installer
once per catalog change. Keep the resulting JSON in trusted storage.

```sh
cargo run --locked --release --example index_catalog -- approved.json ./indexes > installed.json
```

The output preserves host policy and adds a top-level `index` object with
`directory` and `sha256`. Pass that JSON to `gen2_v1_open_catalog`, or pass
the parsed object to the Python or Node open method. Older libraries reject
the unknown field. Leave it out to verify all model files at open.

A preview may select a model before its bytes have been checked. Gen2
verifies the selected file before loading it. See the [index lifecycle](../../docs/embedded-runtime.md#index-an-approved-local-catalog)
for limits and recovery. With `GEN2_LIBRARY` set to a matching release library,
check both modes against your installed files.

```sh
python3 -B tools/package/test_catalog.py installed.json --rounds 5
```

The probe alternates eager and indexed handles, checks selection and
verification state, measures open plus EXPLAIN, then runs a separate
indexed load and short generation. The operating system may cache weights.

### Scope approvals to an application workload

Supply a non-nil UUID in `workload_id` to select a versioned task. Models need a verified `sha256` and a matching entry in `workloads`. Each entry takes a workload ID, 1 to 16 `quality_by_context` scores and optional `cold_costs` in the format below. A model can list 1 to 32 distinct approvals. Duplicate UUIDs, including alternate spellings, are invalid. The following example uses a placeholder digest. Replace it and the illustrative score with your artifact's actual values.

```json
{
  "workload_id": "87bf35dc-3988-44d6-ae90-e6bf4668fe4c",
  "min_quality": 80,
  "models": [{
    "id": "local",
    "path": "/models/local.gguf",
    "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
    "workloads": [{
      "workload_id": "87bf35dc-3988-44d6-ae90-e6bf4668fe4c",
      "quality_by_context": [{"context": 2048, "score": 91}]
    }]
  }]
}
```

On workload requests the planner ignores model-level assistant scores and general costs. Missing scores exclude a model even with no floor. An unverified approval produces `UnverifiedWorkload`. With no `workload_id`, selection retains the original assistant behavior. Omit the field for that behavior. JSON null is invalid. The preview and load attempt store the UUID under `requirements.task.Workload`. The host owns the ID and the approved execution settings. See the [Rust contract](../../docs/embedded-runtime.md#approve-a-specific-workload).

The [Python review helper](../gen2-python/README.md#review-a-selected-workload) can produce a single-model catalog for any v1 host. Open it with the tested context. The host still supplies its runtime budget and checks the deployment environment. The [consumer example](../../benches/results/embedded/hosts/classify/routing/README.md#consumer-check) tests an exported candidate against the original catalog.

### Time each approved window

Put `cold_costs` on individual `quality_by_context` rows for the assistant or
for a workload. The host measures the first visible text including model load
and the time per additional output token. This example uses illustrative values.

```json
{
  "quality_by_context": [
    {"context": 2048, "score": 91,
     "cold_costs": {"first_visible_us": 50000, "per_token_us": 4000}},
    {"context": 8192, "score": 98,
     "cold_costs": {"first_visible_us": 150000, "per_token_us": 6000}},
    {"context": 16384, "score": 93}
  ]
}
```

The third window has no estimate. It remains eligible if its score and resource
requirements pass. A retry at 2,048 tokens uses the first row. To share one
estimate across all rows, supply `cold_costs` alongside `quality_by_context`
instead. Combining both forms for one approval fails at open. Assistant and
workload estimates stay independent. Older v1 libraries reject the new row
field, so deploy a library with this support before sending it.

### Rank models by response time

Each handle starts a new runtime. Give the planner cold estimates for this
device and workload, including model setup in time to first visible text.
The estimates apply to every allowed context and placement for the entry.
Use one configuration when the costs differ substantially.

```json
{
  "models": [
    {"id":"fast","path":"/models/fast.gguf","quality":85,
     "cold_costs":{"first_visible_us":20000,"per_token_us":5000}},
    {"id":"quality","path":"/models/quality.gguf","quality":95,
     "cold_costs":{"first_visible_us":10000,"per_token_us":20000}}
  ],
  "gpu_layers":0,
  "expected_output_tokens":10,
  "completion_target_ms":100
}
```

With these illustrative inputs, only `fast` meets the 100 ms target.
Its estimate is 20 ms plus nine more tokens at 5 ms each. The other
estimate is 190 ms. Adding `first_visible_target_ms` of 15 selects
`quality` because the planner minimizes first-text lateness first.
Admission and quality constraints still apply. Targets guide selection
without setting a timeout. Keep passing the generation limit at start.

Use unsigned integers. The expected length takes 32 bits. Both target
fields, both required timings inside `cold_costs` and the optional
`energy_microjoules` there take 64 bits. Omit unused inputs.

When `completion_target_ms` is set, `gen2_v1_explain` adds `completion`
with a target and estimates keyed by eligible ID. Durations have `secs`
and `nanos` fields. Missing costs or a missing or zero expected length
give `"Unknown"` in place of a `Linear` duration. Check each load
commit's `completion` for the actual attempt, including a recovery.
An attempt denied at preview has no commit.

## Negotiate v1 extensions

Check `gen2_abi_version() == 1`. Resolve `gen2_v1_features` dynamically if
you also support earlier v1 libraries. When present, check that
`gen2_v1_schema_version() == 1` before opening a handle. Test the
`GEN2_FEATURE_*` bits in [gen2.h](include/gen2.h) before resolving optional
functions. Ignore unknown bits. Without the feature query, probe older
extensions such as `wait` by symbol and use the original cancellation and
error functions.

A catalog may specify `"version": 1`. Omitting it selects v1. Validate
the version of the explanation before loading. Ignore unknown report fields.
The text event format stays unversioned. Check the poll status and payload
together. The known finish reasons are `stop`, `length`, `tool_call`,
`cancelled` and `content_filter`. Treat unknown terminal statuses as errors.

With `GEN2_FEATURE_INVOCATION`, capture a token on the consumer thread
after a successful start, before polling. A delayed callback can pass the
handle and token to `gen2_v1_cancel_invocation`. A mismatched token returns
`GEN2_IDLE` and leaves the current turn alone. A closed handle returns
`GEN2_STALE`. Repeated requests are safe. Continue polling until the turn
ends. Synchronize legacy `gen2_v1_cancel` calls with the next start.

With `GEN2_FEATURE_ERROR_DETAILS`, call `gen2_v1_error_details` on the thread
that received a negative status, before another failure on that thread.
Use the same size query and buffer protocol as for reports. A memory
refusal can produce this record.

```json
{"version":1,"status":-3,"failure_kind":"resource_limit","failure_code":"resource_limit","reasons":["MemoryLimit"]}
```

`status` preserves the ABI integer. `failure_kind` gives the Rust recovery
category. `failure_code` preserves the specific code when available and is
otherwise null. `reasons` holds the planner's refusal reasons. Treat unknown
categories as `other` and avoid automatic retries. A positive `GEN2_BUSY`
does not replace the last negative status.

## Compatibility

| ABI | Host | Backend | Coverage |
| --- | --- | --- | --- |
| 1 | macOS 26.3 arm64, C11 and C++17 | llama.cpp, Qwen3 0.6B Q4_K_M | Local text, planner JSON, load reports, severe pressure admission, cancellation, execution reports, analysis JSON, shutdown races |
| 1 | macOS 26.3 arm64, [Python 3.14](../gen2-python/README.md) | llama.cpp, Qwen3 0.6B and Llama 3.2 3B Q4_K_M | Catalog selection, quality rejection, context recovery, polling, async cancellation and reuse |
| 1 | macOS 26.3 arm64, [Node 22.16 and 25.9](../gen2-node/README.md) | llama.cpp, Qwen3 0.6B and Llama 3.2 3B Q4_K_M | Offline package install, worker streaming, catalog selection, pressure denial, authorized context recovery, cancellation, reuse and reports |
| 1 | [Swift and JNI examples](../../examples/embedded-mobile/README.md) | llama.cpp, Qwen3 0.6B Q4_K_M | macOS probes, Swift simulator run, arm64 iOS and Android builds |

The C and C++ tests use POSIX threads. Physical mobile operation is
unverified. Each handle uses one model. Version 1 omits persistent
sessions, callbacks, multimodal inputs, tools and separate draft models.
It disables reasoning for text turns.

## Local audio and images

Check the media feature bit before resolving `gen2_v1_open_projector` and
`gen2_v1_start_media`. Supply trusted local model and projector paths, then
explain, load and create sessions as usual. The [header](include/gen2.h)
defines input bounds and supported combinations. The caller owns the input
buffers through the call. Keep referenced image files available for the
turn. Poll through the finish event and size the output buffer for speech
events, which carry a float array and sample rate. Cancel and close use the
same handles as text. See the [Python example](../../examples/local_voice.py).
