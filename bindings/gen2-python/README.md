# Gen2 for Python

For hosted models, use `connect` with a native library built with `external-api`.
See [cloud setup, tool calls and local-first fallback](../../docs/cloud.md).

Run an offline text conversation with Python 3.10 or newer and a matching
Gen2 ABI v1 library. Supply your own trusted model weights.

## Install a bundled wheel offline

Use a wheel built for your OS, CPU and native dependencies. In a Python
environment, run the following with the wheel from your build.

```sh
python3 -m pip install --no-index --no-deps ./gen2_python-0.1.0-py3-none-*.whl
export PIO_TEST_MODEL=/absolute/path/to/chat.gguf
```

`Gen2()` uses the bundled library without a compiler or configuration.
To override it, pass a trusted path to `Gen2(path)` or set `GEN2_LIBRARY`.
The argument takes priority. An invalid override fails.

To build the wheel from the repository root, use Python 3.11 or newer on
macOS or Linux. The builder loads and bundles the supplied library unchanged.
The wheel targets the build host's architecture and OS. Check the library's
deployment target and system dependencies before sharing it.

```sh
python3 tools/package/bindings.py --target python --library /absolute/path/to/libgen2_ffi.dylib --out target/dist
```

## Install from source

From a Gen2 checkout with the llama.cpp submodule initialized, build the
native library and install the Python package into your environment.

```sh
cargo build --locked --manifest-path bindings/gen2-ffi/Cargo.toml
python3 -m pip install ./bindings/gen2-python
export GEN2_LIBRARY="$PWD/bindings/gen2-ffi/target/debug/libgen2_ffi.dylib"
export PIO_TEST_MODEL=/absolute/path/to/chat.gguf
```

The source package requires a separate library. On Linux use `libgen2_ffi.so`.

## Run a conversation

```python
import asyncio
import os
from contextlib import aclosing
from gen2 import Gen2, Gen2Error

ai = Gen2()

async def reply(chat):
    async with aclosing(chat.stream("Name a city in Brazil.", 64)) as stream:
        async for text in stream:
            print(text, end="", flush=True)
    print()

with ai.open(os.environ["PIO_TEST_MODEL"], budget_mb=4096, context=2048) as chat:
    print(chat.explain()["selected"])
    try:
        chat.load()
    except Gen2Error:
        print(chat.load_report())
        raise
    asyncio.run(reply(chat))
    print(chat.report()["outcome"])
```

Each `ai.open(...)` creates a runtime with its own memory budget. Use one consumer
per conversation. Opening, previewing, loading and closing can block.
Run them off the UI thread. Closing stops any active worker and joins it.
Use `aclosing` to cancel and drain the stream on an early exit. Reuse
the conversation after it drains. Partial text remains in history.

## Share a loaded model

Use `new_session()` for independent conversations on one approved model.
Open and load the model once. Each new session starts with empty history
and its own stream, cancellation, preparation and turn report.

```python
with ai.open(os.environ["PIO_TEST_MODEL"]) as root:
    root.load()
    with root.new_session() as first, root.new_session() as second:
        asyncio.run(reply(first))
        asyncio.run(reply(second))
        print(first.report(), second.report())
```

Closing the original leaves the other sessions usable. They share the
selection, original load report, resident budget and host signals. Native
slots still limit simultaneous inference. Call `ai.open(...)` again for a
separate runtime or a new selection. Older v1 libraries without this
extension raise `NotImplementedError` on `new_session()`.

## Choose a prompt processing policy

When interruptions are likely, request smaller batches in the catalog.
Inspect the dispatch decision after draining a turn.

```python
catalog = {"models": [{"id": "local", "path": os.environ["PIO_TEST_MODEL"]}],
           "prefill_policy": "interruptible"}
with ai.open(catalog) as chat:
    chat.load()
    asyncio.run(reply(chat))
    print(chat.explain_analyze()["schedule"]["prefill_policy"])
```

The [available preferences](../gen2-ffi/README.md#choose-a-prompt-processing-policy)
include `first_text` for earlier output on a quiet Metal device and
`graph_checkpoints` for cancellation inside a prompt batch on macOS.
The default is `responsive`. Compare both first text and cancellation
on your workload before changing it.

## Copy or edit text

Pass `greedy=True` to `start()` or `stream()` for greedy decoding on one
turn. To try prompt lookup, add `--features llama-prompt-lookup` to the
native build command above and supply a soft time limit per block.

```python
async def edit(chat):
    prompt = ("Copy this, changing north to south. Return only the sentence.\n"
              "The old bridge crosses the river just north of the market.")
    async with aclosing(chat.stream(prompt, 32, greedy=True, lookup_block_us=16_000)) as stream:
        async for text in stream:
            print(text, end="", flush=True)
    schedule = chat.explain_analyze()["schedule"]
    print(schedule["prompt_lookup"], schedule["lookup_block_budget_us"])
```

Use a positive 32-bit unsigned integer in microseconds for `lookup_block_us`.
It requires `greedy=True`. Omit it or pass `None` for ordinary decoding.
Older v1 libraries without `gen2_v1_start_greedy` raise `NotImplementedError`
for greedy turns. Builds with that entry point and without the feature
raise `Gen2Error` with code `-1` for lookup requests.

`TryLookup` allows a trial. A token cap outside 4 through 4,096 yields
`OutputLimit` on an otherwise eligible turn. The budget can reduce or stop
future proposals. It cannot interrupt a running block. Lookup can change
greedy answers and increase gaps between updates. See the
[lookup guide](../../docs/embedded-runtime.md#speed-up-copying-and-small-edits).

## Prepare input before confirmation

In a loaded conversation with a completed text turn, the app can authorize
Gen2 to prepare a complete draft while awaiting confirmation.

```python
async def confirm(chat, draft, wait_for_confirmation):
    chat.prepare_message(draft)
    try:
        final = await wait_for_confirmation()
        if final is not None:
            async with aclosing(chat.stream(final, 64)) as stream:
                async for text in stream:
                    print(text, end="", flush=True)
    finally:
        chat.withdraw()
```

`chat.preparation()` returns a receipt or `None` while pending or idle.
When the library exports `gen2_v1_wait`, the stream waits for events on the
default executor. Only the event loop reads text. Each native wait lasts
up to 25 ms and wakes on output. If a worker has yet to start by the next
scheduled poll, the stream switches to timers for the rest of the turn.
Older libraries use timers throughout. The interval is 5 ms, with up to
three initial 1 ms checks if the turn took a hint.
Cancellation drains the queue independently of the executor.
Submit the real text as soon as it is available. The receipt records work
done before submission. Check `chat.report()["kv_reuse"]` after completion
for the actual reuse. Only one hint can be outstanding. Older native v1
libraries without [this extension](../gen2-ffi/README.md#prepare-the-next-message)
raise `NotImplementedError` on these three methods.

If the user has returned to the chat but has yet to type, call
`chat.prepare_opening()` in place of `prepare_message`. It takes
no text and shares the same hint slot. Check `chat.report()["kv_reuse"]`
for `WarmAppend` after submission. A library with only message preparation
raises `NotImplementedError` on `prepare_opening()`.

## Approve more than one model

Pass a dictionary in place of the path. Rust evaluates the
[catalog and fallback policy](../gen2-ffi/README.md#approve-a-local-catalog).
Scores below are illustrative. Supply evidence for your own workload.

```python
catalog = {
    "models": [
        {"id": "small", "path": "/models/small.gguf", "quality": 80},
        {"id": "large", "path": "/models/large.gguf", "quality": 90},
    ],
    "min_quality": 80,
    "fallback": ["smaller_model", "cpu"],
}
with ai.open(catalog) as chat:
    plan = chat.explain()
    if plan["selected"] is None:
        print(plan["candidates"])
    else:
        chat.load()
        print(chat.load_report())
```

To approve only a 2048-token window, replace a model's `"quality"` field with
`"quality_by_context": [{"context": 2048, "score": 90}]`. List up to 16 windows,
including any approved retry window. Unlisted windows get `UnqualifiedContext`.

For app-specific scores, use a [workload catalog](../gen2-ffi/README.md#scope-approvals-to-an-application-workload).
Set `workload_id` to a stable UUID and supply matching `workloads` entries on
verified models. Each approval has its own context scores and optional cold costs.
The same ID appears in `requirements.task.Workload`.
Set [cold costs per window](../gen2-ffi/README.md#time-each-approved-window)
when estimates differ by context. A row with no estimate stays unknown if
another row in that approval supplies one.

The first preview freezes the primary selection. Call `ai.open(...)` again
to refresh it. Only an authorized retry gets a fresh observation.
The returned reports include catalog IDs, so keep identifiers safe to log.

## Review a selected workload

Use independent cases that played no part in ranking. Supply one load report
and a complete map of boolean verdicts for each condition you tested. Include
errors, refusals and wrong answers as `False`. Each condition must independently
meet the explicit floor in its plan.

```python
from gen2.qualification import reviewed_catalog

candidate = reviewed_catalog(
    workload_id, local_path,
    cases=["login", "payment", "delivery"],
    checks=[(ordinary_load_report, ordinary_verdicts),
            (prepared_load_report, prepared_verdicts)],
)
with ai.open(candidate, context=2048, budget_mb=4096) as chat:
    chat.load()
```

Collect each report with `chat.load_report()` after a successful load. The
helper accepts a single direct load per report, an exact context and optional
GPU layer count. It keeps the verified digest, original score and floor for
the selected workload and window. It preserves cold costs on that row, the expected output length and both timing
targets when present. Warm estimates, calibration and times that would require
rounding cannot be exported as cold catalog costs. It drops other models and fallback actions.
Supply the same context when reopening. Opening verifies the file again.

The host owns the verdicts and coverage. Keep the build, device, template,
sampling settings and test records alongside the catalog. Repeat the review
when they change. Test the output in the consuming app before distributing it.
The [ticket example](../../benches/results/embedded/hosts/classify/routing/README.md#consumer-check)
shows a candidate that passed its first review and failed on new requests.

## Keep other approved models available

Use `reviewed_candidates` when the planner can choose among several artifacts
or context sizes. First test each model and window independently on cases
outside the ranking set. Each round contains one tuple per case, model and
window. Use a fresh load report for each case and supply a boolean verdict
from your application's checks.

```python
from gen2.qualification import reviewed_candidates

catalog, failures = reviewed_candidates(
    workload_id,
    {"small": small_path, "large": large_path},
    cases=["login", "payment", "delivery"],
    rounds=[ordinary_samples, prepared_samples],
)
if catalog is not None:
    with ai.open(catalog, context=2048, budget_mb=8192) as chat:
        print(chat.explain())
```

Each sample looks like `("payment", chat.load_report(), correct)`. Count
wrong replies, refusals and errors after a successful load as `False`.
A failed load cannot supply the required evidence. Stop the review and
investigate that configuration.

Use the same workload, floor, placement and timing targets throughout.
Each model ID maps to one distinct digest. Test the same model and window
combinations in every round. Missing or duplicate cases and inconsistent
traces raise `ValueError`. The caller supplies the case IDs and decides which
conditions to cover.

A window survives only if it meets the floor in every round. The helper
preserves each passing window's ranking score and cold costs. It omits
models with no passing window and returns `None` for an empty catalog.
Each entry in `failures` records the model ID, context size, round number
starting at one, correct count and total. No fallback is enabled. A request
can still exceed its memory budget or lack an approved window.

See the [extraction results](../../benches/results/embedded/hosts/windows/startup/review/README.md)
for a review that excluded the faster model at both windows.

## Set timing targets for a cold load

Add estimates to each model and set targets on the catalog. This example
uses illustrative CPU timings for the two models above.

```python
catalog["gpu_layers"] = 0
catalog["models"][0]["cold_costs"] = {"first_visible_us": 20_000, "per_token_us": 5_000}
catalog["models"][1]["cold_costs"] = {"first_visible_us": 10_000, "per_token_us": 20_000}
catalog["expected_output_tokens"] = 10
catalog["completion_target_ms"] = 100
with ai.open(catalog, budget_mb=8192, context=2048) as chat:
    plan = chat.explain()
    print(plan["selected"], plan["completion"]["estimates"])
```

If both models qualify, the planner picks `small`. Its first token takes
20 ms and nine more take 45 ms, for 65 ms total. The estimate for `large`
is 190 ms. Set `first_visible_target_ms` to 15 to favor `large` instead.
The planner compares lateness for first visible text, then completion,
then prefers higher quality. Targets guide selection. Pass the actual
generation limit to `start()` or `stream()`.

Use unsigned integers for all fields. The expected token count fits in
32 bits. Targets in milliseconds and costs in microseconds take 64 bits.
Each `cold_costs` dictionary requires both timings and accepts an optional
64-bit `energy_microjoules`. Omit unused fields instead of passing `None`.

With a completion target, `plan["completion"]` shows the target and estimates
for eligible models. Durations use `secs` and `nanos`. A linear estimate
appears under `Linear`. Missing costs or a missing or zero expected token
count yield `"Unknown"`. The same comparison appears in the corresponding
`load_report()["commits"]` entry and in `explain_analyze()["load"]` after a turn.

## Integrate with a host loop

- `start(prompt, tokens)` sets up one turn. `poll()` returns `None` while
  pending, a dictionary with `text` for each delta and one with `finish`
  on completion. Yield to your loop between pending polls.
- `cancel()` requests a cooperative stop. Continue polling through finish.
  Completion can win the race. Idle cancellation returns `False`.
- `report()` and `explain_analyze()` return the last drained turn or `None`
  before one is available. `load_report()` is independent of generation.
- `signals(memory=0, thermal=0, power_saving=False, foreground=True, paused=False)`
  replaces all host readings. Memory codes 0 through 4 mean unknown, normal,
  constrained, severe and emergency. Thermal codes mean unknown, nominal,
  fair, serious and critical. Refresh current readings within 30 seconds.
- `Gen2Error.code` is the C status. A busy status of 6 means the request
  was declined. Avoid retrying a generation that has emitted output.

## Target a delayed cancellation

After `chat.start(prompt)`, capture `token = chat.invocation()` before
polling. A callback can call `chat.cancel(token)` from another thread.
A stale token returns `False` even if a new turn is active. The consumer
must still drain the turn. `invocation()` returns `None` while idle.
Calling `cancel()` without a token targets the current turn.

The package negotiates [v1 extensions](../gen2-ffi/README.md#negotiate-v1-extensions)
when opening a library. Older v1 libraries still stream text. Token operations
raise `NotImplementedError` when unavailable. Catalogs may specify
`"version": 1`. Unknown major report versions and terminal statuses raise
`Gen2Error`. Unknown report fields pass through.

Inspect `Gen2Error.failure_kind` for the recovery category and `failure_code`
for a specific code when present. `details` contains the native dictionary
or `None` when unavailable. Unknown categories map to `other`.

## Verify

To test both bundled packages, run the following from the repository root
with the Python and Node build tools installed. The test builds twice,
compares the archives and installs them offline. Set `PIO_TEST_MODEL` to
Qwen3 0.6B Q4_K_M to check a reply in each language.

```sh
python3 tools/package/test_bindings.py --library /absolute/path/to/libgen2_ffi.dylib
```

### Test the source package

Run `python3 -B -m unittest discover -s bindings/gen2-python/tests -v` after
installation. Set `GEN2_LIBRARY` to the built library. Without weights,
the tests cover invalid requests, failed loads and artifact verification.
The live tests use `PIO_TEST_MODEL` for Qwen3 0.6B Q4_K_M and
`PIO_TEST_SECOND_MODEL` for Llama 3.2 3B Instruct Q4_K_M. The choice test
requires the second model to be larger and both to fit individually.
Set `GEN2_TEST_LOOKUP=1` with `PIO_TEST_MODEL` and a lookup-enabled library
to test the schedule for eligible and short turns.

## Local audio and images

Use a matching model and projector from a trusted local source. See the
[recorded voice example](../../examples/local_voice.py) for the full poll loop.

```python
with Gen2().open_projector(weights, projector, budget_mb=6144) as model:
    model.load()
    with model.new_session() as chat:
        chat.start_media("Describe the scene.", image="frame.png", tokens=64)
        # Consume poll() events until finish, as for text.
```

For transcription use `start_media(mode="transcribe", pcm=samples)` with
20 ms to 192 seconds of normalized mono 16 kHz float samples. For synthesis
use `start_media("Hello.", mode="speak")` and consume `speech` arrays at
the reported `sample_rate`. Keep media and the resulting events private.
These calls require a library with the media extension.

For a speech model with idle time before a request, call
`model.prepare_speech()` on a worker once after `model.load()`. It runs
one synthetic speech step in a disposable session. It returns true if
audio was emitted and discards the samples. Call it only on a loaded
speech model. It uses the same normal scheduling and budget as a speech
turn. Skip it when the user is already waiting. It adds work to a cold
start. See the [paired measurements](../../docs/plans/matrix-verification.md#speech-preparation).
