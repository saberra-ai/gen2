# Gen2 for Node.js

For hosted models, use `connect` with a native library built with `external-api`.
See [cloud setup, tool calls and local-first fallback](../../docs/cloud.md).

Open a local model, inspect its plan and stream a conversation. Each call to
`open` creates a Rust runtime and budget. Each session has a Node worker. File
verification, planning, model loading, polling and shutdown run on the worker.
The [C ABI v1](../gen2-ffi/README.md) supplies the planner and the reports.

## Install a prebuilt package offline

Use Node 22 or newer with a package built for your OS, CPU and native
dependencies. In your app, run the following with the archive from your build.

```sh
npm install --offline --ignore-scripts --no-audit --no-fund ./gen2-node-0.1.0-darwin-arm64.tgz
export PIO_TEST_MODEL=/absolute/path/to/chat.gguf
```

The archive includes the compiled Node-API bridge and Gen2 library.
Supply your own model weights. To override the library, pass an absolute
path as `library` to `open` or set `GEN2_LIBRARY`. The argument takes priority.
An invalid override fails.

To build the archive from the repository root on macOS or Linux, use
Python 3.11 or newer, Node 22 or newer with headers, npm and a C compiler.
The builder loads and bundles your trusted library unchanged. Check its
deployment target and system dependencies before sharing the archive.

```sh
python3 tools/package/bindings.py --target node --library /absolute/path/to/libgen2_ffi.dylib --out target/dist
```

## Install from a checkout

Use Node 22 or newer with its headers, a C compiler and Rust. Initialize the
llama.cpp submodule first. From the Gen2 repository root on macOS, run

```sh
cargo build --locked --manifest-path bindings/gen2-ffi/Cargo.toml
export GEN2_LIBRARY="$PWD/bindings/gen2-ffi/target/debug/libgen2_ffi.dylib"
export PIO_TEST_MODEL=/absolute/path/to/chat.gguf
app=$(mktemp -d)
(cd bindings/gen2-node && npm pack --offline --pack-destination "$app")
cd "$app"
npm init -y
npm install --offline --no-audit --no-fund ./gen2-node-0.1.0.tgz
```

The source archive includes the matching C header and TypeScript declarations.
Installation compiles the Node-API bridge. If needed, set `NODE_INCLUDE_DIR`
to the directory containing `node_api.h` and `CC` to the compiler executable.
If install scripts are disabled, run `node node_modules/gen2-node/build.cjs`
in the app after installation. Supply your own trusted native library and model
files. Use an absolute library path, or pass `library` to `open`. The Linux
library name is `libgen2_ffi.so`. Only macOS arm64 has been exercised locally.

## Run a conversation

Save this as `chat.mjs` in the app and run `node chat.mjs`. The example
checks a known order reference. Use Qwen3 0.6B Q4_K_M for this fixture.
A normal stop alone cannot tell you whether the answer is correct.

```js
import { open } from 'gen2-node'

const chat = await open(process.env.PIO_TEST_MODEL, {
  budgetMb: 4096, context: 2048
})
try {
  const plan = await chat.explain()
  if (!plan.selected) throw new Error(JSON.stringify(plan.candidates))
  await chat.load()
  const prompt = 'Return only the order reference from this note. "Please ship order B-219 tomorrow."'
  const signal = AbortSignal.timeout(30_000)
  let reply = ''
  for await (const text of chat.stream(prompt, { tokens: 32, signal })) {
    reply += text
  }
  const { outcome } = (await chat.explainAnalyze()).report
  if (outcome !== 'Stop' || reply.trim() !== 'B-219') {
    throw new Error('Order reference check failed')
  }
  console.log(reply.trim())
} finally {
  await chat.close()
}
```

To let Rust select a model, replace the first argument of `open` with a trusted
[catalog](../gen2-ffi/README.md#approve-a-local-catalog). The scores below
are examples. Supply scores from your own task evaluation.

```js
const catalog = {
  models: [
    { id: 'compact', path: '/models/compact.gguf', quality: 80 },
    { id: 'full', path: '/models/full.gguf', quality: 92 }
  ],
  min_quality: 80,
  fallback: ['smaller_model', 'cpu']
}
```

To approve only a 2048-token window, replace a model's `quality` with
`quality_by_context: [{ context: 2048, score: 90 }]`. List up to 16 windows,
including any approved retry window. Unlisted windows get `UnqualifiedContext`.

For app-specific scores, use a [workload catalog](../gen2-ffi/README.md#scope-approvals-to-an-application-workload).
Set `workload_id` to a stable UUID and supply matching `workloads` entries on
verified models. Each approval has its own context scores and optional cold costs.
The same ID appears in `requirements.task.Workload`.
Set [cold costs per window](../gen2-ffi/README.md#time-each-approved-window)
when estimates differ by context. A row with no estimate stays unknown if
another row in that approval supplies one.

- The first preview or load freezes the primary plan. Reopen to refresh it.
  `loadReport()` returns the attempts, including refusals and any authorized
  recovery. It returns `null` before load. A failed load rejects its promise.
- `stream(prompt, { tokens, signal })` starts on the first read. The default
  output limit is 128 tokens. One consumer can read at a time. The worker
  requests the next event on demand. Rust queues up to 16 events including a pending
  read. A slow reader can hold an active session.
- An already aborted signal ends the iterator without starting a turn. Later
  aborts and `await chat.cancel()` request a cooperative stop. Keep reading
  through completion to receive queued text. Completion can win the race.
  `cancel()` returns false when idle. Breaking a loop cancels and drains in the
  worker before returning. The session retains the partial response.
- After draining, `report()` returns the terminal execution report.
  `explainAnalyze()` adds load, admission, scheduling and controller details.
  Both return `null` before a result is available. Fields use the Rust JSON
  names. Treat thrown error messages as private.
- `signals({ memory, thermal, powerSaving, foreground, paused })` replaces the
  host observation. Memory codes 0–4 mean unknown, normal, constrained, severe
  and emergency. Thermal codes 0–4 mean unknown, nominal, fair, serious and
  critical. Boolean defaults are false, true and false respectively. Refresh a
  current reading within 30 seconds. Pause affects background admission.
- `Gen2Error.code` carries the ABI status. Code 6 also signals overlapping
  streams or a full queue. Each conversation limits ordinary outstanding calls
  to 32 and reserves room for cancellation and stream cleanup. Await each host
  update. Avoid retrying turns that have emitted output.
- Always await `close()` in a `finally` block. It rejects outstanding requests,
  cancels generation and waits for the worker to exit. An in-progress native
  load can delay shutdown. Closing again is safe. The library stays mapped for
  Rust thread cleanup. Restart the process before replacing it.

## Share a model and cancel one turn

After `await chat.load()`, use `const sibling = await chat.newSession()`
for an empty conversation on the same model. The sessions share host
signals, the memory budget and the load report. Close each one independently.

Pass an `AbortSignal` to `stream` to cancel that invocation. For your own
delayed callbacks, capture `const token = await chat.invocation()` while
the turn is active. Pass the captured `bigint` to `await chat.cancel(token)`.
A stale token returns `false` even if another turn is running.
`invocation()` returns `null` while idle. Calling `cancel()` without a token
targets the current turn.

The package negotiates [v1 extensions](../gen2-ffi/README.md#negotiate-v1-extensions)
when opening a library. Older v1 libraries still stream text. Unsupported
token or sibling operations reject their promises. Catalogs may specify
`version: 1`. Unknown major report versions and terminal statuses reject
the operation. Unknown report fields pass through.

Inspect `Gen2Error.failureKind` for the recovery category and `failureCode`
for a specific code when present. `details` contains the native JSON record
or `null` when unavailable. Unknown categories map to `other`.

## Choose a prompt processing policy

Add `prefill_policy: 'interruptible'` to a catalog to request smaller
prompt batches. Use `'first_text'` when earlier output on Metal is worth
potentially slower cancellation. On macOS, `'graph_checkpoints'` lets Metal
check for a stop during a prompt batch. The default is `'responsive'`. Inspect
`(await chat.explainAnalyze())?.schedule?.prefill_policy` after the stream
ends. The [planner](../gen2-ffi/README.md#choose-a-prompt-processing-policy)
can adjust the preference when the host is busy.

## Copy or edit text with greedy decoding

Pass `greedy: true` on a turn to select the highest scoring token at each step.
The default is `false`. To try prompt lookup on a copy or small edit, add
`--features llama-prompt-lookup` to the native Cargo build above. With a
loaded Llama or Qwen3 conversation, try a 16 ms budget per lookup block.

```js
const prompt = 'Copy exactly. The old bridge crosses the river just north of the market.'
const options = { tokens: 32, greedy: true, lookupBlockUs: 16_000 }
for await (const text of chat.stream(prompt, options)) process.stdout.write(text)
const { schedule } = await chat.explainAnalyze()
console.log(schedule?.prompt_lookup, schedule?.lookup_block_budget_us)
```

`lookupBlockUs` requires `greedy: true` and an integer from 1 to 4,294,967,295
microseconds. Omit it for ordinary greedy decoding. Both options apply only
to this turn. Older v1 libraries missing greedy support reject greedy turns
with `Gen2Error` code -3. Builds with greedy support but without the feature
reject lookup with code -1.

`TryLookup` permits a trial. The controller may complete zero blocks.
Token caps outside 4–4,096 yield `OutputLimit` and ordinary decoding.
The soft budget can reduce or stop future proposals. It cannot interrupt a
running block or guarantee a cancellation time. See the
[lookup guide](../../docs/embedded-runtime.md#speed-up-copying-and-small-edits)
for memory costs and effects on answer quality and streaming gaps.

## Rank models by expected response time

Set a completion target in milliseconds and supply cold estimates in
microseconds. This CPU example uses illustrative costs for a 10-token reply.

```js
const chat = await open({
  models: [
    { id: 'fast', path: process.env.PIO_TEST_MODEL, quality: 85,
      cold_costs: { first_visible_us: 20_000, per_token_us: 5_000 } },
    { id: 'quality', path: process.env.PIO_TEST_SECOND_MODEL, quality: 95,
      cold_costs: { first_visible_us: 10_000, per_token_us: 20_000 } }
  ],
  gpu_layers: 0,
  expected_output_tokens: 10,
  completion_target_ms: 100
}, { context: 2048, budgetMb: 8192 })
try {
  const { selected, completion } = await chat.explain()
  console.log(selected, completion)
} finally {
  await chat.close()
}
```

If both models qualify, Rust selects `fast`. Its first token takes an estimated
20 ms and the next nine add 45 ms. The estimate for `quality` is 190 ms.
Set `first_visible_target_ms: 15` to prioritize the first visible text.
Then `quality` wins. A `min_quality: 90` floor excludes `fast` altogether.

Targets guide selection. Set `stream`'s `tokens` option to limit generation.
With a completion target, `(await chat.explain()).completion` gives
the target and an estimate per eligible model. Each `Linear` or `MeasuredP95`
duration uses `{ secs, nanos }`. A missing or zero expected length yields
`"Unknown"` for cold estimates. Check `loadReport()` under `commits` or
`explainAnalyze()` under `load.commits` for the same comparison on each commit.

## Prepare input before confirmation

After a completed turn, queue one authorized message on the same conversation.
For example, the application can process a draft while awaiting confirmation.

```js
await chat.prepareMessage(draft)
try {
  const final = await waitForConfirmation()
  if (final != null) {
    for await (const text of chat.stream(final)) process.stdout.write(text)
  }
} finally {
  await chat.withdraw()
}
```

`await chat.preparation()` returns a receipt or `null` while pending or idle.
Submit the actual message as soon as it is available. A successful start
consumes the hint. Check `(await chat.report()).kv_reuse` after completion
for actual reuse. Older native v1 libraries without
[this extension](../gen2-ffi/README.md#prepare-the-next-message) reject
these three methods with `Gen2Error`.

If the user has returned to the chat but has yet to type, call
`await chat.prepareOpening()` in place of `prepareMessage`. It takes
no text and shares the same hint slot. Check `kv_reuse.WarmAppend`
after submission. A library with only message preparation rejects
`prepareOpening()` with `Gen2Error`.

## Verify an installed package

To test both bundled packages, run the following from the repository root
with the Python and Node build tools installed. The test builds twice,
compares the archives and installs them offline. Set `PIO_TEST_MODEL` to
Qwen3 0.6B Q4_K_M to check a reply in each language.

```sh
python3 tools/package/test_bindings.py --library /absolute/path/to/libgen2_ffi.dylib
```

### Test the source package

From the repository root, set `GEN2_LIBRARY` and run
`sh bindings/gen2-node/tests/run.sh`. This packs, installs offline into a
temporary app and tests the public API. Without models it checks
ABI mismatch, declined loads, input validation and queue
pressure. For the full suite set `PIO_TEST_MODEL` to Qwen3 0.6B Q4_K_M and
`PIO_TEST_SECOND_MODEL` to Llama 3.2 3B Instruct Q4_K_M. The live cases
exercise cancellation before and after output, reuse, pressure denial,
completion ranking, and one explicitly authorized context reduction.
Set `GEN2_TEST_LOOKUP=1` with `PIO_TEST_MODEL` and a lookup-enabled library
to check the schedule and output cap on greedy turns.

To check task accuracy separately, copy [check-orders.mjs](examples/check-orders.mjs)
into the installed app and run `node check-orders.mjs`. It sends five requests
through one conversation and prints the finish reason and exact-match verdict
for each. Any failed match sets exit status 1. The text ABI exposes provisional
output. Use the [Rust validation helpers](../../docs/embedded-runtime.md#stream-a-checked-result)
for schema-constrained JSON.
