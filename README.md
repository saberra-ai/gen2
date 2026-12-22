# gen2

Local model inference for Rust. One `Runtime` owns the machine, a `Model` is a
cheap handle you can clone, a `Session` is conversation state you own, and a
`Turn` is one complete model invocation: instructions, tools, messages and
generation options in; structured, streamable output out. Backends today are
llama.cpp, mistral.rs, MLX, LiteRT-LM, or an OpenAI-compatible endpoint.

[Install and inspect Gen2](docs/operations.md) · [Bindings](bindings/README.md) · [Examples](examples/README.md) · [Handbook](docs/site/index.md) · [Engineering matrix](docs/plans/engineering-matrix.md)

[Embed offline text generation](docs/embedded-runtime.md) with a local catalog,
inspectable plans, bounded scheduling and persistent conversations.
For strict JSON and tool proposals, [stream a checked result](docs/embedded-runtime.md#stream-a-checked-result).
For offline text in other languages, see the [C and C++ ABI](bindings/gen2-ffi/README.md),
[Node.js binding](bindings/gen2-node/README.md), [Python binding](bindings/gen2-python/README.md) and [mobile examples](examples/embedded-mobile/README.md).

[Build offline packages](tools/package/README.md#build-offline-packages-for-the-host),
[index an installed catalog](docs/embedded-runtime.md#index-an-approved-local-catalog),
or [run a benchmark](benches/README.md) with `./gen2 bench --suite cold --model /path/to/model.gguf`.
See [implementation priorities and checks](docs/plans/gen2-impact.md).

For local image generation, `Runtime::load_image_model` returns a typed
`gen2::image::ImageModel` with progress, cancellation and shared runtime memory
admission. Enable `backend-stable-diffusion` and supply the Metal bridge and
Qwen-Image-2.1-Turbo components. [API, setup and memory policy](docs/image-generation.md).

For non-generative choice, score and yes/no decisions, the experimental
`gen2::decision` API loads native Laya bundles. Enable `laya-dynamic` on desktop
and supply an ONNX Runtime 1.24 library, or `backend-laya-onnx` for app-linked
builds. [Setup, current evidence and platform gates](tools/laya/README.md).

English transcription of the pinned Conway Research Bark 2.0 checkpoint lives
in `gen2::speech`, separate from generation. Enable `asr-dynamic` for native
ONNX CPU inference; WAV resampling is an opt-in feature. [Speech setup, limits,
verification and example](tools/bark/README.md).

```toml
[dependencies]
gen2 = { git = "https://github.com/saberra-ai/gen2" }

# Only if you declare tools with typed arguments or ask for typed output. The
# derives expand to paths in your own crate, so re-exporting them from gen2 is
# not enough.
schemars = "1"
serde = { version = "1", features = ["derive"] }
```

Defaults to llama.cpp, so a `.gguf` works out of the box. The first build
compiles llama.cpp from source — about a minute on an M-series Mac, a few on
a Linux box — and needs a C++ compiler, `cmake` and `libclang`:

- **macOS**: Xcode Command Line Tools (`xcode-select --install`), then `brew install cmake`.
- **Ubuntu / Debian**: `sudo apt-get install build-essential cmake libclang-dev`.
- **Windows**: Visual Studio Build Tools (C++ workload), `winget install Kitware.CMake LLVM.LLVM`, and `LIBCLANG_PATH` set to LLVM's `bin` directory.

Metal is on automatically on Apple silicon — the llama.cpp binding enables it
for every macOS/aarch64 build, so there is no feature to add. On NVIDIA add
`cuda`. If you rebuild often, [sccache](https://github.com/mozilla/sccache)
caches the C++ half too: the binding's build script forwards every `CMAKE_*`
variable, so `CMAKE_C_COMPILER_LAUNCHER=sccache CMAKE_CXX_COMPILER_LAUNCHER=sccache`
is all it takes. To skip the native build and talk to a hosted endpoint
instead:

```toml
gen2 = { git = "…", default-features = false, features = ["backend-external-api"] }
```

Every example below is compiled by `cargo test --doc`, so none of them can
drift from the API. The design they follow is written down in
[`api_spec.md`](api_spec.md).

---

## The smallest useful thing

```sh
cargo run --example hello
```

No arguments. It fetches Qwen3-0.6B (400 MB) from Hugging Face into a cache,
answers a question, and prints the timings and where the weights went — on an
M-series Mac, `29/29 layers on the GPU (MTL, Apple M4 Pro)`. The whole of it
is two lines:

```rust,no_run
# fn main() -> gen2::Result<()> {
let model = gen2::load("hf:unsloth/Qwen3-0.6B-GGUF")?;
let answer = model.generate("Why is the sky blue?").text()?;
# println!("{answer}");
# Ok(())
# }
```

`gen2::load` takes a path just the same (`gen2::load("/models/model.gguf")`).
For a local llama.cpp GGUF, the execution planner keeps the requested weights,
checks available memory, picks a context size and schedules each generation.
No budget or hardware settings are required. Keep the model for repeated calls.
Loading the same compatible model again on one `Runtime` shares its weights.

Use `model.load_explanation()` for the frozen choice and `model.load_admission()`
to see whether this load reused resident weights. Preview a complete reply with
`model.generate("Hello").explain_for(gen2::planning::Delivery::Complete)`.
See the [runtime guide](docs/embedded-runtime.md) and the
[1.0 API contract and migration notes](docs/plans/gen2-1.0-api.md).

Configured:

```rust,no_run
# fn main() -> gen2::Result<()> {
# let model = gen2::load("/models/model.gguf")?;
let response = model
    .generate("Write a short story")
    .system("You write terse speculative fiction.")
    .temperature(0.8)
    .max_tokens(512)
    .run()?;

response.text();           // the prose
response.reasoning();      // a thinking model's working, kept apart from it
response.finish_reason();  // Stop | Length | ToolCall | Cancelled | …
response.usage();          // prompt and completion tokens
# Ok(())
# }
```

## Run LFM3-Omni-2B in process

Load Liquid AI's GGUF and projector with the default llama.cpp backend. The
same model accepts text, images, 16 kHz mono PCM, and video frames with a
soundtrack. Use the model card's system prompt for transcription or synthesis.
You can also ask for interleaved text and speech in a conversational turn.

```rust,no_run
# fn main() -> gen2::Result<()> {
use gen2::{Event, Runtime};
use gen2::output::OutputMode;

let runtime = Runtime::new()?;
let model = runtime.load_with_projector(
    "LFM3-Omni-2B-Q4_K_M.gguf",
    "mmproj-LFM3-Omni-2B-Q4_K_M.gguf",
)?;
let mut stream = model
    .generate("Hello world.")
    .system("Perform TTS in American English using a female voice.")
    .output_mode(OutputMode::Speech)
    .stream()?;

for event in &mut stream {
    if let Event::SpeechDelta(chunk) = event? {
        // Send chunk.samples to the host's audio player at chunk.sample_rate.
    }
}
let response = stream.finish()?;
# Ok(())
# }
```

Pass a recorded turn through `Input::audio_pcm`. For video, give
`input::Video::new` image frames sampled at 2 fps and the aligned mono PCM
soundtrack. The host decodes the video container. `response.message.content`
keeps the output parts in order.

### Run a voice turn

Call `Turn::voice` on a worker thread with PCM chunks from your microphone.
Declare the source sample rate and channel count once. Gen2 downmixes and
resamples while the source runs, then starts the reply when the source ends.

```rust,no_run
use gen2::{Model, Response, Session, VoiceInput, output::SpeechChunk};

fn voice_turn(
    model: &Model,
    session: &mut Session,
    capture: impl IntoIterator<Item = gen2::Result<Vec<f32>>>,
    play: impl FnMut(&SpeechChunk) -> gen2::Result<()>,
) -> gen2::Result<Response> {
    model.turn(session).voice(
        VoiceInput::new(capture, 48_000, 2),
        play,
    )
}
```

Supply finite, normalized, interleaved `f32` samples. The example uses
48 kHz stereo. For an infallible PCM iterator, pass `capture.map(Ok)`.
Queue speech chunks at their reported sample rate (24 kHz for LFM3), and
reuse the session for follow-up turns.

For explicit capture and commit control, call `Turn::start_microphone`
with mono 16 kHz PCM. Use `OutputMode::Text` and Liquid AI's ASR system
prompt for transcription. The host owns microphone permissions, capture,
end-of-turn detection, and playback.

See the [LFM3-Omni model card](https://huggingface.co/LiquidAI/LFM3-Omni-2B#usage-examples)
for task prompts and the [GGUF files](https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/tree/main)
for the weights and projector.

## Models from Hugging Face

Anywhere a path goes, an `hf:` reference goes too — the grammar `llama-cli
-hf` and `ollama run hf.co/…` use, so a string from a model card works as
written:

```rust,no_run
# fn main() -> gen2::Result<()> {
let model = gen2::load("hf:unsloth/Qwen3-0.6B-GGUF")?;        // the repo's Q4_K_M
let bigger = gen2::load("hf:unsloth/Qwen3-0.6B-GGUF:Q8_0")?;  // by quantization tag
# let _ = (model, bigger);
# Ok(())
# }
```

Qwen3-0.6B is the smoke model: small enough to arrive inside the five
minutes and prove the path. The first size worth building on is Qwen3-1.7B
(`hf:unsloth/Qwen3-1.7B-GGUF`) — same family, same template, and enough
model to follow a tool schema.

The file is downloaded once into a cache in the Hub's own layout
(`GEN2_MODELS_DIR`, else `HF_HUB_CACHE`, else the platform cache directory)
and read from there after that — a second load makes no network request,
so a warm cache works offline. `HF_TOKEN` is sent when set, which gated
repos need. `:file.gguf` names an exact file; a repo that also carries an
`mmproj*.gguf` gets it wired in as the vision projector. For a progress
bar or a cache directory of your own, `gen2::hf::HfModel` is the same
reference as a value: `runtime.load_hf(HfModel::new("owner/repo").on_progress(..))`.
The whole thing is the default-on `hf` feature; `default-features = false`
leaves it out.

## A conversation

A `Runtime` can hold more than one model. A `Session` belongs to you and to
no model in particular.

```rust,no_run
use gen2::{Runtime, Session};
# fn main() -> gen2::Result<()> {
let runtime = Runtime::new()?;
let model = runtime.load("/models/model.gguf")?;

let mut session = Session::new().with_system("Be concise.");

model.turn(&mut session).user("My name is Bob").run()?;
let response = model.turn(&mut session).user("What is my name?").run()?;
assert!(response.text().contains("Bob"));
# Ok(())
# }
```

The system prompt is session state, not a message: `set_system` changes what
the model sees next turn, bumps the session's revision, and leaves the
transcript alone.

## Tools

gen2 renders tool definitions for the model and parses its calls. It never
executes one; your harness does, and the loop stays yours.

```rust,no_run
use gen2::{Session, tool_defs::{ToolDefinition, ToolSet}};

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Weather { city: String }

# fn main() -> gen2::Result<()> {
# let model = gen2::load("/models/model.gguf")?;
let tools = ToolSet::new().with(
    ToolDefinition::new("get_weather")
        .description("Current weather for a city")
        .input_schema::<Weather>(),
);
let mut session = Session::new().with_tools(tools);

session.push_user("What is the weather in Paris?");
loop {
    let response = model.turn(&mut session).run()?;
    if response.tool_calls().is_empty() {
        println!("{}", response.text());
        break;
    }
    for call in response.tool_calls() {
        let args: Weather = call.parse_arguments().expect("schema-checked arguments");
        session.push_tool_result(call.id().as_str(), format!("{}: 18C, clear", args.city));
    }
}
# Ok(())
# }
```

A turn with no new user message is how a tool result reaches the model. Tools
are session state like the system prompt: `add_tool` and `remove_tool` change
the next turn and nothing that already happened.

## Streaming

Events are semantic, not tokenizer fragments. Reasoning arrives on its own
channel; a tool call arrives as a start, argument deltas and an end.

```rust,no_run
use gen2::{Session, event::Event};
# fn main() -> gen2::Result<()> {
# let model = gen2::load("/models/model.gguf")?;
let mut session = Session::new();
let mut stream = model.turn(&mut session).user("Inspect this repository").stream()?;
let cancel = stream.canceller();       // Clone + Send: hand it to a UI thread

while let Some(event) = stream.next() {
    match event? {
        Event::TextDelta(text) => print!("{text}"),
        Event::ReasoningDelta(_) => {}
        Event::ToolCallStart { name, .. } => println!("[{name}]"),
        _ => {}
    }
}
let response = stream.finish()?;       // the same Response run() returns
# let _ = (cancel, response);
# Ok(())
# }
```

`cancel.cancel()` from anywhere ends the stream with `FinishReason::Cancelled`
and whatever partial text was produced; the session records the partial
message under an id you can `remove_message` if you do not want it in context.

## Typed output

```rust,no_run
#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Sentiment { label: Label, confidence: f32 }

#[derive(serde::Deserialize, schemars::JsonSchema)]
enum Label { Positive, Negative, Neutral }

# fn main() -> gen2::Result<()> {
# let model = gen2::load("/models/model.gguf")?;
let s: Sentiment = model
    .generate("Classify: 'the service was fantastic'")
    .greedy()
    .structured()?;
# let _ = s;
# Ok(())
# }
```

Where the backend can constrain decoding, the schema is enforced token by
token, so the result is your type and never prose around it. The same call
exists on a turn.

## Sessions are lossless

Every message has an id. Edits, removals and compaction change the active
projection and append to an event log; nothing rewrites history.

```rust
use gen2::{Message, Session};
# fn main() -> Result<(), Box<dyn std::error::Error>> {
let mut session = Session::new();
let original = session.push_user("helo");
let fixed = session.replace_message(original, Message::user("hello"))?;

assert_eq!(session.messages().len(), 1);        // the active conversation
assert_eq!(session.all_messages().len(), 2);    // every version ever pushed
session.events();                               // how it got here

// Compaction is your policy; gen2 only makes it reversible.
session.replace_messages([Message::user("Summary: we greeted each other.")])?;
session.restore_context([fixed])?;

let branch = session.fork();                    // new id, same past
let json = serde_json::to_string(&session)?;    // Serialize / Deserialize
# let _ = (branch, json);
# Ok(())
# }
```

A projection can never show the model a tool result without its call, or a
call without its result: an edit that would do so is refused.

## A hosted model on the same interface

```rust,no_run
use gen2::Runtime;
# fn main() -> gen2::Result<()> {
let runtime = Runtime::new()?;
let gpt = runtime
    .openai()
    .base_url("https://api.openai.com/v1")
    .api_key(std::env::var("OPENAI_API_KEY").unwrap_or_default())
    .model("gpt-5-mini")
    .connect()?;

let local = runtime.openai().base_url("http://localhost:11434/v1").model("qwen3:8b").connect()?;
# let _ = (gpt.capabilities(), local.capabilities());
# Ok(())
# }
```

A remote `Model` runs the same turns and sessions; `capabilities()` says what
it cannot do (grammar-constrained output, for one).

## Will it fit?

```rust,no_run
use gen2::advanced::fit::ModelInfo;
use gen2::advanced::runtime::HardwareProfile;
# fn main() -> Result<(), gen2::Error> {
let info = ModelInfo::read("/models/model.gguf")?;   // header only, no weights
let hw = HardwareProfile::detect();

info.max_context(&hw);
info.fits(&hw, Some(8192));         // Fits | ContextTooLarge | TooLarge

match gen2::load("/models/model.gguf") {
    Err(e) => if let Some(fit) = e.fit() { println!("{fit}") },
    Ok(model) => drop(model),
}
# Ok(())
# }
```

`gen2::load` runs the same check and sizes the context window to the machine
and to how many sessions the runtime keeps warm; a model that cannot fit is
refused with the verdict on the error, not with a load failure.

Memory admission is a separate check from model/context compatibility. Desktop
admission by default reserves 1/16 of physical RAM for the system, bounded to 512–4096 MiB,
and caps the process at 75% of physical RAM. Its live ceiling counts current
process RSS plus available RAM, minus that reserve. Loading weights therefore
does not itself shrink the ceiling again. Mobile retains the existing OS policy;
desktop qualification does not establish mobile safety.

Desktop hosts can opt into `Runtime::builder().desktop_memory_policy(512, 1024)`:
512 MiB physical headroom and at most 1024 MiB additional admission allowance for
paging. This is a performance tradeoff, not extra physical RAM. The allowance
requires a successful OS commit probe (currently Windows only), is capped at
1/8 of total RAM and 2048 MiB, and turns off below 256 MiB available physical RAM.
The reserve has a 256 MiB minimum. The 75% process cap still applies, and the
entire incremental estimate must also fit available commit minus the reserve.
Unknown commit capacity disables paging; zero commit capacity refuses admission.
`runtime.memory_snapshot().desktop` reports the reserve, paging allowance and
available commit separately. Initial loads, helpers and restores use the same
controller configuration. Mobile ignores desktop options. Admission is a live
estimate; it cannot prevent another process allocating memory after the check.

For supported GGUFs, admission estimates host weights (including an optional
projector), context caches for every configured concurrent session, and working
buffers. The working allowance is at least 500 MiB, plus 1024 MiB when loading
a vision projector (calibrated against a 512px LFM CPU test, not a bound for all
projectors/resolutions). Missing architecture metadata
uses the existing conservative fallback. Automatic context starts at up to 4096
tokens and may decrease to 2048 before refusal. An explicit context is preserved
or refused, never silently reduced. `model.memory_plan()` exposes the selected
context, any reduction, the allocation breakdown and admission budget.
`runtime.memory_snapshot()` exposes the live limits before loading. These are
estimates and headroom heuristics, not a guarantee of peak RSS on every backend.

`Runtime::builder().resident_memory_budget_mb(4096)` sets an explicit inference
allocation, shared by runtime accounting and controller loads, helpers and
restores. It does **not** override live memory pressure or the process ceiling.
Zero denies local model admission. Budget checks precede initial load and reload;
initial-load refusal diagnostics include the estimate, allocation, process usage
and available memory in MiB. This estimate is not a guarantee of peak memory use.

## Async

Behind the `tokio` feature, with the same builders and the same types.
Decoding is a blocking native call, so the async surface runs it on a blocking
task and bridges events through a bounded channel rather than pretending
otherwise:

```rust,ignore
let response = model.turn(&mut session).user("hello").run_async().await?;

let mut stream = model.turn(&mut session).user("hello").stream_async().await?;
while let Some(event) = stream.next().await { /* the same Event */ }
let response = stream.finish().await?;
```

Dropping the stream cancels the generation.

## Embeddings and reranking

Not chat models, and not pretending to be: no session, no turn. They share
the runtime's settings and backends.

```rust,no_run
# fn main() -> gen2::Result<()> {
let runtime = gen2::Runtime::new()?;
let embedder = runtime.load_embedder("/models/embeddinggemma.gguf")?;
let vectors = embedder.embed(["first document", "second document"])?;

let reranker = runtime.load_reranker("/models/bge-reranker.gguf")?;
let ranked = reranker.rerank("how do I cancel?", ["office hours", "to cancel, open Settings"])?;
# let _ = (vectors, ranked);
# Ok(())
# }
```

## The root, and what lives below it

The crate root is exactly the surface above: `Runtime`, `Model`, `Session`,
`Message`, `ToolDefinition`, `ToolSet`, `ToolChoice`, `GenerationOptions`,
`Response`, `Event`, `Error`, `Result`, plus `gen2::load` and the builders a
turn returns. Supporting types sit in `gen2::{model, session, input, output,
event, tool_defs}`. Three modules hold everything else:

- **`gen2::advanced`** — local-only control: the full `GenSpec` and engine
  `Settings`, raw grammars, residency and hardware, the wire types behind
  `Message`, the controller, and a backend seam. A backend you write outside
  this crate registers through `Runtime::builder().backend(plugin)`;
  `crates/gen2-mlxcel` is one, and it is how the MLX fast path ships without
  a registry release.
- **`gen2::legacy`** — the previous facade. `Engine`, `Engine::chat`,
  `Engine::infer` and their types still work, as deprecated aliases with the
  replacement in every warning; the table in `gen2::legacy` maps each old
  name to its new one.
- **`gen2::agent`** — the loop above the inference core: `Agent`, executable
  `FunctionTool`s, approvals, budgets, steering, MCP servers, and the
  durable-agent journal. Behind the `agent` feature, on by default; with it
  off the crate is inference only. Deciding what invocation happens next is a
  harness's job, and nothing at the root needs this layer.

A fourth, `gen2::compat`, is hidden from the docs: the old module tree
(`compat::controller`, `compat::engine`, `compat::backend`, …) re-exported
under its old names so pio-app's `crate::gen2::…` paths resolve through one
`pub use gen2::compat::*;` shim — a list that shrinks as the host moves to the
root.

The controller can also live in another process or on another machine.
Implement the transport, and everything above it is unchanged:

```rust
use gen2::advanced::controller::{ControllerCmd, InferenceHandle, Placement, RemoteDispatch};

struct OverTheWire; // your socket, your peer, your queue

impl RemoteDispatch for OverTheWire {
    fn send(&self, _cmd: ControllerCmd) -> Result<(), String> { Ok(()) }
    fn label(&self) -> &str { "workshop-mac" }
}

let handle = InferenceHandle::remote(OverTheWire);
assert_eq!(handle.placement(), Placement::Remote("workshop-mac"));
```

---

## Things that will otherwise cost you an afternoon

- **`.greedy()` is not the default.** An unconfigured turn leaves `temperature`
  and `seed` unset, which means backend-default sampling with a random seed. The
  same prompt gives different text each run.
- **A thinking model's working is `reasoning()`, not `text()`.** Qwen3 and
  Gemma 4 with thinking on stream it as `ReasoningDelta`; it never lands in the
  prose. `.reasoning(ThinkingMode::Off)` on a turn (`gen2::model::ThinkingMode`)
  switches it off where the model allows.
- **Changing tools or the system prompt reopens the conversation.** Both live in
  the prompt prefix, so a change costs one re-prefill on the next turn. The
  alternative was ignoring the change without telling you.
- **A load that fails part-way leaves no model.** The path is checked before
  anything unloads, so a typo is refused up front. An out-of-memory mid-load
  cannot be undone.
- **Just drop the `Runtime` when you're done.** Each model's controller holds
  its backend on its own thread, and exiting while it runs aborts inside
  ggml's destructors. `Drop` stops and joins them for you.
- **A cancelled turn is a finish, not an error.** `finish_reason()` is
  `Cancelled`, `text()` holds what was generated before the stop, and the
  partial message is already in the session with an id.
- **Two clones of a `Model` are one model.** Handles are cheap and shareable;
  turns on them queue on one controller. Two `Session`s on one model are fine;
  one `Session` from two threads is not, and needs your own lock.

## Benchmarks

gen2 against `llama-bench` built from the same llama.cpp commit the crate links, on the same file; the method, the result schema and how to add a machine are in [benches/results/README.md](benches/results/README.md).

The [LFM3 runtime measurements](benches/results/embedded/hosts/lfm3/v1.2.0/README.md) cover first launch, warm requests, cancellation and memory across text, vision, audio and Omni. The table below measures throughput after warmup.

Rows at `abeec5a` use larger batches for blocking prompts on idle Metal devices. The `1c6b0fd` rows predate that change. A separate [Qwen3 comparison](benches/results/README.md#how-starting-context-affects-qwen3-decode) matches the starting context for decode.

<!-- bench:begin -->
| Model | Machine | tg128 gen2 (tok/s) | tg128 llama-bench (tok/s) | tg128 ratio | pp512 gen2 (tok/s) † | pp512 llama-bench (tok/s) | pp512 ratio † | TTFT (ms) | Gen2 | llama.cpp | Date |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| LFM3-1.7B Q4_K_M | Apple M4 Pro, 64 GB, macOS 26.3 (25D125) | 154.9 ± 1.1 | 155.9 ± 2.5 | 0.99 | 885 ± 8 | 2096 ± 4 | 0.42 | 577.5 ± 5.3 | `1c6b0fd` | `7b923e60` | 2026-12-21 |
| LFM3-1.7B Q4_K_M | Apple M4 Pro, 64 GB, macOS 26.3 (25D125) | 150.3 ± 0.4 | 150.0 ± 6.3 | 1.00 | 2009 ± 17 | 1960 ± 115 | 1.02 | 254.3 ± 2.1 | `abeec5a` | `7b923e60` | 2026-12-21 |
| Llama-3.2-3B-Instruct Q4_K_M | Apple M4 Pro, 64 GB, macOS 26.3 (25D125) | 92.5 ± 0.9 | 92.8 ± 2.3 | 1.00 | 454 ± 2 | 1042 ± 34 | 0.44 | 1133.3 ± 4.7 | `1c6b0fd` | `7b923e60` | 2026-12-21 |
| Llama-3.2-3B-Instruct Q4_K_M | Apple M4 Pro, 64 GB, macOS 26.3 (25D125) | 93.3 ± 1.0 | 95.2 ± 1.2 | 0.98 | 1049 ± 18 | 1031 ± 34 | 1.02 | 490.1 ± 8.7 | `abeec5a` | `7b923e60` | 2026-12-21 |
| Qwen3-0.6B Q4_K_M | Apple M4 Pro, 64 GB, macOS 26.3 (25D125) | 259.8 ± 2.6 | 287.1 ± 6.0 | 0.90 | 5451 ± 95 | 5757 ± 56 | 0.95 | 94.1 ± 1.7 | `abeec5a` | `7b923e60` | 2026-12-21 |

Median ± sample standard deviation over n=5 repetitions after one warmup, greedy, batch 1, both sides on the same GGUF and the same llama.cpp commit. Ratio is gen2 ÷ llama-bench. † pp512 through gen2 includes chat template + session setup, so it is reported, not targeted. TTFT is gen2's prefill-start-to-first-token; llama-bench has no equivalent. Raw samples, machine fingerprint and model hash: `benches/results/`.

1 result file marked `valid: false` (throttled or noisy) is not shown.
<!-- bench:end -->

## Backends

Pick at least one — or none, and bring your own: `gen2::advanced::plugin`
registers a backend built outside the crate, ahead of every built-in rule. A
build with no backend feature compiles; a load then fails at run time, naming
both ways out, unless a registered plugin claims the path. Three tiers, by
what the crate can stand behind.

**Tier 1 — supported.** Built and tested in CI on every push; the README's
claims are about these.

| Feature | Backend |
| --- | --- |
| `backend-llamacpp` | llama.cpp (GGUF). **Default.** Metal is on by itself on Apple silicon (`metal` is an alias kept for compatibility); `cuda` and `vulkan` are opt-in. |
| `backend-external-api` | OpenAI / Anthropic wire formats. Needs no C toolchain. |

**Mobile.** Supported the same way, on the platforms it exists for.

| Feature | Backend |
| --- | --- |
| `backend-litertlm` | LiteRT-LM (Google's on-device runtime), for `.litertlm` bundles. Loads Google's C ABI at run time — nothing is vendored, linked, or downloaded by a build. Point `GEN2_LITERTLM_LIBRARY` at the shared library, or install it where the platform loader finds it. |
| `backend-onnx` | ONNX Runtime GenAI text generation. Requires a GenAI bundle, a host-supplied GenAI 0.15.2 library (`GEN2_ONNX_LIBRARY`) and an ONNX Runtime API 31 library file (`ORT_LIB_PATH`). No native downloads during Cargo builds. CPU qualified on macOS arm64; other providers/platforms are not yet qualified. |

**Experimental.** mistral.rs builds and runs its no-model tests in CI, MLX
gets a clippy pass. Real-model verification is by hand and noted in the
conformance suite. Interfaces and defaults may change.

| Feature | Backend |
| --- | --- |
| `backend-mistralrs` | mistral.rs. GGUF, safetensors and UQFF in one backend. Claims only formats no other compiled backend takes. No per-request seed: `.seed()` under sampling is refused rather than ignored. `metal` and `cuda` forward to it. |
| `backend-mlx` | MLX (Apple Silicon). Needs the Metal Toolchain component. Do not combine with the mlxcel companion below: both link MLX C++. |

mlxcel, the Mac fast path, is not a feature: it lives in `crates/gen2-mlxcel`,
a workspace companion that is never published (mlxcel has no registry release,
and crates.io refuses git dependencies) and joins through the plugin seam —
`Runtime::builder().backend(gen2_mlxcel::plugin()).build()?.load(dir)`. Build
it with `cargo build -p gen2-mlxcel`.

Not a backend, but chosen alongside them:

| Feature | What |
| --- | --- |
| `tokio` | Async API. Off by default. |
| `agent` | `gen2::agent`, the loop above the inference core. On by default. |

llama.cpp, mistral.rs, MLX, LiteRT-LM and ONNX GenAI have been shown to generate
tokens. The former ONNX scaffold and Candle backend were removed; the new
ONNX backend runs native generation rather than declaring a scaffold ready.
Adding a backend never moves an existing one's models:
`backend-mistralrs` takes GGUF only where llama.cpp is absent and safetensors
only where MLX is, and `backend-litertlm` takes only the `.litertlm` bundles
nothing else can read. The conformance suite says which on every run, and fails
if that list goes stale.

### ONNX text generation

Enable `backend-onnx` and load a bundle directory with `genai_config.json`,
its declared decoder graph (usually `model.onnx` plus external weights),
`tokenizer.json` and a chat template. A graph alone is not a generation model;
plain encoder/classifier/audio ONNX graphs are not accepted. The existing
`backend-laya-onnx` decision API is separate and unchanged.

```sh
export GEN2_ONNX_LIBRARY=/runtime/libonnxruntime-genai.dylib
export ORT_LIB_PATH=/runtime/libonnxruntime.1.31.0.dylib
cargo run --features backend-onnx --example text_filler -- /models/woof-genai
```

The usual `gen2::load`, `generate`, `turn`, token stream and `structured::<T>`
work without backend-specific caller code. Native GenAI enforces JSON-schema,
regex and Lark constraints. CPU is selected when `gpu_layers = Some(0)`;
otherwise execution providers come from the bundle, not ggml/Metal defaults.
Each turn replays the transcript into a fresh native generator: there is no
cross-turn KV snapshot import or automatic context truncation. Prompt plus
output budget must fit the declared bundle context. Unsupported sampler
controls (min-p, DRY, XTC and frequency/presence/windowed penalties) fail
explicitly rather than being silently ignored.

Woof's published package has MLX/GGUF weights, not ONNX. The Apple-silicon
exporter in `tools/onnx/export_woof.py` reconstructs the text checkpoint from
MLX affine weights, reverses its convolution/norm transforms, checks every
tensor name and shape, then uses the GenAI Qwen3.5 text-only builder. INT4
re-quantizes the already-quantized source; it is not numerically identical to
the original. Export/runtime dependencies and qualification instructions are
in [tools/onnx/README.md](tools/onnx/README.md). Rust inference needs no Python.

LiteRT-LM's shipped runtime cannot report a bundle's context window, so state
it — `Runtime::builder().settings(settings)` with `settings.system.ctx_size`
set (`gen2::advanced::generation::Settings`). gen2 refuses the load rather
than guessing a number the controller would then plan against.

It asks for the GPU by default and falls back to the CPU through the same load
ladder every other backend uses — reported as `Degraded::GpuOffload`, not
hidden. What the GPU is worth on a given machine is a number for the benchmark
table above, not for this paragraph. It never asks for the NPU: that needs
vendor libraries for a specific chip, and without them the runtime accepts the
request and runs slower than the CPU.

`ios` and `android` carry it alongside llama.cpp. Nothing links: the runtime is
loaded through its C ABI at run time, so `cargo check --target
aarch64-apple-ios --features backend-litertlm` needs nothing but rustup, and CI
checks exactly that. Shipping the runtime itself is the host application's job
— Google publishes `liblitert-lm.so` for Android and a `CLiteRTLM` XCFramework
for iOS.

Use a checkout with its submodule initialized until the Gen2 wrapper packages
are available on the registry. CI runs a coordinated dry run for the native
bindings, Rust wrapper and runtime. See the [package checks](tools/package/README.md)
for the dependency and archive checksums.

```sh
cargo test
cargo check --no-default-features --features backend-external-api   # inference only, no agent layer
```

## Examples

```sh
cargo run --example hello                              # fetches a small model
cargo run --example minimal -- /path/model.gguf        # or hf:owner/repo
```

`hello` · `minimal` · `basic` · `tools` · `structured` · `chat_app` ·
`embeddings` · `fit` · `async_chat` (needs `tokio`) — and, on `gen2::agent`,
`agent` · `coding_agent` · `continuity`.

## Live tests

Unit tests never load a model. These do:

```sh
PIO_TEST_MODEL=/path/model.gguf \
PIO_TEST_TOOL_MODEL=/path/tool-capable.gguf \
PIO_TEST_SECOND_MODEL=/path/a-different-model.gguf \
PIO_TEST_EMBEDDER=/path/embedding-model.gguf \
  cargo test --test live_inference -- --test-threads=1
```

Default features, deliberately: on Apple silicon one of the tests,
`metal_is_on_by_default_on_apple_silicon`, asserts that the model landed on
the GPU with no `metal` feature on the command line. Add `--features tokio`
for the async tests.

`PIO_TEST_SECOND_MODEL` is a second, different chat model: the switching and
residency tests load it next to `PIO_TEST_MODEL` in one runtime and move a
session between the two.

Without the env vars they skip. With them set, a model that will not load or
will not decode fails the test. Serially, because otherwise the tests compete
for residency admission and each other's failures look like yours.

## License

MIT
