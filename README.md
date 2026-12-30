# Gen2

**Gen2 runs language models inside your application.** Load a local GGUF file
to generate text, stream replies or extract structured data offline. You
don't need a server or an API key.

Start with a model path. Gen2 checks available memory, chooses a context
size and schedules requests. If you ship several models, you can set a
memory budget and ask the execution planner which model it would load
and why.

[Quickstart](#quickstart) · [Execution planner](#execution-planner) · [Streaming](#streaming) · [Bindings](bindings/README.md) · [Benchmarks](#benchmarks) · [Handbook](docs/site/index.md)

## Quickstart

Add Gen2 to an existing Rust application. The default build includes llama.cpp
for GGUF files. Use the Git dependency while the registry release is pending.

```toml
[dependencies]
gen2 = { git = "https://github.com/saberra-ai/gen2" }
```

Place a compatible chat model at `model.gguf` in your working directory.
Save this as `src/main.rs` and run `cargo run --release`.

```rust,no_run
fn main() -> gen2::Result<()> {
    let model = gen2::load("model.gguf")?;
    let answer = model.generate("Suggest three names for a neighborhood bakery.").text()?;
    println!("{answer}");
    Ok(())
}
```

Keep the model handle for subsequent requests. Cloning it shares the weights.
Run loading and generation on a worker thread in a UI application.

### Try it from a checkout

```sh
git clone --recurse-submodules https://github.com/saberra-ai/gen2.git
cd gen2
cargo run --release --example hello
```

[hello](examples/hello.rs) downloads Qwen3 0.6B Q4_K_M (about 400 MB)
on first use, then prints the answer, timings and device placement. To use
an existing model offline, run `cargo run --release --example hello -- /path/to/model.gguf`.

### Build requirements

The default build needs a Rust toolchain that supports the 2024 edition,
a C++ compiler, CMake and libclang.

| Platform | Native build tools |
| --- | --- |
| macOS | Xcode Command Line Tools (`xcode-select --install`) and `brew install cmake` |
| Ubuntu / Debian | `sudo apt-get install build-essential cmake libclang-dev` |
| Windows | Visual Studio Build Tools with C++, CMake and LLVM. Set `LIBCLANG_PATH` to LLVM's `bin` directory. |

Metal is enabled on Apple silicon. Release builds [precompile shaders](docs/metal-startup.md)
when the Xcode Metal tools are available. NVIDIA users can enable `cuda`.
For a smaller feature set, use `default-features = false, features = ["inference-only"]`
in the dependency to omit the Hub client and agent layer.

To speed up repeated native builds, point `CMAKE_C_COMPILER_LAUNCHER` and
`CMAKE_CXX_COMPILER_LAUNCHER` at [sccache](https://github.com/mozilla/sccache).

For other languages, start with [Python](bindings/gen2-python/README.md),
[Node.js](bindings/gen2-node/README.md), [C and C++](bindings/gen2-ffi/README.md)
or the [mobile examples](examples/embedded-mobile/README.md).
The [CLI](docs/operations.md) can inspect and run a local model before you
integrate it into an application.

## Execution planner

Use `gen2::load` when you know the file. Use `Runtime::auto` when several
local models could handle the same request. For example, a writing app can
allow two models, require at least 2,048 context tokens and limit managed
resident memory to 4 GiB.

```rust,no_run
use gen2::{Runtime, planning::{Candidate, Task}};

fn main() -> gen2::Result<()> {
    let runtime = Runtime::builder()
        .include_meta(false)
        .resident_memory_budget_mb(4096)
        .catalog([
            Candidate::local("compact", "models/compact.gguf"),
            Candidate::local("large", "models/large.gguf"),
        ])
        .execution_history(16)
        .build()?;

    let request = runtime.auto()
        .offline()
        .task(Task::Assistant)
        .context_at_least(2048)
        .expected_output_tokens(64);

    println!("{}", request.explain()?);
    let model = request.load()?;
    let reply = model.generate("Suggest three titles for a book about tides.")
        .max_tokens(64)
        .run()?;
    println!("{}", reply.text());

    if let Some(report) = reply.execution_report() {
        if let Some(analysis) = runtime.explain_analyze(report.request_id) {
            println!("{analysis}");
        }
    }
    Ok(())
}
```

In a run on an Apple M4 Pro, Qwen3 0.6B (`compact`) and Llama 3.2 3B
(`large`) both fit the budget at Q4_K_M. This excerpt from `explain()`
shows why the planner chose Qwen3. Its estimated memory use was about
half that of Llama.

```text
Selected  compact
Expected output  64 tokens
Context 2048 tokens, 3 sessions
Estimate 1556 MiB (weights 384, context 672, working 500)
Quota 4096 MiB
large  llama.cpp  Some("Q4_K_M")  Off  []
Outranked on Memory
Estimate 3098 MiB (weights 1926, context 672, working 500)
```

- **Before loading**, `explain()` shows the choice and why alternatives were
  rejected. A preview reserves no memory. Calling `load()` on the same
  request preserves the choice and rechecks the file and available resources.
- **During execution**, Gen2 schedules work against the runtime's limits.
  `expected_output_tokens` is a planning hint. `max_tokens` caps generation.
- **After the reply**, `explain_analyze` compares the plan with observed work.
  The example retains the latest 16 execution records.

`Candidate::local` assumes your application has verified each file.
Use `Candidate::verified_local` with an approved SHA-256 digest or
[index an installed catalog](docs/embedded-runtime.md#index-an-approved-local-catalog).
To set a quality floor, supply task scores with `Candidate::quality` and
call `min_quality` on the request. These scores come from your app.
Automatic catalog selection currently covers local llama.cpp text models.
For a choice across engines, see [local routing](docs/operations.md#choose-between-local-engines-before-loading).

**Try the planner with one GGUF.** This example prints the plan, streams the
answer and saves the conversation. Run it again with the same private
directory to continue the session.

```sh
GEN2_EXPLAIN_ANALYZE=text cargo run --release --example embedded_runtime -- \
  /path/to/model.gguf ./private-chat "Suggest three titles for a book about tides."
```

[Planner options](docs/embedded-runtime.md#make-the-load-decision-explicit) · [Execution reports](docs/embedded-runtime.md#explain-a-completed-turn) · [Runnable example](examples/embedded_runtime.rs)

## A conversation

One `Runtime` can manage multiple models. Each `Session` holds an independent
transcript. Use a separate session for each conversation and reuse the same
`Model` handle across them.

```rust,no_run
use gen2::{Model, Session};

fn chat(model: &Model) -> gen2::Result<()> {
    let mut session = Session::new().with_system("Keep your answers short.");
    model.turn(&mut session).user("I'm planning a weekend in Kyoto.").run()?;
    let reply = model.turn(&mut session).user("What should I see on foot?").run()?;
    println!("{}", reply.text());
    Ok(())
}
```

Use `generate` for an independent request and `turn` for a conversation.
A response exposes text, reasoning when available, the finish reason and
token usage. Use `greedy()` for greedy decoding. By default, the backend
chooses sampling settings. A thinking model can emit `ReasoningDelta`
separately from visible text. Use `reasoning(gen2::model::ThinkingMode::Off)`
where the model supports it. Changing the system prompt or tools can require
processing the prompt again on the next turn.

In Gen2 0.x, local llama.cpp prompts include Pio Chat metadata by default.
Use `Runtime::builder().include_meta(false)` when your application supplies
its own [identity and context](docs/embedded-runtime.md#choose-the-applications-prompt-context).

## Streaming

`stream()` returns text, reasoning and tool calls as distinct events. Send
the cancellation handle to the UI and consume events on a worker.

```rust,no_run
use gen2::{Event, Model, Session};

fn stream_answer(model: &Model, session: &mut Session) -> gen2::Result<()> {
    let mut stream = model.turn(session).user("Give me a walking route.").stream()?;
    let cancel = stream.canceller(); // A UI can call cancel.cancel() on another thread.

    for event in stream.by_ref() {
        match event? {
            Event::TextDelta(text) => print!("{text}"),
            Event::ToolCallStart { name, .. } => println!("[{name}]"),
            _ => {}
        }
    }
    let response = stream.finish()?;
    println!("\nFinished with {:?}", response.finish_reason());
    Ok(())
}
```

Call `cancel.cancel()` to stop an active turn. Finish draining the stream
to get the partial response. Check for `FinishReason::Cancelled` and use
`session.remove_message(id)` if the partial reply should leave the conversation.

### Async

Enable the `tokio` feature for `run_async()` and `stream_async()`.
Gen2 runs blocking native work on a worker and delivers events through a
bounded channel. Dropping the stream cancels generation.
See [async_chat](examples/async_chat.rs).

## Typed output

For these examples add `schemars = "1"` and
`serde = { version = "1", features = ["derive"] }` to your dependencies.

```rust,no_run
#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Ticket {
    subject: String,
    urgent: bool,
}

fn classify(model: &gen2::Model) -> gen2::Result<Ticket> {
    model.generate("Extract a ticket from: My account is locked before a demo.")
        .greedy()
        .structured()
}
```

Supported backends can constrain decoding to the schema. The `validation`
feature adds [checked streaming results](docs/embedded-runtime.md#stream-a-checked-result).
Treat deltas as provisional until validation completes.

## Tools

A turn can propose an action. Your app validates arguments, checks permissions,
runs the tool and returns its result. This example uses a simulated weather
report and permits one round of calls.

```rust,no_run
use gen2::{Model, Session, ToolDefinition, ToolSet};

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Weather { city: String }

fn forecast(model: &Model) -> Result<(), Box<dyn std::error::Error>> {
    let tools = ToolSet::new().with(
        ToolDefinition::new("get_weather")
            .description("Current weather for a city")
            .input_schema::<Weather>(),
    );
    let mut session = Session::new().with_tools(tools);
    let reply = model.turn(&mut session).user("What's the weather in Paris?").run()?;
    if reply.tool_calls().is_empty() {
        println!("{}", reply.text());
        return Ok(());
    }

    for call in reply.tool_calls() {
        if call.name() != "get_weather" {
            return Err("unknown tool".into());
        }
        let args: Weather = call.parse_arguments()?;
        session.push_tool_result(call.id().as_str(), format!("{}: 18°C, clear", args.city));
    }
    println!("{}", model.turn(&mut session).run()?.text());
    Ok(())
}
```

The follow-up turn reads the tool results already in the session.
See [tools](examples/tools.rs) for a full loop and [agent](examples/agent.rs)
for a harness that manages tool execution.

## Sessions are lossless

A session keeps an event log and a current view of the conversation.
You can undo edits, restore earlier context or fork a branch. Use
[SessionStore](docs/session-residency.md) to persist conversations across
restarts. For direct JSON serialization add `serde_json = "1"`.

```rust
use gen2::{Message, Session};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut session = Session::new();
    let original = session.push_user("helo");
    let fixed = session.replace_message(original, Message::user("hello"))?;
    assert_eq!(session.messages().len(), 1);
    assert_eq!(session.all_messages().len(), 2);

    session.replace_messages([Message::user("Summary: we greeted each other.")])?;
    session.restore_context([fixed])?;
    let branch = session.fork();
    let json = serde_json::to_string(&branch)?;
    Ok(())
}
```

Store serialized sessions privately. They include historical messages,
even after those messages leave the active context.

## Run LFM3-Omni-2B in process

Load the GGUF and its matching projector. LFM3 Omni supports text, images,
audio and video frames. For speech synthesis, play each chunk at the sample
rate it reports.

```rust,no_run
use gen2::{Event, Runtime, output::OutputMode};

fn main() -> gen2::Result<()> {
    let runtime = Runtime::new()?;
    let model = runtime.load_with_projector(
        "LFM3-Omni-2B-Q4_K_M.gguf",
        "mmproj-LFM3-Omni-2B-Q4_K_M.gguf",
    )?;
    let mut stream = model.generate("Good morning.")
        .system("Perform TTS in American English using a female voice.")
        .output_mode(OutputMode::Speech)
        .stream()?
        .without_collected_speech();

    for event in stream.by_ref() {
        if let Event::SpeechDelta(chunk) = event? {
            println!("{} samples at {} Hz", chunk.samples.len(), chunk.sample_rate);
        }
    }
    stream.finish()?;
    Ok(())
}
```

`without_collected_speech()` avoids keeping a second copy of the audio in
the final response. If the device has idle time before the first request,
`model.prepare_speech()?` runs one synthetic step in a disposable session.
It [reduces the wait after submission](docs/plans/matrix-verification.md#speech-preparation)
on the measured Mac but increases total cold latency. Skip it if a user is
already waiting.

### Run a voice turn

```rust,no_run
use gen2::{Model, Response, Session, VoiceInput, output::SpeechChunk};

fn voice_turn(
    model: &Model,
    session: &mut Session,
    capture: impl IntoIterator<Item = gen2::Result<Vec<f32>>>,
    play: impl FnMut(&SpeechChunk) -> gen2::Result<()>,
) -> gen2::Result<Response> {
    model.turn(session).voice(VoiceInput::new(capture, 48_000, 2), play)
}
```

Run this on a worker. The app supplies normalized, interleaved stereo PCM
at 48 kHz and decides when capture ends. Gen2 downmixes and resamples during
capture, then streams the reply. For recorded audio, use `Input::audio_pcm`
with mono 16 kHz PCM. For video, supply `input::Video::new` with frames at
2 fps and an aligned mono soundtrack.

[Task prompts](https://huggingface.co/LiquidAI/LFM3-Omni-2B#usage-examples) · [Model files](https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/tree/main) · [Recorded voice example](examples/local_voice.py)

## Embeddings and reranking

Retrieval models share the runtime's resources and work independently of chat
sessions.

```rust,no_run
fn retrieve(runtime: &gen2::Runtime) -> gen2::Result<()> {
    let embedder = runtime.load_embedder("/models/embeddinggemma.gguf")?;
    let vectors = embedder.embed(["first document", "second document"])?;

    let reranker = runtime.load_reranker("/models/bge-reranker.gguf")?;
    let ranked = reranker.rerank("how do I cancel?", ["office hours", "open Settings to cancel"])?;
    Ok(())
}
```

## Models from Hugging Face

The default `hf` feature accepts a repository, a quantization tag or an
exact filename. For example, `hf:unsloth/Qwen3-0.6B-GGUF:Q8_0` selects Q8_0.
Use a local path for a model bundled with your application.

```rust,no_run
fn main() -> gen2::Result<()> {
    let model = gen2::load("hf:unsloth/Qwen3-0.6B-GGUF")?;
    let reply = model.generate("Write a one-sentence story.")
        .system("Write terse speculative fiction.")
        .temperature(0.8)
        .max_tokens(128)
        .run()?;
    println!("{}", reply.text());
    Ok(())
}
```

Gen2 checks `GEN2_MODELS_DIR`, then `HF_HUB_CACHE`, then the platform
cache directory. Cached files can be reused offline. Set `HF_TOKEN` for
gated repositories. Use `gen2::hf::HfModel` to specify a file, projector,
cache directory or download progress callback.

## Will it fit?

Use `ModelInfo` to inspect a GGUF header without loading its weights.

```rust,no_run
use gen2::advanced::{fit::ModelInfo, runtime::HardwareProfile};

fn main() -> gen2::Result<()> {
    let info = ModelInfo::read("model.gguf")?;
    let hardware = HardwareProfile::detect();
    println!("{:?}", info.fits(&hardware, Some(8192)));
    Ok(())
}
```

A model can support the requested context and still exceed the available
memory. For supported GGUFs, Gen2 estimates weights, projector, per-session
caches and working buffers. An explicit context must fit. Automatic context
can shrink to stay within budget.

| Inspect | What it tells you |
| --- | --- |
| `runtime.memory_snapshot()` | Current limits, headroom and available memory |
| `model.memory_plan()` | Chosen context, any reduction and estimated allocations |
| `model.load_explanation()` | The planner's recorded choice |
| `model.load_admission()` | Whether this load reused resident weights |

`resident_memory_budget_mb` limits managed allocations across initial loads,
helpers and restores. Live pressure and the process ceiling still apply.
Estimates cannot guarantee a maximum process RSS. See [resource changes](docs/embedded-runtime.md#handle-resource-changes)
and the [memory measurements](docs/plans/matrix-verification.md#memory-and-scheduling).

### Desktop memory policy

On desktop the default system reserve is 1/16 of physical RAM, bounded to
512–4,096 MiB. The process ceiling is at most 75% of physical RAM.
`Runtime::builder().desktop_memory_policy(512, 1024)` requests 512 MiB
of headroom and up to 1,024 MiB of extra admission allowance for paging.
Paging can increase latency. It requires a reliable OS commit probe
(currently Windows), is capped at 1/8 of RAM and 2,048 MiB, and turns off
below 256 MiB of available physical RAM. Mobile ignores these settings.

## Backends

| Cargo feature | Use it for | Deployment notes |
| --- | --- | --- |
| `backend-llamacpp` (default) | Local GGUF models | Metal on Apple silicon. Optional `cuda` or `vulkan`. |
| `backend-external-api` | OpenAI Chat Completions, Responses, Anthropic Messages and Gemini | Disable default features for an endpoint-only build. |
| `backend-litertlm` | Local `.litertlm` bundles | Supply the LiteRT-LM shared library and set the context size explicitly. |
| `backend-onnx` | [ONNX Runtime GenAI text bundles](tools/onnx/README.md) | Supply both native libraries. CPU tested on macOS arm64. |
| `backend-mistralrs` | GGUF, safetensors and UQFF | Experimental. Sampling with a per-request seed is unsupported. |
| `backend-mlx` | MLX on Apple silicon | Experimental. Requires the Metal toolchain. |

Use `model.capabilities()` to check what a loaded model supports. The
[compatibility guide](docs/site/compatibility.md) covers platform requirements.
Register a custom backend with `Runtime::builder().backend(plugin)`.
The [mlxcel companion](crates/gen2-mlxcel) demonstrates this interface.
Build it separately from `backend-mlx` because both link MLX C++.

### LiteRT-LM and ONNX

For LiteRT-LM, set `GEN2_LITERTLM_LIBRARY` or install the library on the
loader path. Specify `settings.system.ctx_size` through
`Runtime::builder().settings(settings)` because the runtime cannot report
the bundle's context window. Mobile hosts supply the native library.

ONNX text generation needs a GenAI bundle with `genai_config.json`, its
decoder, tokenizer and chat template. Set `GEN2_ONNX_LIBRARY` to ONNX
Runtime GenAI 0.15.2 and `ORT_LIB_PATH` to the ONNX Runtime 1.31 library.
Each turn replays the transcript into a fresh generator. The prompt and
output budget must fit the declared context.

### A hosted model on the same interface

Enable `backend-external-api` and explicitly connect to a provider.
The provider receives the requests you send through this model.
See [hosted inference and local-first fallback](docs/cloud.md) for native tools,
JSON schemas, provider options, usage, and Rust, Swift, Python and Node examples.

```rust,no_run
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let runtime = gen2::Runtime::new()?;
    let model = runtime.openai()
        .base_url("https://api.openai.com/v1")
        .api_key(std::env::var("OPENAI_API_KEY")?)
        .model("gpt-5-mini")
        .connect()?;
    println!("{}", model.generate("Explain a database index.").text()?);
    Ok(())
}
```

### Other workloads

| Workload | Guide |
| --- | --- |
| Image generation | [Stable Diffusion backend, Metal bridge and memory policy](docs/image-generation.md) |
| Speech recognition | [Bark 2.0 on ONNX CPU](tools/bark/README.md) |
| Classification and scoring | [Experimental Laya decision API](tools/laya/README.md) |
| Agents and tool execution | [Agent example](examples/agent.rs) and [coding agent](examples/coding_agent.rs) |
| Standard draft models, DFlash2 and native multi-token prediction | [Speculative decoding](docs/plans/dflash2-inprocess.md) and [verification results](docs/plans/native-draft-and-scheduling.md) |

## Benchmarks

### Cold starts and resident requests

Measure the time a user waits on the first request separately from speed
after a model is resident. From a checkout with a local model, run

```sh
./gen2 bench --suite cold --model /path/to/model.gguf
```

On an Apple M4 Pro, a [Qwen3 0.6B startup trace](docs/plans/matrix-verification.md#metal-library-selection)
attributed 11.32 seconds of an 11.73-second reply to Metal source compilation.
All 30 launches with automatic precompilation loaded the binary library.
The slowest complete reply in that group took 604 ms. Its median was
407 ms versus 311 ms for the source group under different host loads.
These runs show the compilation stall can be avoided on this device.
They don't establish a median speedup. The compiled library added 20.4 MiB.

The [LFM3 measurements](benches/results/embedded/hosts/lfm3/v1.2.0/README.md)
cover first launch, resident requests, cancellation and memory for text,
vision, audio and Omni. See [how to measure your own workload](benches/README.md).

### Warm throughput against llama.cpp

The table compares the same GGUF and llama.cpp revision after warmup.
At `abeec5a`, median decode throughput was 100% of llama-bench for LFM3
1.7B, 98% for Llama 3.2 3B and 90% for Qwen3 0.6B on this machine.
The TTFT column starts at prefill and excludes model loading.

Rows at `abeec5a` use larger batches for blocking prompts on idle Metal
devices. The `1c6b0fd` rows predate that change. See the [measurement
method](benches/results/README.md) and the [matched-context Qwen3 comparison](benches/results/README.md#how-starting-context-affects-qwen3-decode).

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

## Examples

Browse [runnable examples](examples/README.md) or start with one of these.

| Goal | Example |
| --- | --- |
| Stream a reply and continue the conversation | [minimal](examples/minimal.rs) |
| Inspect a plan and persist a session | [embedded_runtime](examples/embedded_runtime.rs) |
| Check a model against the device | [fit](examples/fit.rs) |
| Parse structured output | [structured](examples/structured.rs) |
| Ship a local model with an application | [Offline bundle](examples/offline_bundle/README.md) |
| Share one model across many characters | [Godot village](examples/gen2-village/README.md) |

For lower-level integration, `gen2::advanced` exposes engine settings,
grammars, residency controls and custom backends. You can also implement
`RemoteDispatch` to forward controller commands through your own transport.
This stub demonstrates how a handle reports its placement.

```rust
use gen2::advanced::controller::{ControllerCmd, InferenceHandle, Placement, RemoteDispatch};

struct OverTheWire;

impl RemoteDispatch for OverTheWire {
    fn send(&self, _cmd: ControllerCmd) -> Result<(), String> {
        Err("transport not connected".into())
    }
    fn label(&self) -> &str { "workshop-mac" }
}

let handle = InferenceHandle::remote(OverTheWire);
assert_eq!(handle.placement(), Placement::Remote("workshop-mac"));
```

## Live tests

Run `cargo test --locked --doc` to check the Rust examples in this README.
For live inference, supply model paths and run the suite serially so that
tests don't compete for the same memory budget.

```sh
PIO_TEST_MODEL=/path/model.gguf \
PIO_TEST_TOOL_MODEL=/path/tool-capable.gguf \
PIO_TEST_SECOND_MODEL=/path/a-different-model.gguf \
PIO_TEST_EMBEDDER=/path/embedding-model.gguf \
  cargo test --locked --test live_inference -- --test-threads=1
```

Cases skip when their model variable is unset. A bad path fails the test. Use
a different chat model for `PIO_TEST_SECOND_MODEL` to test switching and
residency. Add `--features tokio` before the test arguments for async tests.

[API design](api_spec.md) · [API stability](docs/site/stability.md) · [Migration guide](docs/site/migration.md) · [1.0 proposal](docs/plans/gen2-1.0-api.md) · [Package checks](tools/package/README.md) · [Engineering matrix](docs/plans/engineering-matrix.md)

## License

[MIT](LICENSE)
