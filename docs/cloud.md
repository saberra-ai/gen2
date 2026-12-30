# Hosted inference and local-first fallback

Enable `backend-external-api` in Rust. Keep the default features for local llama.cpp plus hosted inference. For an endpoint-only build, set `default-features = false`. Cloud access is explicit. A remote turn sends its active transcript, system prompt, supplied tools and tool results to the configured endpoint. Use HTTPS for hosted services, keep keys out of URLs, and choose the endpoint in trusted application code.

| Rust builder | SDK provider | API root | Protocol |
| --- | --- | --- | --- |
| `runtime.openai()` | `openai` | `https://api.openai.com/v1` or compatible root | Chat Completions |
| `runtime.responses()` | `responses` | `https://api.openai.com/v1` | Responses with `store: false` |
| `runtime.anthropic()` | `anthropic` | `https://api.anthropic.com/v1` | Messages |
| `runtime.gemini()` | `gemini` | `https://generativelanguage.googleapis.com/v1beta` | streamGenerateContent, bare model ID |

All four adapters use streaming text and native function calls. Chat Completions makes a connectivity probe to `/models`. Credentials and model availability are checked on generation. Provider support for schemas, tools and effort levels depends on the chosen model. Hosted media and embeddings are outside these adapters.

## Rust

```rust
use gen2::{Runtime, Session, ToolDefinition, ToolSet, cloud::{Options, Pricing}};

let runtime = Runtime::new()?;
let model = runtime.responses()
    .base_url("https://api.openai.com/v1")
    .model(std::env::var("OPENAI_MODEL")?)
    .api_key(std::env::var("OPENAI_API_KEY")?)
    .options(Options { retries: 1, timeout_ms: 30_000, ..Default::default() })
    .connect()?;

let tools = ToolSet::new().with(ToolDefinition::new("get_color")
    .description("Look up the selected color")
    .schema(serde_json::json!({"type":"object","properties":{},"additionalProperties":false})));
let mut chat = Session::new().with_tools(tools);
let reply = model.turn(&mut chat).user("What color is selected?").run()?;
if reply.finish_reason() == &gen2::output::FinishReason::ToolCall {
    for call in reply.tool_calls() {
        if call.name() != "get_color" || call.arguments() != &serde_json::json!({}) {
            return Err("unexpected call".into());
        }
        chat.push_tool_result(call.id(), "blue");
    }
    let answer = model.turn(&mut chat).tool_choice(gen2::ToolChoice::None).run()?;
    println!("{}", answer.text());
}
// Example rates only. Supply your own contract prices per million tokens.
let estimate = reply.estimated_cost_usd(Pricing { input: 1.0, output: 2.0 });
```

Use `turn.stream()` for provisional `ToolCallStart`, `ToolCallArgumentsDelta` and `ToolCallEnd` events. Wait for a successful tool-call finish, validate arguments and authorize each action before executing. The optional `agent` feature exposes `Agent::on` for automatic dispatch of registered tools. Choose its approval policy explicitly. Chat Completions can stream interleaved calls. Gemini returns complete argument objects. Gen2 keeps signed provider blocks for recent calls in memory on the originating session and model. Switching remote models, clearing, forking or deserializing a session can require a fresh tool round. The replay buffer holds up to 128 records or 8 MiB.

Use `generate(...).structured::<T>()` for derived JSON Schemas, or `turn.provider_schema(schema)?.run()` for an explicit schema. OpenAI strict schemas require all declared fields and close objects by default. Use nullable fields for optional values. Gen2 sends the schema to the provider and surfaces provider errors. Check the finish reason and validate application semantics. Local exact-context guarantees such as `validated_json` still require a qualified local backend.

Native schemas are enabled for Responses, Messages, Gemini and Chat Completions at `api.openai.com`. For other Chat Completions endpoints, `Options::default()` preserves prompt-based typed extraction. Enable `native_schema`, `completion_tokens` (use `max_completion_tokens`) and `include_usage` individually as supported. The official OpenAI root enables all three. Optional `effort` accepts `low`, `medium` or `high` on supported models. This requests provider reasoning effort without exposing private reasoning as text.

Retries default to zero. Set `retries` from 0 to 5 to retry HTTP 429, 500, 502, 503 and 504 before streaming. Backoff starts at 250 ms and doubles. Integer `Retry-After` values up to 30 seconds take precedence. Longer or unrecognized values return the error. An accepted stream or an ambiguous transport failure is never automatically replayed. Each generation attempt has a separate `timeout_ms` (1 to 600000, default 300000). Blocking reads may delay cancellation. A retry can incur additional charges.

`response.stats().provider_usage()` indicates whether both token counts were reported. Missing usage produces no cost estimate. Flat-rate estimates include reported cached input and reasoning output tokens at the supplied input/output rates. Cache discounts, tiering and non-token fees require separate billing logic.

## Local-first privacy

```rust
use gen2::cloud::{Privacy, Routed};

let result = local.local_first("Summarize this public text", 256,
    Privacy::AllowPromptOnCapacity, || Ok(model.clone()))?;
match result {
    Routed::Local(reply) => println!("{}", reply.text()),
    Routed::Cloud { cause, response } => println!("{cause:?} {}", response.text()),
}
```

The local handle must already exist. The default policy is `LocalOnly`. The opt-in policy invokes the fallback closure only on local busy, capacity, resource or load failure before the stream starts. Build the remote model inside the closure to defer even its connection probe. `local_first_stream` returns the selected route and stream. Only the standalone prompt is sent. No conversation history, tools, results or partial local output accompany it. Normal local turns always stay local.

## Swift, Python and Node

Build the matching native library. Add `--no-default-features` for hosted-only use.

```sh
cargo build --locked --manifest-path bindings/gen2-ffi/Cargo.toml --features external-api
export GEN2_LIBRARY="$PWD/bindings/gen2-ffi/target/debug/libgen2_ffi.dylib"
# Use libgen2_ffi.so on Linux. Link Swift against the same directory.
```

The C extension advertises `GEN2_FEATURE_CLOUD`. `gen2_v1_connect` returns a loaded handle. Existing text methods still work. `gen2_v1_start_cloud` accepts a JSON request and a positive output limit. Use the standard poll, wait, cancellation and close functions. The shared event format carries `text`, `tool_start`, `tool_delta`, `tool_call` and a final `finish` record with optional `usage` and `estimated_cost_usd`. The [binding tests](../bindings/tests/cloud) show each language completing a two-turn tool exchange.

### Swift

Call blocking operations off the UI thread. Supply a provider model ID and key from the host.

```swift
import Foundation
import Gen2

let endpoint = CloudEndpoint(provider: .responses,
    baseURL: URL(string: "https://api.openai.com/v1")!, model: modelID, apiKey: key)
let chat = try Session(cloud: endpoint)
defer { chat.close() }
var request = CloudRequest(prompt: "Name a primary color.")
request.schema = #"{"type":"object","properties":{"color":{"type":"string"}}}"#
try chat.startCloud(request, tokens: 256)
while true {
    let event = try chat.next()
    print(event.json)
    if event.done { break }
}
```

### Python

```python
from gen2 import Gen2

async def ask(model_id, key):
    with Gen2().connect(provider="responses", base_url="https://api.openai.com/v1",
                        model=model_id, api_key=key) as chat:
        async for event in chat.cloud_events({"prompt": "Describe a binary tree."}, tokens=256):
            print(event)
```

### Node

```js
const { connect } = require('gen2-node')
async function ask(model, api_key) {
  const chat = await connect({ provider: 'responses', base_url: 'https://api.openai.com/v1', model, api_key })
  try {
    for await (const event of chat.cloudEvents({ prompt: 'Describe a binary tree.' }, { tokens: 256 })) {
      console.log(event)
    }
  } finally {
    await chat.close()
  }
}
```

The endpoint object accepts `options` with the same fields as Rust. Each request can supply `system`, `prompt`, `tools` (name, description and input_schema), `tool_choice` (auto, none, required or a name), `results` (id and result strings), `schema` and `pricing` (input and output). Send the tools to offer on each turn.

For fallback on a loaded **local** session, pass `{"prompt":"…","allow_prompt_on_capacity":endpoint}` using the corresponding language object. In Swift set `request.allowPromptOnCapacity = endpoint`. The terminal record includes `route` and, for escalation, `fallback_reason`. The existing local session stays untouched.

## Verification

```sh
cargo test --locked --no-default-features --features backend-external-api,agent --test cloud
python3 bindings/tests/cloud/run.py
```

The cross-language test uses a loopback provider and requires Node, Swift and the native library above. Set `PIO_TEST_MODEL` to a local chat GGUF with a hybrid build to also test local generation and an explicit pressure-triggered fallback. These tests require no cloud credentials.

An optional live schema check sends a fixed arithmetic prompt and may incur charges. For an authorized run, supply `GEN2_CLOUD_PROVIDER`, `GEN2_CLOUD_ROOT`, `GEN2_CLOUD_MODEL` and `GEN2_CLOUD_KEY` through the environment. Run `cargo test --locked --no-default-features --features backend-external-api --test cloud live_provider_schema -- --ignored`. Ordinary test runs skip this check.
