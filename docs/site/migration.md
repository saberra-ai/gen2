# Migrate a reference application

## Rust chat applications

1. Replace a per-request legacy engine with one `Runtime` for each trust boundary. Load the selected local model once. Clone the model handle when a worker needs it.
2. Replace engine-owned chat history with a caller-owned `Session` for each conversation. Use [the chat worker](../../examples/chat_app.rs) to move generation and cancellation off the UI thread.
3. Consume streamed events and call `finish()`. Keep partial output distinct from a completed response.
4. Save the session after the turn settles. Follow [the embedded example](../../examples/embedded_runtime.rs) to reopen the same history after restart.

```rust
fn reply(model: &gen2::Model, chat: &mut gen2::Session, text: &str)
	-> gen2::Result<gen2::Response>
{
	model.turn(chat).user(text).max_tokens(128).full_context().run()
}
```

## Mobile applications using a hosted chat endpoint

1. Package an approved local GGUF in private storage. Follow the [SwiftUI and Android examples](../../examples/embedded-mobile/README.md) for the model location and native build.
2. Replace the HTTP request with an [ABI v1 handle](../../bindings/gen2-ffi/README.md) per conversation. Inspect the plan before loading. Run polling and handle shutdown on a worker.
3. Forward cancellation when the screen closes. Keep polling until a terminal event or close the handle to discard pending output.
4. Test with networking disabled. Verify a second turn retains the first answer. Exercise cancellation, a missing model, and an insufficient memory budget.

## Before rollout

Keep a copy of the original saved histories. Compare the old and new applications on the same prompts, output limits, and devices. Check [defaults and compatibility](stability.md) before switching users.
