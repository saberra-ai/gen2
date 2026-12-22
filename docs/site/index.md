# Run Gen2 offline

Use a local model with a Rust application or a native binding. These pages and the example sources work without a network connection. Links marked ↗ lead to external references.

## Start with an installed model

Run this command from a Gen2 checkout with the model and build dependencies already installed.

```sh
cargo run --locked --offline --example minimal -- /path/to/model.gguf
```

Read [the example source](../../examples/minimal.rs) to see how the application streams text and retains the conversation. For a complete setup, follow [Embed offline text generation](../embedded-runtime.md).

## Choose your next step

| Goal | Guide |
| --- | --- |
| Install the CLI and inspect plans | [Operations](../operations.md) |
| Pick a model and device | [Compatibility matrix](compatibility.md) |
| Keep conversations through restarts | [Session storage](../session-residency.md) |
| Check a structured response | [Request schemas](../request-schemas.md) |
| Move an existing app to Gen2 | [Migration guide](migration.md) |
| Review an upgrade | [API stability](stability.md) |
| Find a runnable implementation | [Example index](../../examples/README.md) |
