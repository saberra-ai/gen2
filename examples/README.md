# Gen2 examples

Run commands from the repository root. Supply a local GGUF for offline inference. The `hello` example downloads a model on its first run.

```sh
cargo run --locked --example basic -- /path/model.gguf
cargo run --locked --example chat_app -- /path/model.gguf
cargo run --locked --example embedded_runtime -- /path/model.gguf ./private-data "Hello"
```

## Rust applications

| Task | Source | Additional features or inputs |
| --- | --- | --- |
| First request | [hello](hello.rs), [minimal](minimal.rs), [basic](basic.rs) | Network for hello, local file for the others |
| Compare loaded backends | [compare_resident](compare_resident.rs) | Two local equivalents, enable `backend-mlx` for MLX |
| Chat and streaming | [chat_app](chat_app.rs), [async_chat](async_chat.rs) | `tokio` for async |
| Offline app | [embedded_runtime](embedded_runtime.rs), [index_catalog](index_catalog.rs), [fit](fit.rs) | Installed weights and private data directory |
| Reliability | [embedded_soak](embedded_soak.rs), [reload helper](embedded_soak/reload.rs) | See the soak runner for its settings |
| Typed output | [structured](structured.rs), [validated_stream](validated_stream.rs), [text_filler](text_filler.rs) | `validation` for checked streams, `backend-onnx` for ONNX bundles |
| Tool dispatch | [tools](tools.rs), [agent](agent.rs), [coding_agent](coding_agent.rs), [continuity](continuity.rs) | `agent` for the agent examples |
| Embeddings | [embeddings](embeddings.rs) | Compatible embedding weights |
| Draft decoding | [dflash2_bench](dflash2_bench.rs) | `llama-dflash2` and a compatible draft |
| Speech | [bark_transcribe](bark_transcribe.rs), [bark_benchmark](bark_benchmark.rs) | `asr-dynamic` |
| Speaker timelines | [nemotron_diarize](nemotron_diarize.rs), [nemotron_stream](nemotron_stream.rs) | `backend-diar-nemo` |
| Decisions | [laya_decisions](laya_decisions.rs), [laya_benchmark](laya_benchmark.rs) | `laya-dynamic` for desktop |
| Images | [image_generation](image_generation.rs) | `backend-stable-diffusion` and a native bridge |

## Reference applications

- [Offline distribution](offline_bundle/README.md)
- [SwiftUI and Android](embedded-mobile/README.md)
- [Swift desktop build](gen2-desktop/build.sh)
- [Mobile decisions](laya-mobile/README.md)
- [Godot village](gen2-village/README.md)
- [Python voice](local_voice.py)

See [application migration](../docs/site/migration.md) and [hardware compatibility](../docs/site/compatibility.md).
