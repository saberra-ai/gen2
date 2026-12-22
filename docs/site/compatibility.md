# Model and hardware compatibility

Each row identifies the evidence for one configuration. Match the model variant, backend, and target before relying on a result.

| Model or workload | Hardware and runtime | Evidence | Qualification boundary |
| --- | --- | --- | --- |
| Qwen3 0.6B Q4_K_M | Apple silicon macOS, llama.cpp CPU | [Embedded checks](../plans/gen2-1.0-api.md#verification-and-limits) | Local text generation and session reuse. Test the actual prompt template. |
| Llama 3.2 3B Instruct Q4_K_M | Apple M4 Pro, macOS 26.3 | [Runtime measurements](../../README.md) | Measured configurations only. Recheck memory at the requested context. |
| LFM3 1.7B Q4_K_M | Apple M4 Pro, macOS 26.3 | [Decode results](../../README.md) | Text generation. Recheck structured output separately. |
| Qwen Image 2.1 Turbo | Apple silicon macOS, Metal bridge | [Image setup](../image-generation.md) | Requires the native bridge and matching component files. |
| Nemotron speaker diarization | Native CPU, pinned Q8 bundle | [Diarization guide](../diarization.md) | Speaker timelines require the dedicated backend. |
| Local text GGUF | iOS arm64 and Android arm64-v8a | [Mobile consumers](../../examples/embedded-mobile/README.md) | Cross-link and host checks alone do not qualify physical devices. |
| Local text GGUF | Linux and Windows CPU, CUDA or Vulkan hosts | [Build options](../../README.md) | No device result claimed here. Qualify each driver, build, and model together. |

## Check a deployment

Run [fit](../../examples/fit.rs) with your model. Inspect `runtime.explain_load(path)`, then load and run a representative request. Record the actual offload, context size, peak memory, and result quality. Repeat on every target after changing the model, driver, or runtime.
