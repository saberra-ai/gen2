# Trace a slow LFM3 launch

Use a fresh process to find which native operation held up the first reply.
Run a second request on the same model to see whether it reused the context.

## Run the probe

For a text smoke test, point `GEN2_LFM3_FIXTURES` at a directory containing
`LFM3-1.7B-Q4_K_M.gguf`. Run this command from the repository root on macOS.

```sh
GEN2_LFM3_TRACE=1 cargo test --locked --offline --release \
    --features resource-audit,validation,llama-prompt-lookup \
    --test lfm3_variants -- --exact lfm3_text --ignored --nocapture --test-threads=1
```

Read the `LFM3_TIMING` record on stderr. To include CPU and multimodal cases,
[prepare all six fixtures](../benches/results/embedded/hosts/lfm3/README.md).
Set `BIN` to the absolute path of the test executable printed by Cargo.

```sh
cd benches
python3 -B -m hosts.lfm3 --binary "$BIN" --trace --rounds 1 > startup.jsonl
python3 -B -m hosts.lfm3 --replay startup.jsonl --rounds 1
```

The runner starts a fresh process per workload. Each process runs two independent
turns. Text also checks cancellation on a third turn. Omit `--trace` for ordinary
benchmark collection. Tracing enables execution history and reads the reports
after delivery. A single round checks the instrumentation. It cannot establish
a speedup or the state of storage and driver caches.

## Read the clocks

All times use microseconds. The probe starts its clock after process startup
and input preparation, immediately before it configures the runtime.

| Field | Meaning |
| --- | --- |
| `runtime_ready_us`, `load_us` | Elapsed time until runtime construction and until load returns, respectively. |
| `load_commits[].native` | One map per admission attempt that reached commit. The two turns share this load. |
| `turns[].first_us`, `finish_us` | Host delivery of the first nonblank text or nonempty speech chunk and receipt of the final response. Only the first turn includes startup and load. |
| `turns[].trace` | Request-level queue, first text, completion, controller, decode, and native timings. The backend's first token can precede visible text. |
| `native_us` in replay | Per-phase totals grouped by load, first turn, and resident turn. `observed` counts launches that recorded a phase. An absent phase has no sample. |

Start with `backend_init`, the process-wide llama.cpp initialization call.
Only the caller that runs initialization records it. `weight_load` covers bundle
construction and already includes the primary GGUF `model_load` and any
`projector_load`. Adding these times together would double count the nested work.

Check `context_create` or `context_reuse` on each turn. A long context creation
interval localizes the wait to that call. It cannot identify Metal shader
compilation or another specific cause inside the call.

For text, compare `native.prefill`, `native.prefill_wait`, and
`decode.first_sample` under the turn trace. For multimodal input, `media_prefill` measures MTMD prefix
evaluation including media encoding. Metal can return before device work
finishes. Later sampling may wait for prompt logits. These timings add no GPU
synchronization. See [execution diagnostics](embedded-runtime.md#explain-a-completed-turn)
for the runtime context.
