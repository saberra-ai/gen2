# Stop during a single Metal prompt batch

The experimental `GraphCheckpoints` policy keeps the prompt together and polls for cancellation inside the native graph. The [four-token policy](../README.md) controls when the controller can switch turns. Graph checkpoints let the same controller stop a request while the GPU permit is still held. They add synchronization to uninterrupted requests. The default remains `Responsive`.

## Cancellation and first text

Thirty measured stops per policy and model gave these results. All times are milliseconds. Release starts at the cancellation signal and ends when the controller frees the slot. Terminal measures the caller's wait from the signal through stream completion. The longest native operation can include work that ran before the stop.

| Launch | Policy | Release p50 (range) | Release p95 | Terminal p95 | Longest native call | Under 20 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen](qwen.jsonl) | Responsive | 17.155 (4.880–41.693) | 31.204 | 31.225 | 34.675 | 18/30 |
| Qwen | GraphCheckpoints | 2.470 (1.458–6.771) | 5.124 | 5.146 | 24.611 | 30/30 |
| [Llama](llama.jsonl) | Responsive | 60.423 (18.991–108.248) | 99.955 | 99.987 | 107.213 | 2/30 |
| Llama | GraphCheckpoints | 9.702 (3.173–14.936) | 13.647 | 13.678 | 86.170 | 30/30 |

All 120 cancelled requests recorded a native prompt submission. The trace does not timestamp the submission relative to the stop signal. Each ended in cancellation with no visible text. All 12 measured follow-up checks matched the rebuilt conversation. The [replay](../../../../../responsiveness.py) computes nearest-rank p95, so two observations determine the upper tail of each 30-turn group.

For each policy and model another 30 requests ran to completion.

| Model | Policy | First text p50 (range) | First text p95 | Completion p95 |
| --- | --- | ---: | ---: | ---: |
| Qwen | Responsive | 27.894 (25.309–39.746) | 39.339 | 46.650 |
| Qwen | GraphCheckpoints | 29.243 (27.111–51.656) | 41.698 | 49.277 |
| Llama | Responsive | 105.606 (91.293–132.887) | 132.396 | 152.203 |
| Llama | GraphCheckpoints | 115.919 (94.397–182.934) | 176.702 | 195.745 |

Both models met the 20 ms p95 cancellation target with checkpoints in this run. First text cost more. Llama missed the 100 ms target with both policies. Its checkpointed p95 also exceeded our experimental 25% allowance for overhead relative to responsive first text. Use checkpoints only when cancellation takes priority. These measurements cover warm prompt interruption. Decode, a fresh prompt, active contention and full release qualification remain separate checks.

## What ran

The [release fixture](../../../../../../tests/warm_history/stops.rs) measured one completed request and one interrupted request per policy in each pair. Each arm rebuilt its own 2,048-token history. A 32-token addition brought the rendered prompt to 2,090 tokens. Qwen retained 2,043 and submitted 47 new positions. Llama retained 2,048 and submitted 42. Each completed request submitted exactly one prefill batch and returned the same word as its control. The probe recorded first text and completion from just before turn construction.

The probe reversed policy order on alternate pairs. It scheduled cancellation at the same seeded offset within each pair after observing the retained boundary. Requested delays ranged from zero to under 16 ms on Qwen and under 64 ms on Llama. The replay checks submitted positions, exact responses, terminal delivery, slot release, scheduling fallbacks and a fresh reconstruction after every tenth interrupted turn. It excludes one warmup group per model.

These are development measurements on a shared M4 Pro with a 4,096-token context, one session slot, automatic attention, greedy decoding, reasoning off and the pinned Q4_K_M models. CPU endurance runs and builds overlapped. One launch per model can expose a regression but cannot establish a release guarantee. Check production inputs and output quality separately. A different graph split can change kernel fusion.

## Prove that Metal stopped within the graph

The [native test](../../../../../hosts/metal_checkpoints.cpp) submits a chain of 241 negations to Metal and asks to stop on the second poll. It checks that the first output changed from zero to −1, that the last stayed at zero and that the call returned `GGML_STATUS_ABORTED`. A retry after detaching the callback has to produce −1 at the last node. The [Rust binding test](../../../../../../tests/cpu_abort.rs) checks callback removal after a stopped decode and a completed decode. It compares every logit after clearing the context.

## Reproduce

Set `QWEN` and `LLAMA` to the [pinned files](../../../../../fixtures/embedded/models.json). Build on macOS with the embedded Metal backend and CMake 3.19 or later. From the repository root, set `LIB` to the matching native build's `out/lib` directory.

```sh
set -eu
out=$(mktemp -d)
clang++ -std=c++17 -O2 -Ivendor/llama-cpp-sys-2/llama.cpp/ggml/include \
  benches/hosts/metal_checkpoints.cpp -L"$LIB" -lggml -lggml-metal -lggml-base \
  -lggml-cpu -framework Accelerate -framework Foundation -framework MetalKit \
  -framework Metal -o "$out/checkpoints"
"$out/checkpoints"
export GEN2_GRAPH_CHECKPOINTS=1 GEN2_WARM_ATTENTION=auto
export PIO_SCHEDULER_TRIALS=30 GEN2_STOP_SEED=7462
measure_checkpoints() {
    PIO_TEST_MODEL="$1" cargo test --release --locked --features resource-audit \
      --test cpu_abort -- --ignored --exact metal_abort_is_scoped_to_one_decode
    GEN2_FIRST_TEXT_MODEL="$2" PIO_TEST_MODEL="$1" GEN2_LATENCY_OUTPUT="$out/$3.jsonl" \
      cargo test --release --locked --features resource-audit --test warm_history \
      -- --ignored --exact stops::retained_cancellation --test-threads=1
}
measure_checkpoints "$QWEN" qwen3-0.6b qwen
measure_checkpoints "$LLAMA" llama-3.2-3b-instruct llama
python3 -B benches/responsiveness.py "$out"/*.jsonl
```

To replay the recorded runs, use `python3 -B benches/responsiveness.py benches/results/embedded/latency/stops/graph/*.jsonl`.
