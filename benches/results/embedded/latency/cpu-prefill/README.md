# Measured CPU prompt batches

On a shared 64 GB M4 Pro, the planner brought median completion for one Qwen answer below 100 ms. **18 of 34** timed answers met that target. Llama's longest candidate batch took 529 ms. The planner kept the smaller batches at both tested positive budgets.

Use [measured turns](../../../../../docs/embedded-runtime.md#choose-a-batch-size-from-measured-turns) to try this on CPU. The default stays Responsive. The application chooses the maximum measured batch duration it can tolerate. Another request may have to wait for that batch to finish even when cancellation is fast.

## How much did the caller gain?

The [test](../../../../../tests/prefill_calibration.rs) loaded one verified model per process. Each arm used a fresh conversation. After calibration we replaced `apple` with `blue` in the same template and froze the review. The output had to match exactly, consume one token and stop normally. The cap was four. Each row compares the default with the planner at **250 ms per batch**. We alternated order, discarded one warmup pair and timed 34 pairs. Times are milliseconds.

| Model and planned policy | First text p95 | Completion median | Completion p95 | Released p95 | Completed under 100 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen3 0.6B](qwen.jsonl) FirstText | 201.7 → 144.9 | 114.2 → 97.6 | 201.8 → 145.0 | 201.8 → 145.0 | 0 → 18 |
| [Llama 3.2 3B](llama.jsonl) Responsive | 926.9 → 1079.0 | 799.4 → 807.8 | 927.0 → 1079.1 | 927.0 → 1079.2 | 0 → 0 |

First text and completion come from the execution report. Release includes turn construction, stream finish and waiting for controller release. Qwen saved a median 17.864 ms per pair through release. The two Llama arms used the same sizing and showed wide timing variation. These are repeated observations of one answer on one host. For longer answers see the [separate decode measurements](../../decode/README.md).

## Why the planner chose each policy

The [planner](../../../../../src/planner/prefill_calibration.rs) compared two windows of 30 matched pairs after one warmup pair. Both profiles passed the first-text and process-energy checks. With no energy readings both reviews returned `UnmeasuredEnergy`. Each row compares explicit Responsive and FirstText trials before applying the step budget.

| Model | Prompt tokens | Median batches | First text p95 ms | Completion p95 ms | Mean process mJ | Largest FirstText step ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | 41 | 5 → 1 | 113.9 → 96.8 | 114.0 → 96.9 | 1518 → 1256 | 68.076 |
| Llama | 64 | 37 → 1 | 890.4 → 523.3 | 890.6 → 523.4 | 16970 → 9930 | 529.098 |

At 20 ms both models kept Responsive. At 250 ms the Qwen profile could run. An extra prompt token caused a live shape veto. The warm checks used 44 new tokens on Qwen and 39 on Llama. Both used one FirstText batch. These warm pairs test batch shape only. Energy covers the process through release. The step budget cannot guarantee a deadline.

## Cancellation during inference

A separate [stop test](../../../../../tests/responsiveness.rs) explicitly requested the larger CPU batches on both models. It sampled 30 stops per phase after one warmup, with a seeded delay below 16 ms after one to six prefill steps or text events. It used a 1,300-word repeated prompt for prefill and an essay prompt for decode. The probe identifies the phase without locating the stop within a native call.

| Model | Prefill release p95 ms | Prefill finish p95 ms | Decode release p95 ms | Decode finish p95 ms | Worst release ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen](stop-qwen.jsonl) | 2.905 | 2.930 | 3.123 | 3.159 | 3.275 |
| [Llama](stop-llama.jsonl) | 5.514 | 5.542 | 3.327 | 3.376 | 5.596 |

All 120 measured stops released the slot within 20 ms. See [CPU cancellation](../cpu/README.md) for the separate comparison of native polling and boundary checks. The stop probe uses a 2,048-token context. Calibration uses 4,096.

## Reproduce

The host ran macOS 26.3, Rust 1.98 and llama.cpp `8642541b` with zero GPU layers and four threads for both phases. Reliability runs on earlier builds shared this machine. From the project root, set `PIO_TEST_MODEL` to a [pinned Q4_K_M file](../../../../fixtures/embedded/models.json) and `GEN2_FIRST_TEXT_MODEL` to its key, either `qwen3-0.6b` or `llama-3.2-3b-instruct`. Run each model with fresh output paths. The calibration test retains its historical test name.

```sh
out=$(mktemp -d)
GEN2_PREFILL_CPU=1 GEN2_PREFILL_SHORT=1 GEN2_PREFILL_PAIRS=60 \
  GEN2_PREFILL_OUTPUT="$out/turns.jsonl" cargo test --release --locked \
  --test prefill_calibration -- --ignored --exact measured_metal_batches
GEN2_CANCEL_CPU=1 GEN2_CANCEL_FIRST_TEXT=1 PIO_SCHEDULER_TRIALS=30 \
  GEN2_LATENCY_OUTPUT="$out/stops.jsonl" cargo test --release --locked \
  --test responsiveness -- --ignored --exact randomized_cancel
python3 -B benches/responsiveness.py "$out"/*.jsonl
python3 -B benches/responsiveness.py benches/results/embedded/latency/cpu-prefill/*.jsonl
```
