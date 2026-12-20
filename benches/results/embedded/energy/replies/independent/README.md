# How long does an independent reply take?

On this shared 64 GiB M4 Pro, Qwen3 0.6B on Metal finished 29 of 30 held-out copies in under 100 ms with a cleared context. It also finished 29 of 30 under 100 ms when it had to create a context. Reuse reduced the median caller wait by 17.8 ms. Llama 3.2 3B Instruct took longer than 100 ms after first text alone on every held-out turn on both backends.

The [one-shot forecast](../../../../../../docs/embedded-runtime.md#forecast-a-naturally-stopping-one-shot-reply) times a whole reply even when generation stops early. The [native probe](../../../../../../tests/calibration_matrix/replies.rs) required an exact answer after trimming and a normal stop. All 240 held-out replies passed. Each held-out answer used 11 tokens under a 32-token limit. This is a copy task with resident weights and cold KV. The model had to process all 31 prompt tokens for Qwen or 54 for Llama every time.

## What the caller waited for

Times are milliseconds. The caller timer starts before the trial request and includes the load commit, preview, execution and answer check. First text uses the runtime clock including the commit and queue. The final column counts turns where the interval after first text alone reached 100 ms.

| Backend and model | Allocation | First text p95 | Caller median | Caller p95 | Caller under 100 ms | After first text ≥100 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [CPU Qwen](qwen.jsonl) | Created | 109.6 | 116.8 | 170.7 | 0/30 | 0/30 |
| [CPU Qwen](qwen.jsonl) | Reused | 75.0 | 105.0 | 156.1 | 9/30 | 1/30 |
| [CPU Llama](llama.jsonl) | Created | 816.1 | 876.2 | 1006.6 | 0/30 | 30/30 |
| [CPU Llama](llama.jsonl) | Reused | 791.3 | 847.1 | 984.5 | 0/30 | 30/30 |
| [Metal Qwen](metal-qwen.jsonl) | Created | 46.0 | 75.5 | 97.2 | 29/30 | 0/30 |
| [Metal Qwen](metal-qwen.jsonl) | Reused | 24.8 | 57.6 | 79.6 | 29/30 | 0/30 |
| [Metal Llama](metal-llama.jsonl) | Created | 190.6 | 287.9 | 375.2 | 0/30 | 30/30 |
| [Metal Llama](metal-llama.jsonl) | Reused | 174.2 | 258.3 | 373.4 | 0/30 | 30/30 |

## How the predictions held up

Each profile used 30 earlier copies alternating 10 and 16 output tokens, with an expected length of 12. The training data contained six bicycle sentences. All eight profiles used the same 30 unseen sentences in a library setting. The forecast uses a nearest-rank median of successful training times, including setup. The actual column uses the conventional median of the measured runtime costs including setup. Error is the median of the absolute difference divided by each actual time. The target is below 15% for completed requests.

| Backend and model | Allocation | Predicted median ms | Actual median ms | Completion error | First text error |
| --- | --- | ---: | ---: | ---: | ---: |
| [CPU Qwen](qwen.jsonl) | Created | 131.7 | 116.7 | 17.39% | 12.50% |
| [CPU Qwen](qwen.jsonl) | Reused | 122.1 | 104.8 | 17.52% | 13.01% |
| [CPU Llama](llama.jsonl) | Created | 961.0 | 876.1 | 9.69% | 5.67% |
| [CPU Llama](llama.jsonl) | Reused | 944.5 | 846.9 | 11.52% | 7.59% |
| [Metal Qwen](metal-qwen.jsonl) | Created | 90.1 | 75.4 | 20.03% | 11.89% |
| [Metal Qwen](metal-qwen.jsonl) | Reused | 67.7 | 57.5 | 18.24% | 18.92% |
| [Metal Llama](metal-llama.jsonl) | Created | 326.8 | 287.8 | 16.13% | 3.71% |
| [Metal Llama](metal-llama.jsonl) | Reused | 300.1 | 258.1 | 16.73% | 2.31% |

Only the two Llama CPU profiles met the completion error target. The held-out length distribution changed and the host ran other work, including endurance checks. The observations cannot isolate those effects. Each backend and model combination ran in one process. These runs do not establish a release latency guarantee, a policy for other workloads or an independent device qualification.

## Method

The release build used four CPU threads, Q4_K_M weights, F16 KV, 2,048 context tokens, an 8,192 MiB managed budget, one active session, greedy sampling and reasoning off. Each process checked either zero offloaded layers or all 29 on Metal. The live CPU check asserts zero layers. Only the Metal archives include an offload object. Native revision was `8642541b255bfb5dc39cd351a178be09013a55d6`.

One warmup pair preceded 30 training pairs and 30 evaluation pairs. For the creation arm the harness published and withdrew a restrictive thermal sample before timing. That invalidated any spare. Reuse acquired a cleared allocation after the previous call or the initial preparation. The order changes every two rounds and starts in opposite directions for the two models. No prompt or next-token logits were prepared.

After training, the harness exported the table, imported it, and recorded the evaluation turns in a different table. It verified that the frozen export stayed unchanged and that a different cap or prefill policy had no matching forecast. The replay independently reconstructs every forecast, including the sample counts before 30 successes. It checks the recorded allocation counters, full prompt lengths, timing components, energy conversion and correctness flags. The answer text was checked only during the live runs.

The test executable hashes were `634dba9ef4bb6f79a526574c880f189fe2d83481c6474f3813005ec18cae1284` for CPU and `c3b84efba70552e01505e09b2a34b0ba87c65a045f34cad7cfb8c02370790354` after adding Metal placement to the harness.

## Reproduce

On Apple silicon with the local SDK, set `PIO_TEST_MODEL` to Qwen and `PIO_TEST_SECOND_MODEL` to Llama from the [pinned files](../../../../../fixtures/embedded/models.json). Run from the repository root.

```sh
runs=$(mktemp -d)
for metal in 0 1
do
  prefix=""
  if [ "$metal" = 1 ]; then prefix="metal-"; fi
  for name in qwen llama
  do
    GEN2_REPLY_MODEL="$name" GEN2_REPLY_METAL="$metal" GEN2_ALLOCATION_FILE="$runs/$prefix$name.jsonl" \
      cargo test --release --offline --locked --features resource-audit,validation,llama-prompt-lookup \
      --test calibration_matrix forecast_independent_replies -- --ignored --test-threads=1
  done
done
python3 -B benches/independent_replies.py "$runs"
```

Replay the archive and check the failure cases without a model.

```sh
python3 -B benches/independent_replies.py benches/results/embedded/energy/replies/independent
python3 -B -m unittest discover -s benches -p test_independent_replies.py
```
