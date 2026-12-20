# Can the planner predict a complete reply from input size?

On a shared 64 GiB M4 Pro, the [size estimate](../../../../../../../docs/embedded-runtime.md#predict-completion-from-input-size) brought six of eight profiles below 15% median absolute percentage error. The ordinary median missed that target on all eight profiles. Both predictions used the same training data. They describe the time required by the same inference. This experiment measures prediction accuracy, with no change to decoding.

## What the caller waited for

In the second set of launches, Qwen3 0.6B on Metal with a cleared context finished all 15 nine-token copies under 100 ms. Six of the 15 longer replies missed that deadline. On Llama 3.2 3B Instruct with the same placement and allocation policy, work after the first text alone took at least 100 ms on 27 of 30 turns.

Times are milliseconds. First text includes commit and queue time. The caller clock also includes the preview and the answer check. The two columns of counts split the 30 held-out responses by length. No input was precomputed.

| Backend and model | Context | First text p95 | Caller p95 | 9 tokens under 100 ms | 16 tokens under 100 ms | After first text ≥100 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [CPU Qwen](qwen.jsonl) | Created | 100.5 | 182.0 | 2/15 | 0/15 | 0/30 |
| [CPU Qwen](qwen.jsonl) | Reused | 80.6 | 159.3 | 14/15 | 0/15 | 0/30 |
| [CPU Llama](llama.jsonl) | Created | 2552.3 | 2895.1 | 0/15 | 0/15 | 30/30 |
| [CPU Llama](llama.jsonl) | Reused | 1733.3 | 2610.1 | 0/15 | 0/15 | 30/30 |
| [Metal Qwen](metal-qwen.jsonl) | Created | 68.4 | 133.6 | 14/15 | 2/15 | 0/30 |
| [Metal Qwen](metal-qwen.jsonl) | Reused | 35.1 | 108.5 | 15/15 | 9/15 | 0/30 |
| [Metal Llama](metal-llama.jsonl) | Created | 197.3 | 424.2 | 0/15 | 0/15 | 25/30 |
| [Metal Llama](metal-llama.jsonl) | Reused | 164.0 | 389.9 | 0/15 | 0/15 | 27/30 |

## How much error remained?

Each row uses the same 30 held-out examples. Every request had an estimate and completed without failure or cancellation. Ordinary uses the lower median of the previous 60 complete replies. Selected uses the planner's point estimate before each dispatch. Both columns show the median absolute difference from the measured runtime cost as a percentage of that cost. This cost adds setup, queue, first visible text, remaining decode and validation. The trial's external answer check is outside the runtime cost. Preview times cover both forecast calls together, including the ordinary estimate. They cannot isolate the extra cost of using size.

| Backend and model | Context | Ordinary | Selected | Applied size | Forward error | Preview p95 µs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CPU Qwen | Created | 18.90% | 5.78% | 30/30 | 9.43% | 24.96 |
| CPU Qwen | Reused | 23.18% | 6.57% | 30/30 | 9.24% | 16.08 |
| CPU Llama | Created | 27.15% | 27.15% | 0/30 | 31.43% | 24.50 |
| CPU Llama | Reused | 16.44% | 16.44% | 0/30 | 33.82% | 23.96 |
| Metal Qwen | Created | 15.47% | 7.93% | 30/30 | 6.36% | 70.04 |
| Metal Qwen | Reused | 27.36% | 4.43% | 30/30 | 5.14% | 18.00 |
| Metal Llama | Created | 19.26% | 6.78% | 30/30 | 5.21% | 27.96 |
| Metal Llama | Reused | 18.45% | 7.10% | 30/30 | 8.74% | 18.67 |

The planner tries the same 16-byte size range first. If fewer than ten measurements match, it includes both neighboring ranges. It checks the first and second groups of 30 observations separately. For each observation, it estimates the cost from the other 29 in that group. Within each group the lower median error must improve by at least 10% relative to the ordinary estimate. Finally the first group must cover the second with median error below 15%. Individual errors use integer basis points rounded down. For this forward check Gen2 averages the middle two errors and rounds up to a whole basis point. A failure keeps the ordinary median.

## Why test the earlier group against the later one?

The initial implementation only checked accuracy within each group. With a cleared context on Qwen CPU, median nine-token completion rose from 93.6 ms to 134.2 ms across the training groups and then to 212.3 ms on held-out replies. The size adjustment passed the original checks and made the held-out error worse on both allocation paths. The last column replays the revised check on those same data. It shows what the planner would have predicted. The first two columns use the ordinary estimate and the original run's actual choices.

| Initial launch | Context | Ordinary | Selected | Forward check replay |
| --- | --- | ---: | ---: | ---: |
| [CPU Qwen](initial/qwen.jsonl) | Created | 42.35% | 43.40% | 42.35% |
| [CPU Qwen](initial/qwen.jsonl) | Reused | 51.98% | 52.10% | 51.98% |
| [CPU Llama](initial/llama.jsonl) | Created | 17.26% | 17.26% | 17.26% |
| [CPU Llama](initial/llama.jsonl) | Reused | 14.30% | 14.30% | 14.30% |
| [Metal Qwen](initial/metal-qwen.jsonl) | Created | 14.13% | 11.37% | 11.37% |
| [Metal Qwen](initial/metal-qwen.jsonl) | Reused | 25.09% | 10.31% | 10.31% |
| [Metal Llama](initial/metal-llama.jsonl) | Created | 20.86% | 10.68% | 10.68% |
| [Metal Llama](initial/metal-llama.jsonl) | Reused | 21.08% | 9.95% | 9.95% |

The revised check would have avoided both regressions. The ordinary estimates still missed the target. The second set used fresh processes and repeated the same prompts after the change. It tests the implementation on new timings but cannot establish performance on a new workload. The host ran other jobs including endurance tests and builds. Changes between launches cannot be attributed to the planner.

## Method

The [native test](../../../../../../../tests/calibration_matrix/replies.rs) ran one process per model and backend in each set. It used resident Q4_K_M weights, four CPU threads, zero or 29 offloaded layers, F16 KV, a 2,048-token context, an 8,192 MiB managed budget, greedy sampling and reasoning off. Each request expected 12 output tokens with a limit of 32. Each pair used one newly created context and one cleared context. The order alternated every two rounds with opposite starts between models. As in the [earlier trial](../README.md#method), a temporary thermal restriction withdrew the spare before each creation. Each request processed the entire prompt.

After a warmup pair, training used 60 distinct sentences about animals at a gate. Each profile recorded 30 short and 30 long inputs. All short prompts fell in the 81–96 byte range and all long prompts in the 113–128 byte range. These ranges perfectly distinguished nine and sixteen output tokens on this copy task. Open-ended questions may have little relationship between input size and answer length.

The test exported and reloaded each training table, then recorded the 30 unseen sentences about a bridge in a separate table. It checked that the training table stayed frozen. All 480 held-out outputs across both sets stopped normally and reproduced the expected text after trimming. The archive stores the verdict. Only the live run checks the answer itself.

Native revision was `8642541b255bfb5dc39cd351a178be09013a55d6`. The initial executable SHA-256 was `f7b91f61d7ed08e7a0ef620b618dacbb5dd781abce1e7cd99186ff46b45014e3`. The revised executable used `41791472b7785e9f299fe33bc751347f74fabfb45f2fb6664f7c56dae90a5dd2`.

## Reproduce

On Apple silicon with the local SDK, set `PIO_TEST_MODEL` to Qwen and `PIO_TEST_SECOND_MODEL` to Llama from the [pinned files](../../../../../../fixtures/embedded/models.json). Run from the repository root.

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
      --test calibration_matrix forecast_by_input_size -- --ignored --test-threads=1
  done
done
python3 -B benches/input_size.py "$runs"
```

The current build runs the revised check. Replay both archived versions without a model.

```sh
runs=benches/results/embedded/energy/replies/independent/size
python3 -B benches/input_size.py "$runs/initial" --initial
python3 -B benches/input_size.py "$runs"
python3 -B -m unittest discover -s benches -p test_input_size.py
```
