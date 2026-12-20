# Can Gen2 finish an original title within 100 ms?

On a shared 64 GiB M4 Pro, Qwen3 0.6B on Metal with a cleared context finished 27 of 30 held-out titles under 100 ms. Llama 3.2 3B Instruct finished none with the same placement and context policy. A title passed if the model stopped normally with one nonempty line after trimming. A title can repeat an earlier answer or ignore the subject and still pass. The captures include all prompts and raw answers.

## Time to text and to completion

Each row covers the same 30 unseen prompts. The first text clock includes setup and queue time. The caller clock starts before acquiring the trial and ends after checking the answer. It includes the forecast. The input was unknown to the model before the request. A cleared context reuses memory and processes the entire prompt.

| Placement and model | Context | First text p95 ms | Caller p95 ms | Accepted under 100 ms | Output tokens | Distinct titles |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Metal Qwen](metal-qwen.jsonl) | Created | 113.5 | 215.8 | 23/30 | 7–12 | 25/30 |
| [Metal Qwen](metal-qwen.jsonl) | Reused | 46.1 | 105.0 | 27/30 | 7–12 | 25/30 |
| [Metal Llama](metal-llama.jsonl) | Created | 194.8 | 429.3 | 0/30 | 5–20 | 28/30 |
| [Metal Llama](metal-llama.jsonl) | Reused | 179.7 | 360.4 | 0/30 | 5–20 | 28/30 |
| [CPU Qwen](qwen.jsonl) | Created | 94.2 | 142.9 | 11/30 | 8–12 | 25/30 |
| [CPU Qwen](qwen.jsonl) | Reused | 85.2 | 134.3 | 18/30 | 8–12 | 25/30 |
| [CPU Llama](llama.jsonl) | Created | 2469.3 | 2915.5 | 0/30 | 5–22 | 28/30 |
| [CPU Llama](llama.jsonl) | Reused | 5894.6 | 6392.4 | 0/30 | 5–22 | 28/30 |

## Would input size help predict the finish time?

The ordinary median met the 15% error target on 4 of eight profiles. The [opt-in estimate](../../../../../../../docs/embedded-runtime.md#predict-completion-from-input-size) met it on 4. Qwen CPU improved on both allocation paths. With a cleared context the adjustment increased the error from 12.70% to 14.87% on Qwen Metal and from 42.47% to 45.18% on Llama CPU. The earlier two training windows supported the adjustment. That improvement did not carry over to the held-out titles.

| Placement and model | Context | Ordinary error | Selected error | Size used |
| --- | --- | ---: | ---: | ---: |
| Metal Qwen | Created | 8.78% | 8.78% | 0/30 |
| Metal Qwen | Reused | 12.70% | 14.87% | 30/30 |
| Metal Llama | Created | 18.47% | 18.47% | 0/30 |
| Metal Llama | Reused | 15.33% | 15.33% | 0/30 |
| CPU Qwen | Created | 12.64% | 5.97% | 30/30 |
| CPU Qwen | Reused | 14.79% | 7.08% | 30/30 |
| CPU Llama | Created | 41.11% | 40.00% | 30/30 |
| CPU Llama | Reused | 42.47% | 45.18% | 30/30 |

Each forecast was available before generation. Both columns use the median absolute percentage error against the same measured completion times. Runtime cost includes setup, queue, first visible text, remaining generation and validation. The host's answer check is outside that cost. Every evaluation call had an estimate and passed the format check. No training or evaluation calls failed or were cancelled.

The [earlier copy task](../size/README.md) had two prompt sizes that separated output lengths perfectly. Writing allows many plausible completions. These results do not support automatically changing the model or the decoding method based on user text size.

## Can the same prompt give different answers?

In [round 80](metal-llama.jsonl) the prompt asked for a title about a shy pirate in a coastal town. A fresh context produced “Shores of Silence: The Pirate's Secret” and a cleared one produced “Treasures of the Quiet Cove”. Both passed the format check.

In a separate diagnostic each trial started with a fresh allocation and one of two shorter prompts, about a shy pirate or a clever pirate. The next turn asked the original question in a new or cleared context. The four conditions rotated over 12 groups per launch. Every target submitted all 59 prompt tokens with cold KV. The table counts the “Shores of Silence” answer. Every other answer was “Treasures of the Quiet Cove”.

| Launch | Shy, created | Shy, reused | Clever, created | Clever, reused |
| --- | ---: | ---: | ---: | ---: |
| [1](control/1.jsonl) | 1/12 | 1/12 | 0/12 | 0/12 |
| [2](control/2.jsonl) | 2/12 | 0/12 | 1/12 | 0/12 |
| [3](control/3.jsonl) | 0/12 | 2/12 | 1/12 | 0/12 |

In the first launch, two fresh allocations after the same shorter prompt gave different greedy answers. Cleared allocations also produced both answers. This rules out context reuse as a necessary condition for the variation. It does not establish a cause or prove that clearing is always correct. The separate control binary had SHA-256 `4ea6d31d2da133f987b796e53cbac6ebb6d46560c1060c4a6ff842d16b0dd853`. The first two control processes overlapped briefly with each other and the CPU benchmark. Compare their outputs only.

A [follow-up with fixed prompt tokens](partitions/README.md) reproduced the change in the second output token by varying prompt batch sizes. The earlier captures lack the batch sizes needed to identify what happened on the original pair.

## Method

The [native test](../../../../../../../tests/calibration_matrix/replies.rs) ran one release process per placement and model. Each process loaded resident Q4_K_M weights with a 2,048-token context, F16 KV, four CPU threads and an 8,192 MiB managed budget. CPU offloaded zero layers. Metal offloaded all 29. Sampling was greedy with reasoning off, an expected output of 12 tokens and a cap of 32. The same host ran other jobs including endurance tests. The Llama CPU holdout overlapped with builds and the Metal control, and caller p95 exceeded six seconds with a cleared context. These are contended timings. One launch per configuration cannot establish a speed advantage or a release guarantee.

After a discarded warmup, each configuration used 60 training prompts and 30 evaluation prompts. Each adjective and noun combination appeared with and without a coastal setting. The evaluation prompts used new adjectives and nouns. Qwen processed 24 or 36 prompt tokens and Llama processed 47 or 59. The test created a fresh context by withdrawing the spare with a temporary thermal signal. Allocation order reversed every two rounds and started in opposite directions between models. The training profiles were exported and reloaded, then frozen through evaluation.

Native revision was `8642541b255bfb5dc39cd351a178be09013a55d6`. The release executable had SHA-256 `b7d46e20c91c44874d768e24a71f21d12ebd75094cbc3bc366e063c6b0ddfee2`.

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
      --test calibration_matrix forecast_titles -- --ignored --test-threads=1
  done
done
python3 -B benches/titles.py "$runs"
```

Replay the results, including structural verdicts and the planner's frozen forecasts, without model files.

```sh
python3 -B benches/titles.py benches/results/embedded/energy/replies/independent/titles
python3 -B -m unittest discover -s benches -p test_titles.py
```

Run the control separately with the same environment. Each launch needs a new output file.

```sh
for n in 1 2 3
do
  GEN2_ALLOCATION_FILE="$runs/control-$n.jsonl" \
    cargo test --release --offline --locked --features resource-audit,validation,llama-prompt-lookup \
    --test calibration_matrix title_reuse_control -- --ignored --test-threads=1
done
```
