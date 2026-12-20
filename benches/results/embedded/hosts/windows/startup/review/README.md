# Review each model before routing extraction

Llama 3.2 3B passed both review rounds and returned the exact active code on all 12 new cold requests. Qwen3 0.6B missed the quality floor at both context sizes. The [Python helper](../../../../../../../bindings/gen2-python/README.md#keep-other-approved-models-available) excluded Qwen. Llama missed every cold deadline. With the exact message available in advance, all 48 prepared replies across two runs finished within 100 ms of submission.

## Selection and refusal

We reused the [training records](../fit.jsonl) and [setup](../README.md) on a shared M4 Pro with the installed Python client and debug native library. Zero GPU layers, an 8,192 MiB budget, four expected tokens and a 1,500 ms completion target applied to both windows. The task asks for four space-separated letters from the active field of a synthetic record. The other field contains an expired code. A pass requires an exact match after trimming and a natural stop.

Each [review round](review.jsonl) opened each verified model independently on the three previously seen holdouts. The second round reversed the model order per input. Each window had to reach 80% in **each** round. With three cases this requires three correct answers. The ranking scores and timings came only from training.

| Model | Context | First round | Second round | Decision |
| --- | ---: | ---: | ---: | --- |
| Qwen | 2,048 | 2/3 | 3/3 | Excluded |
| Qwen | 8,192 | 2/3 | 2/3 | Excluded |
| Llama | 2,048 | 3/3 | 3/3 | Kept |
| Llama | 8,192 | 3/3 | 3/3 | Kept |

All three errors were `LAX` for `L A H X`. The [consumer](test.jsonl) tested the surviving catalog on six different codes fixed before review, once per window. All 12 correct replies took 2.58–2.99 s from load start to stream completion, excluding catalog verification and preview. At 4,096 MiB and 8,192 tokens, the planner refused the 5,114 MiB Llama configuration. There were no commits in the [first refusal](reject.jsonl) or [repeat](reject-repeat.jsonl).

A separate [preview diagnostic](partial.jsonl) used only round two to exercise a partially approved catalog. At 8,192 tokens Qwen had no score or cost and received `UnqualifiedContext`. Llama was selected at 8,192 MiB and refused at 4,096 MiB. Neither preview supplied the consumer catalog.

## Moving preparation before confirmation

In each [warm run](warm.jsonl) and [repeat](warm-repeat.jsonl), each arm opened a separate session, loaded the approved catalog and obtained an initial `OK`. Setup took 3.29–3.41 s per session. At each window we tested the six consumer codes in order on ordinary and prepared turns, then reversed both arm and code order. Each group below pools 24 turns across both windows. All 96 responses were correct. The same six codes recur, so the sample gives limited evidence about new inputs.

| Run | Arm | Preparation | First text | Finish | Preparation through finish | Correct under 100 ms from submission |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Ordinary | — | 455.3 ms | 504.8 ms | 504.8 ms | 0/24 |
| 1 | Prepared | 422.4 ms | 22.9 ms | 73.7 ms | 497.3 ms | 24/24 |
| 2 | Ordinary | — | 426.4 ms | 475.4 ms | 475.4 ms | 0/24 |
| 2 | Prepared | 420.3 ms | 22.4 ms | 71.6 ms | 492.6 ms | 24/24 |

Each time is a median of per-turn intervals. First text and finish start at submission. Preparation starts before offering the exact message and ends when the host sees readiness. The client confirmed that the submitted request reused the prepared token count. **Zero replies finished within 100 ms including preparation.** The host can hide this work only if it knows the input early enough. These timings cover short text extraction and exclude any application validation after the stream ends.

## Reproduce

Install the current wheel. Replay the saved traces from the repository root without model files.

```sh
cd benches
dir=results/embedded/hosts/windows/startup
python3 -B -m hosts.review_windows "$dir/fit.jsonl" "$dir/review"
```

For a fresh run, set `GEN2_LIBRARY`, `PIO_TEST_MODEL` and `PIO_TEST_SECOND_MODEL` as in the [training instructions](../../README.md#replay). Run from `benches` on the same device throughout. The refusal check expects the remaining models to exceed the smaller budget. It fails if a new review allows a model that fits.

```sh
set -e
dest=$(mktemp -d)
python3 -B -m hosts.window_costs > "$dest/fit.jsonl"
for step in review test reject warm; do
    python3 -B -m hosts.review_windows "$dest/fit.jsonl" "$dest" --measure "$step" > "$dest/$step.jsonl"
done
python3 -B -m hosts.review_windows "$dest/fit.jsonl" "$dest"
```
