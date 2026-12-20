# Forecasting a reply on a retained conversation

A completed draft can change how long the caller waits, even when the submitted text is identical. The [live conversation forecast](../../../../../../docs/embedded-runtime.md#forecast-a-live-conversation) uses the observed prefix and full prompt length. This comparison freezes both the specific and pooled estimates before scoring new prompts.

## Prediction error

Each percentage is the median of `100 × abs(predicted − observed) / observed` across held-out requests. Lower is better. Pooled uses a single profile for all live turns. Separate uses the expected profile at preview time. Both include queueing from dispatch and exclude the prior load commit. Completion includes the interval after first visible text to terminal delivery. The all-submissions rows include the late withdrawals.

| Model | Case | Turns | Pooled first | Separate first | Pooled finish | Separate finish |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | All submissions | 60 | 61.94% | 4.90% | 20.07% | 5.54% |
| Qwen3 0.6B | Ordinary | 20 | 64.81% | 3.08% | 1.96% | 5.03% |
| Qwen3 0.6B | Prepared | 30 | 53.64% | 3.67% | 45.72% | 4.20% |
| Qwen3 0.6B | Withdrawn after preview | 10 | 65.22% | 76.65% | 2.06% | 32.28% |
| Llama 3.2 3B | All submissions | 60 | 83.16% | 7.61% | 28.87% | 5.64% |
| Llama 3.2 3B | Ordinary | 20 | 84.86% | 4.84% | 21.10% | 3.71% |
| Llama 3.2 3B | Prepared | 30 | 49.89% | 7.38% | 61.33% | 3.99% |
| Llama 3.2 3B | Withdrawn after preview | 10 | 85.33% | 90.23% | 18.91% | 50.01% |

| Raw launch | Pooled first | Separate first | Pooled finish | Separate finish |
| --- | ---: | ---: | ---: | ---: |
| [Qwen 1](qwen-1.jsonl) | 64.52% | 6.35% | 24.94% | 8.38% |
| [Qwen 2](qwen-2.jsonl) | 59.42% | 2.53% | 17.91% | 1.98% |
| [Llama 1](llama-1.jsonl) | 68.00% | 8.12% | 33.79% | 5.98% |
| [Llama 2](llama-2.jsonl) | 83.16% | 7.53% | 27.75% | 4.27% |

These measurements cover a 16-token greedy continuation of a single writing task on one shared device. The [roadmap](../../../../../../docs/plans/embedded-inference-roadmap.md#gen2-10-targets) asks for error below 15% by workload. The withdrawn groups miss that target on both models. The pooled forecast also did better for ordinary Qwen completions, with 1.96% error versus 5.03%. This evidence concerns forecast accuracy. It cannot establish a change in generation speed, general writing quality or a reason to promote a model.

## When the estimate becomes stale

On five held-out requests per launch, the host revoked an already prepared draft after reading the estimate. The caller kept the original prediction. In all 20 cases the recorded key matched ordinary submission because the backend evaluated the longer suffix. The held-out table was separate from the training table throughout.

If the host knows it withdrew the draft, it can ask again using the previous ordinary input. In an **offline replay** substituting the frozen ordinary prediction for these ten requests per model, first-text and completion errors were 4.19% and 6.61% on Qwen and 4.00% and 3.69% on Llama. The live runs never applied that correction. An unexpected cache miss or edit can still invalidate a preview.

The [streaming follow-up](live/README.md) tests that correction during generation on fresh requests. It also measures when the application obtained each forecast.

## Workload and checks

The [fixture](../../../../../../tests/warm_history/forecast.rs) uses the [same story](../../../../../../tests/warm_history/growing.rs) as the [timing comparison](../growing/README.md). It changes the final character perspective, using three roles in training and five different roles in the holdout. Each fresh process alternates the order of the two paths in 30 training pairs, exports and reloads the table, then scores 15 new pairs. Each process produces 60 qualified training turns and 30 predictions. Each held-out role appears on three prepared, two ordinary and one withdrawn turn per process. The verifier checks the recorded role and the number of withdrawals per role.

An earlier pilot withdrew every fifth ordinary turn, always asking about the cook. Its six withdrawals per model had median completion errors of 34.09% on Qwen and 58.44% on Llama. The results here come from fresh runs that withdraw every third ordinary turn so all five roles are represented. The overall mix also changed. No pilot observations enter the tables above.

The matched outputs agreed on their text digest and reached the same cap. The check measures generation parity without rating the writing.

- Qwen retained 90 or 178 of 190 prompt tokens. Native prefill processed 100 or 12.
- Llama retained 109 or 196 of 204 prompt tokens. Native prefill processed 95 or 8.
- The tests used a 4,096-token context, one live slot, disabled snapshot cache, responsive prefill, thinking off, Q4_K_M weights and full Metal offload on an M4 Pro. Two independent CPU soak pilots were running. Cleanup of unused Rust build caches overlapped the start of the second Llama training run. No timing threshold was used to discard trials.
- The eligibility checks include a new session fork, a changed cap, a cold weight key and speech-only or mixed output. A separate [CPU integration test](../../../../../../tests/verified_calibration.rs) covers cold input on loaded weights, live reuse and a rejected task verdict.
- Release executable SHA-256 was `bc4da8832b06f2f71458f7f39d7da24cce3afe8681b8ae4823b16dab4d1de409`. The measured patch from `git diff ba7bd705 -- src tests` had SHA-256 `5cdd889baeafd641b9c00b59c571477db3fb4b40f6c2a0023709f01275d3331c`.

## Reproduce

From the repository root run `python3 -B benches/retained_forecast.py` to [replay the saved launches](../../../../../retained_forecast.py). It checks the model pins, paired outputs, profile separation, actual native input counts and every prediction against the lower median of the original training observations. No GGUFs are needed for replay.

For a new run, set `PIO_TEST_MODEL` to the [pinned Qwen file](../../../../../fixtures/embedded/models.json) and `PIO_TEST_SECOND_MODEL` to the pinned Llama file.

```sh
set -eu
out=$(mktemp -d)
qwen=$PIO_TEST_MODEL
export GEN2_WARM_ATTENTION=auto
for name in qwen llama; do
    if [ "$name" = qwen ]; then
        export GEN2_FIRST_TEXT_MODEL=qwen3-0.6b PIO_TEST_MODEL="$qwen"
    else
        export GEN2_FIRST_TEXT_MODEL=llama-3.2-3b-instruct PIO_TEST_MODEL="$PIO_TEST_SECOND_MODEL"
    fi
    for launch in 1 2; do
        GEN2_LATENCY_OUTPUT="$out/$name-$launch.jsonl" cargo test --locked --offline --release \
            --test warm_history -- --ignored --exact forecast::writing --test-threads=1
    done
    cargo test --locked --offline --release --test verified_calibration -- \
        --ignored --exact native_retained_trial_distinguishes_live_kv_from_loaded_weights
done
python3 -B benches/retained_forecast.py "$out"
```
