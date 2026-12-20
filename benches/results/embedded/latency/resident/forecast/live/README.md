# Updating a live forecast when the prefix changes

On a warm Apple M4 Pro, all 30 prepared Qwen replies finished in under 100 ms. All 30 prepared Llama replies showed text within 100 ms, but none finished by then. The final 15 tokens and delivery took a median 168 ms on Llama even with the input ready.

## Time after dispatch

Each row covers 30 held-out writing requests. The two paths use the same prompts. Shorter prefixes include 20 ordinary submissions and ten withdrawals. The prepared path does work before dispatch while the application still has the draft. All times are milliseconds from the execution report. The intervals have independent medians.

| Model | Prefix | First text median | First text p95 | After first text median | Finish median | Finish p95 | Finished under 100 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | Shorter | 42.2 | 72.8 | 55.3 | 98.5 | 161.9 | 17/30 |
| Qwen3 0.6B | Prepared | 9.8 | 11.4 | 54.4 | 64.5 | 85.8 | 30/30 |
| Llama 3.2 3B | Shorter | 225.4 | 298.6 | 162.6 | 387.8 | 556.1 | 0/30 |
| Llama 3.2 3B | Prepared | 19.6 | 30.3 | 168.1 | 187.0 | 246.5 | 0/30 |

These results cover the first 16 generated tokens of story continuations. The [preparation experiment](../../growing/README.md) measures the work moved ahead of submission. Both paths here ran with forecasts enabled. This comparison measures the effect of preparing the input and gives no estimate of forecast overhead, task quality or performance on a cold start.

## What would it take to finish in 100 ms?

For a turn with Llama's 19.6 ms median prepared start, 80.4 ms remain to deliver 15 tokens. That requires about 187 tokens/s including delivery. The observed median tail of 168.1 ms works out to about 89 tokens/s. Even an instantaneous start would leave that tail over budget. This is a sizing calculation for one fixed length. A p95 target needs measurements on whole turns.

For flexible tasks, compare the smaller model against the application's quality floor. For verbatim spans, [prompt lookup](../../../../lookup/turn/README.md) can reduce decode work. The story fixture gives no evidence that a copy optimization works for free writing.

## Forecast accuracy

Across all 120 held-out requests the observer obtained the update before first visible text. Median read time was 532 µs on Qwen and 375 µs on Llama. The respective p95s were 772 and 408 µs. These numbers measure access to an estimate. The table above measures actual inference.

The application withdrew ten drafts per model after preview. The updated forecast used the longer suffix in all 20 cases. Other forecasts stayed identical. Each percentage below is the median of `100 × abs(predicted − actual) / actual` over individual requests.

| Model | Case | Turns | Preview first | Updated first | Preview finish | Updated finish |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | All | 60 | 4.34% | 4.11% | 3.25% | 2.95% |
| Qwen3 0.6B | Withdrawn | 10 | 78.64% | 6.52% | 37.87% | 5.92% |
| Llama 3.2 3B | All | 60 | 8.23% | 5.46% | 10.29% | 7.44% |
| Llama 3.2 3B | Withdrawn | 10 | 90.84% | 2.68% | 51.73% | 5.22% |

## What the application knew

Each [streamed turn](../../../../../../../docs/embedded-runtime.md#refresh-the-forecast-during-a-live-turn) uses one verified workload key and a frozen table. Before submission the caller picks a profile from the expected input. After native prefix matching, the controller publishes the actual input before queuing the first prompt batch. The application reads it and computes the forecast on its own thread. Normal streaming continues independently.

The [test](../../../../../../../tests/warm_history/forecast.rs) starts the observer clock before calling the API. It includes thread startup and any sleeps between polls at 100 µs intervals. The controller clock starts later at dispatch. We count a read as early only if the longer measurement through the return of `get()` is shorter than dispatch to first text. This test cannot tell whether the reader beat the first native batch. All held-out reads enter the error scores, including any late ones.

## Scope and checks

The [previous comparison](../README.md) describes the story prompts, hardware, model pins and split. Each of two fresh processes per model used 30 training pairs, exported and reloaded the table and ran 15 held-out pairs. Five new roles each had three prepared, two ordinary and one withdrawn submission per process. All paired responses matched on text digest, length and finish reason. The prompts left 12 or 100 tokens for Qwen to process and 8 or 95 for Llama. Both models were already loaded on Metal. Two CPU soak pilots and Rust verification shared the M4 Pro. The runs included no timing-based exclusions.

A separate edit changed a blue light to red. Qwen kept 158 of 190 tokens and Llama kept 176 of 204. Each returned text and withheld the estimate for the untrained size. Pre-cancelled turns published no input. The [CPU test](../../../../../../../tests/verified_calibration.rs) also checks a new session and an untrained live append. These checks run outside the scored turns.

The release test executable had SHA-256 `6fa4b22fec96d55d303437485e0206ee25c09d6d11b442f06c05c87f7e837784`. The measured patch from `git diff f6adc1d3 -- src tests` had SHA-256 `7716a5bc4db6e1639496934f25779d52bb53442d4feea75e3d14e31c6d943b86`.

## Reproduce

Run [the replay](../../../../../../live_forecast.py) with `python3 -B benches/live_forecast.py` from the repository root. It checks both predictions against training medians, the observed input against actual native work, model identity, turn order and paired replies. To collect fresh results set `PIO_TEST_MODEL` and `PIO_TEST_SECOND_MODEL` to the [pinned Qwen and Llama files](../../../../../../fixtures/embedded/models.json).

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
            --test warm_history -- --ignored --exact forecast::live_writing --test-threads=1
    done
    cargo test --locked --offline --release --test verified_calibration -- \
        --ignored --exact native_retained_trial_distinguishes_live_kv_from_loaded_weights
done
python3 -B benches/live_forecast.py "$out"
```
