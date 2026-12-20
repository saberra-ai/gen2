# Cache precision on a warm conversation

Q8 reduced native key and value storage by 210 MiB per model at 4,096 tokens. Q8 took longer to reach first text in 70 of 102 pairs on Qwen and 56 of 102 on Llama. Both formats met the 100 ms p95 target on Qwen. Neither did on Llama.

## Ordinary generation

Times are milliseconds from submission. Each pooled row includes 102 measured requests across three processes. The last two columns compare first text within each matched pair.

| Model | Cache | Median | p95 | Under 100 ms | Completion p95 | Median Q8 − F16 | Q8 faster |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | F16 | 27.884 | 43.097 | 102/102 | 51.970 | — | — |
| Qwen | Q8 | 30.268 | 40.614 | 102/102 | 47.951 | +1.605 | 32/102 |
| Llama | F16 | 104.635 | 136.247 | 40/102 | 161.224 | — | — |
| Llama | Q8 | 106.605 | 142.622 | 26/102 | 165.299 | +1.841 | 46/102 |

All 408 measured responses passed the one-word check. The per-launch results below show why the pooled p95 alone is insufficient for a placement decision.

| Process | F16 p95 | Q8 p95 | Median paired change |
| --- | ---: | ---: | ---: |
| [Qwen 1](qwen1.jsonl) | 39.937 | 38.430 | +1.447 |
| [Qwen 2](qwen2.jsonl) | 43.097 | 40.614 | +1.506 |
| [Qwen 3](qwen3.jsonl) | 46.666 | 53.476 | +2.366 |
| [Llama 1](llama1.jsonl) | 133.324 | 142.622 | +3.917 |
| [Llama 2](llama2.jsonl) | 134.810 | 159.101 | -4.006 |
| [Llama 3](llama3.jsonl) | 151.984 | 153.711 | +5.511 |

## Predictions for the third launch

The [Rust replay](../../../../../../tests/calibration.rs) records the first two launches in a separate table for each model. Each cache format retains its own last 60 successes. The forecasts use the report clocks from dispatch, including queue time. The third process contributes no training rows. The comparison uses the caller clocks in that process, including turn construction and delivery. Times are milliseconds. Error is the median absolute percentage error of the p50 forecast. The coverage column counts first text arriving by the predicted p95.

| Model | Cache | First p50 | First p95 | First error | Coverage | Completion p50 | Completion error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | F16 | 27.926 | 39.934 | 6.31% | 29/34 | 32.139 | 5.22% |
| Qwen | Q8 | 29.137 | 39.374 | 5.03% | 30/34 | 33.106 | 4.37% |
| Llama | F16 | 101.976 | 134.155 | 8.54% | 29/34 | 115.973 | 9.93% |
| Llama | Q8 | 104.272 | 142.618 | 5.66% | 32/34 | 118.864 | 7.90% |

The forecasts missed the slowest requests more often than the nominal 5% in every group. The largest misses by count were on F16, with five of 34 requests per model above the predicted p95. This is a replay on the same prompt family. The calibration comparison returned `UnmeasuredEnergy` for both pairs, so it cannot authorize a policy change.

## What each pair checks

The [release test](../../../../../../tests/warm_history/cache.rs) loaded two catalog entries for the same verified Q4_K_M weights with all 29 layers on Metal. The entries differed in their K and V storage. Each had a 4,096-token context. The runtime allowed one active session, disabled the snapshot cache and left attention on automatic selection. The test checked the planner's reservation and the native K and V allocation log for each model handle. Q8 used 119 MiB per buffer, F16 used 224 MiB. These sizes exclude weights, scratch buffers and other process memory.

Every trial started with a newly seeded 2,048-token history. The timed request added 32 repetitions of “apple” without any hint, draft or precomputation of the new message. The normal responsive policy evaluated a single batch of 47 tokens on Qwen or 42 tokens on Llama, including template work. Both formats retained 2,043 tokens on Qwen and 2,048 on Llama. The test required identical seed replies and identical one-token answers within each launch. Reasoning was off. Each clock starts before constructing the foreground turn. First text ends on the first nonempty text delta and completion ends when the stream finishes.

Both variants stayed loaded. The order alternated after each pair. Each process excluded the first pair as warmup and measured 34 pairs. The [replay](../../../../../warm_cache.py) validates all rows including warmups and computes nearest-rank p95 from individual requests. A negative paired difference means the Q8 call took less time. The trial checks a single short answer. It cannot establish general output quality, energy savings or performance on an idle device.

## Repeat the comparison

The source at `8fe3ac1c` used Rust 1.98.0, native revision `8642541b255bfb5dc39cd351a178be09013a55d6` and release test binary SHA-256 `55010d9634468fbf596dadeb513472d4990e3e212b40b9baf6d94bd9720f7187`. The machine was a 64 GiB M4 Pro on macOS 26.3 and AC power. Three CPU soak tests were running. Builds overlapped both third launches. One-minute load averages at launch were 3.62, 2.84, 2.85, 2.98, 2.36 and 24.66 in the order below on 14 CPU cores. The host reported no thermal warnings at the sampled boundaries.

After the planner changes at `864f38d5`, both models passed a separate release check with one warmup and two measured pairs each. These checks are excluded from the timings above.

Set `PIO_TEST_MODEL` to the [pinned Qwen file](../../../../../fixtures/embedded/models.json) and `PIO_TEST_SECOND_MODEL` to the pinned Llama file. Run from the repository root.

```sh
set -eu
out=$(mktemp -d)
for run in llama1 qwen1 qwen2 llama2 llama3 qwen3; do
  case "$run" in
    llama*) model=llama-3.2-3b-instruct file="$PIO_TEST_SECOND_MODEL" ;;
    qwen*) model=qwen3-0.6b file="$PIO_TEST_MODEL" ;;
  esac
  PIO_TEST_MODEL="$file" GEN2_FIRST_TEXT_MODEL="$model" \
    GEN2_LATENCY_OUTPUT="$out/$run.jsonl" PIO_SCHEDULER_TRIALS=34 \
    cargo test --locked --offline --release --features validation \
    --test warm_history -- --ignored --exact cache::retained_precision --test-threads=1
done
python3 -B benches/warm_cache.py "$out"
```

To replay the saved records without models, use `python3 -B benches/warm_cache.py`. Run `cargo test --locked --offline --test calibration warm_cache_forecasts` to check the recorded forecasts against Gen2.
