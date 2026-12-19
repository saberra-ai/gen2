# Forecast short answers by native context allocation

A model can stay resident while the next independent request either creates a new native context or fills a cleared one. Both requests have cold KV. A single median mixes two different costs. In this test, separating them improved first-text and completion forecasts for both pinned models on a shared M4 Pro.

The table shows the median of five launch errors, followed by the range. Each launch error is the median absolute percentage error across 30 held-out calls. Each prediction uses the lower median of the training observations for its profile.

| Model | Clock | One pooled profile | Separate allocation profiles |
| --- | --- | ---: | ---: |
| Qwen3 0.6B | First text | 39.61% (34.06–44.67) | 3.61% (1.43–4.51) |
| Qwen3 0.6B | Complete | 34.85% (30.43–35.47) | 2.77% (2.07–5.95) |
| Llama 3.2 3B | First text | 18.57% (18.27–19.15) | 1.86% (1.43–4.75) |
| Llama 3.2 3B | Complete | 15.47% (12.93–16.20) | 2.49% (1.42–5.37) |

We required an improvement of at least ten percentage points in both clocks on every launch to call the result consistent for a model. Qwen passed. In [Llama launch 2](llama-2.json) completion error fell by 7.57 points. Keep both estimates when a hit is uncertain. This experiment tests forecasts **conditional on the allocation path**. It does not predict hit probability or qualify automatic placement.

## What the probe measures

The [release test](../../../../tests/context_reuse/forecast.rs) starts with a verified model, one active session slot, a 4,096-token context, a 4,096 MiB resident budget and cleared context reuse enabled. It warms up once and creates a new verified trial for each independent request. All trials use greedy decoding, reasoning off, `PrefillPolicy::FirstText` and a four-token limit.

Each pair asks the same question twice. The order reverses on alternate pairs. Before a fresh allocation the probe sends a fair thermal signal, immediately withdraws it, then plans with normal host conditions. The other request can take the previous spare. Both must receive `TryReuse` and report cold KV. The probe checks the exact response, schedule, token count, load receipt, native construction or acquisition, reset and recorded profile. Any discrepancy aborts the launch.

The first 30 pairs alternate among apple, green and blue. The probe freezes both forecasts and the pooled control before the next 15 pairs use red, white and black. These three words were held out from fitting. They had been checked for repeatability during earlier fixture development. The five repetitions per word measure timing variability. They add no prompt diversity.

All 900 measured responses matched, including 600 training calls and 300 held-out calls. Every held-out reply uses the same frozen estimates. The visible clock includes the measured load commit, queue and first visible interval. Completion adds the interval through terminal delivery. Neither clock includes the request builder, post-delivery cleanup or subsequent memory reclamation. For those costs see the [separate caller and cleanup benchmark](../decode/README.md#reuse-a-cleared-context).

## Replay

```sh
cargo test --locked --offline --test context_reuse -- \
  --exact forecast::replay_generation_forecasts --nocapture
```

The [Qwen runs](qwen-1.json) ([2](qwen-2.json), [3](qwen-3.json), [4](qwen-4.json), [5](qwen-5.json)) and [Llama runs](llama-1.json) ([2](llama-2.json), [3](llama-3.json), [4](llama-4.json), [5](llama-5.json)) store costs and output digests. Replay verifies the held-out split, rebuilds the two profiles, round-trips their serialized representation, checks the frozen estimates and prints each launch’s pooled and separate errors.

For a live run set `PIO_TEST_MODEL` to a [pinned GGUF](../../../fixtures/embedded/models.json), `GEN2_FIRST_TEXT_MODEL` to `qwen3-0.6b` or `llama-3.2-3b-instruct` and `GEN2_TRIAL_DEVICE` to a non-sensitive device and build label. Choose a fresh output file each time.

```sh
GEN2_TRIAL_OUTPUT=run.json cargo test --release --locked --offline \
  --test context_reuse -- --ignored --exact forecast::live_generation_forecast \
  --nocapture --test-threads=1
```

The original runs used default features, Rust 1.98.0, macOS 26.3, Metal on a 64 GB M4 Pro, native revision `8642541b255bfb5dc39cd351a178be09013a55d6` and release test executable SHA-256 `d96eeb31ace42b7eb2b7aa536051b2e3de57118c51c5f7ce9d2325fd40962507`. Model order alternated over five rounds. A separate low-priority Qwen pilot shared the machine. These measurements cannot establish a change in inference speed.

## Forecast before dispatch

The [planner](../../../../docs/embedded-runtime.md#forecast-independent-generations) can now use the controller’s current spare availability to choose a measured profile. The first experiment above selected by the eventual native operation. This follow-up scores the **original preview**, even when the spare disappears before the request runs.

Each of ten fresh processes collected 30 training pairs and froze both profiles and a pooled control. For every held-out call we saved the allocation expected by `explain_schedule()` and the two medians returned by `generation_forecast`. The prompt, model, batch settings and clocks match the first experiment. The test waits for controller cleanup between calls. It measures an available spare under serial use.

On the first, sixth and eleventh held-out pairs we delayed the thermal signal for the fresh allocation until after saving the preview. For all 30 such calls the first preview indicated reuse. Dispatch saw the revocation, chose a new context and recorded the actual operation. The other 270 held-out calls matched their original previews. The 10% miss rate was imposed by the test. All 900 measured answers matched.

| Model | Clock | Pooled error | Preview error |
| --- | --- | ---: | ---: |
| Qwen3 0.6B | First text | 35.38% (31.40–39.08) | 3.57% (1.93–6.44) |
| Qwen3 0.6B | Complete | 29.37% (28.71–31.28) | 2.49% (1.91–7.53) |
| Llama 3.2 3B | First text | 16.30% (14.92–17.91) | 2.83% (1.43–6.53) |
| Llama 3.2 3B | Complete | 11.85% (9.49–13.21) | 2.46% (1.56–7.11) |

As above, each cell gives the median and range of five launch errors. Both clocks improved on every launch. Only Qwen met the ten-point threshold on both clocks in every launch. Llama missed it in four completion comparisons and one first-text comparison. On the 15 revoked calls per model, the median underestimate of completion was 32.0 ms for Qwen and 34.9 ms for Llama. Budget for creation when a late answer would be costly.

### Measured latency for four tokens

Each row pools 75 held-out requests across five launches, grouped by actual allocation. All times are milliseconds. We use the middle observation for p50 and nearest rank for p95. Both clocks include load commit and queueing. These are independent requests with cold KV and resident weights. See the [retained session measurements](../latency/README.md#time-inside-the-first-token) for the separate 2K history workload.

| Model | Allocation | First text p50 | First text p95 | Complete p50 | Complete p95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | New | 56.0 | 59.9 | 66.4 | 73.7 |
| Qwen3 0.6B | Cleared | 24.4 | 27.1 | 34.9 | 41.8 |
| Llama 3.2 3B | New | 111.2 | 120.7 | 143.9 | 160.2 |
| Llama 3.2 3B | Cleared | 79.3 | 88.3 | 111.4 | 127.4 |

All 150 Qwen calls finished within 100 ms. All 75 Llama calls with a cleared allocation reached first text within 100 ms, but none finished in that time. For these 75 calls the median interval after first text was 32.2 ms. The fresh Llama calls all missed 100 ms even for first text. Across the 90 Llama previews predicting reuse, only 75 reached first text within 100 ms because the other 15 lost the spare.

The forecasting change has no measured speedup. The comparison above exercises the existing allocation paths. It excludes work after terminal delivery, including clearing the context for the next call. Concurrent consumers, natural output lengths and other hardware require separate measurements.

### Reproduce the predispatch comparison

The [live test](../../../../tests/context_reuse/forecast.rs) now runs this protocol with the same environment variables as above. Use a separate output path for each launch. These captures used a single release executable with SHA-256 `f8d2e759af40ed22981309334c713f6859c087ef571e3747b7592e86b3070e60`. The hardware, OS, native revision, compiler, alternating model order and concurrent low-priority pilot matched the earlier experiment. The calibration environment label changed and each process learned its own profiles from scratch.

The [Qwen launches](predispatch/qwen-1.json) ([2](predispatch/qwen-2.json), [3](predispatch/qwen-3.json), [4](predispatch/qwen-4.json), [5](predispatch/qwen-5.json)) and [Llama launches](predispatch/llama-1.json) ([2](predispatch/llama-2.json), [3](predispatch/llama-3.json), [4](predispatch/llama-4.json), [5](predispatch/llama-5.json)) include the original forecast on every held-out row. Replay checks those predictions against the frozen training profiles and the revocation schedule, then prints each launch’s pooled and preview errors. The final per-model summary reports the measured latencies in microseconds and counts under 100 ms. This summary was added to replay after capture.

```sh
cargo test --locked --offline --test context_reuse -- \
  --exact forecast::replay_predispatch_forecasts --nocapture
```
