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

## Prepare the empty context before submission

A host can [prepare a context](../../../../docs/embedded-runtime.md#prepare-an-empty-context-before-the-first-request) while the model is resident and an independent request is likely. On this Mac, finishing preparation before submission saved about 31 ms of the caller’s wait. Calling it synchronously at submission offered no consistent advantage.

The [GPU warmup comparison](warm/README.md) adds a third path that exercises prefill and decode on the empty allocation. It reports the extra idle work and the real request separately.

### First request in a fresh process

Each process verified and loaded a model, then ran its first four-token request. One process in each comparison prepared an empty context before calling `stream()`. The other created the context on demand. These are medians in milliseconds across three processes per arm. The clocks exclude loading weights and building the request. A three-run median gives a first-use check only.

| Model | Worker time | First text on demand | First text prepared | Complete on demand | Complete prepared | Worker plus complete |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | 29.6 | 50.4 | 18.9 | 60.9 | 30.3 | 58.8 |
| Llama 3.2 3B | 29.4 | 113.4 | 80.2 | 146.7 | 114.9 | 144.3 |

### Paired resident requests

Each prepared process then measured 34 pairs, giving 102 comparisons per model. Both arms started without a spare. All 408 paired responses and 12 first requests matched the expected four words. Every prompt used one full cold KV batch with reasoning off and greedy decoding. The runtime had one session slot, a 4,096 MiB resident limit, 4,096 tokens of context, `FirstText` prefill and no built-in meta prompt. The test required a native create for each on-demand generation, a reuse for each prepared generation and a reset after every answer.

Times below are milliseconds from calling `stream()`. First text ends at the first nonempty delta. Completion ends when `finish()` returns. The last column includes waiting for the controller snapshot confirming zero active sessions. We pooled the 102 measurements per arm and used nearest rank for p95. The request and its schedule preview were built before timing. The earlier [forecast experiment](#forecast-before-dispatch) included load commit in its clocks.

| Model | Arm | First p50 | First p95 | Complete p50 | Complete p95 | Cleanup observed p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | On demand | 49.3 | 55.1 | 60.0 | 68.2 | 70.6 |
| Qwen3 0.6B | Prepared | 18.3 | 21.6 | 28.7 | 35.3 | 37.8 |
| Llama 3.2 3B | On demand | 101.9 | 115.5 | 133.4 | 153.1 | 156.2 |
| Llama 3.2 3B | Prepared | 70.3 | 80.0 | 101.8 | 122.0 | 125.1 |

Preparation finished before submission in this experiment. It reduced both the wait for first text and the wait for the complete answer in every pair. We required at least 10 ms of median paired savings on both clocks in every launch. The smallest launch median was 30.9 ms for first text and 30.9 ms for completion. All prepared requests produced text within 100 ms. All 102 prepared Qwen requests finished within that time. Only 4 of 102 prepared Llama requests did.

For a caller that blocks on preparation, add the worker time to each prepared completion before comparing pairs. The median worker cost was 31.5 ms on Qwen and 32.1 ms on Llama. The median paired difference including that work was 0.02 ms faster on Qwen and 0.34 ms slower on Llama. Preparation shifts when Gen2 allocates the context. It still requires the full prompt and all four token selections. We measured neither wasted work from unused contexts in production nor energy savings.

| Model | Round 1 captures | Round 2 captures | Round 3 captures |
| --- | --- | --- | --- |
| Qwen | [On demand](prepared/qwen-1-0.json), [prepared and pairs](prepared/qwen-1-1.json) | [On demand](prepared/qwen-2-0.json), [prepared and pairs](prepared/qwen-2-1.json) | [On demand](prepared/qwen-3-0.json), [prepared and pairs](prepared/qwen-3-1.json) |
| Llama | [On demand](prepared/llama-1-0.json), [prepared and pairs](prepared/llama-1-1.json) | [On demand](prepared/llama-2-0.json), [prepared and pairs](prepared/llama-2-1.json) | [On demand](prepared/llama-3-0.json), [prepared and pairs](prepared/llama-3-1.json) |

### Repeat the measurements

The [test](../../../../tests/context_reuse/prepare.rs) used the [pinned models](../../../fixtures/embedded/models.json) on the same M4 Pro, macOS 26.3, Rust 1.98.0 and llama.cpp revision `8642541b255bfb5dc39cd351a178be09013a55d6`. All 29 layers ran on Metal. The release executable had SHA-256 `12d59506c8e51d259a371162db9e9f3266cca621dc1379f157d14ba3570b44e8`. A separate low-priority Qwen pilot shared this machine.

Replay both sets of captures without loading weights. The replay checks the 10 ms threshold per launch and prints paired median differences and win counts, including the serial comparison. These summaries were added after the live captures.

```sh
cargo test --locked --offline --test context_reuse -- \
  --exact prepare::replay_preparation --nocapture
```

For a new measurement, set `PIO_TEST_MODEL` and `GEN2_FIRST_TEXT_MODEL` as in the [forecast test](#replay). Use a new directory per model and round. Run with `GEN2_PREPARE_FIRST=0` for the first on-demand request only, and `1` for a prepared first request followed by the 34 pairs.

```sh
out=$(mktemp -d)
for arm in 0 1; do
  GEN2_PREPARE_FIRST=$arm GEN2_PREPARE_OUTPUT="$out/$arm.json" \
    cargo test --release --locked --offline --test context_reuse -- \
      --ignored --exact prepare::live_preparation --test-threads=1
done
```

In rounds 1 and 3 we ran Qwen 0, Qwen 1, Llama 1, Llama 0. Round 2 reversed that order. Inside a launch we alternated which arm ran first, starting with on demand. Each pair used the same word. The 34 pairs cycled through apple, blue, green, red, white and black. Before each arm a brief fair thermal signal invalidated the previous spare. We withdrew the signal and waited for the controller to process it before timing. This models a missing spare. The test does not predict how often real workloads lose one.
