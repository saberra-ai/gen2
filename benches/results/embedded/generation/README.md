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
