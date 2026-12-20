# Cancelling a prompt copy during generation

On an Apple M4 Pro, prompt lookup cut median completion time on six new passages by about half. Every complete copy matched the source exactly. Lookup also increased the time to release a cancelled request. Both models stayed below 20 ms at p95 across the initial three launches. A [separate recheck](#recheck-after-the-scheduling-change) missed that target on Llama. In a [follow-up with a soft block limit](budget/README.md), both models still had individual cancellations over 20 ms. Keep lookup optional for applications with tight scheduling requirements.

## What the caller saw

Each cell compares ordinary decoding with lookup. Times are milliseconds. Each model supplied 18 pairs, six per launch. The medians pool individual requests across three launches. The gap is the longest time between nonempty text events within a response. First text starts just before streaming. Completion ends at the return from `finish()`. The archive also includes the time through a subsequent controller query. The model and a cleared context were already available.

| Model | Median first text | Median completion | Median gap | Target decode calls across 18 copies |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | 18.18 → 18.07 | 153.40 → 64.25 | 7.25 → 8.90 | 702 → 162 |
| Llama 3.2 3B | 119.98 → 119.36 | 550.12 → 273.74 | 21.95 → 28.55 | 702 → 162 |

Each model accepted 540 of 576 proposed positions. The median of the 18 paired completion savings was 58.14% for Qwen and 49.76% for Llama. Those percentages use the ordinary time of each pair as its denominator. The passages use the same instruction as the earlier [copy experiment](../README.md). These results cover that instruction and the six passages, with no change to the predictor.

## Cancellation during decode

The [probe](../../../../../tests/prompt_lookup/interrupt.rs) reads 8 to 18 nonempty text events, pauses the reader for a requested 0 to 19,999 microseconds, then calls `cancel()`. Both arms use the same position and requested delay. The actual delay varies with host scheduling and is recorded in each row. The 96-token output cap is below the default 512-event queue capacity. The test observes a request during generation. It cannot tell whether the signal interrupted a verification block or arrived between blocks.

Each launch discards the first cancellation pair from the timing distribution. The remaining 24 pairs run each passage four times with each arm first twice. P95 uses the nearest rank over actual cancellations pooled across the three launches. The controller clock starts inside `cancel()` and ends when the controller releases the slot. Terminal time starts just before the call and ends when the caller receives the partial response. Clocks use microseconds in the archive and milliseconds below.

| Model | Mode | Cancelled | Completed normally | Release p95 | Release maximum | Terminal p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen | Ordinary | 72 | 0 | 4.761 | 5.102 | 4.788 |
| Qwen | Lookup | 71 | 1 | 6.541 | 7.186 | 6.564 |
| Llama | Ordinary | 72 | 0 | 11.505 | 14.052 | 11.527 |
| Llama | Lookup | 72 | 0 | 18.703 | 21.854 | 18.728 |

One Qwen lookup completed normally while the signal raced with teardown. It returned the entire correct passage and left a cleared context available. Every cancelled request returned a prefix of the corresponding passage, left no active session and offered no context to the next request. Every lookup request had accepted proposals by teardown. Native maxima include all operations in the request, even ones before the signal. Completed verification blocks reached 24.73 ms on Llama. A block duration alone does not predict cancellation latency.

## Reproduce

The [pinned models](../../../../fixtures/embedded/models.json) used Q4_K_M, a 4,096-token window, one session, greedy sampling, reasoning off, FirstText and Metal. Both arms used the same release test binary at `76120b58` with SHA-256 `8e5437bc8c0446edd31496bf15be8aff3670a51a64bfbd307f0d1ebc145c5da3` and native revision `8642541b255bfb5dc39cd351a178be09013a55d6`. The shared 64 GB machine also ran a separate endurance pilot. These are local timings without a controlled idle host or whole-device energy measurements.

| Seed | Launch order |
| --- | --- |
| 7830 | [Qwen](qwen-1.json) then [Llama](llama-1.json) |
| 7831 | [Llama](llama-2.json) then [Qwen](qwen-2.json) |
| 7832 | [Qwen](qwen-3.json) then [Llama](llama-3.json) |

The replay added after capture runs without model files. It checks identities, seeded positions, order, clock bounds, block counters, complete answers, partial prefixes and release outcomes.

```sh
cargo test --offline --locked --features llama-prompt-lookup --test prompt_lookup replay_paired_stops -- --nocapture
```

To repeat a launch, point `PIO_TEST_MODEL` at the corresponding file. Use `llama-3.2-3b-instruct` for Llama. Give every invocation a fresh output path.

```sh
GEN2_FIRST_TEXT_MODEL=qwen3-0.6b GEN2_LOOKUP_SEED=7830 GEN2_LOOKUP_OUTPUT=qwen-1.json \
  cargo test --offline --locked --release --features llama-prompt-lookup \
  --test prompt_lookup interrupt::paired_stops -- --ignored --exact --test-threads=1
```

## Recheck after the scheduling change

We repeated the same test with the one-shot scheduling changes at `464ec947` and seed 7833. The release executable had SHA-256 `c9eafa34068f7fadd55c22b4058d28e38b5853528ec86650ced6cb086d51aa72`. This run used the default foreground priority. The replay reports these results separately. Changes in build, random offsets and host load prevent attribution to any one cause.

| Model in launch order | Median completion, ordinary → lookup | Release p95, ordinary → lookup | Lookup cancellations at or above 20 ms |
| --- | ---: | ---: | ---: |
| [Llama](llama-4.json) | 559.70 → 274.94 ms | 11.82 → 21.18 ms | 2 of 24 |
| [Qwen](qwen-4.json) | 155.89 → 65.20 ms | 5.05 → 7.03 ms | 0 of 23 |

All twelve full pairs reproduced the passages and one Qwen lookup finished normally during the cancellation test. Llama lookup reached a maximum of 23.04 ms from signal to release. The initial aggregate alone would miss the risk of exceeding the cancellation target. Keep ordinary decoding for latency-sensitive requests until the target profile can demonstrate repeated gains within its scheduling budget.

## Two independent requests

A separate [functional test](../../../../../tests/prompt_lookup/interrupt.rs) ran twice on each pin with two session slots. A background copy began alone. A foreground copy arrived while the first was active. Its preview allowed lookup, but the controller made no proposals while the peer was active. The host then paused background work. Another foreground request completed during the pause. Promoting the original request let it finish. Once the pause ended, a new copy of the foreground passage used lookup and returned exactly the same answer. This test checks correctness on a single controller. It sets no contention latency bound.

```sh
GEN2_FIRST_TEXT_MODEL=qwen3-0.6b cargo test --offline --locked --release \
  --features llama-prompt-lookup --test prompt_lookup \
  interrupt::lookup_yields_to_a_second_generation -- --ignored --exact --test-threads=1
```
