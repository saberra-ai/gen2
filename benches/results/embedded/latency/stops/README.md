# Stopping a request on a retained conversation

On this M4 Pro, four-token prompt batches reduced the p95 wait for a free slot on both models. They also delayed the first visible word. Use [Interruptible](../../../../../docs/embedded-runtime.md#stop-a-short-warm-request-sooner) when stopping early matters more than the time to the first word. Responsive remains the default.

## Release and first text

All times are milliseconds. Each launch has 30 measured pairs of early stops and 30 separate pairs of completed replies. Each timing in this table gives the nearest-rank p95. First text and completion use the uninterrupted requests. Release starts when the client signals cancellation. The last column counts stops that released in strictly less than 20 ms.

| Launch | Policy | Release | First text | Completion | Under 20 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| [Llama](llama.jsonl) | Responsive | 97.041 | 145.321 | 166.739 | 0/30 |
| [Llama](llama.jsonl) | Interruptible | 22.428 | 336.516 | 358.473 | 25/30 |
| [Qwen](qwen.jsonl) | Responsive | 27.702 | 39.505 | 49.212 | 24/30 |
| [Qwen](qwen.jsonl) | Interruptible | 7.228 | 138.180 | 151.215 | 30/30 |
| [Qwen repeat](qwen-repeat.jsonl) | Responsive | 28.689 | 44.949 | 55.476 | 25/30 |
| [Qwen repeat](qwen-repeat.jsonl) | Interruptible | 10.554 | 148.367 | 159.629 | 30/30 |
| [Llama repeat](llama-repeat.jsonl) | Responsive | 99.752 | 129.677 | 145.259 | 1/30 |
| [Llama repeat](llama-repeat.jsonl) | Interruptible | 22.090 | 297.765 | 315.103 | 26/30 |

Pooling both launches gives 60 observations per policy, model and outcome. These percentiles use individual requests across the two launches.

| Model | Release p95, default → interruptible | First text p95, default → interruptible | Interruptible stops under 20 ms |
| --- | ---: | ---: | ---: |
| Qwen3 0.6B | 27.702 → 9.099 | 39.505 → 138.180 | 60/60 |
| Llama 3.2 3B | 97.041 → 22.090 | 141.047 → 299.821 | 51/60 |

## Work at cancellation

All 240 measured stops ended in cancellation. All 24 follow-up checks matched fresh reconstruction. The cancel call, terminal delivery and release after submission columns are p95. The call only signals the controller. Terminal delivery includes the call and waiting for the stream to finish. Release after submission includes only stops with a recorded new prompt submission. The last column counts the stops excluded from that percentile. The longest call covers all native operations on the interrupted requests.

| Launch | Policy | Cancel call | Terminal delivery | Release after submission | Worst release | Longest native call | Before submission |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Llama](llama.jsonl) | Responsive | 0.005 | 97.067 | 97.041 | 99.773 | 117.212 | 0 |
| [Llama](llama.jsonl) | Interruptible | 0.008 | 22.465 | 22.428 | 25.994 | 27.137 | 4 |
| [Qwen](qwen.jsonl) | Responsive | 0.005 | 27.750 | 27.702 | 28.640 | 32.857 | 0 |
| [Qwen](qwen.jsonl) | Interruptible | 0.009 | 7.341 | 7.228 | 9.706 | 12.467 | 3 |
| [Qwen repeat](qwen-repeat.jsonl) | Responsive | 0.006 | 28.709 | 28.689 | 31.648 | 31.401 | 0 |
| [Qwen repeat](qwen-repeat.jsonl) | Interruptible | 0.004 | 10.574 | 10.554 | 13.262 | 13.105 | 1 |
| [Llama repeat](llama-repeat.jsonl) | Responsive | 0.007 | 99.843 | 99.752 | 104.988 | 103.274 | 0 |
| [Llama repeat](llama-repeat.jsonl) | Interruptible | 0.006 | 23.069 | 22.090 | 27.871 | 25.941 | 2 |

On the first Llama launch, all five Interruptible stops that missed 20 ms included a native synchronization wait longer than 20 ms. The longest measured submission on those requests was 2.410 ms. The trace aggregates waits within a request, so it cannot identify exactly which GPU operation overlapped the signal.

## What the tests measure

Each process starts with one excluded group. The next 30 groups each contain one complete request and one interrupted request per policy. Each request starts with its own freshly generated 2,048-token history on a single slot. The seed turn uses FirstText and stops after one token. The measured turn immediately appends 32 repetitions of the fruit name. The rendered prompt has 2,090 tokens. No cache restore, typing hint or draft model participates.

- Llama retains 2,048 tokens. Responsive submits the remaining 42 in one batch. Interruptible submits ten batches of four tokens and a final pair.
- Qwen retains 2,043 tokens. Responsive submits 47 tokens together. Interruptible submits eleven batches of four and a final three.
- The caller starts timing before constructing the measured turn. It records the first nonempty text delta, then finishes the stream. Both policies have the same tracking enabled. Each complete response names the right fruit and matches its control exactly within the launch.
- The client schedules the stop after observing the live retained boundary. The client sleeps for the same requested random delay in each pair. The requested range is 0–63,999 µs on Llama and 0–15,999 µs on Qwen. The records include actual waits and the number of steps observed just after the cancel call. A stop can land while the previous answer still has work outstanding, during a new prompt batch or during the wait for logits. This samples early stops. It does not cover every position in a reply.
- The controller measures from the cancellation signal until it frees the slot. The caller also records the cancel call and the time through stream completion. The longest native call includes any traced operation on a stopped request. A prompt submission can return before the GPU finishes. Its cost can appear in a later wait, sampler call or cleanup.
- Interrupted turns keep the submitted input and commit no answer. Every tenth group also compares the next reply with a fresh reconstruction from those messages. This checks the text, token counts, stop reason and cold start. The receipts include the warmup checks. The tables exclude them.

## Reproduce

The timing executable came from [the fixture](../../../../../tests/warm_history/stops.rs) and runtime at `2814f003`. It had SHA-256 `848416e9b227d25ecfb20bfd9f62bd4be54bc1ff59df1f0591af80dc3df51e3e`. The calibration change at `34ea8f02` separates the workload keys. It does not change the tested backend or the fixture. Both models used Q4_K_M, automatic attention and 29 layers on Metal on a shared 64 GB Apple M4 Pro running macOS 26.3. The [pins](../../../../fixtures/embedded/models.json) and native revision are checked in the release fixture and recorded with every request.

The launches ran serially in this order. Llama, Qwen, Qwen repeat, Llama repeat. The first seed is 7462. Seed 4931 reverses the starting policy in the repeats. Each group flips the order. Other workloads included long-running resource pilots, builds and tests. The one-minute host load average reached 94.8 during the first Llama launch. These timings cannot establish performance on a quiet device or a hard deadline.

From the repository root, set `LLAMA` and `QWEN` to the pinned local paths. Use a new output directory. Run the replay with the current checkout.

```sh
set -eu
out=$(mktemp -d)
export GEN2_WARM_ATTENTION=auto PIO_SCHEDULER_TRIALS=30
measure_warm_stops() {
    GEN2_STOP_SEED=$1 GEN2_FIRST_TEXT_MODEL=$2 PIO_TEST_MODEL="$3" \
    GEN2_LATENCY_OUTPUT="$out/$4.jsonl" \
    cargo test --release --locked --offline --features validation \
      --test warm_history -- --ignored --exact stops::retained_cancellation --test-threads=1
}
measure_warm_stops 7462 llama-3.2-3b-instruct "$LLAMA" llama
measure_warm_stops 7462 qwen3-0.6b "$QWEN" qwen
measure_warm_stops 4931 qwen3-0.6b "$QWEN" qwen-repeat
measure_warm_stops 4931 llama-3.2-3b-instruct "$LLAMA" llama-repeat
python3 -B benches/responsiveness.py "$out"/*.jsonl
```
