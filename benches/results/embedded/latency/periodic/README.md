# Background work during a host deadline

A host can [defer background work](../../../../../docs/embedded-runtime.md#defer-background-work-until-a-deadline) without posting a resume event. This asks the controller to yield between calls. An 8 ms request can arrive and expire inside a single prompt batch.

When the host can predict the next interval, [advance notice](advance/README.md) also lets the planner reduce work before the deadline. That comparison includes both a competing writing turn and a separate test of repeated pauses that lets the background turn finish.

## Repeated short intervals

The [periodic probe](../../../../../tests/host_pressure/periodic.rs) requested the first 8 ms of every 16.667 ms period during a background turn. On Qwen the four-token limit reduced the fraction of requested time overlapping a backend call, but the turn took about four times as long. On Llama the fraction stayed near 84% and the turn got slower. These results support keeping the existing default.

| Model and batch policy | Accepted / scheduled | Call overlap | Median host wait | Median release without requests | Median release with requests |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen responsive](qwen-responsive.jsonl) | 141 / 141 | 89.1% | 8.5 ms | 444 ms | 505 ms |
| [Qwen interruptible](qwen-interruptible.jsonl) | 498 / 498 | 20.5% | 480.2 ms | 1,693 ms | 2,096 ms |
| [Llama responsive](llama-responsive.jsonl) | 666 / 666 | 83.5% | 116.8 ms | 2,581 ms | 2,721 ms |
| [Llama interruptible](llama-interruptible.jsonl) | 1,135 / 1,136 | 84.0% | 58.0 ms | 4,453 ms | 4,784 ms |

Each row uses four pairs on resident weights. Each pair alternates which arm goes first. Both arms sample the same periodic clock. Only one publishes requests. The host started after the first prefill step, slept in slices of at most 400 µs between observations and stopped on slot release. One Llama tick began 11.688 ms late, after its deadline, so the host skipped it. Across both arms and all four launches, seven second observations reached or passed expiry, including that skipped tick. The first pilot with one sleep per observation often woke too late. A second pilot confirmed the shorter sleeps improved sampling. Both pilots predate the overlap counters and are excluded.

The question asked for a single code word after 160 repetitions. The native test compared text, completion tokens and stop reason before writing each pair. Every pair matched. The archive keeps the match result and omits the reply text, so the replay cannot independently verify text equality. Qwen processed 1,024 prompt tokens and returned one token. Llama processed 1,038 and returned two. This measures prompt-heavy work. The two policies ran in separate launches. A comparison within a row controls for the sampling loop. Between rows, load and temperature can vary.

- **Call overlap** divides the sum of `prefill.deferral_overlap_us` and `decode.deferral_overlap_us` across the four deferred turns by 8,000 µs per accepted request. The denominator includes late starts and the end of the final interval even if the controller already released the slot. Both can lower this fraction. The numerator measures controller wall time around backend calls, including descheduling and any delay reacquiring the sample lock. No GPU occupancy or frame times were measured.
- **Host wait** uses `yields.host_us`. It counts time the controller actually deferred work under host policy. It can include wakeup delay. A turn inside a long call can record very little wait.
- **Release** runs from dispatch to controller slot release. The test drains the stream after release. The recorded medians describe this fixed workload on a shared machine. They cannot establish a tail latency guarantee.

Each `windows` entry stores the start of the update, its return and the second observation in microseconds from the scheduled tick, then whether the update was accepted, followed by the completed step count just after the update and at the second observation. The [replay](../../../../responsiveness.py) checks the clocks, matching workload, order, policy, overlap and subsequent progress. It excludes late second observations from progress counts only. An observed step completion can belong to a batch that began before the request.

## A single longer interval

In the [one-second checks](one-second.json), both background turns had completed two steps when the controller answered the first status query after publication. Each foreground request completed while the peer stayed at two steps. All seven Qwen and nine Llama foreground prompt batches observed the eight-token cap. The first subsequent background step completed 24.2 ms and 26.7 ms after expiry, respectively, including the step itself and polling. No resume signal was sent. The [test](../../../../../tests/host_pressure.rs) checked each background answer against an uninterrupted control.

## Reproduce

The four runs used a shared Apple M4 Pro with 64 GiB, macOS 26.3 arm64, Rust 1.98.0, llama.cpp `8642541b` and 29 of 29 layers on Metal. Other reliability probes ran on the machine. Use the [pinned Q4_K_M files](../../../../fixtures/embedded/models.json). Set `PIO_TEST_MODEL` to the corresponding GGUF and `GEN2_PERIODIC_MODEL` to `qwen3-0.6b` or `llama-3.2-3b-instruct`. Use fresh output files.

```sh
for policy in responsive interruptible
do
  GEN2_PERIODIC_OUTPUT="$PWD/$GEN2_PERIODIC_MODEL-$policy.jsonl" GEN2_PERIODIC_PREFILL="$policy" \
    cargo test --release --locked --offline --features resource-audit --test host_pressure \
    periodic_host_deferrals -- --ignored --nocapture --test-threads=1
done
cargo test --release --locked --offline --features resource-audit --test host_pressure \
  native_timed_deferral -- --ignored --nocapture --test-threads=1
python3 -B benches/responsiveness.py benches/results/embedded/latency/periodic/*.jsonl
python3 -B -m unittest discover -s benches -p test_responsiveness.py
```
