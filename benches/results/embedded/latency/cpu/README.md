# Stopping inference inside a CPU batch

On this Mac, all 240 timed stops with CPU polling released the controller slot in under 20 ms. At batch boundaries alone, 25 of 240 took at least 20 ms. Llama accounted for those 25, with 22 during prompt processing and three during generation.

The [Gen2 session](../../../../../src/backend/llama/session.rs) checks cancellation before and after native calls. With zero layers offloaded, an ordinary context now also supplies the request flag to [llama.cpp](../../../../../vendor/llama-cpp-2/src/context.rs) for one decode call. The CPU executor can observe it between graph operations. The wrapper waits for native work and detaches the callback while the borrowed flag is still live. The caller checks the signal before interpreting a backend error. A cancelled context cannot enter the spare pool.

## Caller and controller measurements

Each row is a fresh process on a shared 64 GB M4 Pro running macOS 26.3. The [probe](../../../../../tests/responsiveness.rs) used the [pinned Q4_K_M files](../../../../fixtures/embedded/models.json), a 2,048-token context, zero GPU layers, four threads for both prompt and decode, one active slot and responsive prefill. Each phase ran a warmup and 30 timed requests. The same seed chose a delay of 0–15,999 µs after one to six completed controller steps or visible text deltas. The probe required a cancelled report with the expected presence or absence of text. The replay checks the requested offsets and placement. The randomized probe cannot tell whether a given signal arrived inside a native call or between calls. A separate direct test checks native abort.

Times are milliseconds. Release and terminal are nearest-rank p95 from cancellation to slot release and to the caller’s return from `finish`, respectively. Peak is the longest traced native call anywhere in that phase's timed trials, including calls before the stop. An early signal can interrupt a call even when the same operation on a different request takes much longer.

| Model and run | Stop check | Prefill release | Terminal | Peak | Decode release | Terminal | Peak |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen 1](base-qwen-1.jsonl) | Boundary | 17.675 | 17.694 | 17.955 | 7.411 | 7.452 | 28.203 |
| [Llama 1](base-llama-1.jsonl) | Boundary | 33.745 | 33.766 | 64.699 | 18.809 | 18.842 | 85.685 |
| [Qwen 2](abort-qwen-2.jsonl) | Poll | 2.646 | 2.672 | 18.166 | 3.545 | 3.573 | 21.910 |
| [Llama 2](abort-llama-2.jsonl) | Poll | 5.531 | 6.053 | 97.365 | 3.120 | 3.142 | 65.079 |
| [Llama 3](abort-llama-3.jsonl) | Poll | 3.111 | 3.140 | 62.831 | 4.414 | 4.439 | 65.063 |
| [Qwen 3](abort-qwen-3.jsonl) | Poll | 2.859 | 2.876 | 18.761 | 2.306 | 2.334 | 20.125 |
| [Llama 4](base-llama-4.jsonl) | Boundary | 31.255 | 31.274 | 63.583 | 21.962 | 21.988 | 79.701 |
| [Qwen 4](base-qwen-4.jsonl) | Boundary | 18.507 | 18.527 | 19.574 | 7.327 | 7.349 | 27.275 |

These trials cover early stops on two CPU configurations. The four ongoing memory pilots, other builds and some native checks shared the host. Only two launches per arm and model ran. Repeat on idle hosts, at longer context depths and at later positions before qualifying a device. GPU execution and DFlash2 retain their existing cancellation behavior.

## Cost when the caller never stops

The [direct probe](../../../../../tests/cpu_abort.rs) alternated ordinary and cancellable calls in the same process. Each member of a pair cleared the context, evaluated the same prompt and performed eight greedy one-token advances. It timed each decode through access to the logits and excluded token selection. The first pair warmed up the context. Each model completed 30 timed pairs. The nine predicted token IDs matched within every pair.

| Model | Operation | Ordinary median ms | Polling median ms | Median paired change | Paired range |
| --- | --- | ---: | ---: | ---: | ---: |
| [Qwen](cost-qwen.jsonl) | 16-token prompt | 23.067 | 23.182 | +2.10% | −12.7% to +12.5% |
| Qwen | Eight advances | 38.076 | 38.317 | +0.07% | −17.8% to +35.5% |
| [Llama](cost-llama.jsonl) | 17-token prompt | 130.854 | 130.084 | −0.12% | −18.5% to +127.0% |
| Llama | Eight advances | 147.551 | 145.334 | +0.99% | −16.9% to +34.5% |

The variation exceeds the estimated changes. These single-process comparisons cannot establish an overhead bound. They isolate native polling and synchronization. They do not cover the full planning and scheduling costs.

## Reproduce

The builds used Rust 1.98.0 and llama.cpp `8642541`. The boundary build used `64850837` with the new probe. The polling build added the two runtime source changes. Both test files and the polling implementation are in `44dd7770`. To reproduce the boundary build, use a separate checkout of `64850837` with only `tests/responsiveness.rs` from `44dd7770`. SHA-256 of the release test executables was `6b92063f123048a3851cf9c018733ad3f4606c777c039ee6297b6bbd6d5b827a` for boundary and `c9a5055dae22295ce32a88bb1dab200127431c8f1795b5bd9e13dcd86c79f2e2` for polling.

Set `PIO_TEST_MODEL` to one local GGUF. Use a fresh process for each test. The native abort test checks that the callback can return code 2 and that a subsequent plain call and a call with a fresh flag both produce identical logits. The runtime test interrupts both phases and compares the next turn against the conversation rebuilt from the caller’s history.

```sh
set -eu
out=$(mktemp -d)
GEN2_CANCEL_CPU=1 PIO_SCHEDULER_TRIALS=30 GEN2_LATENCY_OUTPUT="$out/cancel.jsonl" \
  cargo test --release --locked --test responsiveness -- --ignored --exact randomized_cancel
for case in native_abort_is_scoped_to_one_decode cpu_cancellation_preserves_the_next_turn uninterrupted_cpu_decode
do
  GEN2_LATENCY_OUTPUT="$out/cost.jsonl" cargo test --release --locked --test cpu_abort -- --ignored --exact "$case"
done
python3 -B benches/responsiveness.py "$out"/*.jsonl
```

Replay the archive with `python3 -B benches/responsiveness.py benches/results/embedded/latency/cpu/*.jsonl` and `python3 -B -m unittest discover -s benches -p test_responsiveness.py`.
