# Live block limits for calibrated prompt lookup

A fast calibration can be followed by a slow verification block. Gen2 now carries the limit used to select a proposal width into decoding. Once a block exceeds the requested time, the controller drains the verified output and makes no further proposals on that request. It cannot interrupt the block in flight. A later request starts from its own plan.

## Independent copies

The planner chose four proposals for [24 held-out pairs](replies.jsonl) on Qwen3 0.6B Q4_K_M. Both answer lengths, 13 and 16 tokens, stopped naturally under a cap of 24. The host set a 100 ms target for first text and a 20 ms limit for verification, text gaps and cancellation. All answers matched. Each measured copy finished earlier than its ordinary counterpart.

| Metric | Ordinary | Calibrated lookup |
| --- | ---: | ---: |
| First text p95 | 22.365 ms | 21.851 ms |
| Completion p95 | 93.312 ms | 47.549 ms |
| Longest text gap per reply, p95 | 10.279 ms | 12.824 ms |
| Completed under 100 ms | 23/24 | 24/24 |

The longest held-out block took 8.395 ms. This comparison measures prompt lookup against ordinary decoding. Neither arm exercised a live overrun. The faster completion came with longer gaps between deliveries. These passages have high overlap with the input. [Free writing](../README.md) has much less text to copy.

[Retained conversations](retained.jsonl) also selected four proposals at both 20 and 100 ms. Only a matching live prefix and prompt shape allowed verification. An edit, a cold conversation and a different prepared prefix all used ordinary decoding.

## Copies from a prepared message

The [prepared-message run](message.jsonl) calibrated ordinary and fully prepared histories independently. Both selected four proposals at 20 ms. The comparison below uses the same preparation in each arm. It includes 30 paired completions and 30 paired interruptions of a 16-token passage per row. Each entry is p95 in milliseconds, ordinary decoding followed by measured lookup.

| Input | First text | Completion | Cancellation to slot release |
| --- | ---: | ---: | ---: |
| Ordinary live conversation | 21.345 → 20.407 | 96.310 → 48.123 | 5.374 → 9.290 |
| Whole message prepared | 2.132 → 2.293 | 85.131 → 29.512 | 6.282 → 9.220 |
| Preparation withdrawn | 22.717 → 22.715 | 99.744 → 52.147 | 5.090 → 8.676 |

Preparation took 44.321 ms at p95 for the measured arm. Summing the worker time and completion time **per request** before computing p95 gives 128.342 → 74.133 ms for the fully prepared case. Preparation moves work ahead of submission and requires the exact input. Slightly slower first delivery and longer waits at cancellation accompanied the completion gain. Across the 20 and 100 ms settings all 180 measured interruptions released the slot within 20 ms. The probe checked the delivered prefix and subsequent recovery against a fresh conversation.

## Exercising an overrun

None of the measured blocks exceeded its own configured limit. The [native regression](../../../../../src/api/generation.rs) instead injects a selected width and a one-microsecond budget into a matching request. This fixture tests the fallback only. It cannot establish that the planner would qualify that width. The target, native calls and answer are real. Both Qwen3 0.6B and Llama 3.2 3B gave the same counts on a 16-token repetition.

| Width | Budget | Completed blocks | Verified | Accepted | Native decode calls | Overruns |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 1 µs | 1 | 2 | 2 | 13 | 1 |
| 2 | Unlimited | 6 | 12 | 8 | 7 | 0 |
| 4 | 1 µs | 1 | 4 | 4 | 11 | 1 |
| 4 | Unlimited | 4 | 11 | 11 | 5 | 0 |

Every run matched ordinary output and stopped at the cap. The unlimited request immediately followed the tight one. The existing manual budget test also passed, including its intermediate two-proposal step. The replay checks the maximum block duration, feedback, work and native submissions where available. Aggregate counters cannot reconstruct which individual block ran slowly.

## Reproduce

These are single runs on a shared 64 GB M4 Pro with CPU endurance jobs and concurrent builds. The [release probe](../../../../../tests/prompt_lookup/matrix.rs) used 29 Metal layers on Qwen, greedy decoding, reasoning off, a 4,096-token context and a 4,096 MiB managed budget. Each profile used two windows of 30 groups with ordinary, two-proposal and four-proposal arms and matched cancellations. Model loading is outside the clocks. The executable built on `d5c45b53` with this change had SHA-256 `f650a10c6f295ceff3bd14368d7804cbe2896eaf250d5ce178656b03c2412c0c`.

Set `PIO_TEST_MODEL` to the [pinned Qwen file](../../../../fixtures/embedded/models.json) and `PIO_TEST_SECOND_MODEL` to the pinned Llama file. Run from the repository root on Apple silicon.

```sh
out=$(mktemp -d)
export GEN2_FIRST_TEXT_MODEL=qwen3-0.6b
for test in lookup_replies retained::retained_delivery retained::message_cancellation; do
  GEN2_LOOKUP_ORDER=0 GEN2_LOOKUP_SEED=2981 GEN2_LOOKUP_OUTPUT="$out/$test.jsonl" \
    cargo test --release --locked --features llama-prompt-lookup --test prompt_lookup \
    -- --ignored --exact "matrix::$test"
done
python3 -B benches/lookup.py "$out"/*.jsonl
python3 -B benches/lookup.py benches/results/embedded/lookup/live/*.jsonl
for path in "$PIO_TEST_MODEL" "$PIO_TEST_SECOND_MODEL"; do
  PIO_TEST_MODEL="$path" cargo test --release --locked \
    --features resource-audit,validation,llama-prompt-lookup --lib -- --ignored --exact \
    api::generation::tests::injected_lookup_limit_drains_verified_tokens_then_stops_new_blocks --nocapture
done
```
