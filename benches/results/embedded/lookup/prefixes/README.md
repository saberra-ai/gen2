# Choosing a prompt lookup width after the prefix changes

With a 20 ms responsiveness limit on an M4 Pro, the first Qwen3 0.6B run selected two proposals for both profiles. Completion p95 for a prepared 16-token copy fell from 76.9 to 50.4 ms. The same comparison after the host withdrew a draft went from 98.5 to 58.9 ms. Four proposals missed the gap limit in training on both paths. The first Qwen run with a 100 ms limit selected four on the shorter prefix and two on the prepared prefix. Withdrawal switched the actual width back to four.

On the Qwen repeat with 20 ms limits, the shorter prefix missed the gap target at both widths. The first training window had p95 gaps of 20.77 and 20.85 ms. The prepared profile qualified at width four and cut held-out completion p95 from 91.1 to 37.2 ms. Revoking the hint after preview led to ordinary decoding on every withdrawal. The prepared copy met the cost and delivery goals on both launches, with different winning widths.

Llama 3.2 3B kept ordinary decoding on both paths with 20 ms limits. Maximum verification blocks ranged from 26.3 to 27.5 ms across the four candidates. Even ordinary decoding exceeded the desired gap between updates.

## Held-out replies

Each row contains 30 pairs, alternating which arm ran first. The arrow runs from ordinary decoding to the planner's choice on the same input path. A zero in the proposals column means both arms used ordinary decoding. First text and completion show p95 milliseconds from dispatch. Longest gap shows p95 of the largest pause between consecutive text events per reply. Energy change compares summed process energy across the 30 requests. The last column counts replies.

The group headings give the block, gap and cancellation limits. Both policies require first-text p95 at or below 100 ms. The 100 ms policy is an experiment for hosts with looser responsiveness requirements. All 540 held-out pairs ran to completion. Only calibration measured cancellation, so these results leave cancellation on new inputs unverified.

### 20 ms limits

| Run | Input | Proposals | First text | Completion | Energy change | Longest gap | Finished under 100 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | Ordinary | 2 | 22.3 → 23.1 | 125.5 → 62.3 | -38.4% | 11.3 → 11.6 | 28 → 30 |
| Qwen | Prepared | 2 | 10.1 → 11.7 | 76.9 → 50.4 | -38.3% | 10.0 → 12.0 | 30 → 30 |
| Qwen | Withdrawn | 2 | 22.4 → 22.0 | 98.5 → 58.9 | -36.4% | 9.3 → 11.8 | 30 → 30 |
| Qwen repeat | Ordinary | 0 | 23.3 → 23.5 | 105.2 → 105.3 | -1.0% | 11.7 → 10.7 | 27 → 27 |
| Qwen repeat | Prepared | 4 | 12.2 → 11.5 | 91.1 → 37.2 | -47.4% | 10.4 → 12.6 | 30 → 30 |
| Qwen repeat | Withdrawn | 0 | 20.7 → 21.4 | 93.1 → 96.1 | +2.1% | 10.0 → 11.9 | 30 → 30 |
| Llama | Ordinary | 0 | 84.5 → 82.5 | 302.2 → 304.3 | +0.7% | 38.5 → 32.1 | 0 → 0 |
| Llama | Prepared | 0 | 23.7 → 31.9 | 258.1 → 256.8 | +0.3% | 31.7 → 30.5 | 0 → 0 |
| Llama | Withdrawn | 0 | 89.6 → 85.4 | 318.2 → 317.0 | -2.7% | 32.9 → 32.4 | 0 → 0 |

### 100 ms limits

| Run | Input | Proposals | First text | Completion | Energy change | Longest gap | Finished under 100 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | Ordinary | 4 | 25.2 → 21.7 | 100.1 → 50.8 | -45.8% | 14.6 → 13.5 | 28 → 30 |
| Qwen | Prepared | 2 | 13.2 → 11.8 | 83.9 → 59.2 | -37.1% | 9.3 → 14.3 | 30 → 30 |
| Qwen | Withdrawn | 4 | 22.2 → 23.6 | 107.3 → 55.5 | -45.8% | 12.1 → 16.9 | 27 → 30 |
| Qwen repeat | Ordinary | 4 | 23.1 → 24.3 | 96.7 → 48.6 | -47.4% | 11.2 → 12.8 | 30 → 30 |
| Qwen repeat | Prepared | 4 | 11.9 → 13.7 | 96.4 → 48.6 | -47.9% | 12.6 → 14.6 | 29 → 30 |
| Qwen repeat | Withdrawn | 4 | 21.8 → 22.4 | 96.0 → 54.0 | -46.7% | 10.1 → 14.0 | 29 → 30 |
| Llama | Ordinary | 4 | 93.2 → 98.5 | 433.8 → 204.6 | -49.5% | 57.0 → 59.7 | 0 → 0 |
| Llama | Prepared | 4 | 33.2 → 42.0 | 329.6 → 146.1 | -51.5% | 39.5 → 51.4 | 0 → 14 |
| Llama | Withdrawn | 4 | 93.0 → 91.7 | 384.5 → 197.8 | -50.0% | 55.9 → 53.5 | 0 → 0 |

The [interruption follow-up](../cancellation/README.md) pairs fresh stops with complete requests under the same frozen decisions. It checks what the caller received and what Gen2 kept for the next turn.

## Preview cost

The Qwen repeat timed the builder's snapshot of both profiles and `explain_schedule()` before dispatch. The baseline called `explain_schedule()` without lookup. The respective p95s across 90 held-out requests per arm were 35.6 and 1.8 µs with 20 ms limits, and 35.5 and 2.1 µs with 100 ms limits. These measurements exclude session seeding, hint preparation, revocation and input construction. The native prefix check runs after dispatch and is included in the reply times.

## How the planner picked a width

The host supplied two profiles for one fixed-length copy task, with one model resident and one active session. A fresh seed turn preceded each trial. The [fixture](../../../../../tests/prompt_lookup/retained.rs) measured ordinary input first, then fully prepared input. Each profile had its own 60 groups. A group included one ordinary completion and two completions with proposal limits of two and four. A second triple tested release after cancellation. The order rotated. Each process skipped one complete triple per profile before recording. See the [single-profile comparison](../retained/README.md) for interruption timing and the two-window decision rule.

Each held-out turn used the same policy and output limit as training. The sentence changed one word from “market” to “castle”. Every complete reply had to equal the expected 16-token sentence. This tests a new input in a known task. It gives no evidence about free writing or another device. The replay checks the actual proposals, accepted tokens, decode calls and exact answer across both arms. A successful match at width two took six decode calls and accepted ten tokens. Width four took four calls and accepted twelve. The ordinary path took 16 calls.

| Model | Total prompt tokens | Reused after seed | Reused after preparation | Remaining after preparation |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | 55 | 13 | 45 | 10 |
| Llama 3.2 3B | 78 | 42 | 72 | 6 |

The [turn builder](../../../../../docs/embedded-runtime.md#choose-lookup-after-prefix-preparation) snapshots both profiles before submission. For the withdrawal case the host revoked the finished hint after preview. The shorter prefix then matched. A third, partially prepared length and a cold start matched neither profile. An extra token after the seed changed the prefill batch. All three probes used ordinary decoding. If neither width qualified at preview, the schedule recorded that decision and the controller skipped matching.

## Measurement scope

Each model ran on the same shared Apple M4 Pro with a 4,096-token context, Metal offload, a 4,096 MiB managed budget, greedy decoding and thinking off. Two independent CPU soak pilots shared the machine. Rust builds and checks overlapped the first runs. Cleanup of expired compiler caches also overlapped the Llama holdout. The process energy reading spans stream startup through controller release. It excludes the seed, hint preparation, preview and revocation. It cannot establish a whole-device energy saving. The memory check covers the runtime's resident estimate. No timing outliers were discarded.

The first executable had SHA-256 `f9bdd28c78fe24f2da02f0e9d3f1098f222728421035f821ad7a706304599ca3`. The repeat executable had SHA-256 `67c44fa9241f590e54ed4bb0f3e94936013a0708de92eaf99f8fb3ab3fcff027`. The only source changes between them were additional unit tests and preview timing in the fixture.

## Reproduce

Run [the verifier](../../../../lookup.py) with `python3 -B benches/lookup.py benches/results/embedded/lookup/prefixes/*.jsonl`. It reconstructs both reviews from the recorded complete and interrupted requests and validates every held-out pair. For fresh measurements, set `PIO_TEST_MODEL` and `PIO_TEST_SECOND_MODEL` to the [pinned Qwen and Llama files](../../../../fixtures/embedded/models.json). New runs include preview timing.

```sh
set -eu
out=$(mktemp -d)
qwen=$PIO_TEST_MODEL
for name in qwen llama qwen-repeat; do
    if [ "$name" = llama ]; then
        export GEN2_FIRST_TEXT_MODEL=llama-3.2-3b-instruct PIO_TEST_MODEL="$PIO_TEST_SECOND_MODEL"
    else
        export GEN2_FIRST_TEXT_MODEL=qwen3-0.6b PIO_TEST_MODEL="$qwen"
    fi
    GEN2_LOOKUP_OUTPUT="$out/$name.jsonl" cargo test --locked --offline --release \
        --features llama-prompt-lookup --test prompt_lookup -- \
        --ignored --exact matrix::retained::prefix_delivery --test-threads=1 --nocapture
done
python3 -B benches/lookup.py "$out"/*.jsonl
```
