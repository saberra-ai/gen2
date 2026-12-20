# Finishing a copy from a prepared message

On the [Qwen run](qwen.jsonl), Gen2 returned the first text in 2.65 ms and finished the 16-token copy in 31.01 ms at p95 under a 20 ms scheduling limit. With the same prepared input and ordinary decoding, the reply took 81.67 ms. The target model verified four proposed tokens per block, reducing native decode calls from 16 to four. The caller still received 16 individual text events.

The worker evaluated the complete rendered message on an idle session. The target sampled the first token after submission. Prompt lookup accelerated the remaining copy. The application granted permission to prepare the message and opted into both measured profiles. Ordinary decoding remains the default.

## Cost after submission

Each row covers 30 complete pairs on a passage held out of calibration. Times are p95 milliseconds on the shared M4 Pro. The control and measured arms both started from a completely prepared message. The limit governs the longest verification block, p95 text gap and p95 cancellation to release. First visible text has a separate 100 ms limit.

| Model | Limit | Proposals | First text, control → measured | Completion, control → measured | Preparation, measured | Preparation plus completion, measured |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | 20 | 4 | 2.663 → 2.647 | 81.673 → 31.009 | 40.199 | 68.705 |
| Qwen | 100 | 4 | 2.806 → 1.875 | 84.678 → 32.483 | 46.629 | 77.513 |
| Llama | 20 | 0 | 3.151 → 2.873 | 246.494 → 233.210 | 115.533 | 335.893 |
| Llama | 100 | 4 | 1.632 → 1.505 | 212.597 → 80.766 | 103.829 | 184.595 |

Preparation measures the synchronous hint call on an already seeded session. The final column adds this duration to each matching reply before computing the percentile. It estimates the cost if none of the work overlaps idle time. Running preparation after the user submits would delay first text. On Qwen with a 20 ms limit the planner also completed the same task in 55.20 ms at p95 with no preparation.

## What qualified

Both Qwen profiles selected four proposals under both limits. On [Llama](llama.jsonl), the longest blocks during calibration of complete messages were 25.86 ms for two proposals and 25.75 ms for four. Neither width qualified at 20 ms. Both qualified at 100 ms, where the lower worst-window completion p95 favored four.

All 90 prepared copies with a selected width finished under 100 ms after submission. The corresponding controls finished under 100 ms on 60 of 90 requests. The Llama 20 ms row compares ordinary decoding with itself. Its timing difference is run-to-run variation. Even without lookup, the p95 longest text gap exceeded that policy's 20 ms target.

## What it cost to stop

Each row covers 30 paired cancellations on prepared input. Release runs from the cancel signal to controller slot release. Gap is the p95 of the longest gap between visible text events in each completed reply. All times are milliseconds.

| Model | Limit | Release p95, control → measured | Measured releases below 20 ms | Measured gap p95 | Longest completed block |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen | 20 | 7.425 → 9.753 | 30/30 | 13.667 | 9.967 |
| Qwen | 100 | 5.146 → 8.503 | 30/30 | 15.151 | 9.902 |
| Llama | 20 | 19.494 → 17.707 | 30/30 | 32.178 | — |
| Llama | 100 | 15.594 → 22.803 | 25/30 | 37.117 | 23.709 |

The Llama 100 ms policy cut p95 completion by 62%, while cancellation exceeded the 1.0 target of 20 ms at p95. These results support keeping width selection opt-in. The limit checks past measurements and cannot guarantee a deadline.

Every stopped prepared turn that used lookup had one additional four-proposal block submitted before cancellation interrupted verification. The [backend](../../../../../src/backend/llama/puller.rs) can stop after submission and before it records a completed block. Subtracting one anchor per native call and all completed verification positions leaves the unfinished proposals. Rejected proposals in completed blocks count as verified.

## How to interpret the numbers

- One release process per model ran on an Apple M4 Pro with macOS 26.3 and Rust 1.98.0. Both pinned Q4_K_M models used 29 Metal layers, a 4,096-token context, one active session and a 4,096 MiB managed limit. The host also ran two CPU soak pilots and build and test work. These are shared-device measurements.
- The [fixture](../../../../../tests/prompt_lookup/retained.rs) seeded each turn with the same exchange and used greedy text, thinking off, a 16-token cap and the FirstText policy. The training passage contained “market” and the held-out passage used “castle”. The task is exact copying. These results say little about free writing or different input lengths.
- Each profile collected 60 groups with ordinary decoding, two proposals and four proposals in rotating order. Every complete group had a separate cancelled group. Each profile used two windows of 30 groups. Each arm needed a 10% gain in completion p95 or process energy with the other cost within 5% of the control across both windows. The process counter covers foreground work through controller release. It excludes advance preparation and cannot establish whole-device savings.
- The ordinary turn retained 13 of 55 tokens on Qwen and 42 of 78 on Llama. Full preparation retained all 55 or 78. Gen2 checked the saved native position once and submitted no new prompt batch on a full match. A late withdrawal forced an ordinary append. Additional probes used a shorter partial hint, a cold session and an edited prompt.
- For each limit and input case, 30 pairs measured completed replies and 30 pairs measured matched stops. The caller reversed the arm order on alternating pairs. Each stop followed four to six text events and a randomized delay of up to 2,500 µs. Every cancelled answer had to preserve the delivered prefix and agree with committed history. For the first stopped pair in each case, the next turn had to match a fresh reconstruction.

## Replay and reproduce

From the repository root run `python3 -B benches/lookup.py benches/results/embedded/lookup/message/*.jsonl` to [replay the decisions](../../../../lookup.py) without a GPU. The output includes the ordinary and withdrawn controls, energy totals, preparation durations, delivery gaps, release times and interrupted verification counts.

For a new capture set `PIO_TEST_MODEL` and `PIO_TEST_SECOND_MODEL` to the [pinned Qwen and Llama files](../../../../fixtures/embedded/models.json) respectively. The meter requires macOS on Apple silicon.

```sh
set -eu
out=$(mktemp -d)
qwen=$PIO_TEST_MODEL
for name in qwen llama; do
    if [ "$name" = llama ]; then
        export GEN2_FIRST_TEXT_MODEL=llama-3.2-3b-instruct PIO_TEST_MODEL="$PIO_TEST_SECOND_MODEL"
    else
        export GEN2_FIRST_TEXT_MODEL=qwen3-0.6b PIO_TEST_MODEL="$qwen"
    fi
    GEN2_LOOKUP_OUTPUT="$out/$name.jsonl" cargo test --locked --offline --release \
        --features llama-prompt-lookup --test prompt_lookup -- \
        --ignored --exact matrix::retained::message_cancellation --test-threads=1
done
python3 -B benches/lookup.py "$out"/*.jsonl
```

The measured runtime and fixture match `c2a255af` outside unit tests. The executable had SHA-256 `2050950f91681762cd6eda38bab290c7a8de5b5a6ab034769025ff2be9428bb5`. Both runs used native revision `8642541b255bfb5dc39cd351a178be09013a55d6`.

The [reporting follow-up](../../../../../src/planner/decode.rs) at `04bd7714` exposes the count as `ExecutionAnalysis::unfinished_lookup_proposals()`. On both models, `matrix::retained::message_group` checked complete and stopped turns and `lookup_cancellation_records_completed_blocks` checked independent generation. The follow-up executable had SHA-256 `09ecbffade5c0f59c3df75c4fd16d084f3998319b92967f297b688fcfd325aeb`. The replay derives the count from the original traces.
