# Choosing how much text to verify at once

The [planner review](../../../../../docs/embedded-runtime.md#compare-prompt-lookup-widths) favored four proposals for Qwen and kept ordinary decoding for Llama. Both decisions repeated in a second process and on a new word. All 1,440 measured generations returned the expected sixteen words and hit the cap. This is a high-overlap workload on one Mac. It leaves general writing, task transfer, busy devices and cancellation under load open.

## What changed for the caller

The test froze the recommendation on 60 groups repeating “apple”. It then ran all three arms on 60 fresh groups repeating “blue”. The tables show only the second word. Each row pools 60 turns per arm. Triples give **ordinary / two proposals / four proposals** in that order. Each file also contains the independent review on the second word. The planner never switched arms during a generation.

| Model and launch | First text p95, ms | Completion p95, ms | Longest gap per turn p95, ms | Frozen choice |
| --- | --- | --- | --- | --- |
| [Qwen 1](qwen-capture.jsonl) | 21.25 / 21.70 / 22.02 | 87.07 / 63.64 / 54.26 | 6.85 / 11.21 / 12.18 | Four |
| [Qwen 2](qwen-repeat.jsonl) | 20.95 / 18.58 / 21.39 | 89.61 / 57.24 / 49.71 | 7.15 / 9.73 / 10.76 | Four |
| [Llama 1](llama-capture.jsonl) | 84.52 / 84.35 / 85.84 | 284.04 / 220.19 / 185.50 | 16.76 / 36.05 / 37.65 | Ordinary |
| [Llama 2](llama-repeat.jsonl) | 94.50 / 92.07 / 99.44 | 313.29 / 233.07 / 209.89 | 17.64 / 37.60 / 38.78 | Ordinary |

The four-proposal arm cut Qwen's completion p95 by 38% and 45%. It also increased gaps between text deliveries. The first token used the ordinary path. These timings come from the execution report, from dispatch to the first visible text event or terminal result. They exclude earlier preparation and final controller cleanup. The raw process window includes both the blocking call and the subsequent runtime statistics barrier. Times in the files use microseconds.

## Why the planner kept ordinary decoding on Llama

| Model and launch | Process energy per reply, mJ | Longest two-proposal block, ms | Longest four-proposal block, ms | Managed estimate, MiB |
| --- | --- | ---: | ---: | ---: |
| Qwen 1 | 63.97 / 47.11 / 48.34 | 9.467 | 9.507 | 1,341 |
| Qwen 2 | 60.62 / 44.40 / 44.94 | 9.036 | 8.007 | 1,341 |
| Llama 1 | 53.74 / 37.69 / 38.82 | 29.341 | 28.998 | 2,883 |
| Llama 2 | 52.15 / 39.16 / 38.64 | 31.058 | 26.859 | 2,883 |

Both widths qualified on completion and measured process energy in every window. Every Llama profile exceeded the 20 ms block limit for both widths, including the first word. The planner checks the longest completed block of proposal and verification work. Cancellation timing needs [a separate probe](../stops/README.md). The energy column averages changes in the macOS process energy counter over the caller window. It cannot establish total GPU or whole-device energy savings. The memory column shows the runtime estimate at release. Each reading also records end-of-window process footprint and process lifetime peak.

In every group, the ordinary arm made 15 target decode calls. Two proposals needed seven calls and accepted eight positions. Four needed five calls and accepted eleven. A verified batch can already include the last output token. The ordinary path can skip advancing the final token at the cap.

## Protocol

The [release test](../../../../../tests/prompt_lookup/matrix.rs) used one M4 Pro with 64 GB of unified memory, Metal, [pinned Q4_K_M models](../../../../fixtures/embedded/models.json), native revision `8642541b255bfb5dc39cd351a178be09013a55d6` and a 4,096 MiB managed budget. A separate endurance pilot shared the host. One process per model per launch held a resident model, one session slot and a reused cleared context. The window was 4,096 tokens. Each turn used greedy sampling with reasoning off, a 16-token cap and one FirstText prompt batch of 38 tokens for Qwen or 61 for Llama. The probe warmed each arm with “yellow” before recording.

Each group used all three arms. Each 30-group window repeated all six run orders five times. The reference build was `7ed618d1`, executable SHA-256 `622f9582cf1aaeb0d5e50c40aa07f9fd582c973e1128cee6bc1c961b5157f68b`. The first launch ran Qwen then Llama at order offset 0. The repeat ran Llama then Qwen at offset 3. The two process launches per model share hardware and a task template.

For each width, the same cost must improve by at least 10% in **both** windows and the other cost may regress by at most 5% per window. The costs are nearest-rank completion p95 and total process energy over 30 successes, rounded per request to microjoules. Each window also needs accepted proposals and first text p95 at or below 100 ms. Among eligible widths choose the lowest worst-window completion p95, then the smaller width on a tie. If neither qualifies, keep ordinary decoding. Changing one word tests a new input within this template. It supplies no evidence for a different task family.

## Do the same choices hold for a sentence?

Before running these probes we fixed the choice from the two repetition runs for each pin. The [transfer test](../../../../../tests/prompt_lookup/matrix.rs) used that same choice for both tasks, even if the copy review preferred a different setting. Each task still ran every arm in balanced order, so the comparison measures the frozen choice and both alternatives. No profile was applied automatically.

The copy task requested the following passage exactly. The edit task requested the same text with “north” changed to “south”.

> The old bridge crosses the river north of the market. At noon we left.

Each completion column shows p95 in milliseconds across 60 complete replies per arm. The block column shows the largest completed verification time across the 60 replies at each width. The last two columns compare the prior choice with the recommendation computed independently on that task.

| Model and launch | Task | Ordinary | Two | Four | Longest block, two / four (ms) | Frozen | New review |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| [Qwen 1](qwen-transfer.jsonl) | Copy | 86.866 | 55.169 | 47.733 | 8.630 / 10.073 | Four | Four |
| [Qwen 1](qwen-transfer.jsonl) | Edit | 89.682 | 66.402 | 60.362 | 8.991 / 10.767 | Four | Four |
| [Qwen 2](qwen-confirm.jsonl) | Copy | 89.591 | 57.937 | 45.021 | 8.769 / 8.370 | Four | Four |
| [Qwen 2](qwen-confirm.jsonl) | Edit | 90.686 | 67.771 | 57.403 | 7.683 / 8.133 | Four | Four |
| [Llama 1](llama-transfer.jsonl) | Copy | 290.561 | 196.562 | 152.956 | 28.110 / 24.812 | Ordinary | Ordinary |
| [Llama 1](llama-transfer.jsonl) | Edit | 314.708 | 259.737 | 214.448 | 27.604 / 26.804 | Ordinary | Ordinary |
| [Llama 2](llama-confirm.jsonl) | Copy | 299.115 | 201.322 | 165.788 | 24.406 / 25.382 | Ordinary | Ordinary |
| [Llama 2](llama-confirm.jsonl) | Edit | 307.551 | 244.509 | 203.090 | 25.520 / 25.148 | Ordinary | Ordinary |

All 1,440 additional replies matched the full sentence or requested edit exactly. Both independent reviews on each task agreed with the earlier choice. With four proposals Qwen completed the copy in 45–48 ms and the edit in 57–61 ms at p95. On Llama every width had a completed block above the limit. Both four-proposal edit reviews also missed the first-text target, at 111 and 102 ms p95. The planner reports the first failed gate. Other failures can still be visible in the evidence.

Each row covers 60 groups of three checks. The test requires exact text, a length stop and 16 output tokens. It also checks native token submissions and the 4,096 MiB managed estimate limit. The copy used the same prompt batch sizes as the repetition workload. The edit used 44 prompt tokens on Qwen and 67 on Llama. That difference matters because the profile checks batch shape. This experiment applied the prior choice manually and evaluated each new task in a separate profile.

All four transfer runs used the release test at `8dd7179c`, executable SHA-256 `710800f06a7b85e8ee5820057704279560e39571db9d36ad4d0f46312be8f3e2`. Order offset 1 ran Qwen then Llama. Offset 4 ran Llama then Qwen. The first Qwen process started during the tail of the documentation tests. Timings reflect a shared machine. Use the command below with `matrix::lookup_transfer`, the matching order offset and a fresh file to repeat these cases.

## Replay and reproduce

The [independent replay](../../../../lookup.py) checks identities, order, clocks, work counters, energy, the two 30-group comparisons, the frozen recommendation and both reviews. The live test checks answer equality before writing the numeric records. The files omit generated text, so replay cannot regrade answers.

```sh
python3 -B benches/lookup.py benches/results/embedded/lookup/matrix/*.jsonl
python3 -B -m unittest discover -s benches -p test_lookup.py
```

For a fresh run on Apple silicon, point `PIO_TEST_MODEL` at the matching pin. Use a new output path each time. For Llama set `GEN2_FIRST_TEXT_MODEL=llama-3.2-3b-instruct`.

```sh
GEN2_FIRST_TEXT_MODEL=qwen3-0.6b GEN2_LOOKUP_ORDER=0 GEN2_LOOKUP_OUTPUT=qwen-new.jsonl \
  cargo test --offline --locked --release --features llama-prompt-lookup \
  --test prompt_lookup matrix::compare_lookup_widths -- --ignored --exact --test-threads=1
```
