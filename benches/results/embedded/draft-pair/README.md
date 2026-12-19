# Serial greedy drafting on a resident Qwen3 pair

**Keep this pair out of automatic routing.** Qwen3 0.6B drafted for Qwen3 4B Instruct on a shared M4 Pro. One proposal per step preserved every target token but slowed the 128-token story in all three launches. Two and four proposals changed some answers. The most promising case was code, where width four saved 5.2% to 8.1% across the three launches with identical tokens.

The [native experiment](../../../../tests/draft_pair.rs) exercises ordinary autoregressive drafting. The smaller model predicts one token per call. The target verifies several in a batch. Gen2's DFlash2 path uses a different proposal mechanism. These measurements cannot qualify that path or train its calibrated planner.

## Completion time

Each cell gives median milliseconds with the observed range over three launches. Width is the maximum number of proposals per step. The short answer generated one token followed by end of sequence (EOS). Every other row reached the indicated cap. Wider drafts changed the 128-token story and explanation and the 512-token story, so their times compare different answers.

| Task and length | Target alone | Width 1 | Width 2 | Width 4 |
|---|---:|---:|---:|---:|
| Blue, EOS | 51.4 (48.0–54.4) | 63.0 (62.3–77.4) | 77.0 (67.9–77.9) | 77.4 (77.3–80.3) |
| Repeat, 16 | 306.1 (290.1–313.1) | 298.3 (288.5–338.8) | 283.1 (277.9–323.8) | 254.8 (251.8–279.3) |
| Story, 16 | 292.3 (290.8–334.0) | 337.9 (327.9–359.3) | 350.3 (346.8–366.7) | 317.0 (303.3–335.7) |
| Explanation, 16 | 294.4 (291.9–409.4) | 334.6 (303.9–362.3) | 373.4 (311.2–386.4) | 315.8 (288.3–396.0) |
| Story, 128 | 1905.4 (1802.3–2342.9) | 2210.6 (2152.6–2731.5) | 2580.0 (2413.4–2691.2) | 2875.1 (2850.1–2920.3) |
| Explanation, 128 | 1866.4 (1826.6–2259.3) | 2083.8 (2046.8–2135.2) | 2259.3 (2108.7–2379.3) | 2458.9 (2342.7–2523.7) |
| Code, 128 | 2050.0 (1840.0–2247.0) | 1989.7 (1884.0–2118.6) | 1917.7 (1833.9–2003.7) | 1903.9 (1745.1–2065.3) |
| Story, 512 | 7438.2 (7297.4–8474.6) | 10502.3 (9158.3–10738.6) | 10118.1 (9896.2–11077.7) | 11139.2 (10966.8–11989.0) |

The criterion set before testing was identical output and at least 10% lower median paired completion time across the three 128-token prompts in each launch, using one fixed width. For each prompt compute `100 × (1 − drafted_us / ordinary_us)` within the launch. Positive values mean time saved. The table includes failed quality comparisons for diagnosis.

| Proposals | Launch 1 | Launch 2 | Launch 3 | Exact 128-token pairs |
|---|---:|---:|---:|---:|
| 1 | −9.7% | +5.5% | −13.0% | 9/9 |
| 2 | −13.0% | ≈0% | −30.3% | 3/9 |
| 4 | −31.7% | −11.7% | −28.3% | 3/9 |

For the 128-token story, width one cut target calls from 128 to 85, including prompt processing. The smaller model made 84 calls, and 43 of its 84 proposals matched. The median time spent drafting was 413 ms. After the first sample, the median target time fell from 1,812 to 1,707 ms. That saving could not cover drafting. Component medians need not sum to the median total.

For 128 tokens of code at width four, the target accepted 85 of 164 proposals and needed 43 calls. The median longest step grew from 21.3 to 54.1 ms even as median completion improved. For 512 tokens of prose at width four, the target accepted just 231 of 1,113 proposals. The longest observed step was 72.8 ms. These step durations include proposal and verification work. They do not measure cancellation or host scheduling.

## Why the output changed

Of 72 drafted outputs, 54 matched the corresponding target run exactly. Each configuration produced the same token IDs across launches. The first disagreements occurred at token 62 in the story and token 124 in the explanation, counting the first token as one. In the story the next text changed from “now” to “none”. In the explanation it changed from “would” to “is”.

A separate [target-only replay](boundary.json) fed the target its ordinary output tokens in fixed batches, with an empty cache for each run. It used neither a draft model nor cache rollback. At the first disagreement, the gap between the two logits changed sign. The scores below are the original token's logit minus the alternative's. All batches used the same causal prefix.

| Tokens per input batch | Story gap | Explanation gap | Greedy choice |
|---:|---:|---:|---|
| 1 | +0.00416 | +0.00499 | Original |
| 2 | +0.00476 | +0.00482 | Original |
| 3 | −0.05114 | −0.06020 | Alternative |
| 5 | −0.05114 | −0.06020 | Alternative |

Batch shape alone reproduced the switch on these inputs. This control does not isolate which native operation changed the scores. Verifying each proposed token against the target still leaves room for different greedy output on a different batch shape.

## Protocol

The host was a 64 GB M4 Pro running macOS 26.3. A separate Qwen endurance test shared the machine. Both Q4_K_M artifacts were pinned by SHA-256 in the worker. Native load logs reported all 37 target and 29 draft layers offloaded to Metal. llama.cpp revision was `8642541b255bfb5dc39cd351a178be09013a55d6`. The release worker's SHA-256 was `d09c690e25e712daf48216c2eaec3673c714aef4dde6959f8b3ad1e81d7983fd`. A subsequent helper extraction reproduced all 32 non-timing sample records in launch one, including rewinds and block lengths.

Each process loaded both models once and warmed each arm once. Even the ordinary arm paid the pair's residency. Both contexts used 2,048 positions and a 512-token batch. The worker synchronized and cleared both before each sample. It rotated arm order by task and launch. Eight prompt and cap combinations reuse five distinct prompts. The small sample describes these workloads on one machine.

Each timed sample starts before sampler and batch creation. The target processes the rendered Qwen3 Instruct prompt and samples the first token. The draft reuses the target's prompt IDs, including its assistant prefix. It starts only after that first sample, processing the prompt and first output together. Verification stops at the first mismatch, keeps the target correction and removes rejected state. The [native loop](../../../../tests/draft_pair/native.rs) checks cache position after each removal and at completion.

`first_us` measures time to the first sampled token. `complete_us` runs through the last token or EOS. `draft_us` includes draft prefill, catch-up and sampling. `verify_us` covers the remaining target work and rollback. `max_block_us` is the longest post-first interval between groups of sampled tokens, including EOS. All clocks exclude artifact checks, loading, clearing the contexts, rendering, tokenization, detokenization and application delivery. Load clocks follow reading both files for integrity checks. Treat them as warm filesystem observations.

## Reproduce

The [archive checks](../../../../tests/draft_pair/archive.rs) need no weights. They verify order, pins, token and call accounting, the first differences, timing identities and the target-only measurements in the checked-in files.

```sh
cargo test --release --locked --offline --test draft_pair -- --nocapture
```

For a new live run set `GEN2_PAIR_TARGET` to the pinned Qwen3-4B-Instruct-2507 GGUF, `PIO_TEST_MODEL` to the pinned Qwen3-0.6B GGUF and `GEN2_PAIR_DEVICE` to the actual host description. Use a fresh output directory. The final command replays the **checked-in** launch-one prefixes and needs only the target file.

```bash
out=$(mktemp -d)
for n in 1 2 3; do
  GEN2_PAIR_LAUNCH="$n" GEN2_PAIR_OUTPUT="$out/launch-$n.json" \
    cargo test --release --locked --offline --test draft_pair \
    -- --ignored --exact live_draft_pair --test-threads=1 --nocapture || exit 1
done
GEN2_BOUNDARY_OUTPUT="$out/boundary.json" \
  cargo test --release --locked --offline --test draft_pair \
  -- --ignored --exact replay_target_prefixes --test-threads=1 --nocapture
```
