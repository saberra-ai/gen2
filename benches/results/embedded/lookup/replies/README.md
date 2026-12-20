# Lookup for replies that stop early

A copy task has a useful property for prompt lookup. The input contains the answer, so the target model can check several proposed tokens in one call. The [planner](../../../../../src/planner/lookup_calibration.rs) can now compare complete replies that stop before the cap. It uses the same energy, first-text, verification, delivery and cancellation checks as the [fixed-length comparison](../delivery/README.md).

## What changed for the caller

Each row compares ordinary generation with the frozen 20 ms decision on 24 pairs. Each pair requested the same copy in both arms. All answers matched exactly and stopped normally. Times are nearest-rank p95 in milliseconds. Completion measures the execution report through termination. Gap measures the longest pause between visible events in each reply. Win counts compare completion times within pairs.

| Model and run | Proposals | First text | Completion | Gap | Completed under 100 ms | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen3 0.6B](qwen.jsonl) | 4 | 20.247 → 19.262 | 81.276 → 41.627 | 7.954 → 9.840 | 23 → 24 | 24/24 |
| [Qwen repeat](qwen-repeat.jsonl) | 4 | 28.020 → 28.443 | 144.312 → 59.608 | 18.334 → 15.408 | 16 → 24 | 24/24 |
| [Llama 3.2 3B](llama.jsonl) | 0 | 103.079 → 104.171 | 390.311 → 342.599 | 41.326 → 36.113 | 0 → 0 | 11/24 |

Qwen finished all 48 planned copies in under 100 ms, up from 39 ordinary copies. Time to first text changed by less than one millisecond at p95 in either launch. The gain came during generation. The first launch also increased p95 delivery gap by 1.886 ms. Including the final controller stats read, elapsed p95 fell from 83.602 to 44.142 ms and from 147.302 to 62.504 ms. Mean process energy per request fell from 63.64 to 40.42 mJ and from 49.24 to 30.02 mJ.

The Llama run compares ordinary decoding with itself. Its longest two- and four-proposal blocks took 28.861 and 31.643 ms. Both exceeded 20 ms. Its cancellation-to-release p95 also exceeded 20 ms in at least one window for every arm. A refusal to speculate cannot by itself make the baseline meet a latency target.

## How the planner decided

The [native probe](../../../../../tests/prompt_lookup/matrix.rs) kept a verified model resident, reused a cleared context and limited generation to 24 tokens. The two copy prompts rendered to 38 tokens each on Qwen and 61 on Llama. Each answer stopped naturally at 13 or 16 tokens. Both lengths appeared 15 times in each 30-group window. All three arms had to agree on the exact expected text, stop reason and length in each group.

The four-proposal arm used four native decode calls for either length. The ordinary arm used 13 or 16. For the shorter reply, the target verified 12 proposals and accepted nine. For the longer reply it accepted all 12. These counts include the work that led to a normal stop.

Each launch rotated through six orders of ordinary, two and four proposals. After each complete group the probe ran the same input again, requested cancellation after four to six visible events plus a seeded delay of up to 2.5 ms, and checked the returned prefix. Each window had to meet a 100 ms first-text p95, a 20 ms maximum block duration and a cancellation-to-release p95 strictly below 20 ms. We reviewed both 20 and 10 ms delivery gap limits.

With a 20 ms gap limit, four proposals qualified in both Qwen launches. Two failed the gap check in the first launch and qualified in the repeat. The planner preferred four on the repeat because their worst-window completion p95 was lower. Four proposals had cancellation-to-release p95 at most 9.589 ms across the four windows. With a 10 ms gap limit, both Qwen launches rejected both widths. Llama rejected both at either limit.

The planner froze its review before the comparison on changed inputs. We replaced `market` with `castle` in both passages and alternated which arm ran first. An exploratory run had already checked the longer castle passage on both models. Neither castle passage contributed to calibration. Calibration and request construction are outside the completion clock. Energy covers the process from `run()` through the controller stats read. The recordings contain only the test passages. The calibration profile stores costs and counts.

The retained-session check tests rejection and recovery. All timings above use cleared contexts. These runs cover two closely related passages on a shared 64 GB M4 Pro running macOS 26.3, Rust 1.98 and llama.cpp `8642541b`. Other reliability tests ran at the same time. The result cannot predict free writing, unrelated edits, a new output distribution or another device. Keep lookup opt-in.

## Repeat the comparison

Use the [pinned Q4_K_M files](../../../../fixtures/embedded/models.json). From the repository root, set `PIO_TEST_MODEL` and `GEN2_FIRST_TEXT_MODEL` to the path and matching model key. The Qwen key is `qwen3-0.6b`. Llama uses `llama-3.2-3b-instruct`. In launch order we used Qwen with offset 0 and seed 2981, Llama with offset 3 and seed 2982, then Qwen with offset 3 and seed 2983. A separate fixed-length run and a retained-session check preceded the Qwen repeat.

```sh
out=$(mktemp -d)
GEN2_LOOKUP_ORDER=0 GEN2_LOOKUP_SEED=2981 GEN2_LOOKUP_OUTPUT="$out/trial.jsonl" \
  cargo test --release --locked --features llama-prompt-lookup --test prompt_lookup \
  -- --ignored --exact matrix::lookup_replies
python3 -B benches/lookup.py "$out/trial.jsonl"
python3 -B benches/lookup.py benches/results/embedded/lookup/replies/*.jsonl
cargo test --release --locked --features llama-prompt-lookup --test prompt_lookup \
  -- --ignored --exact matrix::retained::natural_stops_on_retained_turns_must_match_within_each_group
```
