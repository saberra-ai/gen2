# Why one greedy request returned two titles

The [original comparison](../README.md#can-the-same-prompt-give-different-answers) produced two answers to the same request on a shared M4 Pro. Changing how the native model processed the same 59 tokens reproduced the first point where the answers diverged.

## Which token changed?

All native runs started with a quotation mark. The two leading candidates for the next token were `Tre` and `Sh`. Greedy decoding picked the larger score in every case. The table shows the score of `Tre` minus the score of `Sh` before sampling. A negative value favors `Sh`.

| Batches after six groups of eight | Last batch | Score difference | Winning prefix | Matches |
| --- | ---: | ---: | --- | ---: |
| 8, 3 | 3 | +0.001413 | "Treasures | 36/36 |
| 9, 2 | 2 | −0.002460 | "Shores | 36/36 |
| 10, 1 | 1 | −0.002151 | "Shores | 36/36 |
| 11 | 11 | +0.001413 | "Treasures | 36/36 |

The [native test](../../../../../../../../src/backend/llama/session/control.rs) bypasses the scheduler. It clears and synchronizes the same context before each target and requests logits only on the last prompt token. It checks the selected token against the largest logit at each of the first three steps. The comparison includes ten partitions, each repeated 12 times per process in rotating order. See [launch 1](native-1.jsonl), [launch 2](native-2.jsonl) and [launch 3](native-3.jsonl).

Each partition produced the same three full score row digests across all repeats. There were four distinct digests at each step across the ten partitions. The archive stores the two leading scores and a SHA-256 digest of each complete row of little-endian float32 scores. Replay can check consistency between records. It cannot recompute these digests without the full rows.

This shows that prompt partitioning alone can change the greedy winner on this fixture. The test does not identify a particular kernel or establish a general relationship between the final batch size and answer quality.

## What happened in Gen2?

Across five launches the [public test](../../../../../../../../tests/calibration_matrix/replies.rs) rotated through the four conditions below 30 times per process. All 600 turns submitted the entire 59-token prompt with cold KV and stopped normally. For new contexts, a temporary thermal signal withdrew the spare before the turn. For cleared contexts, preparation ensured that an allocation was available. The clocks start at dispatch and exclude that preparation, model loading and host delivery.

| Policy | Context | First text median / p95 ms | Completion median / p95 ms | First text under 100 ms | Complete under 100 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Responsive | Created | 167.3 / 221.9 | 280.2 / 377.2 | 0/150 | 0/150 |
| FirstText | Created | 97.4 / 127.6 | 203.2 / 289.2 | 82/150 | 0/150 |
| Responsive | Reused | 143.6 / 205.2 | 252.9 / 353.2 | 0/150 | 0/150 |
| FirstText | Reused | 75.8 / 95.0 | 177.8 / 231.6 | 147/150 | 0/150 |

On the cleared path, median time after first text was 103.9 ms with Responsive and 101.7 ms with FirstText. The titles also differed in length. “Treasures of the Quiet Cove” used eight tokens and “Shores of Silence: The Pirate's Secret” used eleven. These measurements cannot isolate a change in decode speed.

FirstText processed the prompt in a single batch on all 300 requests and always returned the shorter answer. Responsive ended with one token on 27 requests and two tokens on 16. All 43 returned the longer answer. The other 257 ended with three, eight or nine tokens and returned the shorter answer.

| Launch | Reused first text median ms, Responsive | Reused first text median ms, FirstText | Longer answers across both Responsive paths |
| --- | ---: | ---: | ---: |
| [1](public-1.jsonl) | 127.5 | 68.4 | 8/60 |
| [2](public-2.jsonl) | 132.7 | 70.3 | 12/60 |
| [3](public-3.jsonl) | 139.5 | 74.0 | 19/60 |
| [4](public-4.jsonl) | 148.8 | 78.2 | 3/60 |
| [5](public-5.jsonl) | 155.8 | 80.6 | 1/60 |

This experiment repeats one prompt on one machine. Other jobs included endurance checks, builds and native trials. FirstText can use longer uninterrupted batches. Cancellation and task quality need separate checks before changing a workload's default. Inspect the [reported batch sizes](../../../../../../../../docs/embedded-runtime.md#inspect-the-last-prompt-batch) when comparing two replies.

## Would faster decoding be enough?

For each of the 150 FirstText calls on a cleared context, subtract time to first text from time to completion. Apply the same hypothetical change to each pair of intervals and count whole replies strictly under 100 ms.

| Time to first text | Time remaining | Replies under 100 ms |
| --- | --- | ---: |
| Measured | Measured | 0/150 |
| Measured | Halved | 0/150 |
| Zero | Measured | 68/150 |
| Zero | Halved | 149/150 |

These are arithmetic scenarios. The remaining interval includes work beyond decoding. Halving all of it gives a more optimistic result than doubling decode throughput alone. Even free first text leaves 82 replies over budget or exactly at the limit. This workload needs improvements on both sides of the first token to reach a 95% hit rate.

## Reproduce

The test used Llama 3.2 3B Instruct Q4_K_M with all 29 layers on Metal, F16 KV, a 2,048-token context, four CPU threads, greedy sampling and reasoning off. The shared Mac had 64 GiB of memory. Native revision was `8642541b255bfb5dc39cd351a178be09013a55d6`. The public test used a limit of 32 generated tokens.

The first three public launches used executable SHA-256 `6a27ed53ab348017895a92e92f600a61d53da3810397c0fa127da62d10a8bc27`. The last two used `7d12f528a34f9047cc6e5a1facb5cec8d2ab56953316d7053471e15cae50ed70` after adding the last batch diagnostic. All public sequences fit in the existing eight entries. A separate interruptible test submitted the same prompt in 15 calls and checked the last three tokens in EXPLAIN and JSON.

The native captures used `cb5510754b7e0b9b8569ef42d34d3d96625afc7fa45c04e12a3c07fbbdd295c4` with the rendered input from December 20, 2026. The native test now uses [those exact token IDs](../../../../../../../fixtures/embedded/llama-title-tokens.json). With the pinned IDs, executable `df600dc0a439a92ed5332101a9c4c2120f09ba70dadce21e9b0a2577126612b3` reproduced launch 1 byte for byte. This check is excluded from the 360 archived trials. The public API continues to render the chat template, which can include a date. Different template tokens can change the result even when the prompt text and count agree.

Set `PIO_TEST_MODEL` and `PIO_TEST_SECOND_MODEL` to the [pinned Qwen and Llama files](../../../../../../../fixtures/embedded/models.json) respectively. Run from the repository root on an Apple M4 Pro. The replay checks the reported device and native revision against this capture.

```sh
runs=$(mktemp -d)
features=resource-audit,validation,llama-prompt-lookup
for i in 1 2 3 4 5
do
  GEN2_ALLOCATION_FILE="$runs/public-$i.jsonl" \
    cargo test --release --locked --offline --features "$features" \
    --test calibration_matrix title_prefill_control -- --ignored --test-threads=1
done
for i in 1 2 3
do
  GEN2_LOGITS_OUTPUT="$runs/native-$i.jsonl" \
    cargo test --release --locked --offline --features "$features" \
    --lib title_native_logits -- --ignored --test-threads=1
done
cargo test --release --locked --offline --features "$features" \
  --test calibration_matrix title_explains_a_truncated_prompt_trace -- --ignored --test-threads=1
python3 -B benches/title_partitions.py "$runs"
```

Replay the archived M4 Pro captures without model files.

```sh
python3 -B benches/title_partitions.py benches/results/embedded/energy/replies/independent/titles/partitions
python3 -B -m unittest discover -s benches -p test_title_partitions.py
```
