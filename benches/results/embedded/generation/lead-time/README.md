# Can a whole reply be ready at submission?

On an M4 Pro, giving Qwen3 0.6B a 500 ms head start put all 40 checked replies under 100 ms from submission. Llama 3.2 3B finished 34 of 40 in that time. With one changed word, all 160 edited requests needed fresh inference. None finished within 100 ms. Every returned sentence matched the final input.

The [test](../../../../../tests/reply_lead_time.rs) repeats a short sentence with one of five colors. Each answer stopped naturally after 16 tokens with a limit of 48. This is an experiment in scheduling predictable work. It measures neither free writing quality nor an application's ability to predict user intent.

## Wait for a checked reply

Times are milliseconds from submission through the final text check. Each row covers 40 requests, 20 in each launch. The p95 is the 38th sorted observation. “Ready” counts background turns that returned by submission, including stale answers discarded after an edit. “Under 100” always counts the validated answer to the final request.

| Model | Requested lead in ms and input | Median (range) | p95 | Ready | Under 100 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen | 0 ordinary | 131.086 (122.232–217.427) | 165.054 | — | 0 |
| Qwen | 75 exact | 51.300 (40.569–211.805) | 169.863 | 0 | 36 |
| Qwen | 500 exact | 0.030 (0.017–0.109) | 0.097 | 40 | 40 |
| Qwen | 75 edit | 136.329 (123.282–313.753) | 235.896 | 0 | 0 |
| Qwen | 500 edit | 132.194 (119.794–233.441) | 163.410 | 40 | 0 |
| Llama | 0 ordinary | 440.071 (399.325–829.469) | 619.610 | — | 0 |
| Llama | 75 exact | 361.947 (314.929–738.774) | 560.019 | 0 | 0 |
| Llama | 500 exact | 0.029 (0.013–293.320) | 187.042 | 31 | 34 |
| Llama | 75 edit | 448.036 (395.592–736.302) | 714.606 | 0 | 0 |
| Llama | 500 edit | 433.720 (389.120–757.996) | 606.959 | 32 | 0 |

Qwen met the deadline on 18 of 20 exact 75 ms hints in each launch. For Llama the 500 ms exact case fell from 19 to 15 successes across launches. Its median wait hides a 293 ms maximum. A fixed 500 ms hint cannot guarantee a 100 ms reply.

## Cost of the head start

For a match with a 500 ms head start, median elapsed time from starting the preview to finishing generation was 135.6 ms on Qwen and 441.5 ms on Llama. The corresponding p95 values were 263.3 and 688.1 ms. Those clocks include setup and dispatch. The much shorter median submission waits reflect work done in advance. The ordinary calls and exact previews generated the same number of tokens.

For edits, the preview always used “yellow” and the final request used another color. At 75 ms both models cancelled all 40 stale previews. The discarded turns reported 72 tokens on Qwen and zero on Llama. Even with zero generated tokens, Llama spent a median 89.6 ms starting, processing and stopping the preview. At 500 ms Qwen discarded 40 completed answers and 640 tokens. Llama discarded 32 completed answers and eight cancelled turns, totaling 612 tokens. Most edited latency ranges overlap ordinary generation. The cost in energy and contention with other users remains unmeasured.

## Method

The probe uses one resident model, one independent generation at a time, greedy sampling, reasoning off, an 8,192 MiB managed budget and default native placement. There is no conversation or tool use. The background worker drains the entire stream. At submission the caller checks the exact prompt, promotes a match or cancels a miss, joins the worker and runs a fresh foreground request on a miss. Each result must stop naturally and match the requested sentence. All five responses in a round must also match each other byte for byte and agree on token count.

One warmup round precedes 20 measured rounds. Each round rotates the five cases. Case order and color rotate together. The timer starts before the input comparison and ends after the sentence check. It includes waiting for worker cleanup. It excludes loading, time before submission, comparison across cases, JSON serialization and display. Scheduling jitter put actual lead times between 75.4 and 85.1 ms or 500.0 and 510.1 ms. The files retain round zero and the actual clocks in microseconds.

The first pair ran [Qwen](qwen.jsonl) then [Llama](llama.jsonl). The second ran [Llama](llama-2.jsonl) then [Qwen](qwen-2.jsonl). All four processes used release executable SHA-256 `6b34f6b31fc4ea764ee047f5d3271b5ca3040b109013cf610b6f48b2fc53684f`. The 14-core Mac also ran CPU soak tests and builds. The one-minute load average was 6.47 before the repeat and 5.38 afterward. The comparison does not qualify automatic speculation, sustained throughput or an end-to-end UI deadline.

| Fixture | SHA-256 |
| --- | --- |
| Qwen3 0.6B Q4_K_M | `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a` |
| Llama 3.2 3B Instruct Q4_K_M | `6c99cc00ae910f6a532a80022cb4bc1939094527a089c29294b841c0bd87f74d` |

Set `PIO_TEST_MODEL` to each GGUF in the order above. Run one fresh process each time.

```sh
GEN2_LEAD_ROUNDS=20 cargo test --offline --locked --release --no-default-features \
  --features backend-llamacpp,backend-asr-whisper --test reply_lead_time \
  -- --ignored --exact verified_reply_lead_time --nocapture --test-threads=1
```
