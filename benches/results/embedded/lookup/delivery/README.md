# Does faster copying still feel responsive?

For one 16-token copy task on a shared M4 Pro, Qwen finished in about half the time with four proposals. The first visible token arrived at about the same time. Each verification block could delay the next update or cancellation. With a 20 ms limit on gaps the planner chose four proposals on both launches. With a 10 ms limit it kept ordinary decoding. Llama kept ordinary decoding on both launches with either limit.

## What the caller saw

All measurements are **milliseconds**. Each cell shows the larger of two nearest-rank p95 values from successive 30-group windows. Each metric can peak in a different window. Gap means the longest pause between text events in each completed reply. Release means the time from the cancellation signal to controller slot release on a separate interrupted request.

| Model and launch | Proposals | First text | Completion | Gap | Release |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen 1](qwen-initial.jsonl) | 0 | 22.507 | 88.965 | 10.896 | 6.079 |
| Qwen 1 | 2 | 21.148 | 55.731 | 10.286 | 7.335 |
| Qwen 1 | 4 | 22.283 | 48.109 | 13.149 | 8.182 |
| [Qwen 2](qwen-repeat.jsonl) | 0 | 24.210 | 115.310 | 15.693 | 6.891 |
| Qwen 2 | 2 | 23.405 | 72.407 | 21.795 | 8.940 |
| Qwen 2 | 4 | 24.363 | 55.733 | 17.398 | 9.355 |
| [Llama 1](llama-initial.jsonl) | 0 | 96.478 | 315.893 | 29.371 | 16.436 |
| Llama 1 | 2 | 97.248 | 227.693 | 39.629 | 24.347 |
| Llama 1 | 4 | 96.479 | 182.628 | 40.215 | 29.150 |
| [Llama 2](llama-repeat.jsonl) | 0 | 131.218 | 481.357 | 60.617 | 32.235 |
| Llama 2 | 2 | 127.288 | 294.826 | 53.899 | 36.779 |
| Llama 2 | 4 | 122.056 | 245.646 | 64.817 | 40.384 |

Every complete answer matched the expected text, length and stop condition. Four proposals cut target decode calls from 15 to four by accepting 12 tokens in three blocks. This passage already appears in the prompt. [Free writing](../README.md) showed much less overlap.

## How the planner decided

The [three-arm cost comparison](../matrix/README.md) requires sustained completion or process energy gains. We also required first text p95 at most 100 ms, every completed verification block at most 20 ms, p95 gaps at most 20 or 10 ms and p95 release strictly below 20 ms. Every window must pass. Qwen's longest four-proposal block took 11.892 and 14.934 ms. Two proposals hit 24.056 ms on launch two. Both Llama widths exceeded the block limit on launch one and the first-text limit on launch two. A fallback means the evidence ruled out acceleration. Ordinary decoding can also miss a limit.

## Reproduce the measurement

The [probe](../../../../../tests/prompt_lookup/matrix.rs) at `c43951f8` used executable SHA-256 `b6bc88a68f7d7fb1fb18ec2617c6aa4096d88355da1bedc8823d96b9bca144fa`. Both [Q4_K_M pins](../../../../fixtures/embedded/models.json) used Metal, 29 offloaded layers, native revision `8642541b255bfb5dc39cd351a178be09013a55d6`, 64 GB unified memory, a 4,096 MiB managed budget and one resident session slot. A separate endurance pilot shared the host. Each process prepared a cleared context and warmed each arm once. All requests used greedy sampling, reasoning off and a single prompt batch of 38 tokens for Qwen or 61 for Llama.

Each group rotates ordinary, two and four through all six orders. After the three completions, each arm runs again with a common randomized trigger after four to six visible events and a requested delay of 0–2,500 µs. The raw rows include actual delays and terminal times. A completed arm racing cancellation requires a fresh interrupted triple. All 240 groups matched on their first attempt. The harness checked correct prefixes. The trigger does not identify which native operation was running. Energy covers the process counter. These measurements leave device energy, contention, cold loads and the retained 2K-token release workload open.

Run from the repository root with a fresh output path each time. Use Qwen then Llama with offset 0 and seed 9801. Reverse the model order for offset 3 and seed 9802. For Llama set `GEN2_FIRST_TEXT_MODEL=llama-3.2-3b-instruct` and supply its GGUF.

```sh
GEN2_FIRST_TEXT_MODEL=qwen3-0.6b PIO_TEST_MODEL="$QWEN_GGUF" \
GEN2_LOOKUP_OUTPUT=/tmp/qwen-first.jsonl GEN2_LOOKUP_ORDER=0 GEN2_LOOKUP_SEED=9801 \
cargo test --locked --release --features llama-prompt-lookup --test prompt_lookup \
  -- --ignored --exact matrix::lookup_delivery --test-threads=1 --nocapture

python3 -B benches/lookup.py /tmp/qwen-first.jsonl
python3 -B benches/lookup.py benches/results/embedded/lookup/delivery/*.jsonl
```

The [replay](../../../../lookup.py) checks the order, request IDs, native work, interruption clocks and both Rust reviews from the raw records. The current test also applies the [opt-in choice](../../../../../docs/embedded-runtime.md#apply-a-measured-lookup-width) on a changed passage after closing the measured windows.

## Applying the choice on a new sentence

After the guard changes in `66da902c`, a separate run used offset 2 and seed 9803 on both models. The release test executable had SHA-256 `cce4396faf493efca61517dc1cd1c7e9d2926a13d2e6f685cf191ec299515cda`. The caller replaced “market” with “castle” after recording all 60 groups. The first two checks on each model used the 20 ms limits and a 100 ms first-text target. The last two removed the time limits to exercise the alternative route. All eight answers matched the expected strings.

- The [Qwen calibration](application/qwen.jsonl) selected four proposals. The [execution log](application/qwen.txt) shows 12 accepted tokens on the new copy. Changing the task to editing increased the prompt from 38 to 44 tokens. The controller declined lookup after prefill.
- The [Llama calibration](application/llama.jsonl) kept ordinary decoding. In the [execution log](application/llama.txt), lifting the time limits allowed four proposals on the 61-token copy. Changing to an edit with two batches of 64 and three tokens disabled lookup.

Replay the calibration records with `python3 -B benches/lookup.py benches/results/embedded/lookup/delivery/application/*.jsonl`. The text logs capture functional checks after calibration. Their timings do not enter the comparison above.
