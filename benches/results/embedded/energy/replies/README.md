# Choosing between two models for a complete answer

Both launches chose Qwen3 0.6B after measuring complete replies. The static policy chose Llama 3.2 3B. Each model returned the requested sentence on all 68 evaluation requests. The comparison measures model selection on a narrow copying task. It does not establish general answer quality or a speedup within either model.

Each row gives nearest-rank p95 in milliseconds and process energy per successful held-out answer in joules. The forecast covers the time through the end of generation. Caller time also includes planning and the application check. The last column counts caller returns strictly below 100 ms.

| First model | Choice | Training forecast | Held-out completion | Caller | J per reply | Under 100 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Llama](llama-first.jsonl) | Llama | 1406.2 | 1590.2 | 1590.4 | 17.56 | 0/34 |
| [Llama](llama-first.jsonl) | Qwen | 243.0 | 268.4 | 268.6 | 2.18 | 0/34 |
| [Qwen](qwen-first.jsonl) | Llama | 1413.5 | 1916.1 | 1916.2 | 17.59 | 0/34 |
| [Qwen](qwen-first.jsonl) | Qwen | 277.1 | 330.7 | 330.9 | 2.28 | 0/34 |

The measured choice reduced caller p95 by **83.1%** and **82.7%** in the two launches. Neither model met the 100 ms target on any held-out request. The planner chose the smaller predicted miss. Both forecasts understated the eventual p95, especially for Llama in the second launch.

## What the comparison tests

Both pinned Q4_K_M files were resident on one shared 64 GB M4 Pro running macOS 26.3. Each used zero GPU layers, four prompt threads, four decode threads, a 2,048-token context and one active slot. The test disables built-in context and reasoning. It starts every greedy turn with an empty conversation. The runtime budget is 8,192 MiB.

The application assigns Llama 100 and Qwen 90 for this synthetic task and requires 90. These are test inputs that make Llama the static choice. They say nothing about either model's general accuracy. The target is 100 ms to completion. The expected length is 12 tokens. The maximum is 32. The shorter replies used 10 tokens and the longer ones used 16. The task requires a natural stop and an exact sentence after trimming surrounding whitespace.

Each [launch](../../../../../tests/calibration_matrix/replies.rs) warms both models once. The next 60 pairs cycle through three colors and two sentence lengths. After each pair of lengths, the first model switches. The next launch reverses that order. Gen2 exports and imports the measured table, then leaves it unchanged. Each of 34 held-out pairs runs the static and measured policies on the same input. The three evaluation colors give six distinct checks, repeated five or six times per launch. These inputs were withheld from both calibration tables. A preliminary pilot used the same evaluation inputs, so they do not measure generalization to unseen tasks. The probe checks the selected model, completion forecast and comparison evidence against the committed load report. With a 31-token limit the original comparison cannot apply.

The [offline check](../../../../reply_selection.py) recomputes the two windows, pooled costs and selection from the recordings. The archives contain correctness flags and a preview. Only the live test sees the generated text and committed load trace.

The planner measures load commit, queueing and generation through completion. Its first-text and completion percentiles come from individual trials, including setup, before pooling. The caller clock starts before request construction and ends after checking the text. It excludes digest verification during catalog setup, initial model loading, the wait for controller bookkeeping and recording the result. Memory peaks sample the ledger and process before and after each call. They can miss transient allocations. Energy uses the [process counter](../../../../../tests/calibration_matrix/meter.rs) over the caller interval. This counter excludes work charged to other processes and is not a device power measurement.

Compare the two groups of 30 successful training pairs separately. Each must improve the same metric by at least 10% while the other metric regresses by at most 5%. The metrics are completion p95 and total measured process energy. Only a qualified pair can use the pooled 60-turn p95s. When both miss the deadline the smaller miss wins. A first-text target, if set, takes precedence.

An initial check stopped when the caller finished before the controller published the result of pair 85. That partial launch is excluded. The probe now waits up to two seconds for publication without repeating the task. The archived runs used release executable SHA-256 `68fae227da3bf5015e9b16ed878abff142346db0428fcc194d57defbb391111d` and llama.cpp `8642541b255bfb5dc39cd351a178be09013a55d6`. Other endurance jobs shared the host.

The [catalog preview](catalog/README.md) compares both Qwen cache formats against the same Llama baseline and measures all three on inputs withheld from that calibration.

## Reproduce

Set `PIO_TEST_MODEL` and `PIO_TEST_SECOND_MODEL` to the [pinned Qwen and Llama files](../../../../fixtures/embedded/models.json). Run from the repository root on an Apple silicon Mac. The test uses the local SDK to verify the process meter layout.

```sh
runs=$(mktemp -d)
for first in llama qwen; do
  GEN2_ENERGY_FIRST="$first" GEN2_REPLY_MATRIX="$runs/$first-first.jsonl" \
    cargo test --release --offline --locked --features resource-audit,validation,llama-prompt-lookup \
    --test calibration_matrix rank_whole_replies -- --ignored --test-threads=1 --nocapture
done
python3 -B benches/reply_selection.py "$runs"/*-first.jsonl
python3 -B -m unittest discover -s benches -p test_reply_selection.py
```
