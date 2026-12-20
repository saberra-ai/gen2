# Decode timing with execution history

Gen2 records how much of a request the controller spends calling the backend. For this 64-token workload the median share was 83.9% on Qwen and 80.2% on Llama. This includes sampling, filtering and any waits inside backend calls. It cannot isolate GPU kernel time. History overhead was inconclusive. The ranges overlapped, and the 64-token Llama median delivery rate fell 5.8% with history enabled. This comparison measures the cost of switching on execution history. The [direct native control](../README.md) measures the separate 3% runtime overhead target.

## Paired Metal results

The [probe](../../../../examples/dflash2_bench.rs) used a fixed Python cache implementation prompt, greedy sampling with reasoning disabled, an 8,192-token context, 512-token batch setting, four threads, flash attention and Q8 KV. Each turn started a fresh session on a resident model. Every run used the same release binary on an Apple M4 Pro with all 29 layers on Metal. Both sides ran ordinary decoding with no draft. The only switch was a single entry of execution history on the observed side.

The [runner](../../../decode.py) alternated the starting side across six process pairs at each length and model. Each launch issued two warmups and three measured turns. Results below cover 18 turns per side per row. All 72 measured comparisons matched on greedy text and token counts. The output limit stops the answer at a fixed length. This is a generation benchmark and does not establish that the generated code is correct.

| Model | Output tokens | History off tokens/s, median (range) | History on tokens/s, median (range) | Median total ms, off → on | Median backend ms, on | Median share, on |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen3 0.6B](qwen-history.jsonl) | 16 | 243.7 (223.2–261.8) | 238.5 (224.5–244.9) | 123.8 → 125.4 | 75.0 | 60.2% |
| Qwen3 0.6B | 64 | 238.5 (216.7–247.4) | 242.7 (222.3–264.9) | 327.4 → 323.4 | 271.7 | 83.9% |
| [Llama 3.2 3B](llama-history.jsonl) | 16 | 77.3 (26.5–91.5) | 78.8 (64.6–92.9) | 409.4 → 414.6 | 211.1 | 51.1% |
| Llama 3.2 3B | 64 | 79.2 (63.6–87.1) | 74.6 (40.9–87.2) | 1,018.5 → 1,086.4 | 866.5 | 80.2% |

Each run delivered one nonempty text event per output token. All observed measured turns also counted one terminal call and recorded no scheduling waits. Delivery rate divides the number of intervals by the time from first to last text. Total time starts before turn construction and ends when the stream finishes. The observed arm waits for counter publication after this clock stops. The reported share is the median of each turn's backend time divided by its own total. Terminal calls count toward the backend total. The one-minute load average was 2.80 before Qwen, 2.17 before Llama and 36.08 at the end. Rerun on a quiet host before drawing conclusions about overhead.

## Can the whole reply arrive within 100 ms?

The same history-enabled trials show where a 100 ms deadline goes. The [replay](../../../decode.py) reports `first_ms` from request start to first text, `delivery_span_ms` from first to last text and `total_ms` through stream completion. Each column summarizes 18 trials independently, so medians need not sum to the median total. Times are milliseconds.

| Model | Output tokens | Median first text | Median first to last | Fastest first to last | Median total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | 16 | 62.9 | 62.9 | 61.2 | 125.4 |
| Qwen3 0.6B | 64 | 63.8 | 259.5 | 237.8 | 323.4 |
| Llama 3.2 3B | 16 | 224.2 | 190.5 | 161.5 | 414.6 |
| Llama 3.2 3B | 64 | 232.9 | 844.2 | 722.3 | 1,086.4 |

Qwen delivered first text within 100 ms on all 36 turns. Neither model finished a turn within 100 ms. Even with an instantaneous first token and zero finalization cost, a 64-token turn would need to deliver the remaining 63 tokens at 630 tokens/s to finish in 100 ms. The fastest observed span was 237.8 ms. Reusing a prompt could help first text. Meeting the full deadline also requires faster delivery, fewer generated tokens where the task permits, or verified work done before the request.

## Which build ran

The timing run used working changes on `52391f7f` that became `0d5609e7`. It predates the [frequency penalty correction](../../../../docs/plans/embedded-runtime-status.md#decode-work-and-sampling). The workload used default penalties. Two later checks matched the original output digests on both models with history off and on. The table above excludes those checks.

| Run | Turns including warmups | Lengths | Executable SHA-256 |
| --- | ---: | --- | --- |
| Original timing series | 240 | 16 and 64 | `8dc8bf11ef726b5d6b61da9ab5f9c6dfe8e6396d812302d0d3e65b21590e571c` |
| After the sampler fix at `2d0959ae` | 40 | 16 and 64 | `0232c1fbd6c172c5b00459cce07650ca59c1ef2bd26607ac8e65767af3040b9f` |
| After rejecting silent draft fallback in the example | 20 | 16 | `059050541ed5bcc2b81bb902e7eab294a188affa0c79a0d8598b7a45da5ecbe8` |

For strict JSON under narrow grammars, see the separate [paired candidate comparison](../grammar/README.md). It tests the full native penalty chain on a subset of token IDs. The ordinary greedy experiment below is independent.

## Where generation waits

On both models, most of the time inside backend generation calls passed while Gen2 waited for logits and chose the next token. For 64 tokens, that interval accounted for 69.3% of the caller’s total time on Qwen and 73.1% on Llama. The next useful measurement is a device trace separating pending model work from selection on the host. A faster sampler alone could save much less than these percentages suggest.

The [Qwen repeat](qwen-native-repeat.jsonl) and [Llama run](llama-native.jsonl) used the same paired protocol as above with release binary `342654e2ad83` on the shared M4 Pro. A virtual machine and other builds were active. Each run alternated history off and on across six process pairs per output length. The reply digests matched across all 60 pairs of turns per model including warmups. Each row below uses 18 measured turns with history enabled. Times are independent medians in milliseconds. Parentheses give the full range of completion times. The final column shows the median share of backend pull time in sampling and the range of the six launch medians.

| Model | Tokens | First text | Full reply | Sampling | Decode submissions | Sampling share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | 16 | 71.6 | 137.2 (122.9–166.2) | 65.5 | 12.1 | 84.2% (77.9–86.1%) |
| Qwen3 0.6B | 64 | 71.4 | 345.4 (324.4–390.8) | 240.1 | 46.0 | 83.6% (80.0–85.3%) |
| Llama 3.2 3B | 16 | 232.4 | 444.1 (410.5–528.6) | 210.3 | 21.8 | 90.2% (89.8–90.9%) |
| Llama 3.2 3B | 64 | 223.8 | 1,058.3 (1,004.9–1,352.5) | 774.3 | 83.8 | 90.4% (89.3–92.4%) |

Each generated token triggered one sampling call and one native context submission. Metal can finish a submission later. The sampling clock includes waiting for those results and updating the sampler. The first sample can wait on prompt evaluation. The [runtime guide](../../../../docs/embedded-runtime.md#explain-a-completed-turn) explains the overlapping clocks. All 36 measured Qwen turns reached first text in under 100 ms. None of the 72 measured turns across these two models completed in that time.

**One earlier comparison failed.** Replay of the [first Qwen run](qwen-native-mismatch.jsonl) rejects pair 4, length 64, trial 2. The prompt and completion counts matched, but the answer digests differed. The other 59 pairs matched. A [batch replay](#replaying-prompt-batches) reproduced the two replies. The original split remains unknown. We excluded the full run from the table and repeated the matrix without changing the executable. These results support investigating generation latency. They do not establish deterministic output or qualify history overhead.

## Replaying prompt batches

Changing only the batch boundaries reproduced both Qwen digests from the failed pair. The [native test](../../../../src/backend/llama/session/partition.rs) bypassed execution history and the controller. All 244 sessions had the same rendered prompt token digest and produced 64 tokens. Splits of `[8, 16, 24]` and `[8, 16, 18, 6]` reproduced the original control and candidate digests respectively. A second split, `[8, 10, 17, 13]`, also reproduced the candidate digest. Processing all 48 tokens together gave a different reply from either of those two. Check output quality before changing batch policy.

The [archive](qwen-partitions.jsonl) contains 122 splits followed by the same splits in reverse order. Each split gave the same reply on both passes. Together they produced five distinct reply digests. The sweep includes one full batch, one three-batch reference and 120 ways to process 48 tokens in four batches. The latter start at eight tokens, allow at most twofold growth, and use at least eight tokens except at the end. These are forced partitions, so their frequencies do not estimate the probability of different replies in an application.

The original comparison recorded four prefill calls on the candidate and omitted the sizes. The replay demonstrates one mechanism for the difference. It cannot recover the original partition or identify the exact numerical operation responsible. New observed runs record up to eight batch sizes in `prefill.batch_tokens`. The replay still rejects differing answers.

Run with the pinned Qwen3 0.6B Q4_K_M in `PIO_TEST_MODEL`. The recorded release test executable digest starts with `62818bb9e531`. The native revision was `8642541b255bfb5dc39cd351a178be09013a55d6` on the M4 Pro.

```sh
cargo test --release --offline --locked --features llama-dflash2 --lib \
  replay_prompt_partitions -- --ignored --nocapture --test-threads=1
python3 -B -m unittest discover -s benches -p test_decode.py
```

## Greedy token selection

**The direct scan is experimental.** Enable it with the `llama-direct-greedy` Cargo feature. Native sampling remains the default because the longer Llama comparison below showed worse completion time.

For text with zero temperature and no grammar, active penalty or architecture bias, Gen2 can read the maximum logit directly. The [scan](../../../../src/backend/llama/puller/greedy.rs) tracks 16 independent maxima and picks the earliest token on ties. This avoids constructing a candidate record per vocabulary entry. The native chain still handles modified logits and sampling. The grammar path still advances its matcher.

The [fixed-row control](../../../../src/backend/llama/session/control.rs) used one prefilled context per model. It sampled the same row 100 times per arm, alternating which arm ran first over 20 pairs after warmup. Every call selected the same token as the native sampler. The [raw records](greedy-sampling.jsonl) contain nanoseconds per 100 calls. Divide by 100,000 for microseconds per selection.

| Model | Vocabulary size | Native median µs | Direct median µs | Direct faster in |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | 151,936 | 71.7 | 12.3 | 20 of 20 pairs |
| Llama 3.2 3B | 128,256 | 144.1 | 15.0 | 19 of 20 pairs |

These measurements isolate CPU selection on an already computed row. They exclude the model forward pass. Compilations were running on the shared Mac, so the difference between models also reflects variations in host load. Reproduce with one of the pinned local models in `PIO_TEST_MODEL`.

```sh
cargo test --release --locked --offline --lib --features llama-dflash2 paired_greedy_sampling -- --ignored --test-threads=1 --nocapture
```

## Complete generations with direct greedy selection

The first comparison used the same workload and six alternating process pairs as the history test. It compared the retained release example `05905054` with working-tree build `9c9917ef` containing the direct scanner. Both sides disabled history and drafting. The first candidate was built before the sampler commit, while the planner was also changing. Its exact source revision is unverified. Only the fixed-row test isolates token selection.

The arrows run from the original build to the new build. Each row has 18 measured turns per arm after two warmups per launch. The last column counts process pairs where the new build had a higher median delivery rate. All 72 measured pairs matched on prompt count, generated token count and output digest.

| Model | Tokens | Median first text ms | Median tokens/s | Median total ms | p95 total ms | Faster launches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen3 0.6B](qwen-greedy.jsonl) | 16 | 67.4 → 65.6 | 232.1 → 245.2 | 132.0 → 127.8 | 148.5 → 151.9 | 5/6 |
| [Qwen3 0.6B](qwen-greedy.jsonl) | 64 | 67.1 → 67.9 | 228.6 → 246.3 | 343.6 → 326.1 | 388.6 → 443.5 | 5/6 |
| [Llama 3.2 3B](llama-greedy.jsonl) | 16 | 204.9 → 204.7 | 87.2 → 89.1 | 377.5 → 374.2 | 395.2 → 382.4 | 4/6 |
| [Llama 3.2 3B](llama-greedy.jsonl) | 64 | 206.7 → 203.4 | 86.3 → 87.9 | 936.1 → 918.4 | 980.3 → 1,038.4 | 4/6 |

Median 64-token completion improved 5.1% on Qwen and 1.9% on Llama. Both slowest 64-token requests took longer. At 18 samples, nearest-rank p95 is the maximum. The one-minute load average on the shared M4 Pro fell from 18.23 to 8.81 during this run.

### Larger 64-token sample

The second run kept the original control and used `390aac88`, which also includes the explicit trial API and controller eviction fix. Direct selection was active in this build. Each arm ran six launches with two warmups and ten measured requests per launch. Nearest-rank p95 is now the 57th of 60 observations. All 120 measured pairs matched on output digest and token counts.

| Model | Tokens | Median first text ms | Median tokens/s | Median total ms | p95 total ms | Faster launches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen3 0.6B](qwen-greedy-tail.jsonl) | 64 | 67.0 → 67.9 | 254.5 → 260.5 | 314.7 → 310.6 | 359.9 → 325.7 | 6/6 |
| [Llama 3.2 3B](llama-greedy-tail.jsonl) | 64 | 232.9 → 250.4 | 72.0 → 69.7 | 1,108.4 → 1,142.7 | 1,276.8 → 1,753.8 | 2/6 |

Qwen delivered tokens faster in every launch pair and cut median completion time by 1.3%. Llama took 3.1% longer at the median and 37.4% longer at p95. One-minute host load was 7.83 at the start, 9.44 before Llama and 50.20 at the end. That change in load complicates attribution. The fixed-row saving alone is insufficient to promote the scanner. Repeat on a controlled device before enabling it for an application.

### Reproduce the binary comparison

The archived builds used `--features llama-dflash2` before the scan became optional. To isolate the feature today, build the release example twice at the same revision. Use `--features llama-dflash2` for the control and `--features llama-dflash2,llama-direct-greedy` for the candidate. Retain both executables outside the build directory. Set `CONTROL` and `CANDIDATE` to their paths and `PIO_TEST_MODEL` to the same pinned GGUF for both. Use two unused filenames.

```sh
python3 -B benches/decode.py comparison.jsonl --run "$CANDIDATE" --control-binary "$CONTROL" --model "$PIO_TEST_MODEL"
python3 -B benches/decode.py longer.jsonl --run "$CANDIDATE" --control-binary "$CONTROL" --model "$PIO_TEST_MODEL" --tail
python3 -B benches/decode.py comparison.jsonl
python3 -B benches/decode.py longer.jsonl --tail
```

The archives contain executable and artifact digests. The original executable’s SHA-256 starts with `05905054`, the first candidate’s with `9c9917ef` and the later candidate’s with `8cd116ed`. The fixed-row test used the separate optimized test binary `4795588b`.

## Reproduce

Use a [pinned local model](../../../fixtures/embedded/models.json) in `PIO_TEST_MODEL`. From the repository root, run the following with an unused filename. Replaying an existing file needs only Python.

```sh
cargo build --locked --offline --release --features llama-dflash2 --example dflash2_bench
python3 -B benches/decode.py history.jsonl --run target/release/examples/dflash2_bench --model "$PIO_TEST_MODEL"
python3 -B benches/decode.py history.jsonl
```

The archives include binary and model digests, native revision, offload and output digests. They omit paths and generated text. Adding `--draft "$GEN2_DFLASH2_DRAFT"` with its approved target compares ordinary and draft-loaded configurations in separate processes with history enabled on both. This tests the load choice. A per-turn choice on an already loaded pair needs a separate [resident comparison](../../../../tests/dflash2_public.rs). Replay rejects mismatched outputs, missing draft work, inconsistent counters and invalid clocks. Load times are separate from delivery and completion. Do not use this probe alone for energy, memory or quality qualification. The historical 27B pair was unavailable for these runs.

## One-shot session lifetime

Every process started a conversation on a resident model, ran 21 independent calls to `model.generate` and returned to the original conversation. The controller allowed two sessions. The previous implementation kept both slots occupied after each one-shot reply and evicted the original conversation in all 12 processes. The new implementation had one session left after each call and reused the conversation in all 12 processes.

| Model | Prefix tokens reused in the new build | Median follow-up elapsed, previous → new |
| --- | ---: | ---: |
| [Qwen3 0.6B](qwen-one-shot.jsonl) | 34 | 60.5 → 17.7 ms |
| [Llama 3.2 3B](llama-one-shot.jsonl) | 62 | 170.2 → 67.7 ms |

Follow-up times use the execution report, with one follow-up per process. The table below covers the independent calls. Each row has 30 scored pairs from six alternating process pairs. We excluded two warmups per output length per process. Every reply matched the expected words exactly. Each length-limited one-shot call used one fewer native decode submission. The caller clock ends at return, the controller clock measures dispatch through slot release, and the last clock runs from before the call through a synchronous `runtime.stats()` request. The last column counts launches with a negative median paired change in caller time.

| Model | Cap | Median caller (ms) | p95 caller (ms) | Median release (ms) | Median through stats (ms) | Faster launches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | 1 | 51.8 → 49.5 | 54.7 → 52.8 | 51.8 → 51.0 | 51.8 → 51.0 | 6/6 |
| Qwen3 0.6B | 4 | 62.8 → 59.9 | 66.0 → 65.3 | 62.8 → 61.4 | 62.8 → 61.4 | 5/6 |
| Qwen3 0.6B | 16 | 106.1 → 103.7 | 110.9 → 116.2 | 106.0 → 105.2 | 106.1 → 105.2 | 5/6 |
| Llama 3.2 3B | 1 | 103.1 → 99.7 | 108.1 → 103.9 | 103.0 → 101.3 | 103.1 → 101.3 | 5/6 |
| Llama 3.2 3B | 4 | 134.9 → 131.9 | 141.5 → 137.2 | 134.9 → 133.4 | 134.9 → 133.5 | 6/6 |
| Llama 3.2 3B | 16 | 261.5 → 256.5 | 278.8 → 268.5 | 261.5 → 257.9 | 261.5 → 257.9 | 4/6 |

Median caller time fell in all six cases, but Qwen's 16-token p95 increased from 110.9 to 116.2 ms. In a [second Qwen comparison](qwen-one-shot-repeat.jsonl), that p95 moved from 111.1 to 110.4 ms. The repeat also showed that returning an answer sooner can leave more work for the controller. Median release rose from 62.3 to 62.5 ms at four tokens and from 105.4 to 105.9 ms at 16. At 16 tokens the paired median release time increased by 2.34 ms when the control launched first and decreased by 2.13 ms when the candidate launched first. The original conversation again survived every run and follow-up time fell from 59.1 to 18.1 ms at the median. These data support the session lifetime change. They do not establish a consistent reduction in cleanup time or tail latency.

The [probe](../../../../tests/one_shot.rs) used the same checkout of the native engine, one shared M4 Pro on AC power, a 4,096 MiB managed budget, 4,096-token contexts, greedy sampling and reasoning off. We fixed the prompt at one FirstText batch, 38 tokens on Qwen and 61 on Llama. Each launch used one resident model. The two builds differ in both session cleanup and final token handling. The data measure their combined effect. A released controller slot in the previous build could still leave a cached conversation. The synchronous stats call checks the session count after the controller has handled completion.

### How often did inference finish under 100 ms?

On this repeated-word task, Qwen completed all 60 four-token calls under 100 ms. At 16 tokens it reached first text on time in all 60 calls but completed only five on time. Llama missed the deadline on every four-token completion.

| Candidate build on Metal | Cap | First visible text under 100 ms | Caller returned under 100 ms | Caller p95 |
| --- | ---: | ---: | ---: | ---: |
| [Qwen](qwen-one-shot.jsonl) | 1 | 30/30 | 30/30 | 52.8 ms |
| Qwen | 4 | 30/30 | 30/30 | 65.3 ms |
| Qwen | 16 | 30/30 | 1/30 | 116.2 ms |
| [Qwen repeat](qwen-one-shot-repeat.jsonl) | 1 | 30/30 | 30/30 | 51.5 ms |
| Qwen repeat | 4 | 30/30 | 30/30 | 62.8 ms |
| Qwen repeat | 16 | 30/30 | 4/30 | 110.4 ms |
| [Llama](llama-one-shot.jsonl) | 1 | 16/30 | 16/30 | 103.9 ms |
| Llama | 4 | 9/30 | 0/30 | 137.2 ms |
| Llama | 16 | 9/30 | 0/30 | 268.5 ms |

The [replay](../../../one_shot.py) reports `under_100_ms` in control and candidate order for each clock. The table uses the candidate count from `first_us` in Gen2's execution report and `caller_us` around the blocking call. A blocking caller sees the result only on return. Each request starts with a resident model and a fresh prompt. The output has a fixed length and matches the expected words. For an application that needs a valid decision, see the separate [checked label task](../latency/README.md#checked-labels).

### Repeat the one-shot comparison

Build [the same test](../../../../tests/one_shot.rs) in a checkout at `6eceb9de` and in the current tree. Copy the test file into the control's `tests` directory first. Keep the pinned native sources, feature set, release profile and hardware the same. For each build, save the executable path printed by the first command. The [runner](../../../one_shot.py) takes the old executable followed by the new one. Set `GEN2_FIRST_TEXT_MODEL` to `qwen3-0.6b` or `llama-3.2-3b-instruct` and `PIO_TEST_MODEL` to the corresponding [pinned GGUF](../../../fixtures/embedded/models.json). Supply a new result path for each run.

```sh
cargo test --release --locked --offline --test one_shot --no-run
python3 -B benches/one_shot.py results.jsonl --run "$CONTROL" "$CANDIDATE"
python3 -B benches/one_shot.py results.jsonl
```

## Cost of creating a native context

On a resident Metal model, the time to allocate and initialize a fresh llama.cpp context occupied 63% of first-text latency for Qwen and 31% for Llama at a one-token cap. This clock starts inside Gen2 after tokenization and stops before prefill. A warm follow-up created no context in any of the 12 processes.

| Model | Cap | Context ms | First text ms | Caller return ms | Context share of first text | Launch median range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen](qwen-context.jsonl) | 1 | 29.16 | 46.03 | 46.06 | 63.43% | 63.04–63.89% |
| Qwen | 4 | 29.10 | 46.81 | 57.17 | 62.05% | 61.91–62.20% |
| Qwen | 16 | 29.11 | 46.81 | 99.93 | 62.18% | 61.79–62.37% |
| [Llama](llama-context.jsonl) | 1 | 30.12 | 97.77 | 97.81 | 30.65% | 30.17–31.56% |
| Llama | 4 | 30.27 | 98.85 | 129.83 | 30.38% | 30.00–31.08% |
| Llama | 16 | 30.19 | 98.96 | 254.09 | 30.39% | 29.92–31.41% |

Each row reports medians over 30 calls. The share uses the ratio on each call. The range covers the six process medians. The [one-shot test](../../../../tests/one_shot.rs) checks one context construction on a fresh turn, a cold prefix, a single prompt batch, the expected decode submissions and exact repeated words. It excludes the first two calls per cap per process from scoring. All 252 temporary calls passed, including warmups. A [separate CPU test](../../../../tests/kv_cache.rs) on both models observed one context construction followed by one state restore after reopening a conversation. Continuing the live conversation observed neither.

We used the M4 Pro on AC power with all 29 layers on Metal, native revision `8642541b255bfb5dc39cd351a178be09013a55d6` and release executable SHA-256 `6fdc580dab8d0f517d3fb891185f151c60d47d7f722a1d0232ac4c2b690336dd`. The host was shared. The runs used one executable and no control build. They identify time spent in construction. Any potential saving from reusing an allocation must also account for resetting it and the cost of keeping it resident.

Use the [same model settings](#repeat-the-one-shot-comparison) and the executable for the current tree. Omit the binary to replay an existing file.

```sh
python3 -B benches/one_shot.py contexts.jsonl --contexts "$CANDIDATE"
python3 -B benches/one_shot.py contexts.jsonl --contexts
```

## Reuse a cleared context

For repeated independent greedy calls to a resident model, `Runtime::builder().reuse_one_shot_contexts(true)` saved about 30 ms per call on this Mac. It keeps at most one cleared llama.cpp context on each model controller. The first request still builds a context. The option defaults to off because the allocation can stay resident after a request ends.

Times are milliseconds, with the default first and reuse enabled second. Caller time includes the entire blocking generation. The barrier ends when a subsequent `runtime.stats()` returns, after controller cleanup. Each cell summarizes 30 calls per arm. The final column counts caller returns below 100 ms.

| Model | Tokens | First text p95 | Caller median | Caller p95 | Barrier p95 | Under 100 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen3 0.6B](qwen-reuse.jsonl) | 1 | 50.5 → 17.9 | 47.6 → 16.3 | 50.5 → 18.0 | 52.1 → 20.5 | 30 → 30 |
| Qwen | 4 | 50.6 → 18.1 | 58.8 → 27.5 | 60.8 → 29.0 | 62.3 → 31.3 | 30 → 30 |
| Qwen | 16 | 51.0 → 18.7 | 100.8 → 70.5 | 103.3 → 72.9 | 105.1 → 75.4 | 5 → 30 |
| [Llama 3.2 3B](llama-reuse.jsonl) | 1 | 102.4 → 74.3 | 99.7 → 68.3 | 102.4 → 74.3 | 103.9 → 76.4 | 19 → 30 |
| Llama | 4 | 102.8 → 74.6 | 131.5 → 100.7 | 134.8 → 107.7 | 136.2 → 109.8 | 0 → 13 |
| Llama | 16 | 102.9 → 74.4 | 256.0 → 225.7 | 262.2 → 241.8 | 263.7 → 243.9 | 0 → 0 |

The decision required a 10% reduction in both caller and barrier p95 at one and four tokens on at least one model, with faster median paired times in all six process pairs. Both models passed. At these caps, median caller savings per pair ranged from 29.5 to 32.7 ms on Qwen and 27.2 to 32.6 ms on Llama. Both launch orders favored reuse. Across all six rows, median construction took 30.9–31.8 ms and median reset took 2.1–2.2 ms. Reset includes synchronization and clearing KV buffers. The caller can receive the result before reset ends.

The saving is roughly fixed per request. At 16 tokens the controller still performs 16 sampling calls and 15 decode submissions. Llama took another 156 ms between median first text and median return with reuse enabled. No 16-token Llama result finished under 100 ms. This workload measures short, predictable responses with reasoning disabled. Cold model loads, open-ended answers, other devices and competing GPU work need separate measurements.

### Repeat the cleared context comparison

Use a [pinned GGUF](../../../fixtures/embedded/models.json) in `PIO_TEST_MODEL` and set `GEN2_FIRST_TEXT_MODEL` to `qwen3-0.6b` or `llama-3.2-3b-instruct`. Build once. Set `BINARY` to the printed test executable. Choose an unused filename to record a new run.

```sh
cargo test --release --locked --offline --test context_reuse --no-run
python3 -B benches/context_reuse.py pairs.jsonl --run "$BINARY"
python3 -B benches/context_reuse.py benches/results/embedded/decode/qwen-reuse.jsonl
python3 -B benches/context_reuse.py benches/results/embedded/decode/llama-reuse.jsonl
cargo test --release --locked --offline --features resource-audit --test context_ownership -- --ignored --test-threads=1
```

The [runner](../../../context_reuse.py) alternates which arm starts each process pair. The [workload](../../../../tests/context_reuse.rs) uses a 4,096-token context, a 4,096 MiB budget, two session slots and `PrefillPolicy::FirstText`. It changes the word between requests and reverses cap order on alternate trials. Each process runs two warmups and five scored trials per cap. All 504 temporary calls including warmups returned the exact expected sequence with a cold KV status, one full prompt batch and the expected native call counts. A retained conversation resumed with a warm prefix in all 24 processes. The [ownership test](../../../../tests/context_ownership.rs) passed on both models with default placement and with GPU layers set to zero. With history disabled and a single slot, it checked changing natural prompts, strict and sampled requests, cancellation, disconnect, eviction, sustained and transient thermal vetoes, and teardown. A constrained host memory signal freed the spare, kept the model resident and prevented the next reply from leaving a spare. With a severe signal, an explicit idle trim freed the model. These tests inject signals through the host API. They do not force OS-level memory exhaustion.

Both arms used release executable SHA-256 `65f1317154f3ce2b29cc48433c43a9c36238bcc9f8d9ab09364c2529b0bd429c` and native revision `8642541b255bfb5dc39cd351a178be09013a55d6` on the same shared M4 Pro on AC power with Metal offload. Each archive records model and binary digests. The data establish a local result for these workloads. They do not establish a process memory ceiling or a general latency guarantee.

## Greedy selection inside the inference graph

**The speed difference was inconclusive.** Moving greedy selection into the backend left the first-token medians slightly higher on both models. Only Qwen reached token 16 in under 100 ms. Neither model reached token 64 in that time. Host sampling remains the default.

Times run from prompt decode to the indicated token. Each column lists host sampling on the left and backend sampling on the right. All 60 measured pairs matched on every one of 64 generated token IDs.

| Model | Sampled token | Median ms | p95 ms | Range ms, host / backend | Backend faster | Under 100 ms, host / backend |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen3 0.6B](qwen-backend.jsonl) | first | 17.15 → 17.52 | 23.6 → 23.1 | 16.1–25.9 / 16.1–37.5 | 16/30 | 30 / 30 |
| [Qwen3 0.6B](qwen-backend.jsonl) | 16 | 83.4 → 85.9 | 143.8 → 129.3 | 66.7–162.6 / 68.1–166.7 | 14/30 | 21 / 26 |
| [Qwen3 0.6B](qwen-backend.jsonl) | 64 | 302.7 → 295.9 | 488.7 → 429.3 | 233.4–492.8 / 235.5–466.1 | 18/30 | 0 / 0 |
| [Llama 3.2 3B](llama-backend.jsonl) | first | 113.10 → 116.63 | 134.6 → 129.3 | 106.0–137.6 / 104.3–137.3 | 17/30 | 0 / 0 |
| [Llama 3.2 3B](llama-backend.jsonl) | 16 | 358.1 → 340.3 | 404.5 → 432.1 | 286.1–441.5 / 279.5–468.2 | 16/30 | 0 / 0 |
| [Llama 3.2 3B](llama-backend.jsonl) | 64 | 1113.9 → 1088.0 | 1376.7 → 1298.3 | 910.8–1383.6 / 837.5–1308.8 | 19/30 | 0 / 0 |

For token 64, Qwen saved a median 5.39 ms per pair. That fell to 0.11 ms when the control ran first. Llama saved a median 55.47 ms per pair, with launch medians of 131.44, 56.06 and −10.18 ms. This statistic subtracts times within each pair before taking the median. The table summarizes each arm separately.

Most of the wait came after the first token. With ordinary sampling, tokens 2 through 64 took a median 286 ms on Qwen and 999 ms on Llama. Both arms ran one prompt pass and 63 single-token passes. A change to selection alone leaves those evaluations in place. These measurements do not isolate GPU time.

The [native test](../../../../src/backend/llama/session/control.rs) rendered one story prompt with reasoning off. The prompt had 52 tokens on Qwen and 73 on Llama. The test used two resident contexts over the same model with 2,048 positions, four CPU threads, a single prompt batch of at most 128 tokens and one output row. The control used a host greedy chain. The trial attached a greedy chain to sequence zero at context creation and required a backend sample on every step. Missing samples, early end tokens or a single different ID failed the pair. The hashes cover compact JSON arrays of token IDs.

Each arm cleared KV and synchronized before timing. The cumulative clock started at prompt decode, after filling the batch. It stopped at each sampled ID, with no further forward pass after token 64. The interval after the first token covers 63 additional samples. This excludes model loading, rendering, tokenization, Gen2 scheduling, conversion to text and delivery. The [warm first-text requirement](../../../../docs/plans/embedded-inference-roadmap.md#gen2-10-targets) uses a different clock and a retained history.

The [runner](../../../backend_greedy.py) launched three processes per pinned model on a shared 64 GB M4 Pro with macOS 26.3. All 29 layers ran on Metal. Each launch alternated which arm went first, discarded two warmup pairs and measured ten pairs. p95 is the 29th sorted observation out of 30. Other builds and endurance runs were active. The results cover one prompt on this host. The Metal reduction can resolve tied scores differently from the host's first maximum. Matching this prompt does not establish general equivalence.

To replay, run the last two commands alone. To collect fresh measurements, set `BINARY` to the printed unit test executable and `PIO_TEST_MODEL` to a [pinned model](../../../fixtures/embedded/models.json). Use a new output path for each model.

```sh
cargo test --release --offline --locked --features resource-audit,validation,llama-prompt-lookup --lib --no-run
python3 -B benches/backend_greedy.py run.jsonl --binary "$BINARY" --model "$PIO_TEST_MODEL"
python3 -B benches/backend_greedy.py benches/results/embedded/decode/qwen-backend.jsonl
python3 -B benches/backend_greedy.py benches/results/embedded/decode/llama-backend.jsonl
```
