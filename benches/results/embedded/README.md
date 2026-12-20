# Embedded GGUF pilot

These are functional runs on shared hardware. A fresh process uses one local model and records the public stream for each attempt. The release thresholds remain unqualified. Other compiler and linker jobs were active, thermal and power states were uncontrolled, and reading the model digest warmed the filesystem cache.

## Reproduce

From the workspace root, set `QWEN_GGUF` and `LLAMA_GGUF` to files matching the [model manifest](../../fixtures/embedded/models.json). The wrapper checks SHA-256, builds the default release benchmark with the locked dependency graph, launches it, replays the recorded load decisions and checks the workload. Use new filenames for each run. No model is downloaded.

```sh
export CARGO_BUILD_JOBS=3 CMAKE_BUILD_PARALLEL_LEVEL=3
python3 benches/embedded_run.py "$QWEN_GGUF" qwen.jsonl
python3 benches/embedded_run.py "$LLAMA_GGUF" llama.jsonl --reverse
```

The following checks need no model. The Python check needs only the standard library. The Rust replay requires the llama.cpp build toolchain. JSON Lines keeps these files outside the parity table's recursive `*.json` scan.

```sh
python3 benches/embedded_check.py
for file in benches/results/embedded/*.jsonl; do
    GEN2_REPLAY="$file" cargo bench --locked --bench embedded
done
```

## Record format

One launch row precedes 49 attempts. The header identifies the artifact, requested settings, reported context and offload, host, build, and clean native submodule revision. The patch digest covers the binary Git diff against the recorded base plus sorted untracked source paths and file digests. See `fingerprint()` in [the wrapper](../../embedded_run.py) for its exact scope. Frozen plans include one original admission snapshot repeated across turns. Replay evaluates each snapshot independently of request IDs.

* Add `launch_to_main_us`, `dispatch_us` and `visible_us` for process spawn to first visible text. The first interval starts just before Python spawns the child and uses POSIX CLOCK_MONOTONIC. Rust measures the remaining intervals with Instant. `load_us` measures Runtime.load including metadata inspection. Context preparation during dispatch belongs to the turn.
* `dispatch_us` is relative to benchmark entry. Other attempt clocks start just before Turn.stream. `event_gaps_us` measures consecutive events at the consumer. First visible and reasoning deltas must be nonempty. A null clock means no observation. The nested report uses the runtime's own timestamps. `execution.prompt_tokens` is the backend prompt position after templating. llama.cpp measures `avg_tps` from prefill start and leaves cache counters at zero. Neither identifies reused tokens.
* Compare the same retained transcript with a fresh Session reconstructed from it. Each pair alternates order. A synthetic tool result precedes round 5 and the tool set changes before round 11. Compare visible replies in memory and persist only equality. The [workload](../../fixtures/embedded/workload.json) defines the expected outcomes and a provisional 500 ms visible deadline. `--reverse` flips initial order and places the idle control after contention.
* The peer case queues two local compute requests before foreground dispatch, then cancels one and drops the other. A dropped receiver has a terminal report without a Finished event. No tool handler exists. Submission order alone cannot establish native prefill overlap. Decode cancellation fires at first text. Compare its dispatch plus `cancel_us` with the followup dispatch to see the next submission. Slot release, native queue and batch timings, oldest peer progress, true decode-only rate and energy are unavailable.
* `rss_mib` samples Runtime.memory_snapshot at each collection boundary. It estimates RSS rounded to MiB and can fall back to peak RSS. `peak_rss_bytes` uses process getrusage on macOS and Linux. These observations can miss transient memory changes and exclude separate device allocations.

The validator uses nearest-rank p95. These small samples cannot establish a speedup. No controlled 100-attempt series, ten-launch cold series, network isolation, long-context edit matrix, host pressure, mixed media, extraction, soak or speculation results are claimed. DFlash2 crossover cases are fixture specifications only. This pilot needs no draft model.

## Collect a longer series

On a controlled host, supply an empty destination directory per series. The wrapper reuses one binary, starts fresh processes, flips the initial pair and idle order each launch, and checks every file. Reading the digest once per series does not control page residency across the series.

```sh
mkdir qwen-series
python3 benches/embedded_run.py "$QWEN_GGUF" qwen-series/pilot.jsonl --launches 100
python3 benches/embedded_check.py --require-series qwen-series/*.jsonl
```

Repeat with the other pinned artifact in a separate directory. The check groups identical builds and settings, reports medians, ranges, p95, misses and differences within pairs, and rejects short or incorrectly ordered series. It stops on unexpected outcomes. This checks sample coverage for the included workload. It cannot qualify the other M0 targets, including disabled recorder overhead, native parity, or slot release.

## Pilot verdict

**Reply equivalence failed.** Neither timing comparison qualifies a policy change. Both pilots used the inherited planning patch on `eddff569`, before the separate prefill cancellation changes. The two launch records pin the same patch and native revision. Both returned 49 expected terminal reports, including a refusal, a dropped receiver and two cancellations. Both first and restored requests measured 512 prompt tokens. Both foreground requests missed the deadline and both idle controls met it.

| Pilot | Greedy replies differing out of 20 | Zero-based rounds that differed | Round 1 prompt tokens, retained / rebuilt | Round 1 output tokens, retained / rebuilt |
| --- | ---: | --- | --- | --- |
| [Qwen3](qwen.jsonl) | 3 | 1–3 | 192 / 190 | 3 / 6 |
| [Llama 3.2](llama.jsonl) | 17 | 1–3, 5–9, 11–19 | 235 / 210 | 16 / 15 |

The paired calls used equal messages, system instructions, tool sets, greedy sampling, seed 7, reasoning off and a 16-token limit. On Llama, the prompt position gap grew by 25 tokens per continuation, resetting at the tool result and tool change. The [llama.cpp continuation path](../../../src/backend/llama/session.rs#L1814) keeps sampled assistant tokens and templates only the new non-assistant messages. Rebuilding templates the entire transcript. The gap is consistent with that distinction. These records cannot identify which tokens diverged. The series check rejects any reply mismatch.

The launch field `context` is the public Model.info value at this revision. It reported 40960 for Qwen and 131072 for Llama. The requested and planned per-session context was 4096 on both. Treat this discrepancy as unresolved in these runs.

## Follow-up after fixing tool continuations

The optimized [Qwen3](qwen-verified.jsonl) and [Llama 3.2](llama-verified.jsonl) reruns use the same artifacts and native revision as the first pilots. Each launch records its source fingerprint. Both report the configured context of 4096 and **20 of 20 matching greedy replies**. The earlier files above are negative controls. The original timing comparisons remain unsuitable for tuning.

The template can move tool instructions between messages. When tools are present, Gen2 now renders the whole history, compares exact input tokens with the previous prefill and removes the native suffix at the first difference. It rebuilds if native truncation cannot be confirmed. Plain continuations still retain sampled assistant tokens. Metal admission also now accounts for at least the weight file size.

Only Qwen met the foreground deadline in the follow-up. These were single launches on a busy shared M4 Pro, before the latest scheduler changes. They test the repair. They do not establish a tail latency or throughput improvement. Run the series check on new recordings in a separate directory.

## Matched decode control

The [Qwen smoke run](qwen-control.json) measured 213.57 native and 204.31 embedded tokens/s, a 4.33% penalty. [Llama](llama-control.json) measured 79.80 and 79.90 tokens/s, a difference of −0.12%. Each recording has only two measured pairs in one launch. Neither establishes the overhead target. The same native sampler and weights produce 128 tokens on each side. The runner checks output, prompt length and offload, alternates order and compares median rates over 127 decode intervals. It excludes first-token latency. Execution history is disabled.

The [Qwen series](qwen-series.json) covered 102 measured pairs in three launches. The median rates were 273.31 tokens/s native and 275.60 embedded. The −0.84% point estimate is within the 3% overhead target on this run. The [Llama series](llama-series.json) also covered 102 pairs in three launches, with median rates of 76.10 native and 76.18 embedded tokens/s (−0.11%). Other compilation jobs ran concurrently. Treat this as preliminary evidence on one shared host. No speedup is inferred.

Run from the repository root on an otherwise idle device. Choose a fresh destination for each model.

```sh
python3 -B benches/sampled_run.py "$PIO_TEST_MODEL" new-results.json --launches 3 --pairs 34 --require-target
```

### Check a frozen forecast

Use `cargo test --locked --test calibration decode_forecast -- --nocapture` to replay the two optimized series. The runtime keeps the most recent 60 observations from launches one and two. It freezes one prediction per model for the 127 decode intervals, then compares it to each of the 34 observations in launch three.

| Model | Predicted decode time | Median absolute percentage error | Coverage |
| --- | --- | --- | --- |
| Qwen3 0.6B | 475,234 µs | 7.23% | 34/34 |
| Llama 3.2 3B | 1,790,827 µs | 9.10% | 34/34 |

This holds out a process launch with a repeated prompt. The numbers exclude setup, first visible latency, validation, failures and cancellation. No unseen prompt family, new device or alternative policy was tested. Both recordings lack energy samples and cannot promote a configuration.

### Forecast independent generations

The [one-shot trials](generation/README.md) show why a resident model with cold KV can still have two different setup costs. They compare a pooled median with separate forecasts for creating and reusing a cleared native context. The [follow-up](generation/README.md#forecast-before-dispatch) records the planner’s prediction before inference and includes deliberately stale predictions in the score. The [empty context comparison](generation/README.md#prepare-the-empty-context-before-submission) measures how much of the first request can run during an idle window.

### Forecast unseen text previews

On 2026-12-19 the [preview test](../../../tests/latency_forecast.rs) ran against
`d6e31508` on the shared M4 Pro with 64 GB, macOS 26.3, Rust 1.98 and Metal
in the debug test profile. Each model ran in a separate process. The first
request warmed the resident model. Thirty requests used ten topics across
three writing styles. A fourth style and ten new topics were withheld until
the calibration table produced a fixed forecast. The two errors below are
median absolute percentage errors across all ten held-out requests.

| Local Q4_K_M | Predicted first text | First text error | Predicted finish | Finish error | Completed |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen3 0.6B](qwen-preview.json) | 58.50 ms | 5.37% | 119.01 ms | 8.30% | 10/10 |
| [Llama 3.2 3B](llama-preview.json) | 212.98 ms | 3.33% | 375.13 ms | 3.07% | 10/10 |

Each request started with an empty session and 2,048 tokens of context
capacity. Timing started before turn construction, included queueing and
ended at first nonempty text or stream completion. The calibration input
folds queueing into time to first text. Each preview required 16 visible
token deliveries, greedy sampling and reasoning disabled. Both runs had
zero cancellations and zero failures. The test rejects early stops, hidden
reasoning and mismatched delivery counts. It measures a fixed preview
length, without inferring when a free-form answer will end. No energy,
footprint, semantic quality or retained-history measurement entered this
experiment. No calibration entry was persisted or used to switch models.

Replay both records with `cargo test --locked --test latency_forecast`.
To capture a new run, set `PIO_TEST_MODEL` and choose a new output path.

```sh
GEN2_FORECAST_OUTPUT="$(mktemp -d)/preview.json" cargo test --locked \
  --features snapshot-compression,tokio,validation,backend-external-api \
  --test latency_forecast -- live_preview_forecast --ignored --nocapture
```

### Forecast short replies that end naturally

The [reply test](../../../tests/latency_forecast.rs) at `2218ddcb` asks for
one short sentence. It warms the resident model once, then uses 30
completed replies to estimate length. It freezes the lower median token
count, median first-text time and pooled time per remaining token interval.
For each launch it makes **one forecast for all ten unseen prompts**.
The control uses the same rates with the 64-token limit as the length.
The test rejects clipped replies, hidden reasoning, tool calls, and delivery
counts that differ from the token count. It saves no text.

| Q4_K_M and launch | Estimated tokens | Observed range | Predicted finish | First text error | Finish error | Finish error using 64 tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen3 0.6B, 1](qwen-replies-1.json) | 18 | 14–33 | 131.82 ms | 2.82% | 12.47% | 144.70% |
| [Qwen3 0.6B, 2](qwen-replies-2.json) | 18 | 14–33 | 119.77 ms | 1.66% | 9.37% | 131.55% |
| [Llama 3.2 3B, 1](llama-replies-1.json) | 24 | 16–29 | 477.80 ms | 0.93% | 7.01% | 109.54% |
| [Llama 3.2 3B, 2](llama-replies-2.json) | 24 | 16–29 | 466.36 ms | 1.07% | 11.94% | 115.19% |

Errors are median absolute percentage errors. Each repeat used the same
topics, greedy sampling and 2,048-token context in new sessions. Training
used cheerful, descriptive and mysterious sentences. The test held out
humorous sentences about ten other topics. Both launches ran in the default
debug profile with Metal on the same shared M4 Pro as the preview test.
The first overlapped consumer builds. The second ran after they ended.

All 40 held-out replies stopped naturally. Repeated prompts do not increase
the number of distinct test cases. Neither the sentence quality nor the
energy cost was scored. No routing choice changed. The result measures
forecast accuracy for this workload and gives no evidence of a speedup.

Replay all six records using the test command above. To measure a new
model, set `PIO_TEST_MODEL` and run the following command.

```sh
GEN2_REPLY_OUTPUT="$(mktemp -d)/replies.json" cargo test --locked \
  --test latency_forecast -- live_reply_forecast --ignored --nocapture
```

## Native snapshot compression

**Keep compression off for these local storage profiles.** In the
[release probe](../../../src/kv/compression/qualification.rs) at `5ca755b6`,
each model's compressed path won one of eight pairs. Both measured cost
profiles returned `PredictedCost`, skipping compression before allocation.

| CPU, Q4_K_M | Bytes saved | Raw round trip | LZ4 round trip | Median paired cost of LZ4 | Restored tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen3 0.6B](qwen-compression.json) | 1.12% | 30.36 ms | 33.26 ms | +2.87 ms | 508 |
| [Llama 3.2 3B](llama-compression.json) | 1.51% | 40.49 ms | 44.58 ms | +4.41 ms | 534 |

The 2026-12-19 runs used a shared M4 Pro with 64 GB, macOS 26.3, Rust
1.98.0, llama.cpp on CPU, a 2,048-token context, greedy text and reasoning
disabled. Each run used a new process. The repeated prompt was chosen
because its native state compresses. Shorter exploratory snapshots sometimes
grew. This small fixture cannot establish a general compression ratio.

Each pair used the same captured snapshot. The order alternated. Raw time
included an atomic write, file sync and immediate read. LZ4 time added
encoding and decoding, with byte equality checked outside timing. The
columns give medians. The cost column takes the median of differences
within pairs. Filesystem caches were warm. Measurements exclude capture,
native restore, generation and model loading.

The fixture supplies optimistic costs to exercise disk compression. It
then uses median codec and raw storage times per uncompressed MiB and
rounds observed savings down to a whole percent. The cost check rejected
both profiles without trying to encode again. The sample rates are local
observations and are never installed as defaults.

The reader admitted the file and expanded buffer together at 117,251,835
bytes for Qwen and 121,576,402 for Llama. At one byte less, both prewarms
refused and each foreground turn reported `Miss(Budget)` and matched the
retained reply. At the boundary the test removed the file after prewarming,
then required `ExactRestore`, the live prefix count and the same reply.
The ledger charged 112 and 116 MiB respectively, dropping to zero working
MiB after disabling the cache. These figures cover managed cache bytes.
They do not measure process or GPU peaks.

Replay the cost decisions without model files with
`cargo test --locked --features snapshot-compression --lib replay_native_compression_decisions`.
To regenerate, set `PIO_TEST_MODEL` to one of the two pinned files and run
once per model with a new output path.

```sh
GEN2_COMPRESSION_OUTPUT="$(mktemp -d)/compression.json" cargo test --release \
  --locked --features snapshot-compression --lib native_snapshot_compression \
  -- --ignored --nocapture
```

## Reopening a saved conversation

The [CPU fixture](../../../src/kv/cache/qualification.rs) uses one saved history per model on the shared M4 Pro. Each trial restores the original file and opens a fresh runtime before timing the request. The three paths rotate order. Cold prefill skips the snapshot by policy. On-demand restore reads the file. Prepared restore reads first and removes the file before the turn. The fixture requires matching greedy text and verifies the actual reuse in every execution report. It allows four output tokens with reasoning disabled, 2,048 context tokens, one active session and a 128 MiB cache.

The first three trials determine the median time to first visible text for cold and prepared turns and the median file read cost. Both turn timings include the same suffix work. The [planner](../../../src/planner/resume.rs) replays those costs offline with a known snapshot size. A fresh runtime would initially lack that observation. Zero lead time selected on-demand restore. Lead time equal to the median worker duration selected prewarming.

Median time to first visible text in the three held-out trials, in milliseconds

| Model | Reused tokens | Cold | On demand | Prewarmed, adjusted | Lead | Late workers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen3 0.6B](qwen-resume.json) | 508 | 1,206.9 | 123.7 | 96.6 | 28.5 | 0/3 |
| [Llama 3.2 3B](llama-resume.json) | 534 | 7,195.0 | 212.8 | 184.1 | 27.9 | 0/3 |

On-demand restore beat cold prefill in every held-out comparison. With advance notice, preparation beat both other paths in all six comparisons. These are medians on one repeated conversation per model. They cannot establish the 100 ms warm-session p95 target.

The held-out trials repeat the same input. Each adjusted time adds any worker time beyond the frozen lead to the prepared turn's first-visible latency. This models a host waiting for its worker. It does not measure concurrent interference, abandoned work or new prompts. File contents were just written and may still be in the operating system cache. The separate runtime loads and the copy used to reset the fixture are excluded. Treat this as a routing check on one machine.

Set `PIO_TEST_MODEL` to either [pinned GGUF](../../fixtures/embedded/models.json) and use a new output file for each run.

```sh
GEN2_RESUME_OUTPUT="$(mktemp -d)/resume.json" cargo test --release \
  --locked --features snapshot-compression --lib native_resume_costs \
  -- --ignored --nocapture
```

## Quality fixture

Each task has two ranking examples and one held-out example. Each cell gives correct ranking answers out of two, then correct held-out answers out of one. The [fixture](../../fixtures/quality/v1.jsonl) uses greedy decoding, a 2048-token context, 128 output tokens and reasoning disabled. Both models completed all nine cases after the validator accepted nullable numeric annotations. Exact JSON comparisons distinguish omitted keys from nulls.

| Model | Assistant | Extraction | Tools |
| --- | --- | --- | --- |
| [Qwen3 0.6B](quality/qwen.json) | 1/2 and 1/1 | 2/2 and 0/1 | 2/2 and 1/1 |
| [Llama 3.2 3B](quality/llama.json) | 2/2 and 0/1 | 2/2 and 1/1 | 1/2 and 1/1 |

These tiny samples check the scoring pipeline. They cannot qualify a default model. The scores include artifact and template digests. The raw answers stay in the local run directory.

```sh
export GEN2_QUALITY_RUN="$(mktemp -d)/answers.json"
cargo test --locked --features validation --lib local_quality_fixture -- --ignored
python3 -B benches/quality.py "$GEN2_QUALITY_RUN"
```

### Reviewed workload selection

A separate [live run](quality/reviewed.json) on an Apple M4 Pro loaded both verified files with 29 layers on Metal, one active session and a 2,048-token window. All 18 response digests matched the scorecards above. The Rust test gave each task its own workload UUID. At a floor of 80, EXPLAIN produced the following choices.

| Task | Choice | Why |
| --- | --- | --- |
| Assistant | Refused | Qwen scored 50 on qualification. Llama scored 100 but missed the held-out case. |
| Extraction | Llama | Both scored 100 on qualification. Only Llama passed the holdout. |
| Tools | Qwen | Both passed the holdout. Llama scored 50 on qualification. |

The [test](../../../src/planner/quality/reviewed.rs) checked that applying the floor left ranking scores unchanged, loaded both winners from fresh plans and rejected changed settings. The [independent replay](../../test_quality.py) recomputes percentages from exact expected-answer digests and checks every reason and selection. One holdout per task suffices to exercise a veto. Production qualification needs a representative sample and another independent check after choosing the model.

Set `PIO_TEST_MODEL` to the pinned Qwen and `PIO_TEST_SECOND_MODEL` to the pinned Llama. Compare both new results with their saved baselines. The scorer exits with status 2 on a changed answer.

```sh
export GEN2_REVIEW_DIR="$(mktemp -d)"
cargo test --release --locked --lib --features resource-audit,validation,llama-prompt-lookup \
  reviewed_quality_selection -- --ignored --nocapture --test-threads=1
for model in qwen llama; do
  python3 -B benches/quality.py "$GEN2_REVIEW_DIR/$model.json" \
    --baseline "benches/results/embedded/quality/$model.json"
done
python3 -B -m unittest discover -s benches -p 'test_quality.py'
```

### Greedy CPU repeatability

Before the [ARM kernel fix](#arm-prompt-batch-parity), a CPU recovery test produced different eighth tokens before and after an eviction on the same M4 Pro. Three of ten isolated reruns also failed the exact-text check. We repeated the same request on one loaded model to check whether the answer could vary even before eviction.

The [96 replies](quality/cpu-repeat.jsonl) used the pinned Qwen3 0.6B, CPU only, a 2,048-token context and greedy generation with reasoning off. Each independent request asked for one example of a tree and stopped at the eight-token limit. Each row below used one model handle. The test evicted it after request 12 and restored it through the same handle. The reference is the first reply of the first row. A match requires the same text digest and finish reason.

| Prompt threads | Decode threads | Matches before eviction | Matches after eviction | Distinct replies overall | Median warm time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 12/12 | 12/12 | 1 | 434.5 ms |
| 4 | 1 | 6/12 | 8/12 | 3 | 202.2 ms |
| 1 | 1 | 12/12 | 12/12 | 1 | 481.3 ms |
| 4 | 4 | 12/12 | 4/12 | 3 | 153.8 ms |

The four-prompt-thread, one-decode-thread run gave three distinct answers **before the first eviction**. Greedy sampling can select a different token if its inputs change. These results do not isolate a native kernel or establish that restoration always preserves scores. The [recovery test](../../../tests/selection.rs) initially used one prompt thread and four decode threads. It kept the full-text assertion and passed ten consecutive isolated reruns. On builds without the ARM fix, the separate measurement requires matching replies in both single-prompt-thread runs and records all four-thread outcomes. Runtime defaults are unchanged.

Warm time includes generation through return, excluding each group's first request and the first request after eviction (indices 0 and 12). The run used a shared host, fixed group order and one prompt. Use a paired trial on the target workload before choosing thread counts. Release test executable SHA-256 was `12c24f58ab39c2ad9263795968ae6418cf032de342dcfff62d4fe59215c9e96d`.

```sh
# Set PIO_TEST_MODEL to the pinned Qwen3 0.6B file.
cargo test --release --locked --features resource-audit,validation,llama-prompt-lookup \
  --test selection measure_cpu_replies -- --ignored --nocapture --test-threads=1
```

### ARM prompt batch parity

On the same M4 Pro, the [follow-up](quality/arm-batch.json) matched the reference text and finish reason in **96 of 96** Qwen replies, up from 90 of 96 on a fresh baseline. All four thread combinations ran 12 times before and 12 times after eviction. The recovery test again uses four prompt threads on patched builds. It passed ten consecutive isolated reruns. There is no new limit on thread count or adaptive prompt processing.

The scheduler uses elapsed time to choose how many tokens to process together. Identical input can therefore reach llama.cpp in different groups. The packed ARM backend uses matrix multiplication for groups of four rows and matrix-vector multiplication for leftovers. Its Q6_K kernels rounded products differently. The I8MM path also scaled Q4_K partial sums in a different order. Replaying the same token IDs and batch widths reproduced the differences without eviction. The [macOS build](../../../vendor/llama-cpp-sys-2/apple.cmake) now makes both paths round and accumulate in the same order for the affected layouts.

The [partition test](../../../tests/cpu_partitions.rs) compares every final logit bit with the result of 60 single-token calls on the same backend. It uses 60 fixed synthetic token IDs, one full batch and three splits observed in the tree example. All logits must be finite. The baseline failed on the first comparison. Both corrected libraries matched on every comparison within their own builds.

| Model | Scores compared per split | Original 8×4, differing scores on full batch | Exported 8×4, splits matched | Native 8×8, splits matched |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 0.6B Q4_K_M | 151,936 | 151,936 | 4/4 | 4/4 |
| Llama 3.2 3B Q4_K_M | 128,256 | Untested | 4/4 | 4/4 |

The test logs confirmed Q4_K and Q6_K layout selection. The link maps identified the CPU archive used by each test executable. The two layouts can differ from each other. The result covers these prompts, models, compiler and macOS device. It provides no general guarantee of deterministic inference.

**Timing was inconclusive.** An earlier comparison isolated the 8×4 Q6_K change by linking two otherwise identical release clients with either the original or corrected ARM object. Six process pairs alternated launch order. Each loaded Qwen once on CPU, used four prompt and four decode threads, and ran ten independent requests with the same 60-token prompt and eight-token limit. The timer covers the generation call through return. The original matched the reference on 51/60 answers and the correction on 60/60. Excluding each process's first call, the median of process medians was 713 ms (247–912) and 497 ms (305–883), respectively. Builds and endurance jobs shared the machine. Each side won three pairs. Repeat under controlled load before drawing a performance conclusion.

In the archive, each digit of `replies` indexes `text_sha256`, in request order. Zero identifies the original single-prompt-thread reference. `different` counts differing logits in the order of `widths`, starting with the reference. The [offline check](../../test_quality.py) validates case counts, kernel layouts, score differences and reply totals. Executable hashes identify the runs before the final cache identity refinement.

Use the [pinned files](../../fixtures/embedded/models.json) in `PIO_TEST_MODEL` (Qwen) and `PIO_TEST_SECOND_MODEL` (Llama). Run the same commands with `RUSTFLAGS="-C target-cpu=native"` to exercise the CPU-specific build on a compatible Mac. Check the native log for the actual layout.

```sh
features=resource-audit,validation,llama-prompt-lookup
cargo test --locked --release --features "$features" --test cpu_partitions -- --ignored --nocapture
GEN2_FIRST_TEXT_MODEL=llama-3.2-3b-instruct PIO_TEST_MODEL="$PIO_TEST_SECOND_MODEL" \
  cargo test --locked --release --features "$features" --test cpu_partitions -- --ignored --nocapture
cargo test --locked --release --features "$features" --test selection \
  measure_cpu_replies -- --ignored --nocapture --test-threads=1
python3 -B -m unittest discover -s benches -p 'test_quality.py'
```

## Compare two warm policies on unseen instructions

Run the [paired trial](../../../tests/calibration_matrix.rs) with the pinned Qwen3 0.6B and Llama 3.2 3B Q4_K_M files. Supply a new output path for each run.

```sh
GEN2_MATRIX_OUTPUT=matrix.json cargo test --locked --test calibration_matrix \
  paired_warm_policy_matrix -- --ignored --nocapture --test-threads=1
cargo test --locked --test calibration_matrix replay_verified_profiles
```

Both models stay resident under one 8,192 MiB quota. Each turn starts with fresh history, a 2,048-token context, four CPU threads, no GPU layers, greedy sampling, thinking disabled and a 12-token limit. The planner expects four visible tokens. The first model alternates between consecutive pairs within each set. The host accepts only a normal stop with an exact, case-sensitive match after trimming surrounding whitespace.

Five two-word repetitions set each candidate's score in 20-point steps. The floor is 80. Another 60 repetitions per model supply two windows for calibration. The harness freezes the recommendation before either evaluation set. It then times 40 fresh calls each to static EXPLAIN and verified comparison plus EXPLAIN, alternating order. Each timing includes request construction and uses the already verified catalog.

The two evaluation sets ask for the same ten unseen phrases. One repeats the training instruction. The other asks the model to copy the text inside brackets. The order of these instructions alternates. The harness runs both models for each phrase and scores each policy using the model it selected. The fixed policy uses Llama. Reusing a recorded outcome when two policies agree avoids counting it as another independent generation.

[The recorded run](calibration-matrix.json) used the debug test profile at runtime revision `2311646d` on a shared 64 GB M4 Pro. Both models passed screening and both training windows. The static planner selected Qwen. The comparison returned `UnmeasuredEnergy` and left that choice in place. Neither model qualified on the second instruction.

| Policy | Model | Repeat | Copy from brackets | Copy p95 across all attempts |
| --- | --- | ---: | ---: | ---: |
| Fixed | Llama 3.2 3B | 10/10 | 2/10 | 1,012.82 ms |
| Static | Qwen3 0.6B | 10/10 | 0/10 | 121.58 ms |
| With calibration requested | Qwen3 0.6B | 10/10 | 0/10 | 121.58 ms |

All 18 failed copy responses retained the brackets. No correct Qwen task finished in that set, so its successful-task p95 is undefined. The slower of the two successful Llama tasks took 892.444 ms. Wall time includes generation and the host check. The planner's training observations use execution report intervals and the separate check time. Both sets exclude model setup.

Static and calibrated planning took 81 µs and 506 µs at p95 respectively. The largest sampled process footprint across the copy cases was 5,583,863,808 bytes. The ledger reported 3,935,305,728 bytes for both models together. The two samples cover different memory and come from before and after generation. They cannot establish a bound on transient allocation. Other builds ran concurrently. This run measures one device and supplies no energy or release latency evidence.

### Check a structured answer on the same phrases

The initial pilot and the paired trial used the same ten copy cases. The paired trial added the original instruction as a control. Offline replay recomputes the comparisons and summaries from recorded measurements and verdicts. It cannot rejudge the original text.

In a follow-up, both models handled these same ten phrases as extraction tasks. The host requested a JSON object with a `value` field and allowed 64 tokens. Each request used a fresh session and the full-context validation path. The first schema accepted any string. The second allowed the same set of ten phrases on every request. Neither schema identified which one to return. After schema validation, the host called `check` to compare the value with the expected phrase.

| Model | Any string valid | Any string correct | Ten choices valid | Ten choices correct |
| --- | ---: | ---: | ---: | ---: |
| Llama 3.2 3B | 10/10 | 10/10 | 10/10 | 10/10 |
| Qwen3 0.6B | 10/10 | 6/10 | 10/10 | 10/10 |

All 40 results passed schema validation. Four failed the application check. The changed prompt, task, output contract, token cap and known answer set limit this result to the tested workflow. Use new cases before choosing a model for a product.

```sh
cargo test --locked --features validation --test calibration_matrix \
  validate_copy_against_the_same_ten_choices -- --ignored --nocapture --test-threads=1
```

### Measure checked extraction with process energy

Two [optimized CPU runs](energy/README.md) paired the same screened models on
60 new bracketed phrases and ten unseen receipts per launch. The planner
kept its static Qwen choice in both orders. Replay checks the measured
energy, calibration decision and completion forecasts without loading a model.
