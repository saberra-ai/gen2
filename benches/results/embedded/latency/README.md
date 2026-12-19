# Metal cancellation, history reuse and scheduling

These are exploratory release builds on a shared M4 Pro with 64 GB, macOS 26.3, Rust 1.98 and llama.cpp revision `8642541b`. The local GGUFs were [Qwen3 0.6B Q4_K_M](../qwen-preview.json) and [Llama 3.2 3B Instruct Q4_K_M](../llama-preview.json). The linked manifests identify the files. The cancellation and history runs used reduced process priority. Other jobs, power state and thermals were uncontrolled. Each p95 uses the nearest rank after excluding trial zero.

## Cancellation

We ran four launches per model in order A, B, B, A. We reversed model order for launches 3 and 4. A used the runtime at `8e8d346f` with the new probe. B included the prefix correction at `6a79ca75` and the Metal changes in `9c3740d0`. Both used the same timing instrumentation. The tests ran fresh sessions without persistence. Files ending in 1 and 4 are A. Files ending in 2 and 3 are B.

Each launch ran 30 prefill and 30 decode cancellations after a warmup in each phase, with one active slot and a 2,048-token context. Seed 7462 selects a boundary from 1 to 6 completed prefill steps or nonempty text deltas and then a delay from 0 to 15,999 µs. The records include actual waits. This samples early cancellation within each phase. It does not sample arrivals uniformly over an entire turn.

All times below are milliseconds. Release measures cancellation to controller slot release. Terminal measures the caller's cancel and finish calls. The last two columns are maximum single traced native wall times, including synchronization where present. Submission time alone can hide GPU work.

| Model | Launch | Prefill release p95 | Prefill terminal p95 | Decode release p95 | Decode terminal p95 | Longest call during prefill trials | Longest call during decode trials |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | 1 A | 46.205 | 46.266 | 5.936 | 6.305 | 26.998 | 11.146 |
| Qwen | 2 B | 17.717 | 17.753 | 10.126 | 11.253 | 17.422 | 21.025 |
| Qwen | 3 B | 16.728 | 16.751 | 6.412 | 6.448 | 15.259 | 11.098 |
| Qwen | 4 A | 51.381 | 52.241 | 4.968 | 4.987 | 35.351 | 14.812 |
| Llama | 1 A | 53.344 | 53.376 | 14.327 | 14.363 | 31.188 | 33.442 |
| Llama | 2 B | 20.316 | 20.339 | 13.389 | 13.413 | 22.539 | 28.378 |
| Llama | 3 B | 18.030 | 18.067 | 15.070 | 15.392 | 22.325 | 24.072 |
| Llama | 4 A | 53.714 | 53.743 | 14.760 | 14.836 | 28.388 | 32.226 |

Prefill improved in all four comparisons. Qwen decode regressed in both. Llama missed the 20 ms prefill target in launch 2. The `prefill_wait` samples in B include waiting between unfinished batches. Calls during decode trials include the preceding prompt preparation.

We tested synchronization alone before choosing B. In a separate four-trial probe with a 1,300-word input, median caller time to first text rose from 582 to 867 ms on Qwen and from 6.94 to 10.22 seconds on Llama. Adding a floor of eight tokens when the batch capacity permits reduced those medians to 551 ms and 3.03 seconds. Llama's median step count went from 432 to 629 to 170. Treat this small test as a diagnostic.

## History reuse

We measured B with a resident model, three slots, a 4,096-token context and greedy decoding with thinking disabled. Each trial seeded exactly 2,048 tokens including the assistant's first reply, then added 32 repeated words calibrated by token count. The subsequent full prompt had 2,090 tokens including template overhead. The clock starts before constructing the turn and stops at the first nonempty text delta. Each reply had a four-token limit.

The retained and rebuilt cases alternate order. The third case uses a second retained conversation while two background turns are generating. Both peers had emitted text and both returned cancelled after measurement. Each group ends with two checks of text and prompt token counts against the rebuilt reference. These checks concern this specific greedy workload.

| Model | Retained tokens | Retained p95 | Rebuilt p95 | Two background turns p95 | Contended / retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen | 2,043 | 32.298 ms | 1,321.682 ms | 31.383 ms | 0.97× |
| Llama | 2,048 | 117.704 ms | 5,646.246 ms | 136.496 ms | 1.16× |

Each row covers 20 measured groups. Every reply emitted one completion token. All 80 comparisons agreed. Five tokens of the Qwen seed changed when rendering the next turn. The backend recomputed them. Qwen met the 100 ms goal here and Llama missed it. The small apparent Qwen improvement under contention could be noise. Neither workload exercises peer transport. The summary uses nearest rank for both p50 and p95.

## Repeat a launch

Set `PIO_TEST_MODEL` to one local GGUF. Use a fresh output directory per model and per launch. Each probe refuses to overwrite an existing file. Run the same build on the same host in each comparison. To repeat the historical baseline, apply the probe from `6e12de82` to `8e8d346f` without later runtime changes.

```sh
export PIO_TEST_MODEL=/path/to/model.gguf
out=$(mktemp -d)
GEN2_LATENCY_OUTPUT="$out/cancel.jsonl" PIO_SCHEDULER_TRIALS=30 \
  cargo test --release --locked --test responsiveness -- --ignored --nocapture
GEN2_LATENCY_OUTPUT="$out/history.jsonl" PIO_SCHEDULER_TRIALS=20 \
  cargo test --release --locked --test warm_history -- --ignored --nocapture
python3 -B benches/responsiveness.py "$out"/*.jsonl
```

## Host pressure

The [host pressure matrix](host-pressure.jsonl) contains a separate functional probe in debug and release builds. Each build ran Qwen then Llama. Each model ran four pairs of new conversations and warm appends in normal, limited, limited, normal order. A final promotion case paused background work and brought it to the foreground. The checker verifies the order, token counts, overruns and observed clocks. It reports mean first visible time for each pair of observations. The promotion case stays separate. See [setup and results](../../../../docs/plans/embedded-runtime-status.md#host-pressure-and-live-priority) for the synthetic signal and test commands.

## Foreground latency and background progress

On this M4 Pro, two background prefills raised Llama's p95 time to first visible text to **1.68 times idle**. Sharing the 64 ms promotion interval brought that ratio to **1.34**. Both background requests still advanced during every measured foreground prefill. The first submitted peer took longer to make observable progress.

All times are nearest-rank p95 in milliseconds. Each row covers 20 foreground pairs after one excluded warmup pair. The first condition alternates between pairs. The first two timing columns use the foreground caller's clock. Peer columns start at the same foreground submission and end when the caller observes another completed batch for that peer.

| Model and recording | Idle | With peers | Ratio | First peer | Second peer | Yield to other turns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen before](qwen-fairness-1.jsonl) | 298.37 | 416.97 | 1.40 | 105.24 | 85.40 | 136.67 |
| [Qwen after](qwen-fairness-2.jsonl) | 282.60 | 372.51 | 1.32 | 166.71 | 86.64 | 68.58 |
| [Llama before](llama-fairness-1.jsonl) | 1,383.04 | 2,328.86 | 1.68 | 119.12 | 168.74 | 955.01 |
| [Llama after](llama-fairness-2.jsonl) | 1,366.93 | 1,826.31 | 1.34 | 174.94 | 99.11 | 472.93 |

The foreground p95 with peers fell by 10.7% for Qwen and 21.6% for Llama. The first peer's p95 rose by 61.47 ms and 55.82 ms respectively. The scheduler favors the eligible peer least recently served. The first submitted peer can have received the latest batch before the foreground request arrived. Yield time covers the entire foreground turn through slot release. It overlaps the caller's clock and can include work after the first text.

### What the probe checks

The [live test](../../../../tests/fairness.rs) verifies the selected GGUF against [the pinned catalog](../../../fixtures/embedded/models.json). It uses one resident model, three active slots, a 2,048-token context, greedy text, reasoning off and fresh conversations. Two background jobs each receive 1,300 repeated words and a 128-token cap. Both must start prefill before the foreground caller starts timing. That caller submits a short instruction with 512 repeated words and a four-token cap. With templates the foreground prompt has 574 tokens for Qwen or 588 for Llama. The idle case submits the same foreground prompt without peers.

The caller polls the controller counters at a requested interval of 100 µs. After observing the first foreground batch it records a baseline count for each peer. Each count must increase and another foreground batch must complete after each observation. These checks exclude earlier peer work, buffered events and progress only after foreground completion. The reported times are upper bounds on when the observed progress occurred. They include polling delay and exclude prior background admission. The caller reads the first visible text, finishes the foreground turn, cancels both peers and checks all three slot releases. Each pair must match on rendered prompt length and reply text. The archives retain a match flag and counters. Exact text comparison happens live.

The earlier policy at `f866a1e7` let each eligible peer independently earn a promotion after 64 ms. The revised run used the controller changes committed in `8a10c845` on top of `f866a1e7`. While foreground work stays ready, starting a background step sets a 64 ms wait before the next promotion. An uncontended background step resets this shared timer. Each peer still needs 64 ms since its own last service. With no ready foreground work, peers can run immediately. This rule applies at scheduling boundaries. It cannot interrupt an in-flight native call or guarantee a wall-clock response.

We requested no priority adjustment for the fairness runs. The baseline ran Qwen then Llama. The revised policy ran Llama then Qwen. Both used Metal, the release profile, default features plus validation, and the same native revision and hardware described above. One launch per configuration on a shared host cannot qualify a release. This workload exercises two local turns, with no peer transport, long-duration contention or frame rendering. The 1.5× comparison is an interim target. It does not measure warm first-token latency on a retained history.

### Repeat the fairness run

Use a fresh output file per launch and the corresponding local model. Change both variables for `llama-3.2-3b-instruct`. The replay tool checks paired order, model identity, timings, release and evidence of progress. Performance thresholds stay out of automated tests.

```sh
out=$(mktemp -d)
GEN2_FAIRNESS_MODEL=qwen3-0.6b PIO_TEST_MODEL=/models/Qwen3-0.6B-Q4_K_M.gguf \
  GEN2_FAIRNESS_OUTPUT="$out/fairness.jsonl" PIO_SCHEDULER_TRIALS=20 \
  cargo test --release --locked --offline --features validation --test fairness \
  -- --ignored --nocapture --test-threads=1
python3 -B benches/responsiveness.py "$out/fairness.jsonl"
```

## Verify the records

To validate the archived files and recompute the statistics in microseconds from the repository root, run

```sh
python3 -B benches/responsiveness.py benches/results/embedded/latency/*.jsonl
python3 -B -m unittest discover -s benches -p test_responsiveness.py
```

## Priority across two models

With the shared GPU permit enabled, the previous scheduler served controllers in arrival order. At `4e9ba660`, a ready foreground controller can go ahead of a background controller. A controller that has waited 64 ms competes with foreground controllers in its original queue position. A running native call keeps the permit until its next scheduling boundary.

The [two-model probe](../../../../tests/fairness.rs) uses one runtime and two resident models on Metal. Both use three slots per model, greedy sampling and thinking disabled. A background request repeats a word 7,000 times in an 8,192-token context. The longer prompt keeps the faster peer in prefill through the foreground turn. A pilot with 1,300 repetitions finished early and is excluded. After observing a background step, the caller starts a new foreground session with a question, 512 repeated words, a 2,048-token context and a four-token reply limit.

Each launch alternates the order of the competing and idle cases. The caller clock includes turn construction and ends at the first nonempty text delta. The foreground reply matched its idle control in all 80 measured pairs. This is a cold conversation on resident weights. It does not exercise the retained-history target.

### Foreground latency

Times are nearest-rank p95 in milliseconds across 20 measured pairs per row after one warmup pair. The foreground permit column counts reported waits while eligible for GPU service. It can overlap queue delay.

| Foreground / background | Scheduler | Idle | Competing | Competing / idle | Foreground permit |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen / Llama | [FIFO](qwen-device-1.jsonl) | 299.933 | 632.778 | 2.11× | 357.205 |
| Qwen / Llama | [Priority](qwen-device-2.jsonl) | 255.105 | 326.319 | 1.28× | 60.345 |
| Llama / Qwen | [FIFO](llama-device-1.jsonl) | 1,363.337 | 2,546.391 | 1.87× | 1,227.104 |
| Llama / Qwen | [Priority](llama-device-2.jsonl) | 1,340.340 | 1,617.110 | 1.21× | 292.688 |

### Background progress and cancellation

The probe samples the peer's step count after the first foreground step. It requires another peer step and a subsequent foreground step. The progress clock starts at foreground submission. The step count covers the interval from that first sample until foreground completion. Step sizes vary, and the faster foreground finishes sooner. These counts cannot establish sustained throughput.

| Background / foreground | Scheduler | Observed progress p95 (ms) | Extra steps, minimum / median | Cancel to release p95 (ms) |
| --- | --- | ---: | ---: | ---: |
| Llama / Qwen | FIFO | 67.800 | 14 / 15.5 | 24.574 |
| Llama / Qwen | Priority | 116.747 | 2 / 3 | 25.764 |
| Qwen / Llama | FIFO | 61.079 | 71 / 72 | 15.177 |
| Qwen / Llama | Priority | 95.539 | 17 / 17 | 20.769 |

Both foreground requests improved under contention. Each background model progressed later and completed fewer steps. The caller cancels the peer immediately after foreground completion. Both priority runs exceeded 20 ms at p95 for this cancellation point. This timing differs from the randomized offsets in the cancellation probe.

### Reproduce the comparison

The baseline used `7ad244ef`. The second build used the runtime changes in `4e9ba660` with the same probe. The baseline ran Qwen first, then Llama. The revised build reversed that order. Each used the shared M4 Pro described above with no process priority adjustment. One launch per configuration leaves host load and temperature as potential confounders. Counters under `permit` are cumulative. Replay checks a fresh increase in contended grants and waiting time for every pair.

Use a fresh output path for each role assignment. Swap both model names and paths to reverse roles.

```sh
out=$(mktemp -d)
GEN2_FAIRNESS_MODEL=qwen3-0.6b GEN2_FAIRNESS_PEER=llama-3.2-3b-instruct \
PIO_TEST_MODEL=/models/Qwen3-0.6B-Q4_K_M.gguf \
PIO_TEST_SECOND_MODEL=/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf \
GEN2_FAIRNESS_OUTPUT="$out/qwen-device.jsonl" PIO_SCHEDULER_TRIALS=20 \
  cargo test --release --locked --offline --features validation --test fairness \
    -- --ignored --nocapture --test-threads=1
python3 -B benches/responsiveness.py "$out/qwen-device.jsonl"
```
