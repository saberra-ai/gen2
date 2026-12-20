# Metal cancellation, history reuse and scheduling

These are exploratory release builds on a shared M4 Pro with 64 GB, macOS 26.3, Rust 1.98 and llama.cpp revision `8642541b`. The local GGUFs were [Qwen3 0.6B Q4_K_M](../qwen-preview.json) and [Llama 3.2 3B Instruct Q4_K_M](../llama-preview.json). The linked manifests identify the files. The original cancellation and history runs used reduced process priority. Other jobs, power state and thermals were uncontrolled. Each p95 uses the nearest rank after excluding trial zero.

## Cancellation

For zero GPU layers see the [CPU graph cancellation comparison](cpu/README.md) and [measured CPU prompt batches](cpu-prefill/README.md). These Metal runs use a separate path.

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

The [warm cancellation comparison](stops/README.md) samples early stops immediately after a 2,048-token conversation. It measures the tradeoff between a single submission and small batches for the same 32-token user addition.

## History reuse

We measured B with a resident model, three slots, a 4,096-token context and greedy decoding with thinking disabled. Each trial seeded exactly 2,048 tokens including the assistant's first reply, then added 32 repeated words calibrated by token count. The subsequent full prompt had 2,090 tokens including template overhead. The clock starts before constructing the turn and stops at the first nonempty text delta. Each reply had a four-token limit.

The retained and rebuilt cases alternate order. The third case uses a second retained conversation while two background turns are generating. Both peers had emitted text and both returned cancelled after measurement. Each group ends with two checks of text and prompt token counts against the rebuilt reference. These checks concern this specific greedy workload.

| Model | Retained tokens | Retained p95 | Rebuilt p95 | Two background turns p95 | Contended / retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen | 2,043 | 32.298 ms | 1,321.682 ms | 31.383 ms | 0.97× |
| Llama | 2,048 | 117.704 ms | 5,646.246 ms | 136.496 ms | 1.16× |

Each row covers 20 measured groups. Every reply emitted one completion token. All 80 comparisons agreed. Five tokens of the Qwen seed changed when rendering the next turn. The backend recomputed them. Qwen met the 100 ms goal here and Llama missed it. The small apparent Qwen improvement under contention could be noise. Neither workload exercises peer transport. The summary uses nearest rank for both p50 and p95.

## Attention and warm inference

How close does a new turn get to 100 ms after the app keeps a long session alive? This [release test](../../../../tests/warm_history.rs) uses the same 2,048-token history workload as the earlier run. Each new request repeats “apple” 32 times. The template brings the prompt to 2,090 tokens. The ordinary scheduler processed 47 remaining tokens on Qwen and 42 on Llama in one batch. The app streamed the answer, then waited for completion and controller release. Every answer was a single token. Rebuilding the prompt still used resident weights.

Times are in milliseconds. The first four timings use a retained session with no competing turns. The last two give first text after a full rebuild and with two background turns active on the retained path. Each row contains 20 groups after one excluded warmup.

| Model and attention | First text p50 | First text p95 | Complete p95 | Release observed p95 | First text <100 ms | Rebuild p95 | Busy p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen auto](qwen-history-auto.jsonl) | 27.265 | 58.295 | 67.213 | 67.214 | 20/20 | 3000.882 | 52.951 |
| [Qwen disabled](qwen-history-disabled.jsonl) | 29.153 | 34.107 | 40.422 | 40.422 | 20/20 | 1355.886 | 33.851 |
| [Llama auto](llama-history-auto.jsonl) | 96.606 | 111.537 | 125.578 | 125.579 | 11/20 | 5876.965 | 141.227 |
| [Llama disabled](llama-history-disabled.jsonl) | 100.910 | 113.624 | 128.855 | 128.856 | 9/20 | 5102.307 | 138.667 |

All 240 measured answers named the correct fruit. All 160 comparisons of retained and contended output to rebuilt output matched. These results apply to this short answer. See the separate [16 and 64 token measurements](../decode/README.md) for longer generation.

With automatic attention, Llama spent a median 92% of the wait for first text inside the first backend iterator call. That call alone reached 100.795 ms p95. It can wait on work submitted during the last prompt batch. These clocks cannot isolate a Metal kernel or attribute all of this time to decoding. Disabling flash attention did not get Llama below the 100 ms p95 target. Auto leaves the decision to llama.cpp. The runtime default remains auto.

The release executable built for the code in `710bf0ff` used native revision `8642541b255bfb5dc39cd351a178be09013a55d6` on an Apple M4 Pro with 64 GB, macOS 26.3 and 29 layers on Metal. Its SHA-256 was `c6e4123e7d9581fa0d43b4e9562cf97289e5123275d58c79e1bd1362b784f379`. After separate smoke tests, the four launches ran serially in this order. Qwen auto, Llama disabled, Llama auto, then Qwen disabled. Within each group the first two routes alternated order across trials. Contended ran last. Other host activity varied throughout. One launch per mode is insufficient to infer a speed advantage.

To repeat one launch, set `PIO_TEST_MODEL` to the corresponding [pinned file](../../../fixtures/embedded/models.json) and use a new output path. For Llama use `llama-3.2-3b-instruct`. Set `GEN2_WARM_ATTENTION=disabled` for the other policy.

```sh
GEN2_WARM_ATTENTION=auto GEN2_FIRST_TEXT_MODEL=qwen3-0.6b \
GEN2_LATENCY_OUTPUT=history.jsonl PIO_SCHEDULER_TRIALS=20 \
cargo test --release --offline --locked --features validation \
  --test warm_history -- --ignored --test-threads=1
python3 -B benches/responsiveness.py history.jsonl
```

## Time inside the first token

The [resident input comparison](resident/README.md) uses the same 2K history and 32-token addition to test how much of the final prompt batch Gen2 can evaluate before submission.

How much earlier could a caller see text if the runtime handed over the first sampled token before advancing the context? The [warm history test](../../../../tests/warm_history.rs) now records both intervals on the same controller as the request. Ordinary llama.cpp text still advances the context before delivery. In both models that step accounts for a small fraction of the wait. Even removing it entirely in the timing model leaves Llama above 100 ms at p95.

### Caller measurements

Each model ran in three fresh processes with 34 measured groups per process. The table pools individual measurements across the launches. The first four columns after the model use retained state without background turns. Rebuilt and busy times are p95 to first text. Busy uses two active background turns. All timings below are milliseconds.

| Model | First text p50 | First text p95 | Under 100 ms | Complete p95 | Rebuilt p95 | Busy p95 | Busy / idle p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama | 91.412 | 104.778 | 87/102 | 118.710 | 5744.743 | 134.114 | 1.28× |
| Qwen | 25.340 | 28.804 | 102/102 | 32.626 | 1241.650 | 30.523 | 1.06× |

All 612 measured turns returned the correct one-token answer. All 408 comparisons to the rebuilt reference matched on text and prompt token count. Within each group we also subtracted the retained time to first text from the other two measurements.

| Paired difference | Median | p95 |
| --- | ---: | ---: |
| Llama rebuilt | 4785.278 | 5653.332 |
| Llama contended | 26.516 | 44.224 |
| Qwen rebuilt | 987.523 | 1211.937 |
| Qwen contended | 2.170 | 4.758 |

### Sampling and context advance

The sampling interval includes waiting for logits from the final prompt batch. Its share is the median of the per-turn ratios to caller time. The context advance interval measures submitting the chosen token to llama.cpp. The last column subtracts that interval from each turn before taking p95. This is a hypothetical estimate with all other costs held fixed. The app did not receive a token early. No synchronization was added. These measurements cannot separate pure GPU execution from host work and waits.

| Launch | Sample p50 | Share | Advance p50 | Advance p95 | First text p95 | Modeled p95 without advance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama pooled | 80.760 | 87.4% | 1.143 | 2.815 | 104.778 | 102.443 |
| [Llama 1](llama-sample-1.jsonl) | 83.110 | 87.2% | 2.049 | 4.208 | 111.339 | 109.469 |
| [Llama 2](llama-sample-2.jsonl) | 80.540 | 88.9% | 1.211 | 2.724 | 110.089 | 107.526 |
| [Llama 3](llama-sample-3.jsonl) | 80.385 | 88.5% | 1.006 | 2.604 | 97.712 | 95.678 |
| Qwen pooled | 20.737 | 80.7% | 1.077 | 1.665 | 28.804 | 27.065 |
| [Qwen 1](qwen-sample-1.jsonl) | 20.909 | 80.7% | 0.994 | 2.648 | 35.480 | 31.731 |
| [Qwen 2](qwen-sample-2.jsonl) | 20.677 | 80.8% | 1.101 | 1.603 | 28.278 | 26.675 |
| [Qwen 3](qwen-sample-3.jsonl) | 20.706 | 80.6% | 1.074 | 1.294 | 26.887 | 25.826 |

We kept the existing order because a deferred context update can fail after delivery or leave an uncommitted token at cancellation. The next place to investigate is the final prompt batch and the wait for its logits. See [longer generations](../decode/README.md) for the separate cost of producing many tokens.

### Repeat the series

The [attention comparison](#attention-and-warm-inference) describes the prompt shape and hardware. We used automatic attention, ordinary greedy decoding and reasoning off. For each process we excluded one warmup group, alternated the order of retained and rebuilt work and ran the busy turn last. Each process used a fixed model from the [manifest](../../../fixtures/embedded/models.json) with all 29 layers on Metal. The launch order was Llama followed by Qwen, repeated three times. We used one release executable with SHA-256 `f9a9d6f3523f26d9c38f7aac51d7957f498a488978836583c45b8ac9294eba53` and native revision `8642541b255bfb5dc39cd351a178be09013a55d6`. The timing build included the new first-sample counters and preceded the catalog and ranking changes.

The Mac was on AC power. One-minute host load varied substantially during the runs. These results describe shared-host behavior and cannot establish a controlled release pass, a speedup over another build or an energy benefit.

Set `LLAMA_GGUF` and `QWEN_GGUF` to the two local files. The runner refuses to overwrite an existing result.

```sh
out=$(mktemp -d)
for run in 1 2 3; do
  for model in llama qwen; do
    case "$model" in
      llama) file="$LLAMA_GGUF"; id=llama-3.2-3b-instruct ;;
      qwen) file="$QWEN_GGUF"; id=qwen3-0.6b ;;
    esac
    PIO_TEST_MODEL="$file" GEN2_FIRST_TEXT_MODEL="$id" GEN2_WARM_ATTENTION=auto \
      GEN2_LATENCY_OUTPUT="$out/$model-sample-$run.jsonl" PIO_SCHEDULER_TRIALS=34 \
      cargo test --release --offline --locked --features validation \
        --test warm_history -- --ignored --test-threads=1 || exit 1
  done
done
for model in llama qwen; do
  python3 -B benches/responsiveness.py --warm-series "$out/$model"-sample-*.jsonl
done
```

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

## Cancellation at foreground completion

The host often decides whether it still needs background work when a foreground reply ends. With the shared GPU permit, the next background batch can start while the host is processing that reply. Cancelling during submission can leave the controller waiting for GPU work as it drops the session.

We compared the priority scheduler at `3b709067` with the handoff in `8b215c00`. The latter gives controllers already queued for background work up to 64 µs after foreground EOS for the host to send a command. The original aging deadline still applies. Each waiter gets one such window. Foreground work remains eligible. A later fix suppresses the window if a raw channel discards EOS. All measured foreground replies reached the caller.

Run the [two-model command](#reproduce-the-comparison) at each revision in both role assignments. We ran the control with Qwen first and reversed the order for the handoff. Each cell below uses 20 measured pairs after one warmup, on the shared M4 Pro with Metal. All 80 pairs matched their idle greedy output. Both models made progress during every overlap.

### What the caller and scheduler waited for

The call clock surrounds `Canceller::cancel()`. The release clock runs from the stop signal to controller slot release, including synchronous cleanup. Both use whole microseconds, so a value of zero is below the resolution of the recording. The table reports p95, with release converted to milliseconds. The final column sums steps completed after the caller's final peer count sample, just before cancellation. That count includes failed steps and can include a step already in progress.

| Background model | Build | Call (µs) | Release (ms) | Releases ≥20 ms | Later steps |
| --- | --- | ---: | ---: | ---: | ---: |
| Llama | [Control](qwen-handoff-1.jsonl) | 1 | 24.480 | 10/20 | 13 |
| Llama | [Handoff](qwen-handoff-2.jsonl) | 9 | 10.292 | 1/20 | 1 |
| Qwen | [Control](llama-handoff-1.jsonl) | 1 | 23.831 | 5/20 | 13 |
| Qwen | [Handoff](llama-handoff-2.jsonl) | 5 | 17.647 | 1/20 | 2 |

Both revised misses included another step. The longest release took 22.409 ms on Llama and 22.871 ms on Qwen. The handoff cannot interrupt a submitted GPU batch.

### Foreground latency during this comparison

| Foreground model | Build | Idle p95 (ms) | Competing p95 (ms) | Competing / idle | Minimum peer progress (steps) |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen | Control | 292.352 | 416.823 | 1.43× | 2 |
| Qwen | Handoff | 522.188 | 633.071 | 1.21× | 4 |
| Llama | Control | 1,573.458 | 1,853.632 | 1.18× | 18 |
| Llama | Handoff | 1,607.243 | 2,105.708 | 1.31× | 19 |

Foreground latency increased for both models. The host's one-minute load average was 13.09 before the control, 27.37 between builds and 143.21 after the handoff run. These single launches cannot isolate the runtime's effect on foreground latency or qualify a release target. Repeat in alternating order under stable load before drawing that conclusion.

### Random arrivals under heavy load

We repeated the [randomized probe](#repeat-a-launch) on each model with `--features validation`, normal process priority and no shared permit. This run included the delivery fix at `df1f3c4c`. Each phase had a warmup and 30 measured trials. The host's one-minute load average rose from 134.87 before the build to 337.98 after both launches. Treat this as a stress sample. The earlier A/B results used different load conditions and reduced process priority.

| Model | Phase | Cancel call p95 (µs) | Cancel through finish p95 (ms) | Slot release p95 (ms) | Longest native call excluding cleanup (ms) |
| --- | --- | ---: | ---: | ---: | --- |
| [Qwen](qwen-cancel-5.jsonl) | Prefill | 16 | 31.538 | 28.408 | 43.490 prefill wait |
| Qwen | Decode | 5 | 6.581 | 6.541 | 26.430 decode |
| [Llama](llama-cancel-5.jsonl) | Prefill | 27 | 22.626 | 22.539 | 24.497 prefill wait |
| Llama | Decode | 7 | 14.013 | 13.986 | 28.269 prefill wait |

The native peak includes prompt processing during decode trials. Both prefill runs missed the 20 ms release target. All 60 measured prefill stops recorded `prefill_cleanup`. Its maximum duration was 18.587 ms on Qwen and 25.641 ms on Llama. Teardown can wait for native work when cancellation interrupts submission. These durations are already included in the release clock.

## Time to first text

The [paired test](../../../../tests/first_text.rs) compares the default Responsive policy with [FirstText](../../../../docs/embedded-runtime.md#favor-earlier-text-on-a-quiet-device). We ran the two release runtimes in one process with both models resident, one copy per policy, 4,096 tokens of context, greedy sampling and thinking disabled. Each model used Metal for 29 of 29 layers. The starting policy alternated after one warmup pair. Each row summarizes 20 measured pairs. The system load average over one minute was 23.31 before Qwen, 17.49 between models and 27.08 after Llama.

The caller clock starts before constructing the turn. First text means the first nonempty text delta. Total time ends after the stream finishes. The first three cases form a conversation with a repeated word. Each reply used one completion token. The short and longer additions reused a verified prefix in memory. The essay starts a separate session and emits 64 completion tokens. A fresh session here excludes model loading.

| Model and case | Rendered tokens | Median batches | Median first text (ms) | p95 first text (ms) | Median total (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen](qwen-first-text.jsonl) fresh, 512 repetitions | 574 | 17 → 9 | 292.1 → 197.3 | 329.0 → 216.2 | 295.9 → 201.2 |
| Qwen warm, 32 more | 617 | 1 → 1 | 20.6 → 20.6 | 22.8 → 23.2 | 23.7 → 24.1 |
| Qwen warm, 96 more | 724 | 5 → 2 | 60.6 → 40.3 | 65.6 → 42.3 | 63.8 → 43.7 |
| Qwen essay | 63 | 4 → 1 | 73.5 → 61.9 | 83.9 → 71.2 | 306.8 → 304.8 |
| [Llama](llama-first-text.jsonl) fresh, 512 repetitions | 588 | 73 → 10 | 1,389.0 → 750.3 | 1,457.7 → 803.8 | 1,399.6 → 761.6 |
| Llama warm, 32 more | 631 | 1 → 1 | 81.1 → 79.3 | 91.3 → 87.6 | 91.6 → 91.6 |
| Llama warm, 96 more | 738 | 14 → 2 | 252.1 → 158.6 | 273.1 → 176.6 | 264.4 → 170.1 |
| Llama essay | 77 | 10 → 2 | 229.5 → 147.2 | 241.2 → 170.9 | 969.7 → 891.6 |

All 160 measured pairs matched on final text, prompt and output counts, reuse and finish reason. On the essays, each arm delivered 64 text events and 64 completion tokens. Dividing 63 intervals by the time between the first and last text deltas gives median delivery rates of 266.1 → 258.8 tokens/s on Qwen and 85.3 → 84.7 on Llama. This includes streaming and scheduling. Neither model showed a sustained delivery gain. No conclusion about raw backend throughput follows from this sample.

The larger batches shortened the wait on longer prompts. Both short follow-ups already fit in a single batch. This short history cannot establish the 2,048-token history target. An earlier Llama essay stopped at “Eco” in “Ecosystem” and had no usage. We rejected that run and repeated both models after the [stop and usage regression](../../../../tests/stop_usage.rs) passed.

The paired binary SHA-256 was `1ca9a8070c6a42dd3d8fef7c8ded8312c74e9841b9786278d824a2f3234611bb` on the development branch after `2a2ab27c`. After measurement the test gained a bounded wait for counter publication outside the timed interval. The llama.cpp filter constructor was factored into a helper. These changes appear with the stop fix at `bc3a5eb6` and the policy at `8d008704`. We reran two measured pairs per case on each model after the changes. All 16 matched. These functional checks are excluded from the timing table.

Run from the repository root with the pinned Qwen path in `PIO_TEST_MODEL` and a fresh output file. For Llama set the corresponding model path and use `llama-3.2-3b-instruct`.

```sh
PIO_SCHEDULER_TRIALS=20 GEN2_FIRST_TEXT_MODEL=qwen3-0.6b \
GEN2_FIRST_TEXT_OUTPUT=qwen-pair.jsonl cargo test --release --locked --offline \
  --features validation --test first_text -- --ignored --test-threads=1
python3 -B benches/responsiveness.py qwen-pair.jsonl
```

### Cancellation cost of FirstText

We ran the [randomized cancellation probe](../../../../tests/responsiveness.rs) with the same release features. We measured Responsive on Qwen then Llama, followed by FirstText on Llama then Qwen. Each launch had 30 measured trials per phase after warmup. See [the offset protocol](#cancellation) for how we chose the cancellation instant. Reaching the same step number may take longer or consume more prompt tokens under FirstText. The probe measures early arrivals after a step, with no concurrent requests.

| Model | Policy | Prefill release p95 (ms) | Decode release p95 (ms) | Prefill cancel call p95 (µs) |
| --- | --- | ---: | ---: | ---: |
| Qwen | [Responsive](qwen-cancel-responsive.jsonl) | 17.469 | 4.435 | 4 |
| Qwen | [FirstText](qwen-cancel-first-text.jsonl) | 17.269 | 4.146 | 6 |
| Llama | [Responsive](llama-cancel-responsive.jsonl) | 22.861 | 12.108 | 6 |
| Llama | [FirstText](llama-cancel-first-text.jsonl) | 72.773 | 12.249 | 4 |

Each FirstText prefill trial recorded a 64-token adaptive batch on Metal. During Llama prefill, the longest synchronization was 78.660 ms and the longest cleanup was 65.345 ms. A quick return from the cancel call leaves the controller waiting on work already submitted. Both Llama policies missed the 20 ms prefill release target. The [host pressure test](../../../../tests/host_pressure.rs) on both models recorded a 64-token batch followed by batches of at most eight tokens in the same turn after a severe pressure update.

The cancellation binary SHA-256 was `407bff8e31cc4597eaa373a0c04c5c0b38171c1dc30fd0da8db2a626b02a778c`. Repeat the commands for each pinned GGUF in `PIO_TEST_MODEL`, using distinct output paths.

```sh
env -u GEN2_CANCEL_FIRST_TEXT PIO_SCHEDULER_TRIALS=30 GEN2_LATENCY_OUTPUT=responsive.jsonl \
  cargo test --release --locked --offline --features validation --test responsiveness -- --ignored --test-threads=1
GEN2_CANCEL_FIRST_TEXT=1 PIO_SCHEDULER_TRIALS=30 GEN2_LATENCY_OUTPUT=first-text.jsonl \
  cargo test --release --locked --offline --features validation --test responsiveness -- --ignored --test-threads=1
python3 -B benches/responsiveness.py responsive.jsonl first-text.jsonl
```

## Preparing a known prompt

The [release probe](../../../../tests/prompt_latency.rs) tests an app that knows the conversation before the user types the next question. With each pinned GGUF, two runtimes held identical model weights on Metal with 29 of 29 layers offloaded, two session slots, 4,096 tokens of context and `FirstText` enabled. Each comparison used four routes. We rotated the starting route and reversed the order after every four trials. Each route occupied each position four to six times across 20 measured comparisons. Trial zero was warmup.

* **Ordinary** disabled the scoped cache. This route could use 64-token adaptive batches.
* **Shared** enabled ordinary input checkpoints with a 128 MiB memory limit and began empty. Shared prompts use aligned batches up to 32 tokens to maintain reproducibility.
* **Ready** used the same shared configuration after the worker prepared the known input. The real turn consumed the verified checkpoint.
* **Withdrawn** completed preparation, revoked the hint and checked that memory usage returned to zero. The request then ran with an empty shared cache.

Before each route, the test cleared the scoped cache and reconstructed the same serialized history. A system message and a user message gave a code word and 704 repetitions of another word. Only the actual turn supplied the question. The limit was 64 output tokens with greedy sampling and thinking off. Every route had to stop naturally and return the same text as the others. After removing punctuation and case differences, the only accepted answers were “river” and “the code word is river”. An earlier eight-token limit cut off the Qwen run at the budget boundary. We excluded those timings and repeated both models. [Replay](../../../responsiveness.py) also checks matching usage and finish reasons, actual reuse, checkpoint bytes, completed batch counts, discarded work and ordering. The files store timings, counters and the results of both answer checks. They omit the conversation.

Both caller clocks start immediately before turn construction. The first ends at the first nonempty text delta. The second ends when the stream finishes. Both exclude earlier worker time. The worker interval starts at `prepare` and includes controller slot release. The serial figure adds worker time to stream completion within each trial before taking the median. It estimates the cost of starting preparation after the question arrives.

| Model and route | Median first text (ms) | p95 first text (ms) | Median total (ms) | p95 total (ms) | Median worker (ms) | Median serial total (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen](qwen-prompt-routes.jsonl) ordinary | 235.8 | 256.4 | 265.6 | 288.3 | — | — |
| Qwen shared | 309.7 | 332.2 | 340.3 | 371.1 | — | — |
| Qwen ready | 67.3 | 80.9 | 98.1 | 116.3 | 289.0 | 386.5 |
| Qwen withdrawn | 305.4 | 326.8 | 335.2 | 357.2 | 289.2 | 630.5 |
| [Llama](llama-prompt-routes.jsonl) ordinary | 916.2 | 1,024.8 | 992.5 | 1,103.9 | — | — |
| Llama shared | 1,037.5 | 1,133.8 | 1,113.5 | 1,218.8 | — | — |
| Llama ready | 92.0 | 98.1 | 167.8 | 178.4 | 992.8 | 1,156.6 |
| Llama withdrawn | 1,061.4 | 1,166.3 | 1,141.1 | 1,251.2 | 1,004.0 | 2,127.0 |

All 40 comparisons matched across all four routes. Every prepared request beat its ordinary counterpart on first text and completion. With preparation, 20 of 20 Qwen and 19 of 20 Llama requests delivered first text within 100 ms. The entire answer arrived in under 100 ms for 14 of 20 Qwen and 0 of 20 Llama requests.

Qwen reused 704 of 748 tokens and generated eight. Llama reused 736 of 766 and generated seven. Checkpoints occupied 77.01 and 80.51 MiB respectively. Withdrawing all 20 predictions per model discarded 14,080 and 14,720 prepared tokens.

From first text to stream completion, Qwen took a median 29.6 ms on the ordinary route and 29.7 ms on the ready route. Llama took 77.3 and 75.2 ms respectively. These intervals include delivery and teardown. Most of the saving came before the first text. The [64-token test](#time-to-first-text) measures sustained delivery separately.

Worker p95 was 310.6 ms on Qwen and 1,042.3 ms on Llama. Starting preparation after submission increased median wait on both. Enabling shared prompts also made cold turns slower. As a rough estimate, a mix of ready hits and cold shared misses beats ordinary mean completion time above 31% hits on Qwen and 13% on Llama. The threshold is `(shared mean − ordinary mean) / (shared mean − ready mean)` using the replay's `total_mean_us`. This assumes preparation runs entirely in spare time. It excludes energy, contention and interrupted work. Measure actual lead times and miss costs in the host before enabling hints.

The binary SHA-256 was `2f24f4c7c8080fa55e4eeaadead37f3649c1da56dd482c47df8371eb60db9e94` with the runtime at `54e8901e`. The shared M4 Pro's one-minute load average was 10.30 before Qwen, 8.24 between models and 4.85 after Llama. These are repeated short questions on one machine. The sample cannot qualify the 2,048-token retained-history target or predict a deployment hit rate.

Run the following from the repository root with the pinned GGUF in `PIO_TEST_MODEL`. Give each run a fresh output path. For Llama use `GEN2_FIRST_TEXT_MODEL=llama-3.2-3b-instruct`.

```sh
PIO_SCHEDULER_TRIALS=20 GEN2_FIRST_TEXT_MODEL=qwen3-0.6b \
GEN2_PROMPT_OUTPUT=qwen-prompt-routes.jsonl cargo test --release --locked --offline \
  --features validation --test prompt_latency -- --ignored --test-threads=1
python3 -B benches/responsiveness.py qwen-prompt-routes.jsonl
cargo test --release --locked --offline --features validation \
  --test prompt_hint -- --ignored --test-threads=1
```

## Preparing a growing input

An app can prepare the start of a long message and [extend the checkpoint](../../../../docs/embedded-runtime.md#prepare-text-while-the-input-grows) while the user adds text. We tested how soon an update is ready and how long the user waits if both preparation steps finish before submission.

Extension finished sooner than replacement in all 204 paired updates. With a completed update, both methods delivered similar foreground latency. Without lead time, the median serial estimates for both methods exceeded the cold completion time on both models.

The [probe](../../../../tests/prompt_latency.rs) started each route with the same serialized empty conversation, a resident model, two context slots and an empty 128 MiB shared prompt cache. An instruction asked for a fruit in one word. The first draft included 256 repetitions of the fruit, the second included 512, and the final message added the question. The input was one user message. Only the final submission ran generation.

- **Cold** used the shared cache with no prepared checkpoint.
- **Early** prepared the first draft only.
- **Extend** restored the first checkpoint, processed eight more 32-token batches and published the new checkpoint.
- **Replace** revoked the first hint, then prepared the second draft from the beginning.

### Worker time

The update clock runs from the decision to extend or replace until the worker returns. It includes revocation for replacement. All times are in milliseconds. Each paired saving subtracts the update time for extension from that for replacement in the same trial. The final column gives p95 to first text **after submission** for extension in each launch.

| Model and launches | Extend p50 / p95 | Replace p50 / p95 | Paired saving p50 | Faster updates | First text p95 by launch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen [1](qwen-growing-1.jsonl), [2](qwen-growing-2.jsonl), [3](qwen-growing-3.jsonl) | 134.4 / 141.2 | 230.0 / 238.9 | 94.7 | 102/102 | 60.3, 62.6, 65.4 |
| Llama [1](llama-growing-1.jsonl), [2](llama-growing-2.jsonl), [3](llama-growing-3.jsonl) | 367.8 / 402.2 | 767.5 / 851.5 | 396.5 | 102/102 | 96.6, 90.2, 92.7 |

### What the caller waited for

The clock starts before turn construction and ends at the first nonempty text delta or at stream completion. Counts under 100 ms are out of 102 per route. Worker time is the median sum of both preparation calls where applicable. The serial estimate adds each trial's worker time and completion time before taking the median. It illustrates the cost if the application waits for preparation instead of overlapping it with input. The last column estimates the maximum simultaneous prepared checkpoint payload from the published sizes. It excludes native contexts, allocator overhead and unrelated cache entries. A cold turn can also save an ordinary checkpoint.

| Route | First p50 | First p95 | First <100 ms | Complete p95 | Complete <100 ms | Worker p50 | Serial complete p50 | Prepared MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen cold | 243.1 | 252.1 | 0 | 285.4 | 0 | 0.0 | 274.5 | 0.0 |
| Qwen early | 147.2 | 150.6 | 0 | 182.5 | 0 | 135.5 | 314.4 | 31.5 |
| Qwen extend | 58.3 | 62.6 | 102 | 95.4 | 102 | 269.9 | 359.6 | 91.0 |
| Qwen replace | 58.0 | 63.5 | 102 | 95.0 | 102 | 365.6 | 455.1 | 59.5 |
| Llama cold | 809.5 | 896.1 | 0 | 908.0 | 0 | 0.0 | 819.6 | 0.0 |
| Llama early | 411.9 | 445.7 | 0 | 456.2 | 0 | 437.9 | 859.7 | 35.0 |
| Llama extend | 86.3 | 93.1 | 102 | 104.2 | 80 | 804.9 | 901.9 | 98.0 |
| Llama replace | 86.2 | 95.8 | 101 | 106.6 | 78 | 1205.3 | 1303.7 | 63.0 |

Qwen reused 288 or 544 tokens of a 579-token rendered prompt. Llama reused 320 or 576 of 593. Extension and replacement offered the same final prefix. Replacement discarded 288 or 320 tokens of early work per trial. Extension kept both buffers charged until publication. It required more spare memory.

All 816 measured replies were correct, stopped naturally after one token and matched across routes on text and token counts. We rotated the starting route and reversed the order every four trials. We excluded the first group in each process and pooled individual turns across three processes per model. Greedy sampling, reasoning off, a 64-token output limit and a 4,096-token context were fixed. No real typing, edit frequency, energy savings or production hit rate was measured. This is a new conversation with time to prepare, separate from the [retained 2K history](#time-inside-the-first-token).

### Repeat the growing input experiment

We ran Llama then Qwen three times on an M4 Pro on AC power, with all 29 layers on Metal. The one-minute host load at the start and end of launches ranged from 1.16–4.03. No thermal warnings were recorded at those checks. All launches used release executable SHA-256 `7c09b7d430a76aa365bfdda20ec66ec3a1d6cf5ba2e50d89542a4438c3bbf73b` and native revision `8642541b255bfb5dc39cd351a178be09013a55d6`. The release build included the worker and cache changes. Later tests and replay code do not affect the timed executable.

Set `LLAMA_GGUF` and `QWEN_GGUF` to the [pinned files](../../../fixtures/embedded/models.json). Use a new output directory.

```sh
set -eu
out=$(mktemp -d)
for run in 1 2 3; do
    for model in llama qwen; do
        if [ "$model" = llama ]; then
            path=$LLAMA_GGUF
            id=llama-3.2-3b-instruct
        else
            path=$QWEN_GGUF
            id=qwen3-0.6b
        fi
        PIO_TEST_MODEL="$path" GEN2_FIRST_TEXT_MODEL="$id" PIO_SCHEDULER_TRIALS=34 \
          GEN2_GROWTH_OUTPUT="$out/$model-growing-$run.jsonl" \
          cargo test --release --locked --offline --features validation \
            --test prompt_latency growing_prompt_latency -- --ignored --exact --test-threads=1
    done
done
for model in llama qwen; do
    python3 -B benches/responsiveness.py --growth-series "$out/$model"-growing-*.jsonl
done
```

## First text and completion for one-token replies

On this digit-copy task, Llama completed the correct answer sooner when the host disabled Gen2's built-in Pio context. Qwen answered **none of the four unseen digits correctly** with that setting. The default stays unchanged. A fast first token alone would miss both the cost of stopping and the quality regression.

The [probe](../../../../tests/reply_completion.rs) asks “The code is 6. Reply with the single digit and nothing else.” with a varying digit. Each launch got a fresh runtime and a resident, verified model. Each turn started a new session, used greedy sampling, disabled thinking and had an eight-token cap. All turns emitted one text event and one token and stopped naturally. Each file contains the actual synthetic answers. A wrong digit counts as a failed measurement even if the turn stopped normally.

After one warmup, the first 60 turns cycled through digits 0–5. The test froze the linear and [empirical forecasts](../../../../docs/embedded-runtime.md#forecast-a-complete-reply) before the next 34 turns, which cycled through digits 6–9. These are **four distinct checks** repeated eight or nine times each. The first 60 and last 34 counts below exclude warmup. Each table entry gives launch 1 then launch 2.

| Model and built-in context | Input tokens | Correct / 60 | Correct / 34 | First text p95 (ms) | Completion p50 (ms) | Completion p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama on [1](llama-digit-true-1.jsonl), [2](llama-digit-true-2.jsonl) | 82 | 60, 60 | 34, 34 | 212.0, 215.3 | 217.2, 220.4 | 222.4, 225.3 |
| Llama off [1](llama-digit-false-1.jsonl), [2](llama-digit-false-2.jsonl) | 50 | 60, 60 | 34, 34 | 127.4, 133.8 | 135.4, 140.9 | 137.5, 143.9 |
| Qwen on [1](qwen-digit-true-1.jsonl), [2](qwen-digit-true-2.jsonl) | 68 | 30, 30 | 17, 17 | 54.1, 54.3 | 55.6, 56.0 | 57.1, 57.4 |
| Qwen off [1](qwen-digit-false-1.jsonl), [2](qwen-digit-false-2.jsonl) | 27 | 20, 20 | 0, 0 | — | — | — |

Timing columns cover only correct checks. The caller clock runs from before turn construction through the first nonempty text delta or through stream completion. It excludes model loading, request setup before the turn and the test's answer check. Times for failed turns remain in the files. With the built-in prompt, Qwen answered 7 and 8 correctly but returned 1 for 6 and 9. Without it, Qwen returned 1 on every check. No Qwen launch would qualify a promotion. The disabled case also fell short of the 30 successes needed for a forecast.

### Error against caller completion

The forecasts use the execution report clock from the training turns. The linear calculation for a single token ends at median first text. The empirical calculation uses median whole-turn time. We scored both against the later caller clock. Each number is the median absolute percentage error across correct checks in that launch.

| Model and built-in context | Linear error | Empirical error |
| --- | ---: | ---: |
| Llama on | 7.12%, 6.66% | 2.54%, 2.02% |
| Llama off | 7.24%, 7.91% | 0.67%, 0.79% |
| Qwen on | 5.44%, 6.23% | 0.64%, 0.56% |

The historical p95 was less reliable as a limit on future latency. With the built-in prompt, 14/34 and 25/34 correct Llama checks finished within the training p95. With it disabled, 34/34 and 28/34 did. On Qwen with the prompt, the counts were 15/17 and 17/17. These compare the caller's completion clock against the frozen training report p95.

The planner's one-token duration tie-breaker uses the observed **p95** through completion over the 60 pooled measurements for a qualified pair. Qualification checks each 30-sample window separately. The [ranking test](../../../../tests/verified_calibration.rs) uses synthetic timings and energy to check that distinction. These live runs supplied no energy readings and did not switch models. Neither a general task accuracy claim nor a decode throughput improvement follows from this test.

For longer replies, [replaying](../../../../tests/latency_forecast.rs) the four [naturally stopped sentence runs](../README.md#forecast-short-replies-that-end-naturally) gave mixed results. With empirical medians, Qwen's errors were 10.19% and 9.80% versus 12.47% and 9.37% with the length model. Llama's were 7.00% and 11.94% versus 7.01% and 11.94%. These are retrospective comparisons on existing data.

### Repeat the digit comparison

The series ran on one shared 64 GB M4 Pro on AC power, with 29 of 29 layers on Metal, context 2048 and native revision `8642541b255bfb5dc39cd351a178be09013a55d6`. Release test binary SHA-256 was `37dc6e36c0e690a9d9b58211c49480d1b2900bfceff83f62817dd11087a997f7`. The built-in prompt includes the device and local date, so even the token counts can change. The first pilot stopped on an incorrect Qwen response. Subsequent pilots recorded misses and tested the process override. The table uses only the eight launches with the explicit runtime setting, in the order below.

Use the pinned [model files](../../../fixtures/embedded/models.json) and set `QWEN` and `LLAMA` to their local paths. Run from the repository root with the process override unset.

```sh
out=$(mktemp -d)
for pair in qwen-true llama-false llama-true qwen-false qwen-false llama-true llama-false qwen-true; do
    model=${pair%-*}
    id=qwen3-0.6b
    file="$QWEN"
    if [ "$model" = llama ]; then
        id=llama-3.2-3b-instruct
        file="$LLAMA"
    fi
    label="$model-digit-${pair#*-}"
    run=1
    if [ -f "$out/$label-1.jsonl" ]; then run=2; fi
    GEN2_FIRST_TEXT_MODEL="$id" PIO_TEST_MODEL="$file" GEN2_DIGIT_META="${pair#*-}" \
        GEN2_COMPLETION_OUTPUT="$out/$label-$run.jsonl" \
        cargo test --locked --offline --release --features validation \
        --test reply_completion -- --ignored --exact forecast_naturally_stopped_digits \
        --nocapture --test-threads=1
done
python3 -B benches/responsiveness.py "$out"/*.jsonl
```

## Forecasting the time left for input preparation

A worker can take a [publication deadline](../../../../docs/embedded-runtime.md#decide-whether-a-hint-has-time-to-finish). The planner estimates the work left after setup, rendering and token checks. Its clock runs from that decision through the checkpoint copy, including parent restore when applicable. The worker clock runs from the call through return, including setup and cleanup. Neither clock measures time to first text.

On the shared 64 GB M4 Pro on AC power, each pinned model ran in its own release process, Qwen first. Both offloaded 29 of 29 layers to Metal. The runtime had two slots, a 128 MiB shared prompt cache, a 4096-token context and reasoning off. The executable SHA-256 was `4aa6d217ffeb7d4ae5bba155f12ef09c0e71eb6622aaf99014b0e94c85541a8d` with native revision `8642541b255bfb5dc39cd351a178be09013a55d6`.

Each trial began with an empty conversation and a message containing 256 repetitions of a fruit name. The update added 256 more. Qwen saved 288 then 544 tokens, Llama 320 then 576. After 60 pairs, we checked 30 more. The base stayed identical. Each update replaced one word with “green” at a different position among the first 30 words of the added text. The lengths stayed fixed. Each worker had ten seconds to finish.

The frozen forecast uses the lower median of the first 60 measurements for all 30 checks, computed offline. The rolling forecast uses each live decision from the previous 60 attempts. Each error column gives the median absolute percentage error against measured remaining work. These are repeated inputs on one device, with overlapping rolling windows.

| Model and operation | Frozen forecast (ms) | Median work (ms) | Median worker call (ms) | Frozen error | Rolling error |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen](qwen-lead-1.jsonl) base | 99.143 | 99.035 | 135.875 | 0.43% | 0.40% |
| Qwen update | 96.083 | 96.107 | 133.198 | 0.32% | 0.30% |
| [Llama](llama-lead-1.jsonl) base | 404.360 | 409.976 | 448.086 | 1.37% | 1.23% |
| Llama update | 333.821 | 336.981 | 373.883 | 0.97% | 1.36% |

Before training, a zero-length deadline expired before dispatch. After warmup and cache clear, a 50 ms deadline on the longer input without a parent expired after two batches on Qwen and one on Llama. Those calls returned in 60.762 and 76.177 ms respectively and published nothing. This illustrates how a native batch can overrun a deadline.

After training, each model declined a 50 ms base and a 50 ms extension before any parent copy or prompt batch. Only 13–16 ms remained at decision time. The worker calls took 36.011 and 37.950 ms on Qwen, 35.463 and 36.299 ms on Llama. The untrained test had a different prefix and parent length, so subtracting its elapsed time would give a misleading speedup. The foreground turn reused the parent after the rejected extension, answered correctly in one token and matched a cold greedy turn in text, usage and natural stop. Clearing the cache reset the forecast.

This probe checks the time veto after 60 successful calls per operation with generous deadlines. It does not test decisions near the cutoff. Repeated timeouts alone cannot produce a forecast. A separate cache unit test checks the space veto. Energy savings, predictions across workloads and full response latency remain unmeasured here.

### Repeat the deadline experiment

Use the local GGUF files in the [fixture manifest](../../../fixtures/embedded/models.json). Set `QWEN` and `LLAMA` to the respective file paths. Run from the repository root on Metal.

```sh
out=$(mktemp -d)
for model in qwen llama; do
    id=qwen3-0.6b
    path_to_model="$QWEN"
    if [ "$model" = llama ]; then
        id=llama-3.2-3b-instruct
        path_to_model="$LLAMA"
    fi
    GEN2_FIRST_TEXT_MODEL="$id" PIO_TEST_MODEL="$path_to_model" \
        GEN2_LEAD_OUTPUT="$out/$model-lead-1.jsonl" \
        cargo test --offline --locked --release --features validation \
        --test prompt_deadline -- --ignored --exact \
        timed_worker_predicts_from_earlier_publications --nocapture --test-threads=1
done
python3 -B benches/responsiveness.py "$out"/*-lead-1.jsonl
```

## Measured prefill

The [planner](../../../../docs/embedded-runtime.md#choose-a-batch-size-from-measured-turns) compares `Responsive` with `FirstText` for one prompt length and retained-prefix length on a resident model. Both trial arms wait for the final Metal batch. The caller clocks start before turn construction with an empty session. The first ends at the first nonempty text delta. The second ends after the caller finishes the stream and observes controller release. Each arrow compares Responsive with FirstText. The [retained 2K history](#history-reuse) is a different workload.

The [test](../../../../tests/prefill_calibration.rs) asked for a repeated fruit in one word. It used 128 repetitions, greedy decoding, reasoning off, a four-token cap, 4,096 context tokens and a 4,096 MiB managed budget. Each row includes 60 fresh pairs after one warmup. The starting arm alternated. Each measured answer had to stop naturally, identify the fruit, and match the other arm exactly. One run used Qwen then Llama. We repeated in reverse order with an extra check at 20 ms. Both models used 29 of 29 layers on Metal.

| Model and run | Prompt tokens | Median steps | Median first text (ms) | p95 first text (ms) | p95 through slot release (ms) | Mean process energy (mJ) | Longest FirstText step (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen 1](qwen-prefill.jsonl) | 190 | 6 → 3 | 103.5 → 80.9 | 112.1 → 84.5 | 115.0 → 87.7 | 166.2 → 148.1 | 19.1 |
| [Qwen 2](qwen-prefill-repeat.jsonl) | 190 | 6 → 3 | 103.1 → 80.2 | 111.5 → 83.6 | 114.5 → 86.8 | 169.5 → 151.3 | 18.5 |
| [Llama 1](llama-prefill.jsonl) | 204 | 26 → 4 | 507.3 → 339.6 | 619.4 → 416.6 | 633.9 → 431.1 | 173.1 → 129.4 | 173.0 |
| [Llama 2](llama-prefill-repeat.jsonl) | 204 | 24 → 4 | 479.0 → 255.5 | 498.7 → 285.6 | 508.8 → 296.4 | 239.1 → 150.4 | 80.3 |

The planner evaluates p95 first text from the report and mean energy per turn in separate windows of 30 pairs. The latency clock starts at dispatch. Process energy covers turn creation through slot release. We used [the macOS process meter](../../../../tests/calibration_matrix/meter.rs) to exercise the decision. This reading cannot establish GPU or whole-device energy savings. A second profile received the same records without energy and declined promotion.

**Qwen completed 119 of 120 FirstText trials in under 100 ms**, including stream completion and controller release. Responsive completed four within that time. Llama had no sub-100 ms replies in either arm. Each answer contained just one token. This fixture tests a short decision with a known answer.

All 240 scored pairs matched. With a 250 ms step budget, all four profiles selected FirstText for the matching prompt. A one-token addition triggered a live fallback before the first large batch. A zero budget vetoed it at dispatch. On the repeats, a 20 ms budget admitted Qwen (18.5 ms observed maximum) and retained Responsive for Llama (80.3 ms). These are individual dispatch checks after the trials.

The probe checked two additional appends per launch. Both modes had to reuse the same prefix and process exactly the remaining tokens. These checks do not establish a latency distribution for warm appends. The measured step maximum is historical. A different live batch can take longer, and the controller can switch back only at a boundary.

The first release test binary at `dd1173c5` had SHA-256 `e592347d5e173b890ee103447f59ad95e081be73e5725d1266942256a0e3fdd5`. The repeat at `cf9257a5` used `99b7106961fe991c737a7fc2e85029e2d3df7040d7796cab83ae6fe7e3b48828`. Both used the pinned native revision and shared host listed above. Host load and thermals were uncontrolled. These repeated prompts have no held-out task accuracy or device coverage.

Set `PIO_TEST_MODEL` to the matching local GGUF and use a fresh output path. For Llama set `GEN2_FIRST_TEXT_MODEL` to `llama-3.2-3b-instruct`. Replay checks the recorded model, clocks, usage, energy, rolling decisions and actual batch counts.

```sh
GEN2_FIRST_TEXT_MODEL=qwen3-0.6b GEN2_PREFILL_OUTPUT=trial.jsonl \
  cargo test --release --offline --locked --features llama-dflash2 \
    --test prefill_calibration -- --ignored --test-threads=1
python3 -B benches/responsiveness.py trial.jsonl
```

### Short prompts in one batch

For a fresh 41-token prompt, the planner selected one batch on Qwen. The median paired saving through slot release was 9.08 ms over 68 comparisons. Every pair favored the measured plan, with savings from 6.19 to 23.71 ms. For Llama, the 64-token batch exceeded the 20 ms budget in both launches. Both arms kept responsive sizing. A 20 ms budget controls admission based on previous measurements. A live step can exceed it. The longest planned Responsive step on Llama took 23.4 ms.

The [probe](../../../../tests/prefill_calibration.rs) used a resident model, a fresh session for each scored reply, a 4,096-token context, a four-token cap and greedy sampling with reasoning and the built-in meta prompt disabled. Each launch alternated 60 scored training pairs after one warmup pair. It froze the profile and alternated 34 additional pairs after one warmup. Each model ran twice on the shared AC-powered M4 Pro in reverse model order on the second pass. The release executable digest starts with `ffdbdde70ae1`. Builds were active during part of the run.

| Model and launch | Median training steps, responsive → FirstText | Longest FirstText step | Selected policy | Median through release, default → planned | Planned p95 through release |
| --- | ---: | ---: | --- | ---: | ---: |
| [Qwen 1](qwen-short-prefill-1.jsonl) | 3 → 1 | 17.4 ms | FirstText | 62.2 → 52.7 ms | 59.0 ms |
| [Qwen 2](qwen-short-prefill-2.jsonl) | 3 → 1 | 17.3 ms | FirstText | 61.6 → 52.7 ms | 55.4 ms |
| [Llama 1](llama-short-prefill-1.jsonl) | 8 → 1 | 68.4 ms | Responsive | 184.5 → 185.0 ms | 193.5 ms |
| [Llama 2](llama-short-prefill-2.jsonl) | 8 → 1 | 70.6 ms | Responsive | 183.6 → 184.6 ms | 187.9 ms |

Each scored reply had to return the exact lowercase word and stop naturally after one token. All 240 training pairs and 136 subsequent pairs passed. Training used 16 repetitions of “apple” and the later task used “blue”. Both words had been tried while selecting the instruction. An earlier instruction produced formatted or truncated answers. The selected instruction also failed on a longer 153-token Qwen pilot. These measurements apply only to the tested short inputs. A separate warm append fit in one batch on both arms, and the planner rejected it as calibration evidence. The short series omits the longer workload's cancellation check between batches.

Set `GEN2_FIRST_TEXT_MODEL` and `PIO_TEST_MODEL` as above and use a fresh output path per launch.

```sh
GEN2_PREFILL_SHORT=1 GEN2_PREFILL_PAIRS=60 GEN2_PREFILL_OUTPUT=short.jsonl \
  cargo test --offline --locked --release --test prefill_calibration -- --ignored --test-threads=1
python3 -B benches/responsiveness.py short.jsonl
```

### Choosing prompt batches for complete replies

On the shared M4 Pro, both models kept Responsive with a 20 ms allowance per prompt batch. Qwen missed the cost threshold. Llama qualified on speed and energy, but its longest batch took 71.1 ms. The 20 ms limit governs admission and cannot interrupt a running native call. On the subsequent Llama comparisons the longest responsive steps reached 23.9 ms by default and 24.7 ms with the plan.

The [Metal probe](../../../../tests/prefill_calibration.rs) used the same 16-token copy task to compare first text and completion. The planner scored 60 matched pairs per model in two windows. It alternated which policy ran first. Each arrow below runs from Responsive to FirstText. Both clocks start at dispatch. First text ends at the first visible event and completion ends at the terminal report. Process energy covers turn construction through observed slot release. The process meter cannot establish GPU or whole-device energy savings.

| Model | Window | First text p95 (ms) | Completion p95 (ms) | Mean process energy change |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | 1 | 62.3 → 56.8 | 123.3 → 119.1 | -6.3% |
| Qwen3 0.6B | 2 | 60.7 → 54.2 | 123.3 → 115.0 | -5.3% |
| Llama 3.2 3B | 1 | 181.7 → 106.3 | 345.5 → 267.0 | -15.4% |
| Llama 3.2 3B | 2 | 181.4 → 106.3 | 340.8 → 271.3 | -15.1% |

The two verdicts apply the same rule. Across both windows the selected p95 or mean energy must fall by at least 10%, with the other metric increasing by at most 5%. A candidate must also fit the 20 ms step budget. The next table compares the default with the frozen completion plan on 34 subsequent pairs per model. A responsive plan runs the same policy as the default.

| Model | Input tokens | First text verdict | Completion verdict | Longest candidate step | Applied | Median completion (ms) | p95 completion (ms) |
| --- | ---: | --- | --- | ---: | --- | ---: | ---: |
| [Qwen3 0.6B](qwen-completion-prefill.jsonl) | 38 | KeepControl | KeepControl | 20.8 ms | Responsive | 106.7 → 106.5 | 109.1 → 109.7 |
| [Llama 3.2 3B](llama-completion-prefill.jsonl) | 61 | Candidate | Candidate | 71.1 ms | Responsive | 334.0 → 333.7 | 340.2 → 347.1 |

Each scored turn used a resident model, fresh session, 4,096-token context, 4,096 MiB managed limit, greedy decoding and reasoning off. Each had to match all 16 lowercase words byte for byte and finish at the cap. The [replay](../../../responsiveness.py) checks answer hashes, both latency distributions, energy totals, decisions and prompt batches. Training used “apple” and subsequent turns used “blue”. Both words appeared during prompt design and a smoke test. This checks the decision on one repeatable workload. It does not establish general task quality or cancellation latency.

Run once per pinned model on Apple silicon with the environment above and a new output path.

```sh
GEN2_PREFILL_COPY=1 GEN2_PREFILL_PAIRS=60 GEN2_PREFILL_OUTPUT=completion.jsonl \
  cargo test --offline --locked --release --test prefill_calibration -- --ignored --test-threads=1
python3 -B benches/responsiveness.py completion.jsonl
```

#### When the two objectives disagree

After the 20 ms veto we [retrained on Llama](llama-completion-relaxed.jsonl) and allowed 100 ms per step for the subsequent turns. Use `GEN2_PREFILL_RELAXED=1` with the copy command above and a fresh output file to repeat this configuration. The longest measured training step was 86.6 ms. First text qualified, while completion kept Responsive.

| Window | First text p95 (ms) | Completion p95 (ms) | Mean process energy change |
| --- | ---: | ---: | ---: |
| 1 | 260.7 → 168.2 | 514.5 → 488.6 | -11.0% |
| 2 | 286.3 → 244.3 | 648.3 → 488.7 | -9.5% |

Completion improved enough in the second window alone. Energy improved enough in the first alone. The planner requires the same metric to qualify twice. Both sides therefore ran Responsive on the 34 subsequent pairs. Default and planned completion medians were 381.0 and 383.4 ms. Their p95s were 433.5 and 1,120.4 ms. The one-minute host load average rose from 2.43 to 63.86 during the run. The comparison demonstrates the decision under changing load. It cannot tell us how much time the original qualified profile would have saved at 100 ms.

### Responsive cancellation on the same build

On a separate run with the default policy and no profile, we repeated the [randomized cancellation protocol](#cancellation) at `cf9257a5`. The release test binary had SHA-256 `6809553abe50c9733c0fd73759bd9729af23328997df741e60e77d6e4d59b7a2`. Each cell gives p95 milliseconds across 30 measured cancellations after warmup. The last column reports the longest native interval in prefill trials.

| Model | Prefill release | Prefill terminal | Decode release | Decode terminal | Longest prefill call |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen](qwen-cancel-cf9257a5.jsonl) | 15.527 | 15.551 | 3.842 | 3.856 | 15.480 |
| [Llama](llama-cancel-cf9257a5.jsonl) | 23.120 | 23.142 | 9.994 | 10.017 | 22.775 |

Llama missed the 20 ms release target during prefill. Its longest cleanup took 22.775 ms and its longest synchronization took 22.132 ms. The trial budget controls the choice of larger batches. It cannot guarantee a cancellation bound even on the fallback path.

### Planned turns on a second prompt

Can the planner deliver a correct answer in under 100 ms on input it did not use for calibration? It did so on 34 of 102 Qwen turns. All 34 came from one launch. The default achieved 0 of 102. Llama failed the one-word requirement on both routes.

Each process calibrated on 60 measured pairs asking for the repeated fruit. We froze the profile and changed the question to the repeated color with 128 copies of “blue”. Both prompts rendered to 190 tokens on Qwen or 204 on Llama. We used a 32-token cap throughout each launch, allowing a natural stop even for a sentence. Loading and calibration precede these measurements. Each turn started with an empty conversation on a resident model.

After one warmup pair, 34 pairs alternated which arm ran first. The default arm had no profile. The planned arm used a 20 ms step budget. All six profiles recommended trying larger batches. Five hit `StepBudget` at dispatch. No turn switched policy mid-prompt. Times below are milliseconds. The maximum step comes from the larger calibration batches. The arrows compare default with planned p95, measured from the caller through first text and through observed slot release. The last column measures p95 from cancellation to slot release on separate planned turns.

| Launch | Max step | Selected | First text | Completion and release | Cancel |
| --- | ---: | --- | ---: | ---: | ---: |
| [Qwen 1](qwen-plan-1.jsonl) | 17.8 | FirstText | 111.6 → 84.8 | 115.3 → 88.6 | 17.9 |
| [Llama 1](llama-plan-1.jsonl) | 81.6 | Responsive | 545.5 → 531.8 | 682.5 → 662.0 | 19.1 |
| [Llama 2](llama-plan-2.jsonl) | 86.3 | Responsive | 637.7 → 622.5 | 794.3 → 776.0 | 25.3 |
| [Qwen 2](qwen-plan-2.jsonl) | 25.1 | Responsive | 185.6 → 204.9 | 195.1 → 214.0 | 13.9 |
| [Qwen 3](qwen-plan-3.jsonl) | 40.1 | Responsive | 182.2 → 183.8 | 185.7 → 194.3 | 17.4 |
| [Llama 3](llama-plan-3.jsonl) | 95.7 | Responsive | 559.7 → 568.7 | 695.8 → 690.0 | 24.3 |

Both arms produced identical text in every pair. Qwen gave the right one-token answer every time. Llama used ten tokens each time and never returned just the requested word. The check ignores case, surrounding whitespace and trailing periods. This is a repeated fixture, with a single held-out answer. It cannot establish general task accuracy.

Pooling all three launches, Qwen p95 through release rose from 180.4 to 187.0 ms. The median paired difference in the first launch was a 22.9 ms saving. The other two launches used responsive sizing on both arms and had median differences of 0.8 and 5.2 ms in favor of the default. The evidence supports keeping calibration opt-in. It does not establish a general latency improvement.

Each process also ran one warmup and 30 measured cancellations after observing at least one cooperative step, with a seeded delay of 0 to 15,999 µs. No cancelled turn emitted text. Across 90 cancellations per model, Qwen p95 was 17.444 ms with a 36.228 ms maximum. Llama p95 was 24.265 ms with a 26.718 ms maximum. The [default test](#responsive-cancellation-on-the-same-build) uses different arrival points.

The table follows launch order at `b942c065`. The release test binary had SHA-256 `86b10e9fa02c4ded76032b5df355eb009e5bf0aef7ae26c41173db340d9ec3a4`. One-minute host load averages before launches ranged from 7.57 to 17.49. These measurements do not isolate the cause of the spread.

With the matching local GGUF in `PIO_TEST_MODEL`, repeat in a fresh process and use a fresh output file. For Llama use `GEN2_FIRST_TEXT_MODEL=llama-3.2-3b-instruct`.

```sh
GEN2_PREFILL_HOLDOUT=1 GEN2_FIRST_TEXT_MODEL=qwen3-0.6b GEN2_PREFILL_OUTPUT=plan.jsonl \
  cargo test --release --offline --locked --features llama-dflash2 \
    --test prefill_calibration -- --ignored --test-threads=1
python3 -B benches/responsiveness.py plan.jsonl
```

### Checked labels

For a small, known output domain, the application can [supply the choices](../../../../docs/embedded-runtime.md#stream-a-checked-result). The [test](../../../../tests/checked_labels.rs) uses the color prompt above with 128 repetitions of green, blue or red. It checks the parsed JSON string against the expected color independently of schema validation. Every answer stopped naturally after three tokens. All 480 scored answers were correct.

The [grammar owner](../../../../src/backend/common/grammar.rs) already retained a tokenizer for each loaded vocabulary. The control rebuilt llguidance’s parser factory and its vocabulary slices for every request. The change retains that factory with the vocabulary. Each call still builds a fresh parser from the current schema. The first request after a load still pays for preparation. The first optimized grammar setup took 244–256 ms on Qwen and 215–216 ms on Llama, rounded to whole milliseconds.

We ran two builds in order A, B, B, A on each model. A rebuilt the factory. B reused it. The first two rounds ran Qwen then Llama. The last two reversed model order. Each process loaded one model, warmed each of the three labels once and ran 20 more rounds in fixed order. Every request used a fresh session, greedy sampling, reasoning off, a 32-token cap and a 4,096-token context. The grammar route kept responsive scheduling. Model loading, input string construction and schema declaration precede the task clock. It starts before turn construction and ends when the caller receives the validated answer.

| Model | Builds and raw data | Median setup | Median task | Task p95 | Correct under 100 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen | A [1](qwen-labels-1.jsonl), [4](qwen-labels-4.jsonl) | 180.121 ms | 262.5 ms | 269.9 ms | 0/120 |
| Qwen | B [2](qwen-labels-2.jsonl), [3](qwen-labels-3.jsonl) | 0.170 ms | 81.0 ms | 85.9 ms | 119/120 |
| Llama | A [1](llama-labels-1.jsonl), [4](llama-labels-4.jsonl) | 164.173 ms | 451.1 ms | 471.8 ms | 0/120 |
| Llama | B [2](llama-labels-2.jsonl), [3](llama-labels-3.jsonl) | 0.171 ms | 290.3 ms | 314.5 ms | 0/120 |

The two Qwen B launches had task p95 of 86.0 and 84.4 ms, versus 270.6 and 266.0 ms for A. Llama B had 321.2 and 309.4 ms, versus 471.9 and 466.1 ms for A. Qwen’s slowest B answer took 108.8 ms. Llama’s fastest took 279.4 ms.

The native `grammar_setup` trace covers matcher construction. The backend’s own median first-token clock went from 37.3 to 38.0 ms on Qwen and 217.8 to 225.6 ms on Llama. The large saving came from setup outside that clock. These results measure repeated classification on one Mac. They do not predict free-form generation, a cold start or the retained-history target.

The release binaries had SHA-256 `dad975803d0cacf4f4bd8cdbd4868726c6787f487f8ca2d2efd76b7cef45260f` (A) and `a4eb7bedca8314e7646a13a7be64c4831e1099f20f0839a854d147138825ecc9` (B). The matching sources are `3902e817` (A) and `886983c9` (B). Both included the same harness and controller change. Only B included the factory change. Host load averages before launches ranged from 6.01 to 7.67 over one minute.

In [separate process samples](label-rss.json), the largest observed resident sizes for A and B were 2,012.1 and 1,980.7 MiB on Qwen and 3,583.6 and 3,547.9 MiB on Llama. Each pair records the number of complete output rows and `ps -o rss=` in KiB. We waited 100 ms between polls, with one process per build and model during other test work. This can miss spikes and cannot isolate the factory’s retained bytes. The [ownership checks](../../../../tests/request_schema.rs) verify that eviction releases the prepared vocabulary and that the next constrained request rebuilds it.

Set `PIO_TEST_MODEL` and `GEN2_FIRST_TEXT_MODEL` as above. Replay each file separately. To pool by build, concatenate the two launches’ measured rows after dropping each file’s three warmups. Compute quantiles on individual requests.

```sh
GEN2_FIRST_TEXT_MODEL=qwen3-0.6b GEN2_LABEL_OUTPUT=labels.jsonl \
  cargo test --release --offline --locked --features validation \
    --test checked_labels -- --ignored --test-threads=1
python3 -B benches/responsiveness.py labels.jsonl
```
