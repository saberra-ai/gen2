# Cancelling after a measured prompt lookup decision

All 720 held-out cancellations under the 20 ms policy released their compute slot within 20 ms, including 360 controls. Of the other 360, 180 Qwen requests verified proposals and 180 Llama requests fell back to ordinary decoding. The maximum was 17.924 ms. On both launches, Qwen3 0.6B chose four proposals for the shorter and longer prefix. Llama 3.2 3B kept ordinary decoding because both widths exceeded the block limit. The decision applies to this short copy on a shared M4 Pro.

On prepared Qwen in the repeat, completion p95 fell from 85.03 to 36.56 ms. Process energy during the measured requests fell by 48.3%. The tradeoff was a longer wait after a stop. Release p95 rose from 5.07 to 8.08 ms. These paired results cover an exact copy, with one held-out window per policy and input path. They do not authorize automatic promotion.

With the 100 ms policy, Llama selected four proposals. Of 180 interruptions on that path, 34 took at least 20 ms to release. The slowest took 29.144 ms. All 180 ordinary controls on those runs released in under 20 ms. Keep this experiment separate from the 20 ms target.

All 1,440 held-out stops produced cancellations. No held-out pair needed a retry. All 48 successor checks matched a fresh reconstruction. The repeats directly compared 720 committed message pairs with the submitted text and partial answer.

## Reading the measurements

Each row covers 30 paired interruptions on an unseen 16-token copy. The control used ordinary decoding. The planner had two independent prefix profiles. Width zero means both arms used ordinary decoding. Other widths count proposals per verification block. The policy sets limits for block time, gaps and cancellation. The first-text limit was 100 ms under both policies.

All times are milliseconds. Release runs from the cancellation signal to the controller freeing the slot. Terminal runs from the caller starting cancellation through the return of the final response. The first three time columns show nearest-rank p95. Worst release, counts under 20 ms and the longest instrumented native call refer to the planner arm. That native maximum covers the entire request, including prefill before the signal. A native call can return with device work outstanding. Neither the duration of the cancel call nor the longest native call measures release latency.

### 20 ms policy

| Run | Input | Width | Control release | Planner release | Terminal | Worst release | Under 20 ms | Longest native call |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | Ordinary | 4 | 4.38 | 7.27 | 7.30 | 7.42 | 30 | 20.25 |
| Qwen | Prepared | 4 | 5.04 | 7.06 | 7.08 | 7.29 | 30 | 9.32 |
| Qwen | Withdrawn | 4 | 5.92 | 7.78 | 7.80 | 8.11 | 30 | 19.17 |
| Llama | Ordinary | 0 | 16.20 | 13.93 | 13.96 | 16.23 | 30 | 89.73 |
| Llama | Prepared | 0 | 15.63 | 13.58 | 13.66 | 16.08 | 30 | 23.46 |
| Llama | Withdrawn | 0 | 15.10 | 14.32 | 14.35 | 14.50 | 30 | 85.78 |
| Qwen repeat | Ordinary | 4 | 4.80 | 8.08 | 8.12 | 8.10 | 30 | 20.32 |
| Qwen repeat | Prepared | 4 | 5.07 | 8.08 | 8.10 | 10.21 | 30 | 12.57 |
| Qwen repeat | Withdrawn | 4 | 4.75 | 8.52 | 8.55 | 8.59 | 30 | 16.19 |
| Llama repeat | Ordinary | 0 | 13.46 | 14.18 | 14.21 | 15.14 | 30 | 76.74 |
| Llama repeat | Prepared | 0 | 14.28 | 13.88 | 13.90 | 14.73 | 30 | 19.94 |
| Llama repeat | Withdrawn | 0 | 14.04 | 14.41 | 14.44 | 16.18 | 30 | 77.21 |

### 100 ms policy

| Run | Input | Width | Control release | Planner release | Terminal | Worst release | Under 20 ms | Longest native call |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | Ordinary | 4 | 5.42 | 7.76 | 7.78 | 8.26 | 30 | 19.92 |
| Qwen | Prepared | 4 | 4.82 | 8.10 | 8.12 | 8.21 | 30 | 10.47 |
| Qwen | Withdrawn | 4 | 4.75 | 7.40 | 7.42 | 9.03 | 30 | 18.69 |
| Llama | Ordinary | 4 | 13.63 | 22.11 | 22.13 | 22.82 | 26 | 85.17 |
| Llama | Prepared | 4 | 13.39 | 21.76 | 21.79 | 22.03 | 28 | 21.84 |
| Llama | Withdrawn | 4 | 15.09 | 21.46 | 21.49 | 23.70 | 22 | 92.67 |
| Qwen repeat | Ordinary | 4 | 5.89 | 7.51 | 7.53 | 9.78 | 30 | 19.44 |
| Qwen repeat | Prepared | 4 | 5.29 | 6.50 | 6.52 | 6.81 | 30 | 9.48 |
| Qwen repeat | Withdrawn | 4 | 4.76 | 7.78 | 7.80 | 8.63 | 30 | 20.46 |
| Llama repeat | Ordinary | 4 | 13.97 | 22.44 | 22.46 | 29.14 | 24 | 87.68 |
| Llama repeat | Prepared | 4 | 13.73 | 21.80 | 21.84 | 22.92 | 26 | 34.15 |
| Llama repeat | Withdrawn | 4 | 15.52 | 21.81 | 21.86 | 22.98 | 20 | 85.77 |

## Completion and cancellation on the same profiles

The repeats added a complete pair before every interruption pair. Each row compares 30 ordinary completions with 30 submissions to the planner. Time columns are p95 milliseconds to terminal delivery. Energy change compares the total process energy of the complete requests. A pass requires a selected width, a gain of at least 10% on time or energy with at most a 5% regression on the other, first-text p95 at most 100 ms, observed verification blocks within policy on both complete and interrupted requests, p95 gaps within policy during completion, and p95 release strictly below policy. An ordinary fallback receives no credit for changes in timing.

| Model | Policy | Input | Control | Planner | Energy change | Gap p95 | Max block | Result |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen | 20 | Ordinary | 90.99 | 46.59 | -47.2% | 12.01 | 10.07 | Pass |
| Qwen | 20 | Prepared | 85.03 | 36.56 | -48.3% | 12.03 | 9.30 | Pass |
| Qwen | 20 | Withdrawn | 94.23 | 46.62 | -46.9% | 12.98 | 9.27 | Pass |
| Qwen | 100 | Ordinary | 92.19 | 45.12 | -46.4% | 11.92 | 8.35 | Pass |
| Qwen | 100 | Prepared | 80.84 | 38.39 | -46.8% | 11.69 | 9.20 | Pass |
| Qwen | 100 | Withdrawn | 86.69 | 47.81 | -47.2% | 13.67 | 10.32 | Pass |
| Llama | 20 | Ordinary | 275.51 | 272.89 | 0.0% | 28.06 | 0.00 | Fallback |
| Llama | 20 | Prepared | 223.81 | 225.48 | -1.2% | 27.95 | 0.00 | Fallback |
| Llama | 20 | Withdrawn | 273.85 | 281.08 | -1.3% | 28.74 | 0.00 | Fallback |
| Llama | 100 | Ordinary | 304.86 | 159.35 | -48.3% | 37.16 | 23.73 | Pass |
| Llama | 100 | Prepared | 248.85 | 107.81 | -51.5% | 38.52 | 24.43 | Pass |
| Llama | 100 | Withdrawn | 297.08 | 163.98 | -50.5% | 37.05 | 24.62 | Pass |

## What ran

Each launch used the [pinned Q4_K_M weights](../../../../fixtures/embedded/models.json) on an Apple M4 Pro with Metal offload, a 4,096-token context, one active session and a 4,096 MiB managed limit. Two CPU soak pilots shared the device. Rust verification overlapped parts of these runs. The process energy counter covers the complete request through controller release. It excludes seeding, preparing or withdrawing hints and previewing the decision. Whole-device energy and idle-device performance remain open.

The [native fixture](../../../../../tests/prompt_lookup/retained.rs) first calibrated the shorter prefix and then the prepared prefix using [the same three-arm comparison](../prefixes/README.md). Both tables used 60 groups of ordinary decoding, two proposals and four proposals, plus fresh matched interruptions. The held-out request replaced “market” with “castle” after freezing the measurements. For each policy we checked the plan and the actual width after matching the ordinary, prepared or withdrawn input. A partial preparation, a cold start and a changed batch also had to run without proposals. The replay checks [both candidate verdicts](../../../../../docs/embedded-runtime.md#explain-a-rejected-lookup-width) against the original training observations.

For held-out interruptions, the caller stopped after four to six nonempty text events and a randomized delay from 0 through 2,500 µs. Seed 80261 selected the same trigger across the three input cases, both arms and both policies for each group. The caller alternated the order of the arms across groups. A reply can finish just before cancellation and still release the slot afterward. A complete reply must match the expected answer exactly. It cannot contribute a cancellation sample. If either arm completes, the fixture retains that pair and retries both arms with the same trigger.

Every interrupted response had to begin with all the text already delivered and be a prefix of the expected copy. The first interrupted pair per input and policy also ran a new turn and compared the result to a fresh session built from committed messages. Both had to start cold and agree on the answer, token counts and finish reason. The repeats additionally checked the committed user text and assistant fragment directly against the submitted input and returned text before recovery.

The first two launches measured interruptions on held-out inputs. Each repeat added complete comparisons under the same frozen decisions, reversing the order of the arms between a completion pair and the corresponding interruption pair. The same runtime sources were used in all launches. The release test executable hashes were `2f3d82757b00fa4dc09dba8dcf0d930b63fd2b3c42c2709c47491f49468f46a4` for the first runs and `23802a279d7836b553beb6250310631fbbbf1c63184424ff7e02a84c88171507` for the repeats.

## Reproduce

From the repository root run `python3 -B benches/lookup.py benches/results/embedded/lookup/cancellation/*.jsonl` to [recompute the results](../../../../lookup.py) without models. The output includes per-arm cancellation call p95, terminal p95, release p95 and maximum, observed native timings, completion races and both candidate verdicts.

For a new run set `PIO_TEST_MODEL` to the pinned Qwen file and `PIO_TEST_SECOND_MODEL` to the pinned Llama file. New recordings include completion pairs and direct transcript checks.

```sh
set -eu
out=$(mktemp -d)
qwen=$PIO_TEST_MODEL
for name in qwen llama; do
    if [ "$name" = llama ]; then
        export GEN2_FIRST_TEXT_MODEL=llama-3.2-3b-instruct PIO_TEST_MODEL="$PIO_TEST_SECOND_MODEL"
    else
        export GEN2_FIRST_TEXT_MODEL=qwen3-0.6b PIO_TEST_MODEL="$qwen"
    fi
    GEN2_LOOKUP_OUTPUT="$out/$name.jsonl" cargo test --locked --offline --release \
        --features llama-prompt-lookup --test prompt_lookup -- \
        --ignored --exact matrix::retained::prefix_cancellation --test-threads=1 --nocapture
done
python3 -B benches/lookup.py "$out"/*.jsonl
```
