# When to switch to a faster model

The [opt-in planner](../../../../../../docs/embedded-runtime.md#require-an-independent-check-before-switching-models) chose Qwen3 0.6B for exact copying and kept Llama 3.2 3B Instruct for status extraction. Both decisions used the same training data. Each feature supplied its own holdout. Using the training suggestion for both features would have missed every extraction in the two later dispatch runs.

A [second comparison](deadlines/README.md) sets explicit targets for both first text and completion. It checks whether the same turns met both deadlines before approving a switch.

## Which measurements changed the decision?

The [native probe](../../../../../../tests/calibration_matrix/replies.rs) used a shared 64 GiB Apple M4 Pro. All three configurations stayed resident on CPU with four threads, 2,048 context tokens, a single active session and an 8,192 MiB managed budget. Both models used Q4_K_M. Llama used an F16 KV cache. Qwen used either F16 or Q8. The fixture assigned quality 100 to Llama and 90 to both alternatives. With a floor of 90 and no measured costs, the planner picked Llama. These scores were test inputs.

Each turn started a new session with greedy decoding, reasoning off, expected length 12 and cap 32. The caller checked normal stop and exact text after trimming. Failure counts include any output that missed either condition. One warmup per arm and task in each process was recorded and excluded. The [first](window-1.jsonl) and [second](window-2.jsonl) windows each contribute 30 turns per arm per task. The harness varied model order and alternated copying and field extraction.

| Configuration | Bicycle copies correct | First text p95 ms | Completion p95 ms | Status extractions correct |
| --- | ---: | ---: | ---: | ---: |
| Llama F16 | 60/60 | 1,509.1 | 1,911.7 | 60/60 |
| Qwen F16 | 60/60 | 130.1 | 224.9 | 2/60 |
| Qwen Q8 | 60/60 | 144.4 | 280.0 | 0/60 |

The time columns use bicycle copies. The training set repeated six sentences. Qwen F16 had the lowest p95 lateness against a 100 ms completion target. Only this suggestion entered the holdout decision. The status checks returned `Unreliable`, so the load used the original static plan. The planner never tried the runner-up.

We then tested the narrower copying feature separately. [Library window one](library-1.jsonl) and [window two](library-2.jsonl) used the same instruction with 60 new sentences. Llama and Qwen F16 each passed 60/60. First text p95 was 814.2 and 81.5 ms respectively. Completion p95 was 1,035.8 and 142.3 ms. In each window Qwen met the gain and regression checks. It also won the holdout ranking, so the planner bound Qwen F16 with the original training estimates. This supports the copy feature on this fixture only. It leaves the extraction veto intact.

Peak sampled managed and process memory across the 480 measured collection turns was 5,010,096,128 and 6,359,990,272 bytes respectively. Samples bracket the turn and can miss transient peaks.

## What reached the caller?

Each [copy](copies.jsonl) and [extraction](decisions.jsonl) launch ran a three-way comparison with a rotating order. The [copy repeat](repeat/copies.jsonl) and [extraction repeat](repeat/decisions.jsonl) reused the same profiles and prompts in fresh processes after the final load binding change. The static arm ran the original request. The suggested arm forced the training winner. The qualified arm committed the reviewed plan. The test checked the selected model handle, load report and execution history. The caller timer starts before request construction and ends after the answer check. The inputs use school sentences or different order IDs on shipping records. Some expected status values repeat.

| Task | Arm | Correct per run | Median ms, initial / repeat | p95 ms, initial / repeat | Mean process J per attempt, initial / repeat |
| --- | --- | ---: | ---: | ---: | ---: |
| Copy | static | 18/18 | 916.6 / 843.6 | 7,553.7 / 965.5 | 20.62 / 17.48 |
| Copy | suggested | 18/18 | 122.4 / 116.0 | 2,960.6 / 152.4 | 2.50 / 2.00 |
| Copy | qualified | 18/18 | 116.3 / 113.5 | 1,387.1 / 146.5 | 2.37 / 2.01 |
| Extraction | static | 18/18 | 1,243.6 / 1,290.7 | 2,371.4 / 3,335.4 | 20.35 / 20.15 |
| Extraction | suggested | 0/18 | 165.1 / 167.2 | 359.6 / 450.3 | 2.70 / 2.71 |
| Extraction | qualified | 18/18 | 1,191.9 / 1,279.0 | 2,311.3 / 1,681.7 | 20.65 / 19.59 |

With 18 turns per arm, nearest-rank p95 is the slowest turn. None of the measured dispatch turns finished in under 100 ms. Builds, tests and endurance runs shared this machine. The initial copy run had large stalls across all arms. The repeat provides a check on dispatch, not a second independent qualification. These timings cannot isolate the effect of the binding change. Energy is the macOS process estimate per attempt. The suggested extraction arm delivered zero usable answers.

The planner alone took 19.5 / 20.4 µs at p95 for copying and 16.5 / 17.0 µs for extraction across 100 calls per launch on a frozen request and imported table. This excludes catalog inspection, model loading and inference. The archived records contain correctness flags, timings, sampled memory and the plan. Replay checks the flags and reconstructs the training ranking, holdout verdict and dispatch. Only the live harness compares original text and checks actual model handles. This shared-host test does not qualify new devices, unrelated tasks, cold loads or a default policy.

## Reproduce

Use the [pinned files](../../../../../fixtures/embedded/models.json) in `PIO_TEST_MODEL` for Qwen and `PIO_TEST_SECOND_MODEL` for Llama, plus the macOS SDK and Apple silicon process meter. Run from the repository root. Each invocation needs a fresh output path. Keep the private calibration tables local.

```sh
export GEN2_QUALIFICATION_DIR=$(mktemp -d)
run_reply_probe() {
  cargo test --release --offline --locked --features resource-audit,validation,llama-prompt-lookup \
    --test calibration_matrix "$1" -- --ignored --test-threads=1
}
for n in 1 2
do
  GEN2_WINDOW="$n" run_reply_probe collect_reply_window
done
run_reply_probe apply_reply_qualification
for n in 1 2
do
  GEN2_WINDOW="$n" run_reply_probe collect_library_window
done
run_reply_probe apply_library_qualification
python3 -B benches/reply_qualification.py "$GEN2_QUALIFICATION_DIR"
```

This replay expects the measured fixture, including successful training, a training suggestion and an extraction veto. To check the committed data without models, run the following commands.

```sh
data=benches/results/embedded/energy/replies/qualification
python3 -B benches/reply_qualification.py "$data"
python3 -B benches/reply_qualification.py "$data" --decisions "$data/repeat"
python3 -B -m unittest discover -s benches -p test_reply_selection.py
```

The native revision was `8642541b255bfb5dc39cd351a178be09013a55d6`. Recorded test executable SHA-256 values follow.

| Stage | SHA-256 |
| --- | --- |
| Training and extraction collection | `0a49b2da39c277bbef325f43b8380d13174aae5d726e8e8abd2afec2cad85c74` |
| Initial extraction dispatch | `0c6edd6591f1a4e075d826457c3496335f6708996fd0699196d39874592834ee` |
| Library collection and initial copy dispatch | `182292cffc8e720bc0aca1880787fe3f6380edb4fd46dcfc4756ec0c555700ba` |
| Repeated dispatches | `ac30dd3bf9f06c509a30f9b2e2968d82efa7148b8e0224ff88d42ece3ea96827` |
