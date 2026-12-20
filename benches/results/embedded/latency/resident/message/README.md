# First text from a complete message

An app that knows the entire message can [prepare the scores for its first token](../../../../../../docs/embedded-runtime.md#prepare-a-complete-message) while waiting for confirmation. On an exact match Gen2 rendered and checked the real request, sampled the first token and submitted the next decode step. The worker generated no reply. The caller saw first text within 3.6 ms at p95 in each run. Preparation needed up to 304 ms at p95.

## Time to first text and completion

Times are milliseconds. Each launch measured 30 groups after one unscored warmup group. The columns for each metric give nearest-rank p95 across those groups. Warm means a live conversation with no additional preparation. Prefix prepared the stable part of the same message. Full prepared the complete prompt including the assistant marker.

| Launch | First text, warm | Prefix | Full | Full worker | Worker plus first text | 16 tokens, warm | Prefix | Full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen 1](qwen-one.jsonl) | 158.225 | 19.981 | 1.833 | 83.723 | 85.556 | 254.535 | 87.531 | 113.154 |
| [Qwen 2](qwen-two.jsonl) | 149.312 | 16.782 | 1.713 | 82.831 | 84.516 | 219.345 | 71.034 | 72.668 |
| [Llama 1](llama-one.jsonl) | 599.852 | 58.838 | 3.552 | 304.000 | 305.719 | 867.312 | 369.263 | 279.332 |
| [Llama 2](llama-two.jsonl) | 495.358 | 44.373 | 1.646 | 272.102 | 273.435 | 695.508 | 256.399 | 225.451 |

First text starts at submission and ends at the first nonempty text delta. Completion ends when the caller receives the final reply. The test waits for the hint before starting the submission clock. The combined column adds worker and first-text durations within each trial before taking the percentile. A host should let submission interrupt unfinished work. These runs give no hit-rate estimate for real users.

The full path beat the prefix by at least 10% and 2 ms in first-text p95 in both launches per model. All 120 measured groups had identical greedy text within the group. Median completion fell on both models. Qwen completion p95 rose in both runs, by 25.623 and 1.634 ms. Time after first text accounted for most of the delay. These shared-host runs cannot establish the cause or a general decode speedup.

## What ran

The [writing fixture](../../../../../../tests/warm_history/message.rs) rotates the three cases through all six orders. It uses a fresh conversation per case, 32 seed repetitions and six perspectives on the same ship story. The release builds used one active slot, no shared snapshots, 4096 context, automatic attention, greedy generation, thinking off and a 16-token limit. Each worker took steps of up to eight tokens. All foreground turns used the opt-in four-token `Interruptible` policy. The warm column is specific to this policy. Compare [other prefill policies](../../stops/README.md) separately.

| Model | Seed tokens | Warm retained | Prefix retained | Full retained | Foreground prompt tokens, warm / prefix / full |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | 95 | 90 | 180 | 190 | 100 / 10 / 0 |
| Llama 3.2 3B Instruct | 109 | 109 | 198 | 204 | 95 / 6 / 0 |

The full path requires one native position check, a matching live token sequence and no foreground prefill. The replay also checks token counts, the observed boundary, actual decode work and worker timing. A separate lifecycle test exercises an exact 2090-token prompt, edits, extension, withdrawal, cache clearing, host pressure and follow-up turns. A forecast test trains on 30 verified matches, reloads calibration and checks a match and a withdrawal. These checks do not qualify the standard 2048-token warm benchmark.

## Cancellation after first text

A separate launch per model requested cancellation immediately after the first text delta. All 60 measured turns kept a partial answer and released the slot in under 20 ms. Every tenth trial compared a follow-up with a fresh reconstruction. All six scored comparisons matched. This does not cover cancellation during a worker batch or ordinary prefill.

| Launch | Release p95, ms | Worst release, ms | Terminal delivery p95, ms |
| --- | ---: | ---: | ---: |
| [Qwen](qwen-stop.jsonl) | 6.005 | 6.786 | 6.032 |
| [Llama](llama-stop.jsonl) | 15.813 | 16.610 | 15.840 |

## Reproduce

The shared 64 GB M4 Pro also ran builds and separate reliability probes. Writing used one release executable across all four launches, in Qwen, Llama, Llama, Qwen order. Cancellation used a second build with the additional tests. Each row records the model digest, Metal placement and native revision. The two executable SHA-256 values were `69b42dfd15aa604071334200acac6acd9f29f95f5e0db3299eedc18e5cbea7bb` and `1b40a07f4ccf908a4b3432eff3e7181a7a85d395986eaa288e401d87f417062f`. The final harness factors out setup and release polling. The measurements retain their original runs.

From the repository root, run `python3 -B benches/resident_message.py` for the saved data. For a new run, set `QWEN` and `LLAMA` to the corresponding [pinned local files](../../../../../fixtures/embedded/models.json).

```sh
set -eu
out=$(mktemp -d)
export GEN2_WARM_ATTENTION=auto PIO_SCHEDULER_TRIALS=30
measure_message() {
    GEN2_FIRST_TEXT_MODEL=$1 PIO_TEST_MODEL="$2" GEN2_LATENCY_OUTPUT="$out/$3.jsonl" \
    cargo test --release --locked --offline --features validation --test warm_history \
        -- --ignored --exact "message::$4" --test-threads=1
}
measure_message qwen3-0.6b "$QWEN" qwen-one writing
measure_message llama-3.2-3b-instruct "$LLAMA" llama-one writing
measure_message llama-3.2-3b-instruct "$LLAMA" llama-two writing
measure_message qwen3-0.6b "$QWEN" qwen-two writing
measure_message qwen3-0.6b "$QWEN" qwen-stop stop_after_text
measure_message llama-3.2-3b-instruct "$LLAMA" llama-stop stop_after_text
for check in lifecycle forecasts_require_a_verified_match
do
    measure_message qwen3-0.6b "$QWEN" "qwen-$check" "$check"
    measure_message llama-3.2-3b-instruct "$LLAMA" "llama-$check" "$check"
done
python3 -B benches/resident_message.py "$out"
```
