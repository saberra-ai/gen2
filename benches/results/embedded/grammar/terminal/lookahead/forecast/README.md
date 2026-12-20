# Choosing a forecast for a checked answer

A verified load used to produce identical calibration keys with and without grammar lookahead. The same 16-token reply takes [15 native decode submissions in one build and one in the other](../README.md#work-per-answer). The model, output length and workload label alone could not tell the planner which timings to use.

The [regression test](../../../../../../../tests/verified_calibration.rs) loads a verified Qwen3 0.6B Q4_K_M on an Apple M4 Pro running macOS 26.3. All 29 layers ran on Metal. The timed release builds used the same device label, workload, model digest, backend revision and context. Five CPU endurance processes shared the host.

Each launch used four warmups and 30 calibration turns alternating two IDs. Gen2 froze its median and p95 before the first submission of a third ID. The test repeated that single held-out prompt 30 times with a fresh session per turn. It checked the selected ID, the native submission count and the recorded cost of each valid reply. Every prompt had 77 tokens. The clock starts at dispatch on resident weights and includes queueing, generation, delivery and validation. It excludes model loading and schema preparation.

## Prediction error

Times are milliseconds. The forecast uses nearest rank. Observations use the median of the 30 checks. Error is the median absolute percentage error against each positive observed duration. The last column substitutes the other executable's frozen forecast for the same checks.

| Keys | Decoder | Forecast | Observed | Matching error | Other build's error |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | Ordinary | 92.02 | 92.05 | 3.32% | 53.86% |
| Original | Lookahead | 42.47 | 50.12 | 15.26% | 83.60% |
| Revised, busy host | Ordinary | 93.64 | 117.41 | 20.25% | 24.83% |
| Revised, busy host | Lookahead | 88.26 | 80.41 | 20.32% | 24.53% |
| Revised, repeat | Ordinary | 95.59 | 91.46 | 5.80% | 12.04% |
| Revised, repeat | Lookahead | 101.73 | 107.63 | 24.01% | 19.89% |

Four of six matching forecasts missed the provisional 15% goal. Other builds shared the host during the revised runs. The ordinary forecast happened to be closer in that last run. The two builds ran sequentially, so these numbers cannot separate the decoder effect from changes in load. For the speed comparison use the [interleaved pairs](../README.md#completion-time).

The first revised run saved both timing windows. Its extra schedule check stopped at `NoContextPlan` because the preview did not enable greedy context reuse. The repeated run enabled it and checked both directions. These runs measure profile isolation and timing variability on a repeated copy task. They cannot establish general prediction accuracy, task quality or a speedup from changing the key. Each launch used one frozen forecast for all 30 checks with no failures or cancellations.

## Where the wait went

The original lookahead run finished all 30 checked turns in under 100 ms. The first revised run finished 22 in time. The repeat finished 11. Native decode work stayed at one submission per turn across those launches.

In the last launch the median time to first text was 94.96 ms, compared with 46.44 ms in the first lookahead launch. The median remaining wait through validation was 9.07 ms, up from 4.26 ms. These medians come from separate distributions. A shortcut for the end of a response has little room to help when the first visible token already takes most of the deadline.

## Compatibility

At `f64d99b7` the builds exported identical keys. Each process accepted the other process's forecast. With environment v4 and variant v2, the same test imported each table successfully and found the original measurements by their saved key. The current verified key missed the other build's data, placement comparison returned `Incompatible`, and a verified greedy generation preview rejected the supplied foreign key with `VariantMismatch`. Both builds also rejected the ambiguous old profiles. The schedule check uses an ordinary one-shot preview with context reuse enabled. The measured replies use checked session turns.

A third build enabled only `llama-direct-greedy` alongside validation. This shortcut applies to [ordinary text](../../../../decode/README.md). We used that build only to check isolation. Each of the three builds read its own table and rejected the other two plus both original tables. All 12 foreign imports preserved the raw observations and denied reuse on the new verified request. Across these keys, only environment and variant changed.

A host that provides its own fingerprints must still separate builds, task families, schema versions and per-turn settings. See [verified calibration](../../../../../../../docs/embedded-runtime.md#record-a-verified-trial).

## Reproduce

Run from the repository root with the [pinned Qwen file](../../../../../../fixtures/embedded/models.json) in `PIO_TEST_MODEL`. The first call in an empty directory collects the profile. Passing a completed profile tests that an incompatible build rejects it. Use a new directory for every collection.

```sh
set -eu
profiles=$(mktemp -d)
mkdir "$profiles/default" "$profiles/preview" "$profiles/direct"
run_profile() {
    GEN2_PROFILE_DIR="$profiles/$1" cargo test --locked --offline --release \
        --features "$2" --test verified_calibration -- \
        --ignored --exact checked_identifier_profile --test-threads=1
}
run_profile default validation
run_profile preview validation,llama-grammar-lookahead
run_profile default validation,llama-grammar-lookahead
run_profile preview validation
run_profile direct validation,llama-direct-greedy
run_profile preview validation,llama-direct-greedy
run_profile default validation,llama-direct-greedy
run_profile direct validation
run_profile direct validation,llama-grammar-lookahead
python3 -B benches/grammar_forecast.py "$profiles/default/rows.jsonl" "$profiles/preview/rows.jsonl"
```

Replay the three archived pairs without a model.

```sh
dir=benches/results/embedded/grammar/terminal/lookahead/forecast
for version in before busy after
do
    python3 -B benches/grammar_forecast.py \
        "$dir/$version-default.jsonl" "$dir/$version-lookahead.jsonl"
done
```
