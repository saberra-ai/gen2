# Greedy decoding under a JSON constraint

On a shared M4 Pro, the final build returned a checked inventory identifier in a median **96.8 ms on Qwen3 0.6B** and **232.9 ms on Llama 3.2 3B**, down from 103.8 and 238.3 ms. Qwen's p95 was 100.4 ms. All 408 measured pairs matched byte for byte. Every answer parsed as the expected JSON string, passed schema validation and finished with a natural stop. These results cover small, fixed sets of choices. Open-ended text and arbitrary JSON schemas need their own measurements.

A [later comparison](terminal/README.md) measures how much of the remaining decode time Gen2 can save once the grammar permits only the end token.

## What changed

The dense control at `38ba220e` copied the logit row, masked disallowed tokens and built a native candidate entry for every token. In the [new path](../../../../src/backend/llama/puller/grammar.rs), the matcher still computes one mask per step. For temperature zero with compatible penalties, a matching row width and at most one eighth of the vocabulary allowed, Gen2 enumerates the allowed token IDs in order. It retains token zero as a masked initial candidate if necessary to reproduce the native greedy scan on ties or invalid scores. The native sampler still applies penalties and architecture bias, then accepts the selected token once.

Other grammar steps keep the full candidate row, filling masked scores directly from the original logits. The one-eighth cutoff is a conservative implementation choice. This experiment did not optimize it. A model can use both representations on different tokens. A broad grammar may see little benefit.

## What we timed

The [probe](../../../../tests/grammar_decode.rs) sends one of three repeated colors or inventory identifiers and constrains the answer to that set. Each pair uses the same input, allowed values, number of prompt and output tokens, and execution settings. Both builds use strict full context, greedy decoding, reasoning off, a 48-token cap, the default responsive policy, 2048 context, no built-in Pio context, eight execution history entries and a fresh session on resident weights. No draft or restored state was used.

Caller time starts immediately before constructing the turn and ends when the validated result returns. It includes preparing the request schema. Registering the approved model, loading weights, preparing the reusable schema, a separate correctness check and waiting for slot release are outside this clock. The first color and first identifier in each process are warmup. The next 34 of each rotate among three strings and alternate which workload goes first. Each row pools 102 measured pairs from three process pairs. Times are milliseconds.

## Final comparison with the penalty check

Per-request overrides can supply penalties after engine validation. A negative repeat multiplier can turn a masked negative infinity into positive infinity. The final build at `e1b476c6` keeps the dense path for nonpositive repeat multipliers and nonfinite penalties. We repeated the full comparison with this check. All six prompts per model still qualify for compact selection.

| Model and task | Output tokens | Dense median | Compact median | Dense p95 | Compact p95 | Median paired saving | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen label | 3 | 44.81 | 43.31 | 47.32 | 45.31 | 1.58 | 90/102 |
| Qwen identifier | 16 | 103.81 | 96.83 | 107.92 | 100.41 | 7.30 | 101/102 |
| Llama label | 3 | 120.96 | 119.54 | 125.72 | 124.61 | 0.93 | 69/102 |
| Llama identifier | 11 | 238.35 | 232.90 | 249.50 | 247.50 | 4.25 | 85/102 |

Identifier medians fell 6.73% for Qwen and 2.28% for Llama. The median saving within each launch pair ranged from 5.70 to 9.64 ms on Qwen and 2.29 to 6.32 ms on Llama. Gains on short labels were smaller. In the second Llama launch pair, label medians differed by only 0.005 ms in favor of the dense build. The [final launch log](guarded/launches.jsonl) records a higher load range of 4.44 to 10.15. Compare each build against its paired control within the same series. The two series cannot isolate the cost of the penalty check.

The execution report measures first text, which may be a provisional opening quote. The backend columns sum the time inside backend calls after the first pull, including outstanding model work, sampling, filtering and the final stop. This excludes the first pull, which can wait on prefill. These overlapping timings cannot be added. Values are pooled medians in milliseconds.

| Workload | Dense first text | Compact first text | Dense backend after first pull | Compact backend after first pull | Faster backend pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen label | 34.21 | 33.60 | 10.68 | 9.69 | 102/102 |
| Qwen identifier | 42.97 | 42.49 | 60.52 | 54.02 | 101/102 |
| Llama label | 89.37 | 88.75 | 31.34 | 30.47 | 81/102 |
| Llama identifier | 120.05 | 119.36 | 117.79 | 113.14 | 87/102 |

A separate check on assistant, extraction and tool tasks reproduced every archived [Qwen](../quality/qwen.json) and [Llama](../quality/llama.json) answer digest. Each model answered seven of nine correctly. Qwen missed the held-out extraction case and Llama missed the held-out assistant case.

## Earlier comparison before the penalty check

The first series used the same dense executable, inputs and timing protocol. We keep its 408 pairs separate from the final release measurements above.

| Model and task | Output tokens | Dense median | Compact median | Dense p95 | Compact p95 | Median paired saving | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen label | 3 | 42.80 | 41.73 | 43.87 | 42.96 | 0.95 | 90/102 |
| Qwen identifier | 16 | 100.92 | 95.37 | 103.28 | 98.24 | 5.90 | 100/102 |
| Llama label | 3 | 119.03 | 117.62 | 123.66 | 121.24 | 1.40 | 70/102 |
| Llama identifier | 11 | 238.17 | 233.15 | 247.23 | 238.82 | 4.81 | 82/102 |

The identifier medians fell 5.50% for Qwen and 2.11% for Llama. Median paired savings subtract the two caller times within each trial before taking the median. Repeated prompts do not establish accuracy on unseen inputs. Process-level effects matter, particularly for Llama labels.

| Median paired saving (ms) | Launch pair 1 | Launch pair 2 | Launch pair 3 |
| --- | ---: | ---: | ---: |
| Qwen label | 1.668 | 0.912 | 0.392 |
| Qwen identifier | 6.340 | 5.839 | 5.374 |
| Llama label | 3.501 | 0.018 | 0.762 |
| Llama identifier | 10.611 | 2.127 | 3.031 |

| Workload | Dense first text | Compact first text | Dense backend after first pull | Compact backend after first pull | Faster backend pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen label | 32.14 | 31.85 | 10.63 | 9.88 | 96/102 |
| Qwen identifier | 40.91 | 40.86 | 60.14 | 54.81 | 102/102 |
| Llama label | 87.76 | 86.89 | 31.24 | 30.63 | 87/102 |
| Llama identifier | 120.81 | 118.99 | 117.19 | 113.82 | 98/102 |

## Fixed logits in the earlier build

A separate [fixed-row control](../../../../src/backend/llama/session/control.rs) isolates candidate construction and native selection. It uses one real row at the first step of a three-color regex, with repeat, presence and frequency penalties. It checks token equality while priming the chain with eight accepted tokens. It then holds sampler state fixed for 30 alternating pairs of 32 calls. The following numbers are medians and ranges of batch means in **microseconds per call**. They exclude model evaluation and cannot predict whole-turn speedups.

| Model | Dense entries | Compact entries | Dense µs | Compact µs |
| --- | ---: | ---: | ---: | ---: |
| [Qwen](qwen-probe.json) | 151,936 | 12 | 470.31 (460.82–522.67) | 2.09 (2.02–2.78) |
| [Llama](llama-probe.json) | 128,256 | 12 | 364.00 (358.94–370.02) | 2.25 (2.22–2.37) |

## Reproduce and replay

The [first launch log](launches.jsonl) contains timestamps, one-minute system load at launch and SHA-256 digests for every executable and result. Each arm started a separate release process. Qwen ran dense first in rounds 1 and 3. Llama ran dense first in round 2. Within each process the workload order alternated. The shared 64 GB M4 Pro ran on AC with all 29 layers on Metal and native revision `8642541b255bfb5dc39cd351a178be09013a55d6`. Initial launch loads ranged from 1.82 to 3.00. Two preliminary launches and provisional builds are excluded.

Use the same toolchain and pinned [Qwen and Llama files](../../../fixtures/embedded/models.json) for both builds. In separate checkouts, use commit `38ba220e` for the dense control and `e1b476c6` for the candidate. Run this command in each checkout and save the printed executable path. Both checkouts need the vendored llama.cpp sources.

```sh
cargo test --locked --offline --release --features validation --test grammar_decode --no-run
```

Set `DENSE` and `SPARSE` to those two test executable paths and `QWEN` and `LLAMA` to the local GGUF paths. Run from the candidate repository root. The capture directory must be new. Replay checks the archived digests, order, model files by recorded digest, token counts, independent answers, byte equality, stop and validation status, and timing consistency.

```sh
python3 -B benches/grammar_decode.py "$(mktemp -d)/series" \
    --dense "$DENSE" --sparse "$SPARSE" --qwen "$QWEN" --llama "$LLAMA"
python3 -B benches/grammar_decode.py benches/results/embedded/grammar
python3 -B benches/grammar_decode.py benches/results/embedded/grammar/guarded
python3 -B -m unittest discover -s benches -p 'test_grammar_decode.py'
```

For the fixed-row comparison, run this command separately on each of the two pinned files. No executable or model is needed to replay the archived full turns.

```sh
PIO_TEST_MODEL="$QWEN" cargo test --locked --offline --release --features validation \
    --lib paired_grammar_candidates -- --ignored --nocapture --test-threads=1
```

## First checked answer after load

[Preparing the vocabulary](../../../../docs/embedded-runtime.md#prepare-the-vocabulary-before-the-first-structured-request) before the user asks a question moved about 200–230 ms of work outside the request. On Qwen, all 12 prepared answers finished within 100 ms after submission. No Llama answers met that threshold. Both models still paid the construction cost once per load.

| Model and path | Preparation ms | First answer ms, median (range) | Preparation through answer ms, median (range) | Within 100 ms after submission |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 0.6B, on demand | 0 | 321.7 (311.0–334.1) | 321.7 (311.0–334.2) | 0/12 |
| Qwen3 0.6B, prepared | 233.2 | 82.0 (79.8–95.4) | 315.1 (311.8–345.6) | 12/12 |
| Llama 3.2 3B, on demand | 0 | 485.5 (475.1–511.5) | 485.5 (475.1–511.5) | 0/12 |
| Llama 3.2 3B, prepared | 203.6 | 279.2 (270.9–287.0) | 484.3 (473.9–498.7) | 0/12 |

The preparation column reports the median synchronous call. First answer starts immediately before turn construction and ends at the typed, validated JSON response. The combined clock includes preparation and session creation. The medians summarize each clock independently. All three exclude weight loading. Median load time ranged from 137 to 142 ms across Qwen arms and from 260 to 270 ms across Llama arms. Median grammar setup inside the turn fell from 233.8 to 0.199 ms on Qwen and from 204.2 to 0.184 ms on Llama. The experiment measures a shift in when the work runs. It establishes no gain in sustained token throughput.

The [collector and replay](../../../../tests/grammar_preparation.rs) used a shared 64 GiB M4 Pro on AC with Metal offloading all 29 layers. Each of 24 fresh processes ran two independent runtimes on one [pinned Q4_K_M model](../../../fixtures/embedded/models.json). Each arm loaded the model once before its primary answer. The first arm alternated by pair. We repeated each of three color prompts four times per model, twice per starting order. Two pilot processes were excluded. The [records](preparation.jsonl) contain model and executable digests, the native revision, timing in microseconds, validated values and release counts.

Each prompt repeated a color 128 times. Both arms used greedy sampling, thinking off, a 4,096-token context, an output ceiling of 32 and the same three-choice JSON schema. The 48 primary answers all stopped after three tokens, matched their targets and agreed byte for byte within each pair. Each model then answered with `silver` under a disjoint one-choice schema. All 48 evictions left zero live vocabularies and matchers. After both arms, reloading the second handle allowed a power-saving refusal and a successful retry. This setup exercises first use after a load, with no overlapping foreground request. It excludes power consumption, arbitrary schemas and cold file-cache qualification.

### Repeat the first-answer check

Replay the archived pairs without model files.

```sh
cargo test --offline --locked --features validation --test grammar_preparation \
  replay_first_checked_answers -- --exact --nocapture
```

For live measurements on Metal, set `PIO_TEST_MODEL` to the pinned Qwen GGUF and `PIO_TEST_SECOND_MODEL` to the pinned Llama GGUF. Run from the repository root. Each invocation starts a new test process. The collector refuses an existing output file.

```sh
set -eu
output=$(mktemp -d)
for pair in $(seq 0 11); do
  for model in qwen3-0.6b llama-3.2-3b-instruct; do
    path_to_model=$PIO_TEST_MODEL
    if [ "$model" = llama-3.2-3b-instruct ]; then
      path_to_model=$PIO_TEST_SECOND_MODEL
    fi
    GEN2_FIRST_TEXT_MODEL="$model" GEN2_PREP_PAIR="$pair" \
      GEN2_PREP_OUTPUT="$output/$model-$pair.json" PIO_TEST_MODEL="$path_to_model" \
      cargo test --release --offline --locked --features validation \
      --test grammar_preparation first_checked_answer -- --ignored --exact --test-threads=1
  done
done
```

## Cancellation during vocabulary preparation

A strict JSON turn can arrive while a worker prepares the parser factory. Previously that turn waited for the build mutex even after cancellation. With timed lock attempts the controller can release its slot while the worker continues. If the host withdraws permission with the factory built, a waiting turn can use it. If every waiter cancels before adoption, the last one releases the unclaimed factory.

The [native check](../../../../src/backend/llama/engine/grammar_overlap.rs) ran in 20 fresh release processes on a shared 64 GiB M4 Pro on AC. Each process used one [pinned Q4_K_M model](../../../fixtures/embedded/models.json), 29 offloaded layers, a 2,048-token context and one active session slot. Starting model alternated across ten pairs. The clock runs from the cancellation request through controller slot release. Each row summarizes 120 attempts using the nearest-rank p95.

| Model | Median ms | p95 ms | Maximum ms | Under 20 ms |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | 2.656 | 4.722 | 10.446 | 120/120 |
| Llama 3.2 3B | 3.143 | 4.528 | 6.671 | 120/120 |

Each launch paused a worker at the last policy check after constructing the real factory. The test submitted 12 strict requests sequentially, cancelled each after it registered as a waiter and checked that it released the sole slot before the worker finished. All 240 reported cancellation and produced no visible text. The worker then signaled power saving while a thirteenth request waited. The hint returned `Busy`. In each process the final request returned the checked value `silver`, the build count stayed at one and eviction left no live vocabulary or matcher.

This deliberately holds the worker at the point where the controller used to block. It tests cancellation while waiting. It does not interrupt a native factory build or establish a bound during loading, prefill, decode or other scheduler work. A separate backend test alternates strict session creation and ordinary grammar pulls. Its direct cancellation intervals exclude controller cleanup and are outside the table.

[Recorded times](overlap.json) include both model digests and the executable digest. The [replay](../../../../tests/grammar_preparation.rs) checks model identity, process count, ordering and sample counts without enforcing hardware timing thresholds in CI.

```sh
cargo test --offline --locked --features validation --test grammar_preparation \
  replay_grammar_wait_cancellations -- --exact --nocapture
```

For the live checks use the same Qwen and Llama paths as the first-answer check. The first command runs both cancellation tests on one model. The loop repeats only the controller measurement on the two pinned models.

```sh
set -eu
cargo test --release --locked --offline --features validation --lib \
  grammar_overlap:: -- --ignored --nocapture --test-threads=1
for pair in $(seq 0 9); do
  if [ "$((pair % 2))" -eq 0 ]; then
    set -- "$PIO_TEST_MODEL" "$PIO_TEST_SECOND_MODEL"
  else
    set -- "$PIO_TEST_SECOND_MODEL" "$PIO_TEST_MODEL"
  fi
  for path_to_model in "$@"; do
    PIO_TEST_MODEL="$path_to_model" cargo test --release --locked --offline \
      --features validation --lib grammar_wait_releases_controller_before_preparation_finishes \
      -- --ignored --nocapture --test-threads=1
  done
done
```
