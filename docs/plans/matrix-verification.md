# Embedded runtime verification

This is the follow-up to the [engineering matrix](engineering-matrix.md)
at `8b1a7be2`. It includes the Android admission change at `4477b898`.
Of the original 58 partial and two open rows, 56 now have a working
path within the scope shown in the matrix. Four still have gaps. The
physical Android run also supplied the evidence for external row 135.
The [draft and scheduling report](native-draft-and-scheduling.md)
covers decoding, cancellation, fairness, fault injection and leak checks.

## Decisions and limits

| Decision | Evidence | Limit |
|---|---|---|
| Keep cold and resident forecasts separate | A 14.30 s first reply after a 186 ms load caused a needless switch. A regression test now checks that cold samples leave the initial warm estimate intact. | The untraced stall has no proven cause. The traced source compile below is avoidable. |
| Keep timing calibration local to a router | Qwen3 GGUF and MLX each won a cold choice. A scripted failed load released its reservation, fell back and recorded the next transition. | In-process native crashes still terminate the process. |
| Do not lower admission merely because the first turn fits a smaller context | Smaller native contexts reduced device allocation in both tested families. | The configured ceiling stays reserved for subsequent turns. |
| Keep shared multimodal scheduling opt-in | Retrieval and foreground text both progressed. Foreground latency increased. | A scripted image driver exercises the image permit. |
| Keep token retention opt-in | Repeated tokens were shared and outstanding readers survived eviction. | A token sequence can reconstruct input text. |
| Transfer streamed PCM to the C consumer | The response no longer duplicates buffers that the C caller has consumed. | The C event still serializes the samples. |

### Router and lifecycle checks

Use [the operations guide](../operations.md#choose-between-local-engines-before-loading)
and [routing tests](../../tests/cold_router.rs). Each router represents
one workload. Forecasts use setup plus time to first text plus the
remaining tokens times the observed decode interval. The router excludes
incompatible offers before ranking. Energy contributes only when comparable.
Darwin supplies a process counter. Measurements include concurrent work.
On the cross-engine rerun, GGUF took 236 ms to load and 511 ms for the
whole first request. MLX took 330 ms to load and 1,184 ms overall. The
inputs and response limits differed. These timings verify the two paths.

The public [plugin tests](../../tests/backend_contract.rs) use the Rust
extension interface with and without built-in backends. They cover
loading, streaming and rejection before allocating weights. The contract
addresses Rust source compatibility. Binary callers use the C ABI.
Store subprocesses exited after staging and after rename. The restarted
reader saw the expected old or new generation and could save again.
This simulates process exit and does not simulate power loss.

## Metal library selection

A fresh-process replay of the [Qwen3 router test](../../tests/cold_router.rs)
captured a first reply of 11.735 s. Loading took 208 ms. The native trace
put **11.323 s in Metal source compilation**. Disabling BF16 to exercise
source fallback on a precompiled build reproduced the delay at 11.390 s
of source compilation in an 11.785 s reply. This explains both traced
stalls. The earlier untraced 14.30 s turn cannot be attributed with certainty.

| Release build, 30 fresh launches each | Median library ms | Max library ms | Median reply ms | Max reply ms |
|---|---:|---:|---:|---:|
| Source | 16.35 | 11,322.90 | 311 | 11,735 |
| Explicit precompilation | 9.13 | 19.00 | 330 | 679 |
| Automatic selection | 8.95 | 20.62 | 407 | 604 |

The router requested 24 tokens on the M4 Pro. Reply time includes load.
These groups ran in sequence under changing host load. They establish
which operation was removed. They do not establish a median speedup.
All 60 compiled launches loaded the binary. The driver can still
compile individual pipelines. No system caches were cleared.

Run the following in fresh processes with `PIO_TEST_MODEL` set to Qwen3
0.6B Q4_K_M. Repeat with `GEN2_PRECOMPILE_METAL=0` for a source build,
or `GGML_METAL_BF16_DISABLE=1` for runtime fallback.

```sh
GEN2_METAL_TRACE=1 cargo test --locked --release --test cold_router -- \
  --ignored --exact explain_load_generate_and_learn_without_explicit_recording --nocapture
```

The [build policy](../metal-startup.md) chose compiled shaders with the
tools installed and source when the compiler probe failed or the build
opted out. Native import accepted the auto-selected archive and a matching
explicit setting. It rejected a mismatched setting. The arm64 release
library grew from 27,365,648 to 48,782,064 bytes.

## Cold placement sweep

On an Apple M4 Pro, macOS 26.3, Qwen3 0.6B Q4_K_M, 2,048 context,
4,096 MiB budget, 16 greedy tokens. Seven fresh Python processes per
arm ran in alternating order with a potentially warm filesystem.
Timing starts before importing the binding. Each process also opened
a second session on resident weights. With seven launches, nearest-rank
p95 is the maximum. Other jobs shared the host.

| Requested GPU layers | Cold median ms | Cold p95 ms | Resident p95 ms | Cold completion p95 ms |
|---|---:|---:|---:|---:|
| Planner default | 354 | 648 | 71 | 704 |
| CPU | 787 | 1,308 | 653 | 1,590 |
| 14 | 454 | 719 | 399 | 1,112 |
| 29 | 301 | 363 | 77 | 424 |
| 29 with 2 MiB read-ahead and two prefetch layers | 320 | 369 | 73 | 464 |

The 29-layer catalog passed a separate digest-verified load. The sweep
timed trusted local opens. A full digest scan on every open adds work.
Explicit and automatic offload can produce the same native placement.
The sweep selects among measured requests and gives no causal estimate
of the gain from pinning. In these launches the longest traced Metal
library creation was 28.8 ms and the largest per-launch sum of traced
pipeline creation times was 2.3 ms. The 14 s outlier came from a separate
run without that trace.

A follow-up used 30 pairs of fresh processes with 29 GPU layers,
reversing the order after every pair. All 30 archive runs logged
pipeline hits. None of the controls did.

| Metal archive | Cold median ms | Cold p95 ms | Cold max ms | Resident p95 ms | Pipeline creation p95 ms |
|---|---:|---:|---:|---:|---:|
| None | 279.28 | 342.34 | 354.09 | 63.23 | 2.46 |
| Prepared | 277.09 | 315.42 | 320.06 | 58.92 | 1.29 |

Pipeline creation alone cannot account for the cold p95 difference.
The earlier long stall did not recur. Keep cold spikes visible when
deciding whether to use a particular configuration.

Use [the tuner](../../tools/qualification/tune.py) with Python 3.11+
and a compatible model. Supply layer counts for the model under test.

```sh
export GEN2_LIBRARY="$PWD/bindings/gen2-ffi/target/release/libgen2_ffi.dylib"
export PYTHONPATH="$PWD/bindings/gen2-python/src"
python3 -B tools/qualification/tune.py "$PIO_TEST_MODEL" --layers 14 29 --rounds 7 --output placement.json
```

Add `--archive DIR` to include a [prepared Metal archive](../metal-startup.md)
at the highest requested layer count. The tuner excludes that arm if
any launch lacks a recorded pipeline hit. With `--max-cold-ms N` a
single cold miss excludes the configuration. If all fail, the tuner
saves the observations, omits the recommended catalog and exits nonzero.

The output contains local paths. Keep it private. Review the recorded
device, binary digest, workload and memory budget before using the
catalog with Python's `Gen2().open`. Apply any recommended environment
variables before launching the host. Rerun after hardware, OS, weights,
build or workload changes. The tool never changes global defaults.

## Memory and scheduling

[Resource planning](../../tests/resource_planning.rs) sampled each
configuration five times on Metal with a 4,096-token ceiling. Median
increases over baseline in current device allocation are in MiB.
Ranges were identical to the reported precision.

| Model | KV | Fixed | Demand sized |
|---|---|---:|---:|
| Qwen3 0.6B | F16 | 858.1 | 462.0 |
| Qwen3 0.6B | Q8 | 657.9 | 432.1 |
| Llama 3.2 3B | F16 | 2,443.5 | 2,047.4 |
| Llama 3.2 3B | Q8 | 2,235.1 | 2,023.3 |

Each of 160 word-copy checks passed. This is a narrow compatibility
check. General model quality was outside the experiment. Peak process
and device measurements individually stayed below the full charge.
Heap slack overlapped. The snapshot churn test only supports a claim
about the tested large snapshots.

Qwen3 Embedding 0.6B Q8_0 and BGE reranker v2 m3 Q4_K_M peaked at
2,797 MiB managed in the concurrent utility check. A request one MiB
over budget failed and teardown released the charge. In five alternating
mixed runs, each run validated 384 embeddings, 192 scores and indices,
and ten correct text replies. The shared policy issued 240 retrieval
grants. Median foreground completion rose from 56.9 to 84.7 ms and
reranking from 3,290 to 4,421 ms.

The three-minute monitored run completed 642 turns and 20,445 tokens
at Fair with normal pressure. It released all managed charges.
It cannot qualify real sustained throttling, recovery or a 72-hour soak.

## LFM3 Omni

The [paired probe](../../tools/qualification/media.py) starts fresh
processes in alternating order. Each opens LFM3 Omni 2B Q4_K_M with
its matching projector and uses separate sessions for speech, ASR and
a 384×384 PNG. Each pair compared full output digests. The macOS arm64 library for this comparison had SHA-256
`bc91ebde21649de65b7225790bbdf7064b4d87143562c92d3d0f0b159e2c2952`.
The baseline used the previous release library staged before rebuilding
and the Python package from `8b1a7be2`.

| Median across ten final pairs | First event before → after, ms | Complete before → after, ms |
|---|---:|---:|
| Speech | 83.54 → 82.97 | 334.51 → 333.14 |
| ASR | 76.96 → 74.94 | 127.02 → 125.37 |
| Image | 676.83 → 677.05 | 682.43 → 683.17 |

All digests matched. Results depend heavily on load. In an earlier
ten-pair pass during builds, first transcript rose from 108 to 124 ms,
speech completion from 575 to 770 ms, and image first response from
1,981 to 2,268 ms. Treat the small final end-to-end differences as
inconclusive. The following measurements isolate specific work.

| Operation | Median before → after | Checks |
|---|---:|---|
| Snapshot 26,014 float32 samples from Python | 1,623 → 4.75 µs | 200 iterations per version with byte comparison |
| Encode first speech event | 91.13 → 5.96 µs | 1,000 alternating trials, 4,096 vs 256 samples |
| Validate and decode PNG bitmap | 720.08 → 708.79 µs | 200 alternating pairs with identical pixels |

Five concurrent trials began recognition after the first writer delta.
All eight ASR deltas arrived before the last of 128 writer deltas in
every trial. This establishes interleaving at the consumer. GPU kernel
overlap was not measured.

```sh
python3 -B tools/qualification/media.py "$GEN2_LFM3_FIXTURES" --pcm-cost
python3 -B tools/qualification/media.py "$GEN2_LFM3_FIXTURES" --overlap 5
python3 -B tools/qualification/media.py "$GEN2_LFM3_FIXTURES" --rounds 10 \
  --base-root "$BASE_CHECKOUT" --base-library "$BASE_LIBRARY" --output paired.json
cargo test --locked --release --lib compare_bitmap_inputs -- --ignored --nocapture
cargo test --locked --release --manifest-path bindings/gen2-ffi/Cargo.toml \
  --lib compare_first_audio_encoding -- --ignored --nocapture
```

### Speech preparation

Run `model.prepare_speech()?` in Rust or `model.prepare_speech()` in
Python once on an idle worker after loading a speech model. A disposable
session generates one step from “Hello.” and discards the audio. The
call repeats the work each time. Rust requests background priority and
skips text-only models. The Python helper uses an ordinary speech request.
Neither submits text from the application's session. Skip the call when a
request is already waiting.

On the same M4 Pro and LFM3 Omni model, 20 pairs alternated launch order
using the Python client and library
`1a106e73143a2f157685a2552782cc2c96c05b67b5d162ae4e2d0571e2b73077`.
Each process loaded the model and synthesized “Good morning.” in a new
session with a 128-token limit. Prepared requests delivered the first
samples sooner in all 20 pairs. All output digests matched. The Rust
fixture also compared the samples before and after preparation.

| Median in ms | Ordinary | Prepared |
|---|---:|---:|
| Idle preparation | 0 | 85.37 |
| Request to first audio | 85.32 | 65.10 |
| Request to completion | 344.03 | 323.62 |
| Start of model load to first audio, including preparation | 368.59 | 436.14 |

The last row excludes Python startup. The difference shows why this
optimization is opt-in. It increases cold latency. A separate pass
during compilation also favored prepared requests in all 20 pairs
with identical output, at 93.75 versus 69.51 ms to first audio.

After enabling automatic Metal precompilation, a further 20 pairs
during compilation again matched every output digest. All 20 prepared
requests delivered first audio sooner. Median first audio went from
85.00 to 70.30 ms. Load to first audio went from 388.72 to 467.43 ms.
Median preparation took 84.67 ms.

```sh
python3 -B tools/qualification/media.py "$GEN2_LFM3_FIXTURES" \
  --compare-speech-preparation --rounds 20 --output speech-preparation.json
cargo test --locked --release --test lfm3_variants -- \
  --ignored --exact speech_preparation_discards_the_temporary_turn
```

## Distribution

[Six native clients](../../bindings/README.md) agreed on Unicode text,
image input, recognition and synthesis. Speech contained 26,880 samples
at 24 kHz across 16 chunks. The Android 16 arm64 device accepted a
350 MiB compact SmolLM2 135M plan with 513 MiB available. It streamed
eight events. Larger models correctly failed admission. Nominal and
battery saver off matched the device. The critical and saver-on case
used injected signals.

macOS arm64 wheel, npm and SDK archives passed repeat builds, relocation,
offline installs and process restarts. The Python and Node checks include
a local inference turn. Both [Linux jobs at 8ea20b2f](https://github.com/saberra-ai/gen2/actions/runs/51022495791)
passed on arm64 and x86-64. Intel Mac validation remains outstanding.
The controller now publishes residency before it sends the load or
restore reply so a planner on another thread immediately sees the result.
Regression tests also wait for the controller to release its slot before
reading final scheduling and permit counters.

Two independent Astra 6.3 agents used the shipped instructions, local
packages and an existing model to build fresh offline applications.
Python took 22 seconds and Node took 36 seconds. Each agent revised
the prompt once. Neither accessed implementation code or used a
library override. These runs exercise the instructions. The ten-minute
target still needs first-time human developers.

Standalone Dart ran inference. Flutter 3.50.4 built a debug APK against
Android API 36. Inspection verified the app assets, DEX, Flutter runtime,
Gen2 library and C++ runtime. The Flutter APK still needs device execution.
The Unity Editor, Unity player and Unreal plugin builds need their
respective engines. Registry publication remains on hold.
