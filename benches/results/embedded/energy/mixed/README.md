# One resident placement and one reload

When only CPU was resident, a warm Metal estimate understated the time to load the weights and process the first prompt. Restricting those estimates to resident handles cut p95 by **60% and 64%** across two launches. It also raised process energy per checked answer by **25% and 32%**. Both changes matter. The automatic calibration comparison kept Metal in a separate experiment that enforced the energy limit.

## When only warm hints are available

Each launch timed 30 paired receipt extractions. Both policies started with the same quality scores and timing estimates from the [warm comparison](../placement.md). The generic `Candidate::costs` setter supplied them for both states, making Metal look cheaper. The `resident_costs` setter supplied them only for a resident hit. The Metal reload then had unknown cost. At equal quality and without a first-visible target, the planner preferred the known CPU cost. This is a static configuration choice. These trials did not train a policy.

| Archive and first policy | Hint | Selected | Median ms | p95 ms | Median load commit ms | Process J per answer | Correct |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Generic first](scoped-cpu.json) | Generic | Metal | 484.58 | 517.50 | 121.15 | 1.387 | 30/30 |
| Generic first | Resident only | CPU | 154.34 | 207.60 | 5.86 | 1.738 | 30/30 |
| [Resident only first](scoped-metal.json) | Generic | Metal | 445.45 | 497.14 | 109.35 | 1.457 | 30/30 |
| Resident only first | Resident only | CPU | 114.14 | 180.46 | 5.55 | 1.931 | 30/30 |

CPU finished sooner on every matched pair. Only one CPU turn and no Metal turn finished in under 100 ms. The same 30 item names appeared in both launches, with three sets of ten allowed values. They also appeared in the earlier packing lists. Each launch generated 256 tokens on Metal and 283 on CPU. The exact field values matched. These are application latencies, including differences in output formatting and work after the load commit.

## When both states have verified observations

The [collector](../../../../../tests/calibration_matrix/residency.rs) first pinned each placement to time the same 60 extractions. The catalog supplied the generic estimates as a control. Its initial choice was Metal. `calibrate_verified_pair` evaluated the resident CPU alternative. Both configurations answered every training item correctly in both launches. The table below uses the trial clock for setup, queue, first text, remaining decode and terminal validation. Each energy value is the mean per successful trial in that window.

| Training order | Window | CPU p95 ms | Metal p95 ms | CPU process J | Metal process J |
| --- | ---: | ---: | ---: | ---: | ---: |
| [CPU first](cpu.json) | 1 | 359.41 | 772.16 | 1.380 | 1.082 |
| CPU first | 2 | 235.33 | 720.05 | 1.438 | 1.117 |
| [Metal first](metal.json) | 1 | 244.66 | 594.89 | 1.399 | 1.144 |
| Metal first | 2 | 245.46 | 690.96 | 1.467 | 1.230 |

CPU cleared the 10% p95 improvement threshold. Its process energy exceeded the allowed 5% increase in all four windows. Both reviews returned `KeepControl`. After freezing the tables, we ran ten pairs per launch through the full catalog on receipts held out from training. All 40 answers were correct. Both policies used Metal every time. Two receipt names appeared in a preliminary pilot whose measurements were excluded. No speedup is attributable to automatic promotion here.

The [detailed preview](../../../../../docs/embedded-runtime.md#inspect-a-calibration-decision) reports the exact sums behind the rounded means. Replaying the CPU-first launch with Metal as control and CPU as challenger gives the following result.

```text
Both windows (30 turns per variant) require at least 10% gain on the same metric and at most 5% regression on the other
Window 1 (control -> challenger)   completion p95 772155 -> 359406 µs (MeetsGain)   total energy 32454243 -> 41388221 µJ (ExceedsLimit)
Window 2 (control -> challenger)   completion p95 720052 -> 235333 µs (MeetsGain)   total energy 33523464 -> 43138430 µJ (ExceedsLimit)
```

A [separate native test](../../../../../tests/verified_calibration.rs) uses synthetic times and energy on actual load handles to force a qualified switch. It checks an intervening load or eviction before evaluation and a measured memory violation. The [shadow tests](../../../../../tests/calibration.rs) reject incomplete cold setup evidence, different environments, unmatched workloads and failed turns.

## Measurement conditions

The shared 64 GiB M4 Pro ran on AC. Both placements used the same [Qwen3 0.6B Q4_K_M](../../../../fixtures/embedded/models.json), F16 KV, four CPU threads, a 2,048-token context, ten expected output tokens, a 64-token cap, greedy decoding, no reasoning and no built-in prompt. The runtime allowed one active session and 8,192 MiB of managed memory. Both handles were loaded and exercised once. CPU offloaded zero of 29 layers and Metal offloaded all 29. Setup checked the verified warm keys against the corresponding earlier capture. The native revision was `8642541b255bfb5dc39cd351a178be09013a55d6`.

Before each timed turn we explicitly evicted Metal and verified that only CPU remained resident. An eviction of an already unloaded handle does nothing. OS file caching was left intact. The experiment measures the cost of a runtime reload. It excludes eviction time and disk cold starts. A real application that retains Metal after the first call can amortize that cost. One-minute host load readings at launch were 16.39 and 18.55 for verified comparisons and 11.34 and 11.39 for resident-only hints. Compare arms within each launch.

Each pair alternated the starting order. File suffixes identify the source warm archive. During training they also identify the first placement. For the receipt comparisons the CPU suffix starts with the generic policy and the Metal suffix starts with its alternative. The caller clock starts before request construction and stops after checking the typed answer. Catalog registration, schema construction and memory samples lie outside it. The load commit is a subset of elapsed time. Energy uses the [process meter](../README.md#what-a-reading-covers). These readings cannot establish whole-device or battery consumption.

## Reproduce

Replay checks the original model and placement evidence, live commit flags, ordering, parsed field values, successful timing and energy records, profile keys, calibration recommendation and held-out selections. The archives contain extracted values, without the original serialized JSON whitespace. Replay does not perform fresh inference or resolve the catalog again.

```sh
cargo test --locked --offline --release --features validation --test calibration_matrix \
  energy::residency::replay_mixed_residency -- --exact --nocapture
```

On the capture host, point `PIO_TEST_MODEL` at the pinned Qwen GGUF. Use the same native revision, settings and source archives. Each capture opens a new file. Collection requires Apple silicon, Metal and the same process accounting support as the [warm experiment](../README.md#reproduce-the-comparison).

```sh
set -eu
out=$(mktemp -d)
for test in paired_residency_energy paired_resident_hints; do
    for first in cpu metal; do
        GEN2_ENERGY_FIRST="$first" GEN2_RESIDENCY_OUTPUT="$out/$test-$first.json" \
            cargo test --locked --offline --release --features validation --test calibration_matrix \
            "energy::residency::$test" -- --ignored --exact --nocapture --test-threads=1
    done
done
```

The first executable SHA-256 was `495e473942de98b28ab5298cc4be537b8918e9fc49337d22ee83196445ad8308`. The resident-hint comparison used `416c640c72c099880eb449167e7431ea289b10a07c0f11b70c975146c90dafbd`. The second build added the state-specific setters and the corresponding comparison. Replay and shared item lists were added after capture.
