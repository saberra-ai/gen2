# Warm CPU and Metal placement for checked extraction

On one M4 Pro, Gen2 chose CPU with the static catalog and Metal with verified calibration. **Calibrated requests finished under 100 ms in 60 of 60 trials. Static requests did so in 4 of 60.** All 120 requests returned the correct JSON value. This measures routing between two already resident configurations of Qwen3 0.6B Q4_K_M. It excludes loading either set of weights from storage.

See the [reload comparison](mixed/README.md) for the same variants when only CPU is resident.

## Time through a usable answer

Each launch used the same 30 distinct packing lists and three sets of ten permitted item names. These inputs were absent from screening and calibration. A fresh process rebuilt the profiles using training observations alone, exported and imported the table, verified both live keys and warmed the models. Each pair alternated which policy ran first. The next launch used the other profile and reversed the order.

| Training order | Policy | Actual placement | Median ms | p95 ms | Under 100 ms | Exact | Process J per answer |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [CPU first](routed-cpu.json) | Static | CPU | 109.93 | 113.14 | 2/30 | 30/30 | 2.035 |
| CPU first | Calibrated | Metal | 78.36 | 81.65 | 30/30 | 30/30 | 0.140 |
| [Metal first](routed-metal.json) | Static | CPU | 109.76 | 114.85 | 2/30 | 30/30 | 2.041 |
| Metal first | Calibrated | Metal | 78.24 | 81.30 | 30/30 | 30/30 | 0.141 |

The [routed test](../../../../tests/calibration_matrix/routed.rs) starts the caller clock before building the two-candidate request. It includes applying the comparison when enabled, planning, loading the selected resident handle, preparing the validated request, generation, JSON validation and checking the value against the packing list. Prompt formatting, creating an empty session and constructing the reusable schema are outside that clock. The harness confirms the returned model ID belongs to the selected placement and requires a natural stop. Replay parses the stored answer for every request.

P95 fell by 27.83% and 29.21% against the static plan. Each launch had 23 pairs with byte-identical JSON and the same token counts. Within those pairs the median saving was 31.65 and 31.38 ms respectively. The other seven pairs differed in JSON whitespace. CPU generated 307 tokens and Metal generated 298 per launch. This is a task latency comparison. It does not measure raw kernel speed.

The measured p95 and the old linear forecast both favor Metal on these inputs. The gain here comes from choosing a different placement than the static policy. The [ranking regression](../../../../tests/verified_calibration.rs) uses synthetic trials to show when the two formulas disagree.

## How the planner chose

The [training harness](../../../../tests/calibration_matrix/energy.rs) used a shared 64 GiB M4 Pro on AC, llama.cpp revision `8642541b255bfb5dc39cd351a178be09013a55d6`, the [pinned Qwen GGUF](../../../fixtures/embedded/models.json), F16 KV, a 2,048-token context, four CPU threads and one active session. The CPU handle offloaded zero of 29 layers and Metal offloaded all 29. Both stayed resident under an 8,192 MiB managed limit. The maximum sampled ledger charge was 2,318,401,536 bytes and the maximum sampled process RSS was 1,980,153,856 bytes. Boundary samples can miss spikes. Each request used a fresh session with the built-in prompt disabled, greedy decoding, reasoning off and a 64-token limit. The expected output bucket was ten tokens. Packing list replies ranged from seven to twelve tokens.

Both placements answered all ten screening items correctly, above the 80-point quality floor. The initial catalog preferred CPU. The verified comparison checked two consecutive windows of 30 paired extractions, then ranked the qualified pair by pooled p95. Both windows met the required 10% latency improvement with process energy within the allowed limit. Each training launch checked another ten receipts after freezing the decision. Receipt timings below come from single-candidate trials. Each p95 is the largest of ten times. These archives store receipt verdicts, so only the later packing lists support independent rescoring.

| Archive | Placement | Window 1 p95 ms | Window 2 p95 ms | Ranked p95 ms | Receipt p95 ms | Correct receipts |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [CPU first](cpu-first.json) | CPU | 107.39 | 106.45 | 107.02 | 115.18 | 10/10 |
| CPU first | Metal | 79.23 | 81.92 | 80.65 | 88.97 | 10/10 |
| [Metal first](metal-first.json) | CPU | 107.31 | 106.35 | 106.79 | 115.33 | 10/10 |
| Metal first | Metal | 80.89 | 81.10 | 80.89 | 83.39 | 10/10 |

The planner combines observed setup, queue, first text, remaining decode and terminal validation. The packing list clock also includes host work and the live catalog decision. In these launches 25/30 and 28/30 Metal calls met the training p95 value. Only 5/30 and 3/30 CPU calls did. A measured ranking can be useful even when it underestimates wall time on a new prompt family. Static EXPLAIN took 10 and 11 µs at p95 across 40 calls per launch. With verified calibration it took 28 µs in both.

The [process meter](README.md#what-a-reading-covers) measures the host process. The readings do not establish whole-device energy, GPU energy or battery savings. The experiment leaves learning opt-in. More hosts, output lengths, power states and independently scored workloads still need qualification.

## Independent rerun of the commands

We repeated collection with the explicit source path below, rebuilding the profiles from new trials and alternating the placement order. The CPU-first and Metal-first runs used the same 30 packing lists as before. They check repeatability on one host. They add no new prompt coverage.

| Fresh training archive | Routed archive | Static p95 ms | Calibrated p95 ms | Static under 100 ms | Calibrated under 100 ms | Exact across both policies |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [CPU first](repeat/cpu-first.json) | [Packing lists](repeat/routed-cpu.json) | 117.99 | 81.90 | 2/30 | 30/30 | 60/60 |
| [Metal first](repeat/metal-first.json) | [Packing lists](repeat/routed-metal.json) | 112.68 | 81.95 | 2/30 | 30/30 | 60/60 |

Both training and execution used release executable SHA-256 `06c534be08ea9da845d333bc1b93db980d4714f1bbed47bb5bb8248461d8e758`. The archive replay now checks both series.

## Reproduce

Replay the eight placement archives and earlier CPU comparisons without a model or Apple process counters.

```sh
cargo test --locked --offline --features validation --test calibration_matrix energy:: -- --nocapture
```

For fresh measurements use Apple silicon with Metal, the macOS process counters described above and the pinned file in `PIO_TEST_MODEL`. The script collects new data in an empty directory. Each second-stage run reads its own first-stage data. Run from the repository root.

```sh
set -eu
out=$(mktemp -d)
for first in cpu metal; do
    export GEN2_ENERGY_FIRST="$first"
    export GEN2_PLACEMENT_SOURCE="$out/$first-first.json"
    GEN2_ENERGY_OUTPUT="$GEN2_PLACEMENT_SOURCE" \
        cargo test --release --locked --offline --features validation --test calibration_matrix \
        energy::paired_placement_energy -- --exact --ignored --nocapture --test-threads=1
    GEN2_ENERGY_OUTPUT="$out/routed-$first.json" \
        cargo test --release --locked --offline --features validation --test calibration_matrix \
        energy::routed::execute_restored_placement -- --exact --ignored --nocapture --test-threads=1
done
```

The original runs collected both training sets before either packing list run. The training executable SHA-256 was `85c0bfe78471c9bdd1c71d73e6220591904a9e8d9b716a40c2e509fb0e534659`. The packing list executable was `b9d0f5bfcf64bf202a1bf0edaad008aa1eb3c901baa4a41a5cb0726120348d14`. Subsequent harness edits added the explicit source path and strengthened replay checks. The planner code is in `b1604ff5`.
