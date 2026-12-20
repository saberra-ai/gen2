# Process energy for checked extraction

For the same model on two backends, the [CPU and Metal placement experiment](placement.md) measures the static and calibrated choices through the public runtime. The comparison below varies the model and keeps both on CPU.

See the [completion target comparison](deadlines/README.md) for two-model selection with different application targets and a workload change.

For fresh text sessions, the [whole-reply comparison](replies/README.md) checks routing at a fixed limit when the answer length varies.

## Two models on CPU

The static planner selected Qwen3 0.6B. After 60 paired observations the planner kept that choice in both launches. **The calibration data supports retaining the default for this fixture.** This comparison establishes no advantage for learned routing. It covers one shared Mac, two CPU configurations and a constrained task.

Both policies choosing Qwen share the same measured answers. The fixed Llama 3.2 3B baseline gives the other eligible configuration. The two archives contain the [Llama-first run](llama-first.json) and [Qwen-first run](qwen-first.json). Rows below cover the unseen receipts only.

| First in launch | Model | Exact | p95 to usable answer | J per exact answer | J per generated token | Forecast | Median absolute percentage error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama | Llama | 10/10 | 914.93 ms | 12.531 | 1.627 | 786.19 ms | 13.01% |
| Llama | Qwen | 10/10 | 470.82 ms | 2.845 | 0.266 | 308.29 ms | 4.65% |
| Qwen | Llama | 10/10 | 938.87 ms | 12.192 | 1.583 | 755.74 ms | 10.29% |
| Qwen | Qwen | 10/10 | 437.61 ms | 2.724 | 0.255 | 300.23 ms | 4.28% |

All 320 scored turns passed the exact check, including 40 screening, 240 training and 40 receipt turns. The collector recorded a nonzero energy reading for every scored turn and added each to its designated table. In the Llama-first launch the planner took 21 µs at p95 for static EXPLAIN and 53 µs with verified comparison. In the Qwen-first launch those figures were 20 and 48 µs. This catalog has just two entries.

The replay computes each model's forecast from the frozen training estimate at ten tokens. It uses median time through first output, nine more token intervals at the pooled rate and median validation time. The error denominator is observed end-to-end time for each exact answer. Across ten receipts per launch, Llama generated 77 tokens and Qwen generated 107. Energy per token includes prompt processing and validation, so the per-answer column is the better comparison for this task.

Idle energy ranged from 0.60 to 10.74 mJ across 160 sleep intervals lasting 100.08 to 112.28 ms. Across both runs, the maximum managed charge was 3,935,305,728 bytes. Maximum sampled process RSS was 5,625,298,944 bytes. The largest observed lifetime physical footprint was 3,188,462,296 bytes. These metrics cover different memory and cannot be added together.

Both launches ran on the same machine with the same ten receipts. Training and receipt prompts used different vocabulary and instructions, but shared the two-word task and ten-choice schema. A new device, unconstrained extraction, thermal drift and workloads with mixed success rates still need independent evaluation. Both runs leave runtime defaults unchanged.

## Reproduce the comparison

Run the [matrix](../../../../tests/calibration_matrix/energy.rs) in a fresh test process for each order. Collection requires Apple silicon, macOS with version 6 process accounting, the C compiler and SDK, and both approved local artifacts. The Rust test checks each digest. Use new output paths. The test opens each file exclusively.

```sh
export PIO_TEST_MODEL=/models/Qwen3-0.6B-Q4_K_M.gguf
export PIO_TEST_SECOND_MODEL=/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf
for first in llama qwen; do
    GEN2_ENERGY_FIRST="$first" GEN2_ENERGY_OUTPUT="$first-first.json" \
        cargo test --release --locked --offline --features validation \
        --test calibration_matrix paired_process_energy -- --ignored --nocapture --test-threads=1
done
```

Replay the two CPU runs and the same-model placement comparison with the llama.cpp backend and validation enabled. The collector checks exact strings live and keeps only the verdicts. Replay can recount those verdicts but cannot rescore the answers. It checks the model order and energy conversion, rebuilds the table from training alone and compares the recommendation and estimates with the saved planner review. It requires neither the GGUFs nor Apple process counters.

```sh
cargo test --locked --offline --features validation --test calibration_matrix replay_process_energy
```

### Protocol

The shared M4 Pro had 64 GiB of memory and ran macOS 26.3 on AC power. We used Rust 1.98.0, the release profile with validation, and llama.cpp revision `8642541b255bfb5dc39cd351a178be09013a55d6`. Both Q4_K_M models stayed loaded under an 8,192 MiB managed budget. Each request used a fresh session, four CPU threads, zero GPU layers, a 2,048-token context, greedy sampling, reasoning off and a 64-token cap. The planner expected ten visible tokens. Each answer had to pass JSON validation against ten allowed values and equal the expected string exactly.

1. Warm each model once. Discard those observations. Alternate the first model on successive pairs. Reverse that order for the second launch.
2. Screen ten bracketed phrases and score each correct answer at ten points. Give the static planner both candidates with a quality floor of 80. The fixed baseline always uses Llama.
3. Collect six new lists of ten bracketed phrases. Each group of three lists supplies a 30-pair comparison window. The planner sees only measurements accepted by the verified trial API. Compare using the static choice as control. Each window needs a 10% reduction in the same metric, p95 completion or energy, with the other cost no more than 5% higher.
4. Freeze the selection before evaluating receipts. Time 40 calls each to static and calibrated EXPLAIN in alternating order. Both include request construction. The calibrated timing includes key derivation and comparison.
5. Change the instruction, vocabulary and input format. Extract one item name from each of ten short receipts. Measure both models on each receipt, writing to a disposable table. Score policies by looking up their frozen choices in these same pairs. Policies choosing the same model share observations.

### What a reading covers

The [test meter](../../../../tests/calibration_matrix/meter.rs) asks `proc_pid_rusage` for its own process. It checks the version, buffer layout and field offsets against the local SDK before sampling. The energy estimate is the difference between two [Apple XNU `ri_energy_nj` counters](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/sys/resource.h) surrounding the task. The wall clock starts just after the first sample and ends just before the second. Both intervals cover planning and warm load through the checked result. They exclude artifact verification, prompt and schema construction, session creation, memory probes, calibration updates and writing the archive. Controller cleanup may continue past delivery. The planner uses its own disjoint intervals for the comparison.

A nonincreasing counter yields missing energy. Calibration rounds once to the nearest microjoule and drops readings that round to zero. Summary ratios use total raw energy for all attempts divided by exact answers or by all reported completion tokens. This includes the cost of mistakes. An incomplete energy series or zero denominator leaves the ratio unknown. A missing token count removes the token ratio. Nearest-rank p95 over ten successful answers is the slowest one.

The counter covers the test process, including its other threads. This is an OS estimate without a known error bound. We have no separate GPU, battery or whole-machine measurement. Each pair includes a separate 100 ms sleep before both attempts. These controls expose background work and delayed accounting. We leave them unsubtracted. The ledger and RSS samples before and after a task can miss short peaks. Physical footprint is an endpoint reading, and the lifetime maximum includes setup and both models.
