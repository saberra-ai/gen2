# Prompt batching for independent generations

A cleared context saves the cost of creating an allocation. The model still has to read the prompt on every call. The [planner](../../../../../src/planner/prefill_calibration.rs) now applies measured batch sizes to `model.generate()` when the new request matches the trial conditions. A conversation, a new allocation and a cleared allocation each need their own evidence.

**The first-text gain repeated on Qwen. The full-answer decision changed.** Two runs of the 16-token workload qualified the larger batch for first text. Only the first run qualified it for completion. Use the objective that matches what the caller waits for.

## One-word answers

Each row covers 60 matched trial pairs. First text is the execution report's p95 in milliseconds. The last column shows the policy applied to a different word after calibration. The CPU step budget was 250 ms and the Metal budget was 20 ms.

| Device and model | Prompt tokens | Responsive | FirstText | Longest FirstText batch | Held-out policy |
| --- | ---: | ---: | ---: | ---: | --- |
| [Metal Qwen3 0.6B](metal-qwen.jsonl) | 41 | 37.7 | 22.7 | 22.5 | Responsive |
| [Metal Llama 3.2 3B](metal-llama.jsonl) | 64 | 178.1 | 83.6 | 85.0 | Responsive |
| [CPU Qwen3 0.6B](cpu-qwen.jsonl) | 41 | 104.9 | 87.2 | 277.0 | Responsive |
| [CPU Llama 3.2 3B](cpu-llama.jsonl) | 64 | 1,249.2 | 599.8 | 739.4 | Responsive |

The larger batch exceeded the step budget for each row. CPU Qwen also missed the latency gate. In its first window of 30 pairs, p95 rose from 124.6 to 198.4 ms. The pooled comparison hides that regression. All four held-out comparisons used the same batch policy on both arms. Differences between those arms show run-to-run variation.

## Sixteen-token answers

For a caller that waits for a complete answer, we calibrated against completion with a 100 ms step budget on Metal. Each held-out row contains 34 timed pairs. The clocks start at dispatch. The interval after first text includes delivery and finalization. All times are milliseconds.

| Model and policy | First text median | After first text median | Completion median | Completion p95 | Completed under 100 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen](copy-qwen.jsonl) default | 21.1 | 52.7 | 74.4 | 132.5 | 29/34 |
| Qwen planned FirstText | 17.5 | 54.4 | 72.3 | 124.7 | 31/34 |
| [Qwen repeat](copy-qwen-repeat.jsonl) default | 27.0 | 69.8 | 96.4 | 162.5 | 19/34 |
| Qwen repeat planned Responsive | 28.8 | 77.0 | 107.3 | 153.1 | 13/34 |
| [Llama](copy-llama.jsonl) default | 176.7 | 243.8 | 413.8 | 467.2 | 0/34 |
| Llama planned Responsive | 169.5 | 235.7 | 409.3 | 490.9 | 0/34 |

In the first launch, Qwen delivered first text earlier in all 34 pairs and finished earlier in 27. The median of the paired completion savings was 4.26 ms. The difference between the two completion medians was 2.03 ms. Each statistic answers a different question because the medians can come from different pairs. The second calibration window qualified on energy savings while completion p95 stayed within the allowed 5% regression.

The first Qwen launch had a peak batch of 26.0 ms. The planner selected FirstText at 100 ms and declined it at 20 ms. On the repeat, the peak was 24.1 ms. First-text p95 fell from 34.4 to 25.6 ms across the explicit trials. The first window's completion p95 fell only from 120.3 to 118.1 ms and energy improved by 7.8%. Neither reached the required 10% gain in that window. Both held-out arms therefore ran Responsive. Most of the wait for a complete answer remained after the first text. Llama's longest batch took 108.7 ms, so the planner kept Responsive. In Llama's explicit trials the faster arm still took 198.1 ms at the median **after** first text. Changing prompt batches alone cannot bring that workload under 100 ms.

For workloads that repeat the input, measure [prompt lookup](../../lookup/README.md) separately. It can reduce the number of decode calls. If the host knows the whole message before submission, [preparation](../resident/message/README.md) can move prompt work earlier. Include that work in the energy and scheduling budget.

## Scope and reproduction

We ran each configuration once on a shared 64 GB M4 Pro and repeated the Qwen copy comparison on the final build. Concurrent CPU endurance jobs, builds and tests limit comparisons across runs. Each process loaded a [pinned Q4_K_M model](../../../../fixtures/embedded/models.json), used 4,096 context positions and a 4,096 MiB resident budget, and prepared one spare allocation. CPU runs used four threads for prompt and decode. Metal runs used the runtime defaults. Model load and spare preparation are outside the timed request. The meter tracks process energy and lifetime peak footprint.

The [release test](../../../../../tests/prefill_calibration.rs) uses greedy text with reasoning and optional template metadata disabled. Each arm must use a cleared allocation with cold KV. For each workload it alternates order, skips a warmup pair, measures two 30-pair windows, checks the matched prompt, an edit and two step limits, then alternates 35 pairs on a second word and excludes the first pair. It checks exact replies, stop conditions, energy, and memory. A four-token cap allows a natural one-token stop. The copy workload ends at 16 tokens. The two words exercise one template and do not measure general task quality. Step limits compare past measurements and cannot guarantee latency on the next run.

The initial six runs used an executable with SHA-256 `78666dfe7811d5e61db2e0b60a06f56f0be3707ea126a68f514bc3b7db681fec`, built with working changes on `c8a7c0cb`. It read the first allocation from a snapshot of native timings. The final implementation reads the same counters under the existing lock, adds the allocation to text reports and excludes these requests from ordinary forecasts and prompt lookup calibration. The repeat used this build with SHA-256 `edb3c4743a6a8c7c748201587028d7bbdfc914eab985fd97c135e9906d4376da`. Build and host load both changed, so these runs cannot isolate the effect of the implementation changes.

Run from the repository root on Apple silicon. Set `PIO_TEST_MODEL` to the matching local file and `GEN2_FIRST_TEXT_MODEL` to `qwen3-0.6b` or `llama-3.2-3b-instruct`. Start with a fresh output directory for each model.

```sh
out=$(mktemp -d)
export GEN2_PREFILL_GENERATE=1 GEN2_PREFILL_PAIRS=60
for cpu in 0 1; do
  GEN2_PREFILL_SHORT=1 GEN2_PREFILL_CPU="$cpu" GEN2_PREFILL_OUTPUT="$out/word-$cpu.jsonl" \
    cargo test --release --locked --features resource-audit --test prefill_calibration \
    -- --ignored --exact measured_metal_batches
done
GEN2_PREFILL_COPY=1 GEN2_PREFILL_RELAXED=1 GEN2_PREFILL_OUTPUT="$out/copy.jsonl" \
  cargo test --release --locked --features resource-audit --test prefill_calibration \
  -- --ignored --exact measured_metal_batches
python3 -B benches/responsiveness.py "$out"/*.jsonl
python3 -B benches/responsiveness.py benches/results/embedded/latency/independent/*.jsonl
```
