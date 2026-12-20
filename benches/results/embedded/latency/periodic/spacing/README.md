# When one prompt token exceeds the available time

Four Llama background turns spent 10.80 seconds inside the host’s requested pauses. With [spaced batches](../../../../../../docs/embedded-runtime.md#when-one-token-takes-too-long) they spent 4.46 seconds there. Median time to release the controller slot fell from 17.25 to 8.59 seconds. On Qwen the release and overlap ranges intersected, so these runs do not establish a speedup.

## Background completion

The [periodic test](../../../../../../tests/host_pressure/periodic.rs) asked the host to reserve 8 ms every 16.667 ms. In each launch, four pairs alternated ordering between a request at the tick and a request one tick ahead. The table compares the **advance arm** across revisions. Overlap is summed across four turns, release spans dispatch to slot release and the longest step covers every prefill call. The baseline used `8d5a6794`. The trial used this change. Baseline ran first. Warmth, host load and thermals can vary between launches.

| Model and revision | Release range (s) | Total overlap (s) | Share of requested time | Spaced / all prefill steps | Longest step (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Llama baseline](llama-baseline.jsonl) | 17.01–17.48 | 10.798 | 32.7% | 0 / 4,055 | 43.75 |
| [Llama trial](llama-trial.jsonl) | 8.35–8.62 | 4.463 | 27.5% | 444 / 681 | 28.02 |
| [Qwen baseline](qwen-baseline.jsonl) | 1.81–2.67 | 0.162 | 4.1% | 0 / 499 | 12.53 |
| [Qwen trial](qwen-trial.jsonl) | 1.55–2.15 | 0.169 | 4.8% | 5 / 428 | 15.09 |

Each Llama turn previously took over 1,000 steps. The first eight reported batch sizes show the reduction to one token. The planner now yields through several short gaps after two consecutive single-token overruns. When the next eligible gap arrives it tries a batch of up to eight tokens. Every Llama trial finished more than 20% sooner and accumulated over 20% less overlap than even the fastest and lowest-overlap baseline runs. The controller still spent over a quarter of requested time inside calls. An individual larger batch can occupy an entire pause.

The [overlap clock](../advance/README.md#finishing-the-background-turn) measures controller time in backend calls during accepted reservations. The denominator includes the full terminal reservation. Of the advance requests, Llama accepted 4,130/4,130 before and 2,032/2,041 after. Qwen accepted 496/499 and 441/442. The host cannot assume every reservation succeeds. These measurements say nothing about GPU utilization or frame rate. The tests check greedy output, stop reason and length against the reactive control within each pair. The first launches omitted text and fingerprints, so they cannot establish cross-revision text equality. The [repeat](#check-the-replies-across-revisions) adds that check.

## Foreground writing

This second experiment uses the updated runtime for both arms. It changes when the host announces the **final** 500 ms pause, so it measures the benefit of advance notice with repeated contention. It cannot isolate the effect of spacing on foreground latency.

The [test](../../../../../../tests/warm_history/message.rs) first prepares the complete writing prompt on a live conversation. A separate background request then runs through 12 to 15 prior 8 ms pauses spaced 16 ms apart. Both arms announce those pauses one period ahead. The host announces the final pause either at submission or one period ahead. The shortest measured advance notice exceeded 15 ms. Each model ran one warmup pair and 20 measured pairs across four prompts, alternating order. Every measured Llama background request used spaced batches. None of the Qwen writing peers needed them.

Times are nearest-rank p95 milliseconds, with each arrow going from notice at submission to advance notice. First text ends at the first nonempty text delta. Completion ends at the final 16-token reply. Both clocks begin after preparation and all prior pauses. Win counts compare the two times within each pair.

| Model | First text | Completion | Earlier text | Earlier completion | Preparation plus completion |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Llama](llama-writing.jsonl) | 21.59 → 11.53 | 229.57 → 216.74 | 20/20 | 14/20 | 462.18 → 454.24 |
| [Qwen](qwen-writing.jsonl) | 8.21 → 3.49 | 71.89 → 95.05 | 18/20 | 17/20 | 153.91 → 178.79 |

Qwen’s completion p95 worsened by 23.16 ms despite most pairs improving. Time after first text rose from 67.41 to 92.10 ms at p95. A sample of 20 turns per arm makes this sensitive to two slow turns. Both arms finished under 100 ms on all Qwen turns and no Llama turns. Each pair produced identical text and used the prepared input. The last column adds each request’s actual preparation and completion durations before taking the percentile. It excludes the peer’s startup and the gap between preparation and submission. None of the 80 sums fell below 100 ms.

## Cancellation and priority

A [separate control](../../../../../../tests/host_pressure/periodic.rs) limited each adaptive step to four tokens, then repeatedly reserved 17 ms out of every 20. Both models entered spaced mode. During a final two-second pause each model released a cancelled background turn without further prompt progress. A second turn on each model progressed after foreground promotion and then honoured cancellation before expiry. The test also checks EXPLAIN and the observed batch cap. This checks behavior under stress. Four cancellations are insufficient to qualify the 20 ms release target.

## Reproduce

Run each model separately on a shared Apple M4 Pro with 29/29 layers on Metal and the [pinned Q4_K_M files](../../../../../fixtures/embedded/models.json). Set `PIO_TEST_MODEL` to the corresponding local GGUF. Replace the key below with `llama-3.2-3b-instruct` for Llama. Use a fresh destination each time. Run the first command at the baseline and again at this revision. The writing and cancellation probes use this revision. Three existing resource probes remained active during measurement.

```sh
model=qwen3-0.6b
GEN2_PERIODIC_MODEL="$model" GEN2_PERIODIC_ADVANCE=1 GEN2_PERIODIC_PREFILL=responsive \
  GEN2_PERIODIC_OUTPUT="$PWD/$model-$(git rev-parse --short HEAD).jsonl" \
  cargo test --release --locked --offline --features resource-audit --test host_pressure \
  periodic_host_deferrals -- --ignored --nocapture --test-threads=1
GEN2_FIRST_TEXT_MODEL="$model" GEN2_WARM_ATTENTION=auto GEN2_WRITING_PERIODIC=1 \
  GEN2_LATENCY_OUTPUT="$PWD/$model-writing.jsonl" \
  cargo test --release --locked --offline --features resource-audit --test warm_history \
  prepared_writing_during_background_prefill -- --ignored --nocapture --test-threads=1
cargo test --release --locked --offline --features resource-audit --test host_pressure \
  spaced_background_prefill -- --ignored --nocapture --test-threads=1
python3 -B benches/responsiveness.py benches/results/embedded/latency/periodic/spacing/*.jsonl
python3 -B -m unittest discover -s benches -p test_responsiveness.py
```

### Check the replies across revisions

We reversed launch order for the repeat. All 16 corresponding replies had matching fingerprints across revisions, including eight reactive controls. The same 20% margin held for each Llama release time and aggregate call overlap. The longest Llama call grew from 29.8 to 32.5 ms on this repeat. A single pause can still be missed completely.

| Model | Median release, before → after | Total overlap, before → after | Requested time occupied, before → after |
| --- | ---: | ---: | ---: |
| Llama [baseline](repeat/llama-baseline.jsonl) and [trial](repeat/llama-trial.jsonl) | 17.08 → 8.62 s | 10.637 → 4.487 s | 32.5% → 27.2% |
| Qwen [baseline](repeat/qwen-baseline.jsonl) and [trial](repeat/qwen-trial.jsonl) | 1.77 → 1.89 s | 0.119 → 0.168 s | 3.5% → 4.6% |

Qwen spent more total time in pauses on both comparisons. The repeated trial used spacing in only one of 458 prefill steps. The range of release times again overlapped the baseline. The two launches do not establish the cause of the increase.

Each new periodic trace stores `reply_sha256` for the synthetic response bytes before trimming. The replay checks the two arms inside each pair, then compares every corresponding reply across revisions with the same model, placement, prompt token count and output length. It rejects older archives without these fingerprints. A matching fingerprint here only checks the returned text. It cannot assess answer quality.

To repeat the comparison, use the same fixture at both revisions. In a separate checkout of `8d5a6794`, add the following import and one field to the existing `run` JSON in `tests/host_pressure/periodic.rs`. Leave the library sources unchanged.

```diff
 use serde_json::{Value, json};
+use sha2::{Digest, Sha256};
 ...
     let mut run = json!({
+        "reply_sha256":hex::encode(Sha256::digest(reply.text().as_bytes())),
```

Run the periodic command above on the updated runtime first, then on the instrumented baseline. The archived check uses the following commands from the repository root.

```sh
dir=benches/results/embedded/latency/periodic/spacing/repeat
for model in qwen llama
do
  python3 -B benches/responsiveness.py --compare-periodic \
    "$dir/$model-baseline.jsonl" "$dir/$model-trial.jsonl"
done
```
