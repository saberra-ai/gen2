# Advance notice for a foreground request

On a shared Apple M4 Pro, a host that knew when a prepared writing request would arrive could reduce the wait for the first word. The 16-token response still took longer than 100 ms on Llama in every measured trial. The planner accepts one [upcoming interval](../../../../../../docs/embedded-runtime.md#announce-the-next-busy-interval) per runtime.

## Time seen by the caller

The [writing probe](../../../../../../tests/warm_history/message.rs) compared asking for a 500 ms pause at submission with announcing the same pause 16 ms in advance. Each pair used the same story and role for both prompts. The model wrote a continuation with greedy decoding and thinking disabled. One warmup pair preceded 20 measured pairs per model, with order reversed on each pair. The table reports nearest-rank p95 in milliseconds. The final column counts replies that finished in under 100 ms.

| Model | Notice | Preparation | First text | After first text | Finished | Under 100 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen3 0.6B](qwen-writing.jsonl) | At submission | 86.05 | 17.49 | 69.71 | 84.07 | 20/20 |
| Qwen | 16 ms early | 81.45 | 6.76 | 72.72 | 78.28 | 20/20 |
| [Llama 3.2 3B](llama-writing.jsonl) | At submission | 306.06 | 22.46 | 271.51 | 276.76 | 0/20 |
| Llama | 16 ms early | 270.51 | 15.29 | 250.55 | 255.19 | 0/20 |

Advance notice delivered earlier text on 20 of 20 Qwen pairs and 14 of 20 Llama pairs. Completion was earlier in 17 of 20 pairs on each model. All pairs matched on the actual reply and reached the 16-token cap. The probe checks replies in memory and stores only the match result. The replay can check the recorded match, lengths and reuse. It cannot reconstruct the text.

**Preparation precedes both arms.** Gen2 used an existing conversation, processed the exact next message and kept the hint alive. It then started a background turn with 2,048 repetitions of a word. After two prompt batches the host scheduled submission 16 ms ahead. Preparation, initial seeding, peer startup and the lead interval all precede the caller clock. The recorded delay from the scheduled tick to starting the request was below 0.2 ms at p95 in all four groups. First text ends at the first nonempty text delta. Completion ends at the final reply. The after-first interval is computed per reply before taking the percentile. Percentiles cannot be added.

If the host had to pay the full preparation cost at submission, none of the 80 measured replies would fit within 100 ms using the observed times. Adding preparation and completion per turn gave p95 of 170.1 ms at submission and 159.7 ms with advance notice on Qwen, and 582.8 and 525.7 ms on Llama. This sum illustrates the work involved. It excludes peer startup, the lead interval and any change in contention from moving preparation later.

Both paths reused the complete rendered input, 190 tokens on Qwen and 204 on Llama. The first attempt exposed a bug where a timed pause invalidated the ready input. The test stopped on the failed reuse assertion. Timed pauses now preserve published resident input while still interrupting new preparation. Explicit eviction, hint withdrawal and restrictive host samples still invalidate resident work.

In the advance arm a final limited prompt step ran in 20 Qwen and 11 Llama trials. A native step already in progress can consume the entire lead time. Background prompt calls still overlapped the pause in 10 Qwen and all 20 Llama trials. The test cancels the peer after the reply and verifies its cancellation. The next experiment lets it finish.

## Finishing the background turn

These results precede the [follow-up on repeated single-token overruns](../spacing/README.md). It tests a controller that can skip short gaps and reports the new completion cost.

The [periodic probe](../../../../../../tests/host_pressure/periodic.rs) lets a prompt-heavy job run to completion. It requests 8 ms every 16.667 ms, either at the tick or one tick ahead. Each model ran four alternating pairs under responsive sizing. Qwen consumed 1,024 prompt tokens and returned one. Llama consumed 1,038 and returned two. The responses, token counts and stop reasons matched in every pair.

| Model | Notice | Accepted / sent | Share of requested time inside background calls | Total overlap across four turns | Median slot release |
| --- | --- | ---: | ---: | ---: | ---: |
| [Qwen](qwen.jsonl) | At tick | 141 / 141 | 91.2% | 1.029 s | 0.509 s |
| Qwen | One tick early | 585 / 585 | 4.3% | 0.201 s | 2.145 s |
| [Llama](llama.jsonl) | At tick | 666 / 666 | 86.3% | 4.596 s | 2.798 s |
| Llama | One tick early | 4,221 / 4,222 | 34.9% | 11.782 s | 17.571 s |

One Llama reservation returned false even though the host called 16.65 ms ahead. The trace records the refusal without identifying its cause.

Use the fraction to judge how much of a typical requested interval background work occupied. Use the absolute time and the final column to assess the cumulative cost. On Llama, the fraction fell while total overlap increased. The planner can cut adaptive batches down to a single token. Even a single native call can take longer than the 8.667 ms available between requests. For a sustained workload like this, defer the job to a longer idle interval if the app can tolerate the delay.

The numerator sums controller wall time in prompt and decode calls during accepted intervals. It includes thread scheduling and lock delays. The denominator counts 8 ms per accepted request, including late starts and any unused time after release. It includes the last reservation each advance run published before observing release. That reservation has no progress sample. These measurements do not establish GPU utilization, energy use, application frame times or a hard deadline.

Each `windows` entry contains publication start, publication return, second observation, acceptance, completed steps at the first and second observations, then first observation time. All times are signed microsecond offsets from the nominal tick. Advance publication can precede both observations. The final `terminal_reservation` holds publication start, return and acceptance. The [replay](../../../../../responsiveness.py) checks the clocks, counts early publications, bounds overlap by accepted time and excludes late second observations from sampled progress. All reported runs used separate test launches. An earlier Qwen pilot ran alongside a duplicate and is excluded.

## Reproduce

Use the [pinned Q4_K_M models](../../../../../fixtures/embedded/models.json) and set `PIO_TEST_MODEL` to the matching local file. The runs used Metal with 29 of 29 layers on an Apple M4 Pro, llama.cpp `8642541b`, two active session slots for writing and one background turn in the periodic test. Three long-running resource probes shared the host. Run the experiments sequentially with fresh output paths. Replace the model key with `llama-3.2-3b-instruct` for Llama.

```sh
model=qwen3-0.6b
GEN2_FIRST_TEXT_MODEL="$model" GEN2_WARM_ATTENTION=auto GEN2_LATENCY_OUTPUT="$PWD/$model-writing.jsonl" \
  cargo test --release --locked --offline --features resource-audit --test warm_history \
  prepared_writing_during_background_prefill -- --ignored --nocapture --test-threads=1
GEN2_PERIODIC_MODEL="$model" GEN2_PERIODIC_ADVANCE=1 GEN2_PERIODIC_PREFILL=responsive \
  GEN2_PERIODIC_OUTPUT="$PWD/$model.jsonl" \
  cargo test --release --locked --offline --features resource-audit --test host_pressure \
  periodic_host_deferrals -- --ignored --nocapture --test-threads=1
python3 -B benches/responsiveness.py benches/results/embedded/latency/periodic/advance/*.jsonl
python3 -B -m unittest discover -s benches -p test_responsiveness.py
```
