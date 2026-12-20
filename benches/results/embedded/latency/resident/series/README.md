# First text and completion across three launches

On the [same 2,048-token warm conversation](../README.md#method-and-reproduction), every prepared request returned the same one-word answer sooner than the ordinary turn in its trial. All 102 prepared replies per model finished within 100 ms of submission. This depends on finishing the worker in advance. Counting worker time raised first-text p95 on both models.

## What the caller waited for

All times are milliseconds. Pool the 102 measured trials per case before computing nearest-rank p95. The paired column gives the median of the 102 individual differences in completion time against ordinary generation. Serial first text includes preparation and any withdrawal. Last column counts completed replies strictly below 100 ms.

| Model | Case | First p95 | Complete p95 | Paired change | Worker p95 | Serial first p95 | Below 100 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | Ordinary | 31.599 | 37.523 | 0 | 0 | 31.599 | 102 |
| Qwen | Prepared | 16.835 | 21.636 | −11.287 | 49.957 | 67.604 | 102 |
| Qwen | Edited | 22.961 | 27.535 | −5.997 | 49.078 | 71.685 | 102 |
| Qwen | Revoked | 28.426 | 33.605 | −1.276 | 48.952 | 78.422 | 102 |
| Llama | Ordinary | 126.021 | 142.170 | 0 | 0 | 126.021 | 8 |
| Llama | Prepared | 29.397 | 45.790 | −74.880 | 141.174 | 172.327 | 102 |
| Llama | Edited | 67.780 | 83.076 | −43.077 | 138.660 | 207.184 | 102 |
| Llama | Revoked | 103.516 | 118.309 | −11.486 | 130.240 | 231.289 | 54 |

After withdrawal, both models reused exactly the ordinary token count. The revoked arm still performed the extra work before submission. The experiment cannot isolate the effect of device activity on the next turn. Prepared requests left 12 foreground tokens on Qwen and 8 on Llama. The worker sampled no output. These results cover one synthetic short answer on a shared M4 Pro and do not measure sustained output speed or qualify the ordinary warm-session target.

## How much lead time to allow

Use the higher of the first two launches' prepared worker p95s as a fixed lead for launch three. This includes dispatch and setup. Count workers that finished within that time, before adding any withdrawal. This retrospective test measures readiness. The caller waited for every worker, so there are no measurements of takeover at a live deadline here.

| Model | Lead ms | Third prepared p95 ms | Prepared ready | Edited ready | Revoked ready |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen | 53.856 | 49.898 | 34/34 | 34/34 | 34/34 |
| Llama | 169.603 | 151.128 | 34/34 | 33/34 | 34/34 |

One edited Llama worker ran 7.902 ms past its projected submission. Avoid blocking the real turn for a late worker.

## Reproduce

The [launch log](run.txt) pins the release executable built at `271ef3d1`. An older resource pilot ran alongside this test. Host load varied. Each process rotated four arms, with one discarded warmup per arm and 34 measured groups. Raw records in launch order are [Qwen 1](1/qwen.jsonl), [Llama 1](1/llama.jsonl), [Llama 2](2/llama.jsonl), [Qwen 2](2/qwen.jsonl), [Qwen 3](3/qwen.jsonl) and [Llama 3](3/llama.jsonl).

Use the parent page's `run_trial` function and model variables. Set `PIO_SCHEDULER_TRIALS=34` and `GEN2_WARM_ATTENTION=auto`. Call only `resident_prefix` in the order above with separate output directories named `1`, `2` and `3`. The [replay](../../../../../resident_series.py) also checks for repeated groups, different answers and profile drift.

```sh
python3 -B benches/resident_series.py benches/results/embedded/latency/resident/series
```
