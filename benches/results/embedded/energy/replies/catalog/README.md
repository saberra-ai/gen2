# Comparing three resident configurations before a switch

Both launches of the [catalog review](../../../../../../docs/embedded-runtime.md#preview-every-eligible-model-for-a-complete-reply) suggested Qwen with an F16 cache. On the held-out copies, Qwen with Q8 had a faster median. F16 had a lower p95 in both launches. The request ranked by p95 lateness against a 100 ms completion target. No configuration met that target consistently.

The review left the static winner, Llama, in the load plan. The test ran each configuration independently to check the suggestion. No policy was promoted. The labels `llama`, `qwen` and `qwen-q8` mean Llama 3.2 3B Instruct with F16, Qwen3 0.6B with F16 and the same Qwen weights with Q8. Both GGUFs use Q4_K_M.

## Measurements

Only the training column uses the 60 calibration replies per configuration in each launch. All subsequent columns use the 18 held-out replies per configuration in that launch. For 18 observations the nearest-rank p95 is the slowest observation. First text uses the runtime clock including setup and queueing. The caller timer starts before building the request and stops after checking the answer.

| Launch | Configuration | Training finish p95 ms | First text p95 ms | Caller median ms | Caller p95 ms | Under 100 ms | Mean process energy J |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [forward](forward.jsonl) | llama | 1508.2 | 870.0 | 981.4 | 1130.3 | 0/18 | 17.21 |
| [forward](forward.jsonl) | qwen | 239.5 | 104.1 | 144.4 | 200.3 | 0/18 | 2.12 |
| [forward](forward.jsonl) | qwen-q8 | 288.9 | 129.4 | 138.6 | 221.1 | 1/18 | 2.15 |
| [reverse](reverse.jsonl) | llama | 1428.1 | 1099.3 | 903.5 | 1393.1 | 0/18 | 17.85 |
| [reverse](reverse.jsonl) | qwen | 255.7 | 95.2 | 142.9 | 173.6 | 0/18 | 2.15 |
| [reverse](reverse.jsonl) | qwen-q8 | 296.1 | 126.8 | 139.0 | 224.3 | 1/18 | 2.25 |

In each launch all three configurations returned the exact sentence and stopped naturally on all 79 trials, including one warmup. The sampled managed total peaked at 4,778 MiB for the three resident models together on held-out turns. Maximum sampled process RSS was 6,061.4 MiB. Samples taken before and after each turn can miss spikes. Energy comes from the same [process meter](../../README.md) as the two-way experiment.

Starting from an already frozen EXPLAIN and imported table, 100 reviews per process took 11.67 and 12.69 microseconds at the median and 12.75 and 12.88 microseconds at p95. Timings include constructing the returned report and exclude serialization, file verification, model load, evidence collection and the equality check.

## What the probe checks

The [native test](../../../../../../tests/calibration_matrix/replies.rs) loaded three separate configurations on a shared M4 Pro. Each ran on CPU with four threads, one active session, a 2,048-token context and a fresh conversation for each prompt. The admission budget was 8,192 MiB. The supplied quality scores of 100 for Llama and 90 for Qwen make Llama the static control at a floor of 90. These scores are fixture inputs. Both alternative configurations were compared independently with that control.

The test rotates the three arms, alternates their direction and reverses that order in the second process. Every round asks all three to copy the same short or long sentence, alternating 10 and 16 output tokens. The output cap is 32, expected length 12, decoding greedy with reasoning off. Two consecutive 30-trial windows per configuration supply the cost gate. After export and import the review uses only those observations. The test checks each row against the explicit two-entry API, repeats the review on the same request, verifies the static plan stays unchanged and checks that a different cap produces no suggestion.

The evaluation uses three other colors and two lengths, six distinct sentences repeated three times. This holds back inputs within one prompt family on one device. It cannot qualify other tasks, other hardware or deployment. Endurance tests shared the machine. The live checks compared text and load reports. The archive contains correctness flags, timings, memory samples and a single frozen review per launch. Offline replay checks the flags and reconstructs both cost windows, pooled costs, each projected decision and the final recommendation. It cannot recheck the original text.

## Reproduce

Use an Apple silicon Mac, the [pinned files](../../../../../fixtures/embedded/models.json) in `PIO_TEST_MODEL` for Qwen and `PIO_TEST_SECOND_MODEL` for Llama, and the local SDK for the process meter. The recorded release executable had SHA-256 `6900c053c2788417d1f37134a6f9cd6ef38f80bd5c97839b0e925e4d6096f1d3`. The native revision was `8642541b255bfb5dc39cd351a178be09013a55d6`.

```sh
runs=$(mktemp -d)
for order in forward reverse
do
  GEN2_CATALOG_ORDER="$order" GEN2_CATALOG_MATRIX="$runs/$order.jsonl" \
    cargo test --release --offline --locked --features resource-audit,validation,llama-prompt-lookup \
    --test calibration_matrix review_catalog_replies -- --ignored --test-threads=1
done
python3 -B benches/reply_selection.py "$runs"/*.jsonl
python3 -B -m unittest discover -s benches -p test_reply_selection.py
```
