# How quickly can a local model return a correct decision?

On a shared M4 Pro, Llama 3.2 3B Instruct returned 33 correct ticket labels in 36 attempts. With the message ready before submission, all 33 correct answers finished within 100 ms. Starting preparation at submission would have put all 33 correct letter replies over budget. Qwen3 0.6B was faster but answered every letter prompt with A.

## End to end through Python

Each row covers 36 ordinary and 36 prepared turns per launch. Each cell shows the [initial run](initial.jsonl) followed by the [repeat](repeat.jsonl). The first three timing columns are p95 milliseconds through the end of the stream. The last three count correct replies strictly under 100 ms out of all 36 attempts. Serial adds each turn's measured preparation time to its measured finish time before scoring.

| Model and answer format | Ordinary | Prepared | Serial | Ordinary hits | Prepared hits | Serial hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama letters | 106.4 / 124.0 | 21.8 / 22.7 | 163.1 / 164.6 | 27 / 20 | 33 / 33 | 0 / 0 |
| Llama words | 119.7 / 138.0 | 21.9 / 26.4 | 150.8 / 167.1 | 18 / 21 | 33 / 33 | 3 / 2 |
| Qwen letters | 51.1 / 50.3 | 9.2 / 9.2 | 50.8 / 68.5 | 11 / 12 | 12 / 12 | 12 / 12 |
| Qwen words | 34.4 / 31.3 | 9.1 / 15.6 | 45.2 / 90.1 | 13 / 13 | 13 / 13 | 13 / 13 |

First nonblank text arrived in 2.9 / 3.0 ms at p95 on prepared Llama letter turns. The caller still had to wait for the stop event. All 288 pairs matched on seed, answer, token count and stop reason. All replies stopped naturally. Correctness was unchanged by preparation. Llama scored 33/36 with both formats in each launch. Qwen scored 12/36 with letters and 13/36 with words. The words experiment followed the poor letter result. The repeat reversed the launch order.

These are six distinct tickets repeated in different conversation positions. The model sees earlier answers. This is a latency probe with a correctness check. Use independent examples to establish any application quality floor. A 36-turn p95 is the second slowest turn. Four CPU resource probes shared the machine, and the client did not record GPU placement.

## What the planner can use

A host that already has authorized input can [prepare it on the idle conversation](../../../../../bindings/gen2-python/README.md) and submit the final text as usual. A prepared timing assumes the work finished before submission. When there is no lead time, ordinary dispatch won over serial preparation on Llama. Use [separate forecasts for each input state](../../../../../docs/embedded-runtime.md#forecast-a-live-conversation) and a quality floor established for the exact model, task and prompt. Look at the [16-token writing results](../../latency/resident/forecast/live/README.md) before extrapolating to longer replies.

## Reproduce

Use the installed Python wheel and native library from the [copy experiment](../lookup/README.md). The native SHA-256 is recorded on each line. The wheel SHA-256 is `efbfe529147e2ac7f3b1ebd4da1eebd069a36bb6c6c7e66afd7ef8fafd795394`. Set `GEN2_LIBRARY` to the library, `QWEN` and `LLAMA` to the [pinned GGUF files](../../../../fixtures/embedded/models.json). Each arm loads a fresh handle, uses a 2,048-token window and 4,096 MiB budget, seeds a warm conversation and submits six greedy requests capped at eight tokens. The [client](../../../../hosts/classify.py) rotates the starting ticket and alternates which arm runs first. Timing includes Python polling, excludes loading, seeding and reading the final report, and records preparation separately. The [replay](../../../../hosts/ticket_results.py) compares case-sensitive labels after trimming outside whitespace and requires a natural stop. The initial archive adds the known `words` switch from each invocation. The repeat includes the switch directly.

```sh
cd benches
python3 -B -m hosts.ticket_results results/embedded/hosts/classify/{initial,repeat}.jsonl
out=$(mktemp -d)
(
  set -e
  PIO_TEST_MODEL="$LLAMA" python3 -B hosts/classify.py llama-3.2-3b-instruct --words
  PIO_TEST_MODEL="$QWEN" python3 -B hosts/classify.py qwen3-0.6b --words
  PIO_TEST_MODEL="$LLAMA" python3 -B hosts/classify.py llama-3.2-3b-instruct
  PIO_TEST_MODEL="$QWEN" python3 -B hosts/classify.py qwen3-0.6b
) > "$out/repeat.jsonl" && python3 -B -m hosts.ticket_results "$out/repeat.jsonl"
```
