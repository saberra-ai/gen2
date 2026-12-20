# Prompt batching in fresh Python sessions

The [first_text preference](../../../../../bindings/gen2-ffi/README.md#choose-a-prompt-processing-policy) brought all 36 measured Qwen extractions below 100 ms. On Llama it cut median time to first text from 242 to 136 ms, but 23 of 36 cancellations took at least 20 ms to release the slot. Keep the responsive default when cancellation matters. The interruptible policy gave the shortest median cancellation times.

## Results after the first request

Each row covers 36 short requests and 36 separate cancellations. First text and finish are medians from submission. Release starts when the Rust canceller receives the signal and ends when the controller releases the slot. The batch column gives the largest completed adaptive batch on the short requests.

| Model | Preference | Batch tokens | First text | Finish | Correct under 100 ms | Median release | Worst release | Release under 20 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | responsive | 32 | 60.2 ms | 74.9 ms | 30/36 | 10.3 ms | 44.9 ms | 35/36 |
| Qwen3 0.6B | first_text | 64 | 46.7 ms | 61.1 ms | 36/36 | 9.2 ms | 21.3 ms | 35/36 |
| Qwen3 0.6B | interruptible | 4 | 107.6 ms | 121.4 ms | 0/36 | 3.3 ms | 6.8 ms | 36/36 |
| Llama 3.2 3B | responsive | 10 | 242.3 ms | 289.8 ms | 0/36 | 9.9 ms | 18.2 ms | 36/36 |
| Llama 3.2 3B | first_text | 64 | 135.6 ms | 181.7 ms | 0/36 | 36.2 ms | 76.3 ms | 13/36 |
| Llama 3.2 3B | interruptible | 4 | 398.9 ms | 444.7 ms | 0/36 | 7.7 ms | 19.6 ms | 36/36 |

All 216 measured replies matched the four-letter field after trimming and stopped naturally. Qwen processed all 80 input tokens and Llama all 94. Each turn used a new session, reported cold prompt state and produced four tokens. The six inputs recur throughout, so keep the [independent quality review](../windows/startup/review/README.md) for model approval.

## Timing boundaries

The [runner](../../../../hosts/prefill.py) used an installed Python wheel, a debug native library and default offload on a shared M4 Pro. Each group loaded one pinned Q4_K_M model at 2,048 context tokens and 4,096 MiB. The client called `start` with greedy decoding and a 16-token cap and polled at 1 ms intervals. First text means the first nonblank piece. Finish includes the terminal event. Neither timer includes opening a handle, loading, reading reports or application validation. The [session comparison](../sessions/README.md) used a different polling interval and included session creation.

Each group first ran a separate startup request. The [forward process](forward.jsonl) took **10.23 seconds** in native context creation on its first Qwen turn and 10.65 seconds from submission to first text. The [reverse process](reverse.jsonl) started on Llama and spent 32.9 ms creating its first context. Both the starting model and the state of the host could differ. The traces cannot isolate the cause. All 36 initial requests remain in the archive, separate from the measured rows.

Each process rotated three policies through all three order positions. The reverse process reversed the group order. With first_text, Qwen's median completion was 60.9 and 61.3 ms across the two processes, and Llama's was 180.6 and 182.5 ms. Larger batches reduce the number of times the controller can check for cancellation.

For each cancellation the runner prefixed the prompt with 180 repeated sentences. It requested cancellation after a seeded delay of 35 to 125 ms after start returned. The archive records the actual signal time relative to submission. All 216 cancellations submitted native prefill work, produced no text and returned a slot-release measurement. These tests cover prompt processing. They cannot establish the release gate for decode, competing work, or other devices.

## Reproduce

From the repository root, replay the records without weights.

```sh
cd benches
dir=results/embedded/hosts/prefill
python3 -B -m hosts.prefill --replay "$dir/forward.jsonl" "$dir/reverse.jsonl"
python3 -B -m unittest test_host_prefill
```

For live measurements, install the [Python package](../../../../../bindings/gen2-python/README.md), set `GEN2_LIBRARY`, and set `PIO_TEST_MODEL` and `PIO_TEST_SECOND_MODEL` to the [pinned](../../../../fixtures/embedded/models.json) Qwen and Llama files. From `benches` run both orders with the same library.

```sh
python3 -B -m hosts.prefill > /tmp/gen2-forward.jsonl
python3 -B -m hosts.prefill --reverse > /tmp/gen2-reverse.jsonl
python3 -B -m hosts.prefill --replay /tmp/gen2-forward.jsonl /tmp/gen2-reverse.jsonl
```
