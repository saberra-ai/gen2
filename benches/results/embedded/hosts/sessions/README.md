# Share one loaded model across independent sessions

For a verified local catalog, opening a fresh [Python session](../../../../../bindings/gen2-python/README.md#share-a-loaded-model) on a loaded model took a median of 39 µs on Qwen and 28 µs on Llama. Each session processed a full prompt. First text still took 94 ms and 247 ms respectively.

## What the caller waited for

The [runner](../../../../hosts/session_reuse.py) compared two ways to handle six unrelated inputs. The first opened the pinned catalog and loaded a model for each input. The second did that once before the group and called `new_session()` for each input. It closed each session before starting the next. A second pass reversed the group and input order for each model. Each row summarizes 12 requests from the [raw records](runs.jsonl).

| Model | Load frequency | Median ready | Median backend first token | Median first text | Median finish | Mean finish including setup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | Each request | 638 ms | 59 ms | 725 ms | 744 ms | 890 ms |
| Qwen3 0.6B | Once per six | <1 ms | 51 ms | 94 ms | 112 ms | 265 ms |
| Llama 3.2 3B | Each request | 1,331 ms | 219 ms | 1,563 ms | 1,617 ms | 1,748 ms |
| Llama 3.2 3B | Once per six | <1 ms | 224 ms | 247 ms | 297 ms | 546 ms |

Qwen delivered first text in 82–119 ms with shared loads and 523–1,931 ms with separate loads. Llama took 237–291 ms with shared loads and 1,522–2,383 ms with separate loads.

Ready, first nonblank text and stream completion start just before opening the individual conversation. Backend first token comes from the execution report and excludes model setup. The mean adds both shared setup intervals to the sum of the 12 completion times before dividing by 12. Those loads took 895 and 917 ms for Qwen and 1,432 and 1,449 ms for Llama. Report reads, application validation and teardown fall outside the timers. The main saving came from avoiding repeated catalog verification and model setup. Llama's backend first token time stayed above 200 ms at the median.

All 48 replies stopped naturally and matched the four-letter code after trimming. Eight of 12 shared Qwen requests delivered text under 100 ms. **No request finished under 100 ms.** Each turn reported `Cold` with 80 prompt tokens for Qwen or 94 for Llama. Each shared group used six distinct request IDs. No hints or earlier turns supplied input. These six repeated cases cannot establish general quality. Qwen previously [failed an independent quality check](../windows/startup/review/README.md#selection-and-refusal).

The installed Python client used the default debug native library on a shared M4 Pro, 4,096 MiB per runtime, 2,048 context tokens, default offload, Q4_K_M weights, greedy sampling, reasoning off and a 16-token cap. The archive identifies the native library and model digests. The process and filesystem caches could stay warm across groups. These are exploratory timings. The [live tests](../../../../../bindings/gen2-python/tests/test_gen2.py) separately exercised two outstanding turns among 500 handles, host pressure, cancellation and independent close order.

## Reproduce

Replay without weights from the repository root.

```sh
cd benches
python3 -B -m hosts.session_reuse --replay results/embedded/hosts/sessions/runs.jsonl
python3 -B -m unittest test_session_reuse
```

For a live run install the [Python client](../../../../../bindings/gen2-python/README.md) and set `GEN2_LIBRARY`. Point `PIO_TEST_MODEL` and `PIO_TEST_SECOND_MODEL` to the [pinned](../../../../fixtures/embedded/models.json) Qwen and Llama files respectively. From `benches` run the following commands.

```sh
python3 -B -m hosts.session_reuse > /tmp/gen2-sessions.jsonl
python3 -B -m hosts.session_reuse --replay /tmp/gen2-sessions.jsonl
```
