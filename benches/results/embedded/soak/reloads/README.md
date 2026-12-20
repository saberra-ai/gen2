# Resident memory after unloading a model

On this Mac, the first few reloads increased resident pages in empty large malloc regions even when llama.cpp loaded only the vocabulary. Each model produced the same sequence in both launches across the three loading modes. Inspection alone showed no increase in this category.

- Qwen3 0.6B started at zero KiB after the initial release, reached 15,440 KiB after the first reload and 19,008 KiB after the second.
- Llama 3.2 3B started at 12,592 KiB and reached 22,176 KiB after the first reload.
- Those levels held through reload eight and teardown. Live heap bytes and blocks were flat or lower at reload eight in all 16 processes.

This reproduces the early change without any session, KV cache or generated token. A vocabulary-only load still initializes the backend and reads model metadata. These samples cannot identify a particular allocation or distinguish work inside loading from work inside release. They do not explain the later increases in empty small regions in the [longer pressure pilots](../heap/README.md).

## Change from the first release to reload eight

Each cell gives launch one and launch two. RSS and the two empty-region columns are KiB. Live heap changes are bytes. The allocator and RSS measurements use different clocks. Empty pages can move between region categories. Do not subtract the region totals from RSS to infer the size of a leak.

| Model and operation | Logs | RSS KiB | Empty large KiB | Empty small KiB | Live heap bytes |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen inspect | [run 1](qwen-1-inspect.jsonl) / [run 2](qwen-2-inspect.jsonl) | +496 / +464 | 0 / 0 | 0 / +64 | 0 / 0 |
| Qwen vocab | [run 1](qwen-1-vocab.jsonl) / [run 2](qwen-2-vocab.jsonl) | +20,688 / +23,216 | +19,008 / +19,008 | +1,248 / +3,728 | -161,728 / -166,976 |
| Qwen native | [run 1](qwen-1-native.jsonl) / [run 2](qwen-2-native.jsonl) | +22,752 / +21,344 | +19,008 / +19,008 | +3,648 / +2,400 | -172,560 / -172,352 |
| Qwen managed | [run 1](qwen-1-managed.jsonl) / [run 2](qwen-2-managed.jsonl) | +22,672 / +22,640 | +19,008 / +19,008 | -432 / +3,616 | -167,312 / -167,312 |
| Llama inspect | [run 1](llama-1-inspect.jsonl) / [run 2](llama-2-inspect.jsonl) | +480 / +576 | 0 / 0 | 0 / +80 | 0 / 0 |
| Llama vocab | [run 1](llama-1-vocab.jsonl) / [run 2](llama-2-vocab.jsonl) | +9,424 / +9,536 | +9,584 / +9,584 | +128 / 0 | -167,312 / -172,224 |
| Llama native | [run 1](llama-1-native.jsonl) / [run 2](llama-2-native.jsonl) | +11,616 / +11,600 | +9,584 / +9,584 | +2,256 / +2,032 | -173,712 / -168,256 |
| Llama managed | [run 1](llama-1-managed.jsonl) / [run 2](llama-2-managed.jsonl) | +11,488 / +10,912 | +9,584 / +9,584 | +512 / -4,096 | -173,584 / -173,376 |

The [native probe](../../../../../examples/embedded_soak/reload.rs) ran on a shared 64 GB M4 Pro with macOS 26.3, Rust 1.98 and llama.cpp `8642541b`. It used the [pinned Q4_K_M files](../../../../fixtures/embedded/models.json) and a 4,096 MiB budget for the Gen2 paths. The runtime reported zero GPU layers for both managed models. Every managed process released all nine model owners, returned to zero charge after each eviction and balanced its tracked owners at teardown. The two direct native modes bypass Gen2 ownership counters.

## Reproduce

Follow the [reload instructions](../../../../soak/README.md#isolate-memory-after-repeated-model-loads). We ran Qwen then Llama in the listed order and repeated Llama then Qwen with the four operations reversed. Each process hashed its input before loading. The example was built against `2844d7c0` with the reload probe added. The executable SHA-256 was `5e1e3ad75c2e3f5e82c9abeb8fc63a195d1fa890ff584f35bedb1d9bf06c5e03`.

```sh
python3 -B benches/soak/reloads.py benches/results/embedded/soak/reloads/*.jsonl
python3 -B -m unittest discover -s benches/soak
```

The [replay](../../../../soak/reloads.py) checks identity, cycles, operations, heap and region readings, and teardown. Median operation time omits cycle zero, which can reuse an already loaded handle. `last` and `teardown` compare like process measurements with cycle zero. The normal release checker rejects every reload log.
