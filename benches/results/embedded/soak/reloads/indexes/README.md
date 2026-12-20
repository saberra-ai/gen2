# Returning vocabulary index memory on macOS

After the eighth managed reload, idle RSS fell by 22,928 and 23,728 KiB on Qwen and by 32,560 and 32,416 KiB on Llama. All four managed comparisons had slower median reloads. The short pressure run still accumulated resident memory.

## What changed

The [previous build](../mapped/README.md) already mapped large vectors. The [index allocator](../../../../../../vendor/llama-cpp-sys-2/macos-vocab.h) also groups the buckets and nodes of the token ID and BPE merge tables into anonymous mappings of at least 2 MiB. The vocabulary owns the blocks. Both maps destroy their keys and values before the blocks are unmapped. This works because the loader builds both tables once and the tokenizer only reads them afterwards. Individual string payloads still use the normal allocator. The [build hook](../../../../../../vendor/llama-cpp-sys-2/apple.cmake) applies to macOS with CMake 3.19 or later. Other platforms keep their existing build.

These mappings are outside malloc statistics. Check RSS, the native release test and the owner records together. The change preserves the existing planner charges and invalidates previously measured macOS profiles for the mapped build.

## Full model preload and eviction

We ran two processes per build and model with an initial load and eight reloads each. The order was earlier, candidate, candidate, earlier with Qwen then Llama at each step. Each process used a 4,096 MiB budget, 2,048 tokens and zero GPU layers. All nine model owners per process were released. Idle charges returned to zero after every eviction.

Memory columns are KiB. First and eighth are idle RSS after the initial release and the eighth reload. Empty small measures resident pages of `MALLOC_SMALL (empty)` at that last idle checkpoint. Peak is lifetime peak RSS at the same checkpoint. Time is the median of eight timed operations after the initial release. The timer covers preload through eviction and excludes sampling.

| Process | First | Eighth | Empty small | Peak | Median ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| [qwen-earlier-1](qwen-earlier-1.jsonl) | 48,976 | 51,792 | 11,392 | 836,208 | 343.8 |
| [qwen-earlier-2](qwen-earlier-2.jsonl) | 48,560 | 52,432 | 7,408 | 836,864 | 356.2 |
| [qwen-candidate-1](qwen-candidate-1.jsonl) | 27,472 | 28,864 | 1,792 | 833,456 | 348.2 |
| [qwen-candidate-2](qwen-candidate-2.jsonl) | 27,024 | 28,704 | 1,504 | 833,296 | 360.3 |
| [llama-earlier-1](llama-earlier-1.jsonl) | 59,248 | 61,504 | 15,200 | 4,014,096 | 1,472.0 |
| [llama-earlier-2](llama-earlier-2.jsonl) | 59,184 | 61,392 | 18,416 | 4,013,984 | 1,415.3 |
| [llama-candidate-1](llama-candidate-1.jsonl) | 27,568 | 28,944 | 1,040 | 4,010,464 | 1,491.5 |
| [llama-candidate-2](llama-candidate-2.jsonl) | 27,664 | 28,976 | 2,464 | 4,010,496 | 1,535.2 |

The four increases in median operation time ranged from 4 to 120 ms. This shared 64 GB M4 Pro ran macOS 26.3, other endurance probes and overlapping builds. Changing contention limits the timing comparison. Keep cold load profiles separate and measure again on the target host.

## Vocabulary alone

We repeated the launch order with the native vocabulary-only loader. The timer covers loading, checking the token count and freeing the model. The reduction in idle RSS also appeared here. Both models had one faster and one slower candidate median. These runs cannot explain the full managed timing difference.

| Process | First | Eighth | Empty small | Peak | Median ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| [qwen-earlier-1](vocab/qwen-earlier-1.jsonl) | 45,792 | 49,168 | 9,696 | 64,720 | 79.4 |
| [qwen-earlier-2](vocab/qwen-earlier-2.jsonl) | 46,192 | 50,096 | 19,696 | 65,664 | 71.1 |
| [qwen-candidate-1](vocab/qwen-candidate-1.jsonl) | 24,864 | 26,432 | 0 | 62,144 | 65.6 |
| [qwen-candidate-2](vocab/qwen-candidate-2.jsonl) | 25,184 | 27,216 | 1,840 | 62,928 | 73.4 |
| [llama-earlier-1](vocab/llama-earlier-1.jsonl) | 56,608 | 59,024 | 18,528 | 75,728 | 96.3 |
| [llama-earlier-2](vocab/llama-earlier-2.jsonl) | 56,448 | 59,216 | 17,264 | 75,920 | 86.5 |
| [llama-candidate-1](vocab/llama-candidate-1.jsonl) | 25,376 | 26,688 | 1,552 | 72,320 | 93.1 |
| [llama-candidate-2](vocab/llama-candidate-2.jsonl) | 25,440 | 26,784 | 1,024 | 72,432 | 88.1 |

## Mixed pressure

The [earlier](baseline.jsonl) and [candidate](mixed.jsonl) Qwen processes each completed 13 cycles with 39 analyses, 52 independent generations, 13 pressure trims and 12 cache resumes. Both balanced the tracked owners at teardown. The heap in use after teardown rose by 10,176 bytes and 31 blocks from warmup in both processes.

| Process | Timed seconds | Idle RSS range KiB | Peak RSS KiB | Teardown RSS change KiB | Empty region change KiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier | 94.831 | 78,384–89,744 | 1,332,320 | +14,944 | +10,528 |
| Candidate | 93.289 | 55,952–70,464 | 1,333,264 | +20,368 | +17,712 |

Absolute idle RSS fell throughout this run. Growth relative to warmup increased and peak RSS was slightly higher. Neither log establishes what happens over hours. The [checks](../../../../../soak/test_reloads.py) reject both logs for 24 and 72 hours. Keep the sustained growth gates unchanged.

## Reproduce

Use the [reload probe](../../../../../soak/README.md#isolate-memory-after-repeated-model-loads) with `managed` and `vocab` for the [pinned models](../../../../../fixtures/embedded/models.json). Use the [pressure configuration](../../../../../soak/README.md#compare-live-heap-and-rss-at-a-known-placement) with 90 seconds and zero GPU layers. We ran the release example with default features plus `resource-audit` and native revision `8642541b`. The earlier build used Gen2 `85b1809e`. The candidate used the changes accompanying this report.

| Executable | SHA-256 |
| --- | --- |
| Earlier | `9c40cba5f24adb9fb4fe533148cbd90e3fca41e6d7b82341b24b72853046c1c2` |
| Candidate | `e6b550ea147a153e9bbf863faa92a92cfff45568ae5c77560cee9854bcbc2c32` |

The [native test](../../../../../../tools/package/macos-vocab.cpp) checks alignment, overflow, bucket-sized mappings and node addresses across both index types. It also passed with address and undefined behavior sanitizers on the test executable. The linked GGUF library was a release build. The upstream GGUF suite passed 145 cases with seed 61890.

The [tokenization probe](../../../../../../tools/package/hash_tokenization.sh) matched across both builds on Apple silicon. It records token metadata and both piece renderings, then concatenates groups of 73 token texts and tokenizes them with special parsing enabled and disabled. The last group includes all remaining entries. The macOS 14 deployment build produced the same hashes.

| Q4_K_M | Entries | SHA-256 |
| --- | ---: | --- |
| Qwen3 0.6B | 151,936 | `0ce34417148197e80d102c85db9dca2a9f69dbdaf9a54d763375dc24cf04074e` |
| Llama 3.2 3B | 128,256 | `95ce43af2d42694e78e33af06438e901cc2b5b6285f90515e116b90af112f9bd` |

Replay the recorded checks from the repository root without weights.

```sh
python3 -B -m unittest discover -s benches/soak
```
