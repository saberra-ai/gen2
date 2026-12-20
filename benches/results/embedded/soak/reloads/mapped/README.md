# Releasing vocabulary tables on macOS

After eight managed CPU reloads, Gen2 held about 20 MiB less idle resident memory on both pinned models. The [earlier vocabulary-only comparison](../README.md) had isolated growth in resident pages from empty large allocations. With dedicated mappings, the number of those pages stayed constant from the first release through teardown in all four candidate runs. Other memory still grew.

## What changed

On macOS with CMake 3.19 or newer, the [native build](../../../../../../vendor/llama-cpp-sys-2/README.md#apple-builds) transfers decoded GGUF string arrays into metadata. The GGUF arrays and the token and piece tables use private anonymous mappings for allocations of at least 2 MiB. Destruction unmaps the pages. The cutoff covers the multi-megabyte tables observed in these two models. The host allocator and weight mapping policy stay unchanged.

The [native test](../../../../../../tools/package/macos-vocab.cpp) exercises allocations just below, at and above the threshold. It checks that both ends of a released mapping are inaccessible, round-trips small and large GGUF string arrays and rejects truncated data. The pinned GGUF test passed 145 cases with seed 61890. A separate byte comparison covered every token ID, text, score, attribute, end-of-generation and control flag and both renderings of each piece. All 151,936 Qwen and 128,256 Llama records matched.

## Repeated eviction

We used a shared 64 GB M4 Pro with macOS 26.3, Rust 1.98 and llama.cpp revision `8642541b`. The [managed probe](../../../../../../examples/embedded_soak/reload.rs) opened one of the [pinned Q4_K_M files](../../../../../fixtures/embedded/models.json) at 2,048 tokens with zero GPU layers and 4,096 MiB. Each launch released its initial load, then reloaded and evicted eight times. The order was earlier, candidate, candidate, earlier with Qwen then Llama at each step. Each process returned to zero managed charge at every idle sample. All nine model owners were released.

All memory columns are KiB. The delta compares idle RSS after the eighth reload with idle RSS after the first release in the same process. Empty large measures the change in resident pages of `MALLOC_LARGE (empty)`, converted to KiB. Time is the median of eight operations from preload through eviction, excluding the first release and subsequent checkpoint sampling.

| Log | First idle | Eighth reload | RSS delta | Empty large delta | Median operation ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| [qwen-earlier-1](qwen-earlier-1.jsonl) | 50,384 | 73,520 | +23,136 | 19,008 | 319.7 |
| [qwen-earlier-2](qwen-earlier-2.jsonl) | 50,256 | 73,408 | +23,152 | 19,008 | 326.7 |
| [qwen-candidate-1](qwen-candidate-1.jsonl) | 48,816 | 52,848 | +4,032 | 0 | 317.1 |
| [qwen-candidate-2](qwen-candidate-2.jsonl) | 48,720 | 52,784 | +4,064 | 0 | 316.9 |
| [llama-earlier-1](llama-earlier-1.jsonl) | 69,680 | 81,776 | +12,096 | 9,584 | 1,349.4 |
| [llama-earlier-2](llama-earlier-2.jsonl) | 69,760 | 81,744 | +11,984 | 9,584 | 1,365.4 |
| [llama-candidate-1](llama-candidate-1.jsonl) | 59,088 | 61,712 | +2,624 | 0 | 1,350.8 |
| [llama-candidate-2](llama-candidate-2.jsonl) | 58,928 | 61,376 | +2,448 | 0 | 1,361.0 |

Llama retained 137 resident pages in empty large allocations throughout both candidate runs. Qwen had zero. The live heap statistics exclude anonymous mappings. A drop in heap bytes alone would be insufficient evidence of a decrease in RSS. Keep the absolute samples and the teardown checks. The timings come from two launches per build on a shared host and cannot establish a speed improvement.

## Mixed pressure smoke

The [candidate on Qwen](mixed.jsonl) ran for 93.056 s with zero GPU layers and pressure, context reuse, analysis, heap and region sampling enabled. It completed 13 pressure trims, 12 resumptions, 52 temporary request checks and 39 analyses. All tracked owner counts balanced at teardown. Managed charge peaked at 1,456 MiB.

The three region samples showed zero empty large pages. From warmup to teardown, empty small pages rose from 2,385 to 3,191, an increase of 12,896 KiB. RSS rose 17,504 KiB and the live heap ended 31 blocks and 10,176 bytes higher. These counters have different coverage and sampling times. Investigate the remaining growth separately. This run fails both the 24-hour and 72-hour duration checks. Earlier running executables cannot qualify the new mappings.

## Reproduce

Build the [reload example](../../../../../soak/README.md#isolate-memory-after-repeated-model-loads) at `ecdca53c` for the earlier arm, then on the changed source for the candidate. Keep a copy of each executable. Set `PIO_TEST_MODEL` to the corresponding local file for each launch. Run from the repository root.

```sh
GEN2_SOAK_HEAP=1 "$binary" --reload-only managed 8 > "$output"
python3 -B benches/soak/reloads.py "$output"
python3 -B -m unittest discover -s benches/soak
```

The earlier executable SHA-256 was `85bb783f01bda8de7a2d86246d993267bbd6ff44d408f3bc7fa1dd9ed755a4ca`. The candidate was `05ffa5bba0e7c74d9acfe3592aee3397e5221ee2493bbd92808022c6696b15e0`. These identities were recorded separately from the reload logs.
