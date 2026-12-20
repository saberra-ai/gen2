# Delivering local text to Python

The installed Python client can wait for native output after an empty poll. Across 400 fresh-session turns, the median gap between the runtime's first visible event and Python receiving it fell from 2.77 to 0.28 ms on Qwen and 3.36 to 0.31 ms on Llama. This gap includes worker setup, event delivery and event-loop scheduling.

Each workload has 100 pairs per model across three launches. Timings below are milliseconds. “Paired saving” is the median of timer time minus wait time within each pair. The p95 uses the nearest rank across all 100 samples per method. All 800 turns passed the live output checks.

## A new prompt on a loaded model

| Model | Time in ms | Timer median | Wait median | Timer p95 | Wait p95 | Paired saving |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | First gap | 2.774 | 0.279 | 6.079 | 0.424 | 2.518 |
| Qwen3 0.6B | First text | 61.922 | 57.510 | 100.243 | 84.053 | 2.245 |
| Qwen3 0.6B | Finish | 98.169 | 93.853 | 157.428 | 140.783 | 2.805 |
| Llama 3.2 3B | First gap | 3.359 | 0.314 | 6.350 | 0.790 | 2.941 |
| Llama 3.2 3B | First text | 229.938 | 228.070 | 349.871 | 309.461 | 2.603 |
| Llama 3.2 3B | Finish | 349.729 | 342.822 | 538.458 | 500.965 | 5.896 |

Median Python polls per turn fell from 27 to 22 on Qwen and 66.5 to 28 on Llama. The median gap between runtime completion and Python finishing fell from 3.28 to 0.19 ms on Qwen and 3.24 to 0.22 ms on Llama. Total time varied across launches. On the third Qwen launch p95 time to first text rose from 80.77 to 91.75 ms. On the first Llama launch it rose from 270.02 to 309.46 ms. These data do not establish faster model computation.

## When the application knows the input early

Another 400 turns each started with a short seed conversation. The client then gave Gen2 the exact next message, waited for a preparation receipt and submitted the same text. Every report confirmed reuse of 94 tokens on Qwen or 107 on Llama. The timer path already checks sooner when the worker takes a hint.

| Model | Time in ms | Timer median | Wait median | Timer p95 | Wait p95 | Paired saving |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | First gap | 0.987 | 0.216 | 1.157 | 0.304 | 0.752 |
| Qwen3 0.6B | First text | 2.682 | 1.924 | 2.767 | 2.250 | 0.768 |
| Qwen3 0.6B | Finish | 40.450 | 37.586 | 53.051 | 71.729 | 2.783 |
| Qwen3 0.6B | Preparation | 28.506 | 28.552 | 53.961 | 42.239 | 0.025 |
| Qwen3 0.6B | Preparation plus first text | 31.194 | 30.470 | 58.447 | 44.878 | 0.777 |
| Llama 3.2 3B | First gap | 1.093 | 0.237 | 1.288 | 0.362 | 0.849 |
| Llama 3.2 3B | First text | 2.699 | 1.783 | 2.816 | 2.186 | 0.920 |
| Llama 3.2 3B | Finish | 125.383 | 117.968 | 194.504 | 186.280 | 3.533 |
| Llama 3.2 3B | Preparation | 72.526 | 73.609 | 101.329 | 106.614 | -0.353 |
| Llama 3.2 3B | Preparation plus first text | 75.209 | 75.488 | 104.005 | 108.929 | 0.627 |

Prepared Qwen needed two more polls at the median. Its p95 finish rose from 53.05 to 71.73 ms even as its median fell. First text and finish start at submission. Time including preparation adds the receipt delay on each turn before taking the median or p95. The two workloads have different histories. Compare delivery methods within a row. For a prediction that changes before submission, see the [edited-input trials](../../generation/lead-time/README.md).

## Reproduce

Use the [pinned Q4_K_M models and host instructions](../README.md#reproduce), a default debug build of the [v1 library](../../../../../bindings/gen2-ffi/README.md) with `gen2_v1_wait` and an installed [Python wheel](../../../../../bindings/gen2-python/README.md). Set `GEN2_LIBRARY` to the library and `PIO_TEST_MODEL` to one GGUF. Run from the repository root for each model. Use an empty output directory for each set of results.

```sh
out=$(mktemp -d)
for first in timer wait
do
  python3 -B benches/hosts/wait.py "$first" > "$out/$first.jsonl"
  python3 -B benches/hosts/wait.py "$first" --prepared > "$out/prepared-$first.jsonl"
done
python3 -B benches/hosts/wait.py timer --pairs 40 > "$out/repeat.jsonl"
python3 -B benches/hosts/wait.py timer --pairs 40 --prepared > "$out/prepared-repeat.jsonl"
```

The [driver](../../../../hosts/wait.py) alternates the order within each process and discards one warmup per method. The first two processes start with opposite methods. The third starts with the timer and adds 40 pairs. The timer arm hides the optional symbol in the same client and uses the same library as its paired wait arm. Each measured turn uses a separate session, greedy decoding, a 32-token cap and an exact ten-token sentence. The driver requires identical text, ten deltas, a natural stop and agreement between the report and EXPLAIN ANALYZE. Timing excludes model loading, the seed turn and reading the report. A poll counts one Python call, which can involve two C calls for a sized read. Native waits are separate calls.

The shared M4 Pro ran macOS 26.3 and Python 3.14.7 with background endurance probes. Placement used runtime defaults. All twelve launches shared one native binary and one installed wheel. The native SHA-256 was `00ef9197e62ca4634f98e931588a9d89a6c944fe1abee752c431e7caf60fd7b4`. The wheel SHA-256 was `3c9642260d6991a0d22a4a072110019be0151947d21808ac1d8ac17107fd126f`. The sample covers a short copy on two models. It does not qualify free writing, long contexts, contention or a release latency target.

Replay all 800 archived rows with `python3 -B benches/test_host_wait.py`. Each pair of values is the median and nearest-rank p95 in microseconds or calls. The final value is the median paired saving. Run `python3 -B -m unittest discover -s benches -p test_host_wait.py` to check orders, counts, recorded reuse and timing consistency. The live driver checks text. The archive omits text.
