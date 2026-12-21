# LFM3 after the Gen2 dependency refresh

**The first Metal launch is the largest remaining latency risk.** On the dependency refresh build the first streaming text request waited 5.60 s for visible text. The next four fresh processes took 302–322 ms. All five observations count. Reusing a resident model brought the median to 91 ms. The upgrade alone did not eliminate slow starts.

## Blocking prefill after the planner change

At Gen2 `abeec5a7` the [blocking probe](../../../../../../tests/lfm3_variants.rs) ran one resident LFM3 1.7B Q4_K_M model with 25 layers on Metal, 2,048 context tokens, a native batch capacity of 512 and an eight-token output cap. It used the same 473-token input and greedy decoding in both arms. No response quality was scored.

The [recorded pairs](blocking.jsonl) alternate order. Round zero includes cold setup and remains in the file. Throughput ran first and waited 12.98 s for the first visible text. The remaining five pairs compare resident requests. The blocking default took less time in every pair.

| `Model::generate` policy | Median batches | Median first visible text | Median backend first token |
| --- | ---: | ---: | ---: |
| Explicit `Responsive` | 33 | 556 ms | 546 ms |
| Automatic blocking `Throughput` | 1 | 249 ms | 239 ms |

A single large batch can delay cancellation or other work arriving after submission. The same test checked that ordinary streaming still split the prompt, that a longer blocking request respected the 512-token cap and that a power-saving signal limited batches to eight. See [how to choose a policy](../../../../../../docs/embedded-runtime.md#favor-earlier-text-on-a-quiet-device).

With the fixtures above, run this from the repository root on a Metal Mac.

```sh
cargo test --release --locked --features resource-audit,validation,llama-prompt-lookup \
  --test lfm3_variants lfm3_blocking_prefill -- --ignored --nocapture
```

### Comparison with llama-bench

The [matched run](../../../../parity/m4pro-14c-64g/2026-12-21-abeec5a-lfm3-1-7b-q4-k-m.json) used the same LFM3 file and native commit on both sides. Gen2 processed 511 prompt tokens at **2,009 tokens/s**. llama-bench processed 512 at **1,960 tokens/s**. Median Gen2 time from prefill start to first token fell from 578 ms in the [original run](../../../../parity/m4pro-14c-64g/2026-12-21-1c6b0fd-lfm3-1-7b-q4-k-m.json) to 254 ms. For 128-token decode Gen2 measured **150.3 tokens/s** against **150.0 tokens/s** for llama-bench.

Treat the close rates as parity on this host. The harness reported an Ollama process. Reference prefill varied by 115 tokens/s in the new run, larger than the difference between the two medians. The comparison includes Gen2 template handling and session setup, and uses a different prompt and clock from the blocking probe. Neither measurement establishes cold-start or cancellation latency.

## Separate runs for each build

On 2026-12-21 a shared Apple M4 Pro with 64 GiB, macOS 26.3, ran the [original build](control.jsonl) followed by the [final build](final.jsonl). Both use the [same fixtures and clock definitions](../README.md). The working tree was based on Gen2 `1c6b0fd5`. The comparison covers the whole refresh, including llama.cpp 0.8.0 (`8642541b`) to 1.2.0 (`7b923e60`), Rust dependencies and the binding adaptations. It cannot isolate any single dependency. Each record identifies the executable by SHA-256.

Each row summarizes five fresh processes per build, reversing task order every round. Cold time starts before runtime construction and includes model load. The clock excludes process spawn and fixture preparation. Warm time uses a new request with the model still loaded. All 120 timed requests delivered visible text or speech. Values are medians in milliseconds except peak process RSS in MiB. Parentheses show the full range.

| LFM3 workload | Old cold | Final cold (range) | Final load | Old warm | Final warm | Final finish, warm | Final peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.7B text, Metal | 305 | 314 (302–5,600) | 189 | 91.5 | 91.3 | 535 | 1,296 |
| 1.7B text, CPU | 735 | 752 (717–799) | 370 | 376 | 386 | 967 | 2,253 |
| VL 2B, image to text | 458 | 477 (426–495) | 293 | 160 | 162 | 215 | 1,585 |
| Audio 2B, speech to text | 371 | 364 (329–387) | 296 | 66.9 | 64.5 | 123 | 1,533 |
| Omni 2B, video with sound to text | 721 | 689 (665–720) | 327 | 345 | 352 | 605 | 1,712 |
| Omni 2B, text to speech | 381 | 415 (378–467) | 314 | 76.5 | 80.5 | 601 | 1,681 |

| Text workload | Old first launch | Final first launch | Old → final warm tokens/s | Old → final cancel ms | Old → final peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Metal | 4,754 ms | 5,600 ms | 151.9 → 146.0 | 6.63 → 7.21 | 1,275 → 1,296 |
| CPU | 741 ms | 799 ms | 112.0 → 108.5 | 1.21 → 1.22 | 2,242 → 2,253 |

The text probe estimates delivery rate as 63 tokens divided by time from the first visible fragment to completion at 64 tokens. A third request cancels after its first visible fragment. All 20 cancellations completed. Metal offloaded 25 of 25 layers. CPU offloaded zero. Sampling was greedy with a 4,096-token context. These are runtime measurements only.

## Cold starts and run order

An earlier [smoke test](pilot.jsonl) took 12.78 s. We then interleaved [old](before.jsonl) and [upgraded](after.jsonl) binaries for 60 launches, alternating which binary ran first by round and workload. The first Metal launch took 11.02 s on the old build and 12.68 s on the upgrade. Of 49 Metal launches after the initial one, all 30 following the other binary took 3.97–12.68 s. All 19 following the same binary took 292–806 ms. This groups consecutive Metal launches across tasks and skips CPU launches. Host and shader cache state were uncontrolled. The association warrants tracing Metal initialization and compilation on an actual first install.

The [first standalone upgrade run](standalone.jsonl) measured 292 ms cold (284–12,314), 86 ms warm and 155.7 tokens/s on Metal. These initial runs preceded the correction for resampler startup delay. The fixtures already supply mono PCM at 16 kHz. We rebuilt and repeated the suite after the fix. The spread between runs and fixed order of the final two builds limit conclusions about small differences.

## Original native reference before the planner change

The [parity run](../../../../parity/m4pro-14c-64g/2026-12-21-1c6b0fd-lfm3-1-7b-q4-k-m.json) measured **154.9 tokens/s** in Gen2 and **155.9** in llama-bench for 128 generated tokens after warmup. The ratio was 99.4%. Gen2 processed 511 prompt tokens at 885 tokens/s including chat template and session setup. The reference processed 512 at 2,096 tokens/s. The reference rate dropped 4.0% in the closing run and the harness detected an Ollama process. This [protocol](../../../../README.md) uses the Engine API and different prompts and clocks from the user-visible streaming probes.

## Python registration and diagnostics

Using the same installed Python client with [old](before-catalog.jsonl), [intermediate](after-catalog.jsonl) and [final](final-catalog.jsonl) release libraries, five pairs per version alternated verified and local registration. Timing begins before Python starts. On the final build median first text was 381 ms local and 864 ms verified, compared with 381 and 888 ms originally. Verification added 484 ms at open and 476 ms to first text by median paired difference. The host verified the model digest before and after each series. Local registration serves as a timing control.

The separate [metadata-off diagnostic](final-no-meta.jsonl) still failed on CPU and Metal, as it did [earlier](no-meta.jsonl). Both turns hit the 64-token cap with reasoning bytes and no visible text despite thinking being off. The normal text runs use the default metadata prompt. The Omni and microphone streaming checks used synthetic fixtures.

## Reproduction

Use the [fixture setup and release build instructions](../README.md#reproduce). From `benches`, replay the timed records without models.

```sh
out=results/embedded/hosts/lfm3/v1.2.0
for run in control final before after standalone; do
  python3 -B -m hosts.lfm3 --replay "$out/$run.jsonl"
done
for run in before after final; do
  python3 -B -m hosts.lfm3_catalog --replay "$out/$run-catalog.jsonl"
done
```

To compare two saved release executables, set `OLD` and `NEW` to their absolute paths. Use a fresh output directory for each experiment.

```sh
python3 -B -m hosts.lfm3 --binary "$OLD" > control.jsonl
python3 -B -m hosts.lfm3 --binary "$NEW" > final.jsonl
python3 -B -m hosts.lfm3 --compare "$OLD" "$NEW" interleaved
```
