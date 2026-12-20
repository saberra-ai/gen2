# Short prompt processing on Apple silicon

On a shared M4 Pro, the experimental kernel reduced the time to first text in 34 of 36 paired Llama writing requests. All six launch pairs favored the kernel at the median. The Qwen result was less consistent. The change did not bring 16-token answers reliably below 100 ms. Keep the option off unless measurements on the intended workload favor it.

## Writing after a short exchange

Each number is in milliseconds. The two values in each cell show the standard build followed by the experimental build. “Faster” counts paired wins for the experimental build. Each output had 16 tokens. The caller clock starts before constructing the turn. First text ends when the caller sees a nonempty text event. Completion includes terminal delivery.

| Model | Interval | Median | p95 | Median paired change | Faster | Under 100 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Llama](story-llama.jsonl) | First text | 93.7 → 79.8 | 115.7 → 96.1 | −13.8 | 34/36 | 24 → 35 |
| Llama | After first text | 223.9 → 207.8 | 305.2 → 319.4 | −26.3 | 21/36 | 0 → 0 |
| Llama | Complete | 316.6 → 289.2 | 407.9 → 422.0 | −43.5 | 24/36 | 0 → 0 |
| [Qwen](story-qwen.jsonl) | First text | 24.5 → 22.8 | 96.3 → 66.1 | −1.2 | 23/36 | 35 → 36 |
| Qwen | After first text | 105.0 → 94.9 | 265.6 → 194.0 | −21.1 | 22/36 | 16 → 21 |
| Qwen | Complete | 132.8 → 118.1 | 287.7 → 255.6 | −15.0 | 22/36 | 6 → 10 |

The [writing probe](../../../../../tests/warm_history/message.rs) opened a fresh session for each topic and asked the model to say it was ready. The timed request then asked for the start of a story. Llama reused 76 positions and processed 34 new ones. Qwen reused 57 and processed 39. The [runner](../../../../short_prefill.py) alternated build order across six process pairs per model. Each launch had one warmup and six measured requests. The replay matches the shape, topic, position, build mode, output length and text digest in every pair, including warmups. Each measured topic appeared six times. Llama produced three distinct output digests across the six topics. This is an equivalence check on a small fixture, with no stylistic or task-quality score.

The median experimental minus standard first-text times by launch were −2.0, −25.1, −20.9, −8.1, −18.0 and −12.8 ms on Llama, and −2.9, −6.8, −0.6, +2.1, −10.4 and +2.5 ms on Qwen. These differences compare the two launch medians. The table instead takes the median of the individual paired differences. The host was busy with other builds and CPU endurance tests. Large variations after first text, when this kernel is idle, show why the full change in completion time cannot be attributed to the kernel. Llama completion p95 increased by 14.1 ms.

## First text and cancellation on a long conversation

These requests retained about 2,048 tokens. A new 32-token message required 47 additional positions on Qwen and 42 on Llama once the template and reusable boundary were accounted for. The answer was a single word. Each model had one launch with the short kernel enabled. The [probe](../../../../../tests/warm_history/stops.rs) alternated scheduling policies, excluding the initial warmup group. The [replay](../../../../responsiveness.py) checked the replies, order, submitted work, cancellation and cold recovery. Each row contains 30 completions and 30 separate stops. Times are milliseconds.

| Model | Policy | First p50 | First p95 | First under 100 ms | Complete p95 | Cancel to release p95 | Stops under 20 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen](stop-qwen.jsonl) | Responsive | 26.960 | 36.134 | 30 | 42.864 | 31.769 | 21 |
| Qwen | GraphCheckpoints | 28.555 | 50.241 | 30 | 61.646 | 4.381 | 30 |
| [Llama](stop-llama.jsonl) | Responsive | 91.134 | 106.914 | 25 | 122.713 | 75.695 | 3 |
| Llama | GraphCheckpoints | 95.955 | 158.497 | 18 | 180.878 | 12.625 | 30 |

With checkpoints, cancellation to terminal delivery took 4.404 ms p95 on Qwen and 15.308 ms on Llama. The longest native calls on cancelled turns were 25.213 and 82.661 ms respectively. Those calls can include time before the stop. Every stopped turn submitted prompt work, and every tenth cancellation passed a comparison with a rebuilt conversation.

For context, [earlier runs](../stops/graph/README.md) used the default kernel. Llama first-text p95 with checkpoints fell from 176.702 to 158.497 ms between runs, while Qwen rose from 41.698 to 50.241 ms. The sessions ran at different times on a shared host with concurrent builds, CPU endurance probes and other GPU checks. Two observations determine p95 here. This comparison cannot isolate the effect of the kernel. Llama still missed 100 ms p95 with either policy.

## Build identity

The timing builds used work based on `13bce225` and the pinned native revision in each trace. The stop run preceded the addition of the kernel tag to the calibration and snapshot identities. The writing runs included it. Subsequent naming and comment edits preserved the tile dimensions. The native matrix checks were repeated with the final shader via the precompiled build and source fallback. Explicit tensor mode matched the reference with both specialized pipelines absent.

| Executable | SHA-256 |
| --- | --- |
| Standard writing | `5d00b119a3ff45611fff1a3dc9c30cf29d2488b1645b2bed4f97ac67bade0656` |
| Short writing | `506c22977a66f20e67e16314e44596289602ff4effa208f5d9778346134a906d` |
| Short stops | `19c42b1a530f6cfa4c59a6b480d558b7783b76739dd5aa71a86f6f7deaa8b1aa` |

## What changed

The ordinary Metal matrix kernel computes up to 32 prompt columns per tile. The experimental [kernel](../../../../../vendor/llama-cpp-sys-2/short-prefill.metal) handles 33 through 48 in one tile. It computes 32 output rows at a time and unpacks 64 channels of weights per step. It retains the existing Q4_K and Q6_K dequantizers. The last partial group writes only the requested columns. The caller still submits one prompt batch and sees the same cancellation policy.

The [dispatch check](../../../../../vendor/llama-cpp-sys-2/apple.cmake) requires dense aligned 2D matrices, F32 input activations and output, a reduction dimension divisible by 256, an output row count divisible by 64 and no tensor API. Unsupported products keep the existing kernel. Single-token generation always falls outside the new path. The default build is unchanged. Build selection is independent of planner batch selection. Changing the build setting changes the identity used by KV snapshots, calibration variants and [native packages](../../../../../tools/package/README.md).

## Check correctness

The [matrix test](../../../../hosts/metal_short_prefill.cpp) uses the same weights and activations for a 64-column reference and 18 shorter products per input shape. It compares every output element, requires finite values and checks that both new pipelines loaded. Cases cover 256, 768 and 3,072 input channels, both eligible and ineligible output shapes, and both sides of the width interval. Run it with `--control` on a default build or when explicitly testing tensor fallback.

## Reproduce

Use a Mac with Apple silicon and CMake 3.19 or newer. The saved series used an M4 Pro, a 4,096-token context, a single session slot, greedy decoding, automatic attention and reasoning off. Set `QWEN` and `LLAMA` to the [pinned files](../../../../fixtures/embedded/models.json). From the repository root, run the following in Bash. The copy after each build preserves both executables when Cargo reuses a path.

```bash
set -euo pipefail
out=$(mktemp -d)
for flag in 0 1; do
    GEN2_METAL_SHORT_PREFILL=$flag cargo test --locked --release --features resource-audit \
        --test warm_history --no-run --message-format=json > "$out/build-$flag.jsonl"
    exe=$(python3 -c 'import json,sys
print(next(r["executable"] for r in map(json.loads,sys.stdin)
           if r.get("executable") and r["target"]["name"] == "warm_history"))' \
        < "$out/build-$flag.jsonl")
    cp "$exe" "$out/warm-$flag"
done
for name in llama qwen; do
    file=$LLAMA
    pin=llama-3.2-3b-instruct
    if [[ $name == qwen ]]; then file=$QWEN; pin=qwen3-0.6b; fi
    python3 -B benches/short_prefill.py "$name" "$out/story-$name.jsonl" \
        --run "$out/warm-0" "$out/warm-1" "$file"
    GEN2_GRAPH_CHECKPOINTS=1 GEN2_WARM_ATTENTION=auto PIO_SCHEDULER_TRIALS=30 \
        GEN2_STOP_SEED=7462 GEN2_FIRST_TEXT_MODEL=$pin PIO_TEST_MODEL="$file" \
        GEN2_LATENCY_OUTPUT="$out/stop-$name.jsonl" "$out/warm-1" \
        --ignored --exact stops::retained_cancellation --test-threads=1
done
python3 -B benches/responsiveness.py "$out"/stop-*.jsonl
```

Set `LIB` to the matching enabled build’s native `out/lib` directory. Run the matrix test again after building with both `GEN2_PRECOMPILE_METAL=1` and `GEN2_METAL_SHORT_PREFILL=1` to cover the precompiled library. With that binary, set `GGML_METAL_BF16_DISABLE=1` to exercise source fallback.

```bash
clang++ -std=c++17 -O2 -Ivendor/llama-cpp-sys-2/llama.cpp/ggml/include \
    benches/hosts/metal_short_prefill.cpp -L"$LIB" -lggml -lggml-metal -lggml-base \
    -lggml-cpu -framework Accelerate -framework Foundation -framework MetalKit \
    -framework Metal -o "$out/check"
"$out/check"
```

To replay the saved runs, use the following commands.

```bash
saved=benches/results/embedded/latency/short
python3 -B benches/responsiveness.py "$saved"/stop-*.jsonl
for name in llama qwen; do
    python3 -B benches/short_prefill.py "$name" "$saved/story-$name.jsonl"
done
```
