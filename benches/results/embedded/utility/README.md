# Memory during batched embedding

The [embedder](../../../../src/backend/llama/embedder.rs) now chooses how many documents can share a batch **after** accounting for the longest input. The old calculation allowed eight documents of up to 2,048 tokens each to drive a single 16,384-token allocation. Gen2 now requests at most 2,048 tokens for the context, batch and microbatch. This preserves the previous per-document limit. The native library may round allocations up. One long document can reduce parallelism for the rest of that call.

## Observations

The [public API test](../../../../tests/embedding_batches.rs) loads one local model, embeds eight distinct 384-word documents together and then embeds each separately. Every packed vector had 768 dimensions and cosine similarity above 0.999 to the same input embedded alone. The runtime's working reservation returned to zero after the final handle dropped.

Each number is the median of three fresh processes. The columns show the original and limited versions in that order. RSS and footprint are process peaks in MiB from macOS `/usr/bin/time -l` across the entire test. Time covers the first packed call after load, including tokenization and native context creation.

| Model and logs | Maximum RSS (MiB) | Peak footprint (MiB) | Packed call (ms) |
| --- | ---: | ---: | ---: |
| [Qwen3 Embedding 0.6B Q8_0](qwen.txt) | 1,217.55 → 1,043.19 | 653.06 → 478.75 | 673 → 612 |
| [EmbeddingGemma 2 Q8_0](gemma.txt) | 607.42 → 541.69 | 360.02 → 293.50 | 384 → 268 |

All six comparisons showed lower maximum RSS with the cap. This is one repeated-word workload, a debug build and a shared 64 GB M4 Pro on macOS 26.3 with other processes active. The test uses llama.cpp `8642541b` with default embedding placement. The traces do not isolate device allocations. Three launches provide limited timing evidence. No release throughput or managed memory guarantee follows from these results.

## Reproduce

The first and third pairs ran the original implementation first. The second pair reversed that order. The original and limited binaries included the controller queue fix before its final refactor. The last entry in each log checks the final code separately. To repeat the control in another checkout, use the same test with the embedder source from `e0995a44`. Keep the model filenames so the loader detects the family.

| Artifact | SHA-256 |
| --- | --- |
| `Qwen3-Embedding-0.6B-Q8_0.gguf` | `06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439` |
| `embeddinggemma-2-Q8_0.gguf` | `6f1bd4ac6c5df7444f9cca7ca36cafe6cfa34cd6f49fefb1e0b4be8143aed8bc` |
| Original | `24321bf62f4bd74370a89cc02f63584d214e628fc110a9ec2bf3555c371a49ff` |
| Limited | `edab2243aeca0cdb5689af5b8dd1dad345f7504ca06f682c9bc99fd8ea19e797` |
| Final | `d17e2013fab66538e5dc9fcb8fe8d6474f65eb0a13a33ce947fc7bb8ba49c472` |

### Check the final build

Two further pairs per model compared the original and final binaries in the same small directory. The second pair reversed the order. Both [Qwen](qwen-final.txt) and [Gemma](placement.txt) had lower maximum RSS with the cap in both pairs. The separate measurements above retain their original binaries.

### Control the launch directory on macOS

Use a small executable directory to match these runs. Running the byte-identical final binary directly from this checkout's large `target/debug/deps` instead raised peak RSS to about 737 MiB. The test harness alone used about 11 MiB in either location. A separate two-second sample during model load found Metal device initialization reading directory entries through the main bundle. This connects the directory to startup work. The stack does not attribute individual allocations.

From the repository root, set `GEN2_TEST_EMBEDDER` to either local GGUF. Run the test executable directly to exclude Cargo from the peak.

```sh
export GEN2_TEST_EMBEDDER
exe=$(cargo test --locked --test embedding_batches --no-run --message-format=json |
  python3 -c 'import json,sys
for line in sys.stdin:
    item = json.loads(line)
    if item.get("executable") and item["target"]["name"] == "embedding_batches":
        print(item["executable"])')
stage=$(mktemp -d)
cp "$exe" "$stage/"
/usr/bin/time -l "$stage/${exe##*/}" --ignored --nocapture --test-threads=1
```
