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
/usr/bin/time -l "$stage/${exe##*/}" --ignored --nocapture --test-threads=1 \
  --exact packed_documents_match_independent_embeddings
```

## Memory admission

The [runtime handles](../../../../docs/embedded-runtime.md#budget-embedding-and-reranking) estimate the cost of an idle worker processing a batch. We compared that estimate with [nine fresh processes](admission.txt), three per model. Values are MiB. The RSS column gives the median maximum resident set size and the range across launches. Footprint is the median of macOS's separate peak memory footprint counter.

| Model | Resident | Scratch | Request | Estimated peak | RSS (range) | Footprint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 Embedding | 610 | 920 | 1 | 1,531 | 1,046.0 (1,045.0–1,046.4) | 480.5 |
| EmbeddingGemma | 296 | 830 | 1 | 1,127 | 540.3 (539.6–541.9) | 291.0 |
| BGE reranker | 419 | 840 | 1 | 1,260 | 630.7 (630.6–632.2) | 249.8 |

The [estimator](../../../../src/api/embed/memory.rs) allows for a full context with sequence padding, native workspace and the model's output width before truncation. It reuses the GGUF memory estimate with a 500 MiB workspace floor. The margin can cause Gen2 to refuse a batch that would fit. These workloads leave considerable headroom. They cannot bound other model families, tokenizer expansion, concurrent workloads or GPU allocations.

The [tests](../../../../tests/embedding_batches.rs) compared eight packed vectors against independent calls and checked ordering and scores on two ranking documents. All 48 vector comparisons exceeded 0.999 cosine similarity. All three rankings put the relevant document first. After each batch the ledger held the model charge alone. After dropping the handle it returned to zero.

Use the launch procedure above with the two pinned embedding files. For ranking, set `GEN2_TEST_RERANKER` to `bge-reranker-v2-m3-Q4_K_M.gguf` (SHA-256 `e186a244ed455b4ab66ec64339ce7427a6ae13f5c0b5e544de96e50f0f8b3673`) and run the following in the same shell.

```sh
export GEN2_TEST_RERANKER
/usr/bin/time -l "$stage/${exe##*/}" --ignored --nocapture --test-threads=1 \
  --exact ranking_releases_work_before_returning_scores
```

Repeat Qwen, Gemma and BGE in order three times. This series used one debug executable (SHA-256 `53b07cb2710e80a2af6f3ca324ab83a97d4e28f761b67096dcae859277626a9c`) on the same shared M4 Pro during other tests and builds. Each process includes startup, model loading, all calls and teardown. Use these samples for the memory comparison only.

## Concurrent embedding and reranking

The [native test](../../../../tests/utility_memory.rs) submitted two 512-document batches to one embedding worker and eight long documents to a separate BGE ranking worker. All [six launches](concurrent.txt) reached the predicted managed charge. While those reservations overlapped, a separate request that would exceed the 4,096 MiB budget by 1 MiB failed with `ResourceLimit`. After the calls returned, only the model charges remained. Dropping both handles returned the ledger to zero.

All values below are MiB. Each row covers three launches. RSS shows the median process maximum and range from `/usr/bin/time -l`. The Metal columns show device allocations after loading, the highest value sampled during the three requests and the reading after dropping both handles. Each device reading was the same across the three launches for that model pair.

| Models | Managed peak | RSS (range) | Metal loaded | Metal peak | Metal after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 Embedding and BGE | 2,797 | 1,582.1 (1,576.6–1,583.3) | 783.7 | 1,121.5 | 0.7 |
| EmbeddingGemma and BGE | 2,391 | 1,082.9 (1,080.1–1,085.4) | 324.6 | 417.1 | 0.7 |

Qwen used 610 MiB for the loaded model, 920 MiB of shared scratch and two 3 MiB request charges. Gemma used 296, 830 and two 2 MiB charges respectively. BGE added 419 MiB of model memory, 840 MiB of scratch and 2 MiB for the request. The ledger includes waiting work. The embedding worker processes one batch at a time.

Each embedding batch alternated two words. Every returned vector had 768 elements and cosine similarity above 0.999 to the matching independent embedding. The two reference vectors also had to differ. The ranking fixture repeated each of two sentences 4,096 times per document to exercise input storage and truncation. All four relevant documents outranked the others. These checks cover 6,144 vectors and 48 ranking results.

On macOS the test first observed an increase of 4,194,304 bytes for a known shared buffer and released it. The sampler reads the runtime ledger, process RSS and the default Metal device's `currentAllocatedSize` with a 1 ms sleep between iterations. The three readings are sequential. The sampled RSS peak was within 64 KiB of the process maximum in these runs. Brief peaks can escape sampling. Process RSS and device allocations can overlap on this machine, so adding them would double-count some memory. A low final Metal reading alone cannot establish leak freedom.

### Repeat the concurrent test

Set `QWEN_EMBEDDER`, `GEMMA_EMBEDDER` and `GEN2_TEST_RERANKER` to the pinned files above. From the repository root on macOS, run the following in a fresh shell. The recorded debug runs shared the M4 Pro with other builds, tests and soak processes.

```sh
set -eu
export GEN2_TEST_RERANKER
exe=$(cargo test --locked --offline --test utility_memory --no-run --message-format=json |
  python3 -c 'import json,sys
for line in sys.stdin:
    item = json.loads(line)
    if item.get("executable") and item["target"]["name"] == "utility_memory":
        print(item["executable"])')
stage=$(mktemp -d)
cp "$exe" "$stage/measured"
shasum -a 256 "$QWEN_EMBEDDER" "$GEMMA_EMBEDDER" "$GEN2_TEST_RERANKER" "$stage/measured"
for round in 1 2 3; do
  for model in "$QWEN_EMBEDDER" "$GEMMA_EMBEDDER"; do
    echo "Launch $round with ${model##*/}"
    GEN2_TEST_EMBEDDER="$model" /usr/bin/time -l "$stage/measured" \
      --ignored --exact concurrent_utility_peaks --test-threads=1 --nocapture
  done
done
```
