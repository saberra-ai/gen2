# Foreground replies during embedding and reranking

Keep independent execution as the default. On this M4 Pro, the wider GPU permit moved work between the three callers. It reduced embedding time and increased reranking time. Foreground results varied by launch. All 100 unrestricted replies showed text within 100 ms. Five shared replies missed that target, four of them in the same launch.

## Results

Times in milliseconds from submission to the first nonempty text event and to successful completion. Each row pools 100 measured replies. The last two columns show the median and range of the ten per-launch medians.

| GPU permit | Retrieval | First text median / p95 | Four tokens median / p95 | First text across launches | Four tokens across launches |
| --- | --- | ---: | ---: | ---: | ---: |
| Off | Idle | 20.58 / 26.16 | 31.36 / 44.77 | 20.54 (19.50–23.43) | 31.12 (29.46–37.85) |
| Shared | Idle | 20.40 / 29.45 | 30.58 / 58.68 | 20.34 (19.51–29.92) | 30.70 (29.07–59.66) |
| Off | Busy | 28.37 / 57.76 | 62.74 / 151.26 | 29.35 (26.46–53.11) | 64.05 (55.09–140.76) |
| Shared | Busy | 25.20 / 88.08 | 73.07 / 137.45 | 26.31 (23.88–64.91) | 72.79 (54.20–89.87) |

During retrieval, sharing improved median first text in seven pairs and completion in three. The paired change in first text was −2.04 ms at the median (−29.23 to +33.99). Completion changed by +6.95 ms (−75.35 to +21.39). The variation leaves a general speed advantage unproven. Under 100 ms, 84 unrestricted and 91 shared replies finished all four tokens.

| Work from the common thread launch | Off, median ms (range) | Shared, median ms (range) |
| --- | ---: | ---: |
| 384 embeddings | 3,336 (2,767–3,812) | 2,520 (2,346–2,865) |
| 192 reranked documents | 2,952 (2,485–3,358) | 3,910 (3,644–4,160) |

The slower job determines when both results are available. Embedding finished last in every unrestricted launch. Reranking finished last in every shared launch. Both calls were still unfinished after each of the 200 busy replies. That check establishes overlapping requests. It cannot show simultaneous GPU execution.

Sharing admitted 48 embedding batches and 192 ranking documents per launch, in addition to generation. The median process maximum hold was 52.39 ms (36.57–91.37) and the median maximum wait was 98.74 ms (92.97–147.52). The counters include warmup. The 64 ms aging rule changes order at the next opportunity. It cannot shorten a native call. Three of the five misses had queue delays below 3 ms. The recorded clocks cannot attribute the remaining delay to individual kernels.

## Method and limits

The [probe](../../../../../tests/utility_scheduling.rs) ran on a shared 64 GiB Apple M4 Pro, macOS 26.3, with three CPU soak pilots running. The same release binary ran ten pairs of fresh processes. Odd pairs started unrestricted and even pairs started shared. The [samples](paired.jsonl) include the binary and GGUF SHA-256 values, native revision, reported offload, permit counters and all timings. Qwen3 0.6B Q4_K_M reported 29 of 29 layers on Metal. The other two models were Qwen3 Embedding 0.6B Q8_0 and BGE reranker v2 m3 Q4_K_M.

Each launch warmed all three models once. It ran ten idle replies, started both retrieval calls, waited for their combined reservations and another 20 ms, then ran ten busy replies. Every prompt used 38 tokens in a cleared 4,096-token context with one active slot, FirstText prefill, greedy decoding and thinking off. The resident budget was 8,192 MiB. Each reply had to match four repetitions of “apple” exactly. All 400 measured replies passed. The probe checked each vector against the warm vector, stable ranking order and scores within 0.001 of the warm score. The repeated inputs isolate scheduling and give no quality evidence for diverse inputs. Idle always came first. Load time, long replies, power and other hosts need separate tests.

## Reproduce

The timed binary (`e2895aaa…`) preceded a formatting change to one assertion in the compatibility test at `8df6192b`. A separate post-format run (`70525cb0…`) passed the native smoke test and one pair. The table excludes that pair.

The smoke test rejects malformed strings before decode. A separate [recovery test](../../../../../src/backend/llama/embedder.rs) passed an empty batch to llama.cpp while holding the permit. The backend returned `NTokensZero`. The permit had no owner or waiters afterward, and the same context returned a finite vector on the next grant. Run it with `GEN2_TEST_EMBEDDER` set to the Qwen embedding file and `cargo test --locked --offline --lib native_decode_failure_releases_the_retrieval_permit -- --ignored`.

From the repository root, replay the recorded rows with `python3 -B benches/retrieval.py`. For live measurements set `PIO_TEST_MODEL`, `GEN2_TEST_EMBEDDER` and `GEN2_TEST_RERANKER` to the three local GGUF files, then run the following in Bash.

```bash
set -euo pipefail
stage=$(mktemp -d)
cargo test --release --locked --offline --test utility_scheduling --no-run --message-format=json >"$stage/build.jsonl"
exe=$(python3 -c 'import json,sys
print(next(x["executable"] for x in map(json.loads,sys.stdin)
           if x.get("executable") and x["target"]["name"]=="utility_scheduling"))' <"$stage/build.jsonl")
cp "$exe" "$stage/probe"
shasum -a 256 "$stage/probe" "$PIO_TEST_MODEL" "$GEN2_TEST_EMBEDDER" "$GEN2_TEST_RERANKER"
"$stage/probe" --ignored --nocapture --exact retrieval_grants_follow_native_batches
for i in {1..10}
do
    arms="false true"
    if (( i % 2 == 0 ))
    then
        arms="true false"
    fi
    for arm in $arms
    do
        GEN2_RETRIEVAL_PERMIT=$arm "$stage/probe" --ignored --test-threads=1 --nocapture \
            --exact foreground_during_retrieval | tee "$stage/$i-$arm.log"
    done
done
```
