# Decode timing with execution history

Gen2 records how much of a request the controller spends calling the backend. For this 64-token workload the median share was 83.9% on Qwen and 80.2% on Llama. This includes sampling, filtering and any waits inside backend calls. It cannot isolate GPU kernel time. History overhead was inconclusive. The ranges overlapped, and the 64-token Llama median delivery rate fell 5.8% with history enabled. This comparison measures the cost of switching on execution history. The [direct native control](../README.md) measures the separate 3% runtime overhead target.

## Paired Metal results

The [probe](../../../../examples/dflash2_bench.rs) used a fixed Python cache implementation prompt, greedy sampling with reasoning disabled, an 8,192-token context, 512-token batch setting, four threads, flash attention and Q8 KV. Each turn started a fresh session on a resident model. Every run used the same release binary on an Apple M4 Pro with all 29 layers on Metal. Both sides ran ordinary decoding with no draft. The only switch was a single entry of execution history on the observed side.

The [runner](../../../decode.py) alternated the starting side across six process pairs at each length and model. Each launch issued two warmups and three measured turns. Results below cover 18 turns per side per row. All 72 measured comparisons matched on greedy text and token counts. The output limit stops the answer at a fixed length. This is a generation benchmark and does not establish that the generated code is correct.

| Model | Output tokens | History off tokens/s, median (range) | History on tokens/s, median (range) | Median total ms, off → on | Median backend ms, on | Median share, on |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen3 0.6B](qwen-history.jsonl) | 16 | 243.7 (223.2–261.8) | 238.5 (224.5–244.9) | 123.8 → 125.4 | 75.0 | 60.2% |
| Qwen3 0.6B | 64 | 238.5 (216.7–247.4) | 242.7 (222.3–264.9) | 327.4 → 323.4 | 271.7 | 83.9% |
| [Llama 3.2 3B](llama-history.jsonl) | 16 | 77.3 (26.5–91.5) | 78.8 (64.6–92.9) | 409.4 → 414.6 | 211.1 | 51.1% |
| Llama 3.2 3B | 64 | 79.2 (63.6–87.1) | 74.6 (40.9–87.2) | 1,018.5 → 1,086.4 | 866.5 | 80.2% |

Each run delivered one nonempty text event per output token. All observed measured turns also counted one terminal call and recorded no scheduling waits. Delivery rate divides the number of intervals by the time from first to last text. Total time starts before turn construction and ends when the stream finishes. The observed arm waits for counter publication after this clock stops. The reported share is the median of each turn's backend time divided by its own total. Terminal calls count toward the backend total. The one-minute load average was 2.80 before Qwen, 2.17 before Llama and 36.08 at the end. Rerun on a quiet host before drawing conclusions about overhead.

## Which build ran

The timing run used working changes on `52391f7f` that became `0d5609e7`. It predates the [frequency penalty correction](../../../../docs/plans/embedded-runtime-status.md#decode-work-and-sampling). The workload used default penalties. Two later checks matched the original output digests on both models with history off and on. The table above excludes those checks.

| Run | Turns including warmups | Lengths | Executable SHA-256 |
| --- | ---: | --- | --- |
| Original timing series | 240 | 16 and 64 | `8dc8bf11ef726b5d6b61da9ab5f9c6dfe8e6396d812302d0d3e65b21590e571c` |
| After the sampler fix at `2d0959ae` | 40 | 16 and 64 | `0232c1fbd6c172c5b00459cce07650ca59c1ef2bd26607ac8e65767af3040b9f` |
| After rejecting silent draft fallback in the example | 20 | 16 | `059050541ed5bcc2b81bb902e7eab294a188affa0c79a0d8598b7a45da5ecbe8` |

## Reproduce

Use a [pinned local model](../../../fixtures/embedded/models.json) in `PIO_TEST_MODEL`. From the repository root, run the following with an unused filename. Replaying an existing file needs only Python.

```sh
cargo build --locked --offline --release --features llama-dflash2 --example dflash2_bench
python3 -B benches/decode.py history.jsonl --run target/release/examples/dflash2_bench --model "$PIO_TEST_MODEL"
python3 -B benches/decode.py history.jsonl
```

The archives include binary and model digests, native revision, offload and output digests. They omit paths and generated text. Adding `--draft "$GEN2_DFLASH2_DRAFT"` with its approved target compares ordinary and draft-loaded configurations in separate processes with history enabled on both. This tests the load choice. A per-turn choice on an already loaded pair needs a separate [resident comparison](../../../../tests/dflash2_public.rs). Replay rejects mismatched outputs, missing draft work, inconsistent counters and invalid clocks. Load times are separate from delivery and completion. Do not use this probe alone for energy, memory or quality qualification. The historical 27B pair was unavailable for these runs.
