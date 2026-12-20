# Faster CPU restores on macOS

The planner can reload an evicted model on demand. On a 64 GB Apple M4 Pro, specializing the four- and eight-byte copies in CPU weight packing cut the median time to preload and evict Qwen3 0.6B from 347.5 to 178.6 ms and Llama 3.2 3B from 1,732.1 to 618.5 ms.

## Where the time went

We used macOS `sample` at two-millisecond intervals for five seconds during repeated managed CPU restores of Llama. The [earlier stack](earlier-stack.txt) shows 1,151 samples in CPU repacking out of 1,289 inside the native load. The [candidate stack](candidate-stack.txt) shows 721 out of 989. Each excerpt retains the repack subtree and its callers within the loader. The windows cover different numbers of loads. These counts identify work to investigate. Use the unsampled runs below to measure the change.

The pinned llama.cpp code passes a constant interleave width into a helper that packs eight rows at a time. The original binary still called variable-length copies inside the inner loops. The [CMake hook](../../../../../../vendor/llama-cpp-sys-2/apple.cmake) asks Clang to inline both helper levels for Q4_K and Q6_K on macOS. It leaves dispatch, offload, CPU features, memory locking and quantization intact. Large copies remain in the profile. The [planner](../../../../../../src/api/runtime/planning/calibration.rs) separates calibration data collected with this optimization.

The [native parity test](../../../../../../tools/package/test_repack.sh) compared 168 cases and 20,182,400 packed bytes with the upstream implementation, including unchanged Q5_K controls. Both four- and eight-byte widths matched byte for byte. The test used the compiler flags from each of two local builds. The external Rust host also produced the same answer from a source build and an exported native package.

## Restore and release

The [managed reload probe](../../../../../../examples/embedded_soak/reload.rs) used the [pinned Q4_K_M files](../../../../../fixtures/embedded/models.json), a 4,096 MiB budget, 2,048 tokens and zero GPU layers. Cycle zero released the initial load. Each of the next eight intervals covered preload, placement and ledger inspection, then eviction. Every release returned to zero managed charge. Native model ownership balanced after all 72 releases. Each build ran in two separate processes per model. The order was earlier, candidate, candidate, earlier with Qwen then Llama at each step.

| Model | Earlier medians, ms | Candidate medians, ms | Pooled medians, ms | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Qwen | [348.8](qwen-earlier-1.jsonl), [347.4](qwen-earlier-2.jsonl) | [211.4](qwen-candidate-1.jsonl), [170.9](qwen-candidate-2.jsonl) | 347.5 → 178.6 | 48.6% |
| Llama | [1,667.0](llama-earlier-1.jsonl), [2,210.8](llama-earlier-2.jsonl) | [596.4](llama-candidate-1.jsonl), [644.6](llama-candidate-2.jsonl) | 1,732.1 → 618.5 | 64.3% |

## Restore and answer

A [separate caller](../../../../../soak/cpu_reply.rs) forced eviction and checked zero residency before timing preload followed immediately by a greedy eight-token answer. It checked the exact text, completion count, terminal reason and CPU placement every time. There were 79 prompt tokens on Qwen and 93 on Llama. The input requested repetition of the same word with reasoning disabled. Each process discarded one warmup and retained eight replies. The [CSV files](replies) record microseconds. The first-visible time in the execution report is internal to generation. The total clock includes preload through caller return.

Each cell shows an earlier median followed by the candidate median in milliseconds. The last row for each model pools 32 replies per build. Medians of the intervals need not sum to the total median.

| Model and round | Preload | Generation after preload | Total |
| --- | ---: | ---: | ---: |
| Qwen 1 ([earlier](replies/qwen-earlier-1.csv), [candidate](replies/qwen-candidate-1.csv)) | 357.6 → 158.8 | 200.6 → 301.4 | 553.4 → 460.2 |
| Qwen 2 ([earlier](replies/qwen-earlier-2.csv), [candidate](replies/qwen-candidate-2.csv)) | 306.3 → 135.2 | 173.8 → 173.7 | 480.3 → 307.9 |
| Qwen 3 ([earlier](replies/qwen-earlier-3.csv), [candidate](replies/qwen-candidate-3.csv)) | 347.2 → 171.2 | 216.5 → 181.1 | 576.9 → 363.6 |
| Qwen 4 ([earlier](replies/qwen-earlier-4.csv), [candidate](replies/qwen-candidate-4.csv)) | 325.1 → 150.6 | 175.2 → 192.7 | 504.4 → 340.7 |
| Qwen pooled | 325.1 → 154.0 | 184.2 → 181.7 | 522.8 → 340.7 |
| Llama 1 ([earlier](replies/llama-earlier-1.csv), [candidate](replies/llama-candidate-1.csv)) | 1,367.2 → 659.6 | 1,375.9 → 2,528.9 | 2,731.5 → 3,091.3 |
| Llama 2 ([earlier](replies/llama-earlier-2.csv), [candidate](replies/llama-candidate-2.csv)) | 1,340.9 → 494.3 | 1,335.4 → 1,325.0 | 2,701.9 → 1,816.5 |
| Llama 3 ([earlier](replies/llama-earlier-3.csv), [candidate](replies/llama-candidate-3.csv)) | 1,333.7 → 500.3 | 1,217.3 → 1,328.1 | 2,572.6 → 1,818.6 |
| Llama 4 ([earlier](replies/llama-earlier-4.csv), [candidate](replies/llama-candidate-4.csv)) | 1,308.5 → 485.0 | 1,248.8 → 1,269.3 | 2,601.1 → 1,745.9 |
| Llama pooled | 1,339.5 → 501.2 | 1,292.2 → 1,373.3 | 2,667.7 → 1,896.4 |

The slowest replies matter for latency-sensitive callers. P95 is the second-slowest of 32 observations per build and model, using nearest rank. With this sample size, two outliers can move it substantially.

| Model | P95 preload, ms | P95 total, ms |
| --- | ---: | ---: |
| Qwen | 385.0 → 210.5 | 620.5 → 1,092.9 |
| Llama | 1,442.0 → 812.1 | 2,915.8 → 5,430.1 |

The first two rounds ran candidate, earlier, earlier, candidate during other work including compilation. The first candidate round contained the three slowest candidate replies for both models. The first Llama comparison had a slower total with the candidate despite a shorter preload. We retained both rounds and ran another two after compilation, reversing the order. Six CPU endurance processes shared the host. These are short local samples with file pages potentially cached. Generation alone took 81.1 ms longer on Llama at the pooled median. First-install latency, Metal performance and release qualification remain open.

## Reproduce

The earlier release soak binary used Gen2 `4848a810`. The candidate used the accompanying change. Both used macOS 26.3, Rust 1.98, the default features plus `resource-audit` and native revision `8642541b`. The separate reply comparison linked one Rust library twice. The earlier executable linked the original CPU repack object before the archive, compiled with the same release flags. The candidate used the generated archive normally. We checked that the two variable-width helper symbols were present only in the earlier executable. This isolates the packing code in the reply comparison. Neither caller used saved calibration data.

| Executable | SHA-256 |
| --- | --- |
| earlier | `e6b550ea147a153e9bbf863faa92a92cfff45568ae5c77560cee9854bcbc2c32` |
| candidate | `d61f56535e47cd86f5d6ea70489a1fb4e353c2c5afe582f2aa6148c1be71764f` |
| reply-earlier | `9fe8ac29c86a9768b7cfabd930228d7fba9d7b20e5b0d5dd0c76866ed3079288` |
| reply-candidate | `c0896fb3a9f085788707ba29498893fe02dee803d25f258fac08ea87cf51f6e5` |

Replay without models from the repository root. For each median series the first entries are per-process medians in launch-pair order. The final entry is the pooled median.

```sh
python3 -B benches/soak/repack.py benches/results/embedded/soak/reloads/repack
python3 -B -m unittest discover -s benches/soak
```

For a fresh source comparison, keep the [reply probe](../../../../../soak/cpu_reply.rs) in a separate file and set `PROBE` to its path. Run these commands in each checkout with `PIO_TEST_MODEL` pointing to one pinned model at a time. Use fresh output paths per invocation and repeat in both orders. This builds each checkout's Rust library as well as its native backend.

```sh
cargo build --locked --offline --release --features resource-audit --lib --example embedded_soak
GEN2_SOAK_HEAP=1 nice -n 10 target/release/examples/embedded_soak --reload-only managed 8 > "$LOAD_LOG"
python3 -B benches/soak/reloads.py "$LOAD_LOG"
rustc --edition=2024 -Copt-level=3 "$PROBE" -o "$BIN" -L dependency=target/release/deps \
  -L native="$(xcrun clang -print-resource-dir)/lib/darwin" --extern gen2=target/release/libgen2.rlib
"$BIN" > "$REPLY_LOG"
```
