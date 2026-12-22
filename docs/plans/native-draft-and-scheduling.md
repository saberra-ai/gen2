# Native draft and scheduling checks

These checks ran on a shared Apple M4 Pro with the release profile and
llama.cpp `7b923e60af99239b876f33c192b736623ab573cf`. The results describe
the workloads below. Other builds were active during these runs.

## Greedy text verification

Use [the draft settings](dflash2-inprocess.md#standard-drafting-and-native-mtp)
with these GGUFs. The [pinned fixture list](../../benches/fixtures/embedded/models.json)
identifies the Qwen3 0.6B draft and the Llama 3.2 3B scheduling peer.

| Role | File | SHA-256 |
|---|---|---|
| Standard target | Qwen3-4B-Instruct-2507-Q4_K_M.gguf | `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597` |
| MTP target | unsloth/Qwen3.5-0.8B-MTP-GGUF Q4_K_M | `ac7c9d7a1b3e3695bb3bd50f8ceaa97f9c93e99ccc3d3d1a620301b6dd6d3d86` |

The [public tests](../../tests/native_draft.rs) used CPU inference with four
threads, a 512-token context, a batch size of 32 and a draft width of three.
The baseline loaded only the target. Text and completion counts matched at
every cap. The counts below show accepted tokens over all proposals,
including proposals clipped at the output cap.

| Mode | 1 token | 2 tokens | 7 tokens | 32 tokens |
|---|---|---|---|---|
| Standard | 0/0 | 0/3 | 4/9 | 23/27 |
| Native MTP | 0/0 | 1/3 | 5/6 | 23/27 |

The test released the idle external draft, kept the target resident and
reloaded the draft on demand. It checked that a live session prevented
release. The reservation stayed in the ledger. A deliberately low control
budget forced backoff and a later probe. The standard pair produced the
same 32-token reply with 11 proposals. This test checks recovery logic.
It does not estimate a speedup.

## Cancellation and fairness

The [cancellation probe](../../tests/responsiveness.rs) used the same random
offsets in both policies. Each phase had a warmup and 20 measured requests.
The clock starts at cancellation and stops when the controller releases
the slot. All 29 Qwen3 layers ran on Metal. Interruptible prefill changed
its batch sizes from 4 to 2 to 1 to 2 to 4 in trial 14.

| Policy | Prefill p95 / maximum | Decode p95 / maximum |
|---|---|---|
| Responsive | 17,856 / 19,977 µs | 5,850 / 6,563 µs |
| Interruptible | 6,895 / 7,008 µs | 6,690 / 7,056 µs |

The [fairness probe](../../tests/fairness.rs) alternated idle and contended
order across 20 measured pairs after warmup. Qwen3 processed a 512-word
foreground prompt. Llama processed a 7,000-word background prompt on the
same GPU. Every foreground reply matched the idle control. The background
request advanced at least four steps during each foreground request.
Foreground p95 time to visible text was 489 ms idle and 601 ms contended.
Native calls still determine when a request can yield. The observed
maxima do not guarantee a deadline.

Set `PIO_TEST_MODEL` to the Qwen3 0.6B file and `PIO_TEST_SECOND_MODEL` to
the Llama file. Use fresh output paths.

```sh
export PIO_SCHEDULER_TRIALS=20
GEN2_LATENCY_OUTPUT=responsive.jsonl cargo test --release --features resource-audit --test responsiveness -- --ignored --exact randomized_cancel
GEN2_LATENCY_OUTPUT=interruptible.jsonl GEN2_CANCEL_INTERRUPTIBLE=1 cargo test --release --features resource-audit --test responsiveness -- --ignored --exact randomized_cancel
GEN2_FAIRNESS_MODEL=qwen3-0.6b GEN2_FAIRNESS_PEER=llama-3.2-3b-instruct GEN2_FAIRNESS_OUTPUT=peers.jsonl cargo test --release --features resource-audit --test fairness -- --ignored --exact foreground_and_peer_progress
python3 -B benches/responsiveness.py responsive.jsonl interruptible.jsonl peers.jsonl
```

## Recovery and leak detection

Three CPU workers synchronized eight times. Each round included a reader
disconnect, two cancellation calls on one stream, and a truncated GGUF
load during generation. The probe checked slot release, rejected all eight
corrupt files, recovered the exact control reply and reconciled the ledger.

```sh
cargo test --release --features resource-audit --test responsiveness -- --ignored --exact concurrent_fault_recovery
python3 -B -m unittest discover -s benches/soak
python3 -B -m unittest discover -s benches -p test_responsiveness.py
```

The [soak checker](../../benches/soak/README.md) now detects recurring
positive allocation deltas across six idle cycles. Its tests include
historical logs with increasing RSS and a simulated fixed-size leak.
A smoke run cannot qualify 72 hours or rule out rare deadlocks.

The CPU smoke ran six measured cycles in 16.4 seconds after warmup.
All tracked owners balanced. The checker validated 18 analyses and 18
temporary requests. Teardown RSS exceeded the warmed baseline by 14,736 KiB.
Live heap increased by 10,176 bytes and 31 blocks. Longer runs are needed
to distinguish retained allocations from continuing growth.

```sh
cargo build --release --features resource-audit --example embedded_soak
GEN2_SOAK_GPU_LAYERS=0 GEN2_SOAK_HEAP=1 GEN2_SOAK_ANALYSIS=1 GEN2_SOAK_ONESHOT=1 target/release/examples/embedded_soak 16 > smoke.jsonl
python3 -B benches/soak/check.py --require-one-shot --require-heap --require-gpu-layers 0 --require-analysis smoke.jsonl
```
