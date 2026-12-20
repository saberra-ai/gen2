# Resident memory after conversation capture

The [single-buffer writer](../../../../../docs/embedded-runtime.md#budget-for-saving-a-conversation) lowered the larger of two idle RSS readings in every pair. The differences were 45,392, 49,392 and 50,128 KiB. This measures short-term process memory under pressure. Sustained growth and generation speed require separate tests.

## Fresh processes

Rows are in launch order. Each process ran a warmup cycle, dropped the runtime, recorded its own baseline, ran two measured cycles and dropped the runtime again. Idle RSS is the range across the two trims. Peak RSS includes warmup. The last column subtracts the warmed baseline from final RSS. All three memory columns use KiB.

| Trace | Writer | Idle RSS | Peak RSS | Teardown change |
| --- | --- | ---: | ---: | ---: |
| [1a](ordinary-1.jsonl) | Two buffers | 200,944–215,088 | 1,045,744 | +44,640 |
| [1b](direct-1.jsonl) | Direct | 167,856–169,696 | 1,023,024 | +11,200 |
| [2a](direct-2.jsonl) | Direct | 169,488–173,152 | 1,026,800 | +14,720 |
| [2b](ordinary-2.jsonl) | Two buffers | 203,712–222,544 | 1,052,896 | +49,056 |
| [3a](ordinary-3.jsonl) | Two buffers | 202,528–217,264 | 1,048,080 | +48,512 |
| [3b](direct-3.jsonl) | Direct | 164,784–167,136 | 1,020,832 | +14,192 |

All six processes passed owner reconciliation, six execution analyses, eight one-shot checks, two context reuse checks and one cache resume. The minimum reused prefix was 73 tokens. Every measured trim took the cache from about 12.6 MiB to zero. Peak managed charge stayed at 1,461 MiB under a 4,096 MiB budget. The process can retain pages after Gen2 releases its own allocations.

The [separate diagnostic](regions.jsonl) sampled the resident pages in empty large and small malloc regions at baseline, the first idle checkpoint and teardown. The two classes together grew by 4,368 KiB while RSS grew by 4,496 KiB. Those numbers describe a single instrumented process. They cannot explain the [earlier four-hour increase](../../../../../docs/plans/embedded-runtime-status.md#the-repaired-qwen-pilot-also-failed-the-memory-check).

## Reproduce

The runs used the default llama.cpp placement on a 64 GB M4 Pro running macOS 26.3 on AC power with Rust 1.98.0, llama.cpp `8642541` and Qwen3 0.6B Q4_K_M. The seven traces omit the actual GPU layer count. The model SHA-256 was `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`. Two earlier reliability runs and builds shared the host.

A [follow-up trace](placement.jsonl) using the same build command recorded the loader’s placement after preload. Both measured cycles reported all 29 layers on Metal on the Apple M4 Pro. This run used the updated example with SHA-256 `7e6cec83909c0b68482c40bc4a004f5584e3ff3c0d015e4d0e66a8505949895b`. It is separate from the memory comparison. Keep the original placement unknown when replaying the earlier logs.

Build each revision in a separate checkout with submodules initialized. Copy the resulting executable into a common scratch directory under the indicated name. The hashes identify the recorded local binaries.

| Revision | Executable | SHA-256 |
| --- | --- | --- |
| `f94fdac7` | ordinary | `66030ea7fb578fd72a4085a336508e65378baf35b638e76baf18ce7ba844d8e5` |
| `3f0e3f2b` | direct | `04ad2db6866e9ded95bc2558c6e75d282f27e442c0ed0b92c175d03e78b47f1c` |
| `9b1dba66` | regions | `7b618b099abc720c78ac15b355bcf77782d30a3bd172d570153e5f48677c07e8` |

```sh
cargo build --offline --locked --release --features resource-audit --example embedded_soak
cp target/release/examples/embedded_soak "$scratch/$name"
```

From a checkout containing the [checker](../../../../soak/check.py), set `PIO_TEST_MODEL` to the local file and `scratch` to the common directory. Use a fresh output directory.

```sh
set -eu
export PIO_TEST_MODEL
export GEN2_SOAK_ANALYSIS=1 GEN2_SOAK_CONTEXT_REUSE=1 GEN2_SOAK_PRESSURE=1
unset GEN2_SOAK_REGIONS
out=$(mktemp -d)
for tag in ordinary-1 direct-1 direct-2 ordinary-2 ordinary-3 direct-3
do
  nice -n 12 "$scratch/${tag%-*}" 0 > "$out/$tag.jsonl"
  python3 -B benches/soak/check.py --require-context-reuse "$out/$tag.jsonl"
done
GEN2_SOAK_REGIONS=1 nice -n 12 "$scratch/regions" 0 > "$out/regions.jsonl"
python3 -B benches/soak/check.py --require-context-reuse --require-regions "$out/regions.jsonl"
```

Replay the archived processes with `python3 -B -m unittest discover -s benches/soak -p test_capture.py`. The tests also require rejection of the diagnostic under both duration gates.
