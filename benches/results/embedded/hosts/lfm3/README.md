# Gen2 runtime measurements on LFM3

See the [llama.cpp 1.2.0 rerun](v1.2.0/README.md) for the updated runtime and the comparison with 0.8.0. The original measurements follow.

**The largest delay in the verified catalog path was opening the catalog.** In a five-launch Python run, first text took 915 ms, including 484 ms opening the catalog and 7 ms planning. Start by profiling file verification and reuse of verified installations. Keep artifact integrity checks and invalidate any cached result when the file changes.

## Direct Rust runtime

[Thirty fresh processes](native.jsonl) on a shared Apple M4 Pro with 64 GiB running macOS 26.3. Each row reports medians over five launches, reversing order on alternate rounds. All 60 measured turns delivered the requested output type. These are small samples under variable build load. Filesystem and Metal caches were uncontrolled. Cold starts here use installed weights.

| Workload | Load ms | Cold first output ms (range) | Warm first output ms | Warm finish ms | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.7B text, Metal | 240 | 361 (347–378) | 96 | 510 | 1,276 |
| 1.7B text, CPU | 391 | 897 (795–1,082) | 423 | 1,116 | 2,240 |
| VL 2B, image to text | 328 | 500 (477–665) | 156 | 208 | 1,565 |
| Audio 2B, speech to text | 320 | 430 (373–452) | 68.5 | 122 | 1,503 |
| Omni 2B, video with sound to text | 368 | 767 (703–829) | 342 | 585 | 1,701 |
| Omni 2B, text to speech | 360 | 495 (406–496) | 76 | 558 | 1,668 |

The [native probes](../../../../../tests/lfm3_variants.rs) start the clock before constructing the runtime, after process startup and input setup. Load includes creating the runtime, loading weights and any projector. Cold first output includes load. Warm uses a new one-shot request on the same model. Delivery means first nonblank text delta or first nonempty 24 kHz speech chunk. Peak RSS comes from macOS `time -l` for the whole process. It cannot establish GPU memory use or managed budget compliance.

Metal offloaded 25/25 layers. CPU offloaded zero. All requests used 4,096 context tokens, greedy decoding and thinking off. Text used the default metadata prompt. Media used the fixture-specific prompts with metadata off. Vision used one 384 × 384 image. Audio used 26,014 mono samples at 16 kHz. Omni combined four copies of that image with the same PCM. Each workload exercises a different path.

* Warm text streamed at an estimated **152 tokens/s on Metal** (129–155) and **91 on CPU** (54–109). Divide 63 by elapsed seconds from first visible fragment to completion of the 64-token stream. This approximates delivery rate when the first fragment carries one token.
* A third text request cancelled at first visible output. The median time from requesting cancellation through a terminal cancelled response was **6.77 ms on Metal** (6.34–7.31) and **1.95 ms on CPU** (1.59–2.21). This covers active decode only.
* [Two separate diagnostic launches](no-meta.jsonl) reproduced an empty visible reply when the text metadata prompt was disabled. On both CPU and Metal, both cold and warm turns reached the 64-token limit with 286 bytes of reasoning and zero visible text bytes despite `ThinkingMode::Off`. The prompt changed from 65 to 28 input tokens. Investigate template rendering and reasoning channel handling before attributing the behavior to a particular layer. Keep missing visible output distinct from fast completion.

## Python catalog path

The [installed client baseline](catalog.jsonl) used the release FFI library, one verified 1.7B file, 25 GPU layers, 8,192 MiB budget, 4,096 context tokens and the same 64-token text workload. Its clock starts before spawning Python. First text took 851–931 ms cold and a median 91 ms warm. Median time before open was 63 ms, open 484 ms, explicit explain 7 ms and load 213 ms. These separate medians need not add to the total.

[Five subsequent pairs](paired.jsonl) ran during much heavier concurrent builds. Each pair alternated order and changed only whether the entry requested digest verification during registration. The host checked the pinned file digest before and after the series. The local entry is a diagnostic control. Compare within this series.

| Registration | Open ms | Cold first text ms | Warm first text ms |
| --- | ---: | ---: | ---: |
| Local | 0.163 | 911 | 117 |
| Verified | 1,314 | 2,255 | 106 |

The median paired increase was 1,314 ms at open and 1,380 ms at first text. All five pairs had higher open time with verification. These timings measure the registration path including contention. The [FFI catalog](../../../../../bindings/gen2-ffi/src/catalog.rs) calls [verified_local](../../../../../src/api/runtime/planning.rs) while opening. No production code or verification policy changed.

## Reproduce

From `benches`, replay without weights.

```sh
out=results/embedded/hosts/lfm3
python3 -B -m hosts.lfm3 --replay "$out/native.jsonl"
python3 -B -m hosts.lfm3_catalog --replay "$out/paired.jsonl"
```

For live probes, use the [text pin](../../../../fixtures/embedded/gamut.json) and [media pins](pins.json). Place the GGUF files in a fixture directory. Set `GEN2_LFM3_FIXTURES` and `GEN2_MODEL_DIR` to its absolute path. The Audio loader uses an offline Hub cache because the local projector API requires vision. From that directory prepare the cache and synthetic fixtures on macOS.

```sh
hub=hub/models--LiquidAI--LFM3-Audio-2B-GGUF
rev=16545e15b5d3a32fb419bc7a35a5874eff7ff830
mkdir -p "$hub/refs" "$hub/snapshots/$rev"
printf %s "$rev" > "$hub/refs/main"
for f in *LFM3-Audio-2B-Q4_K_M.gguf; do ln -s "$PWD/$f" "$hub/snapshots/$rev/$f"; done
say -v Samantha -r 155 -o pineapple.aiff 'The secret word is pineapple.'
ffmpeg -loglevel error -i pineapple.aiff -ar 16000 -ac 1 -f f32le pineapple.f32le
ffmpeg -loglevel error -f lavfi -i color=c=red:s=384x384 -frames:v 1 red.png
```

From the repository root at source base `1c6b0fd5`, build the release test and use its printed executable path. The collector runs each case separately on macOS. The Python comparison also requires the installed Gen2 wheel and `GEN2_LIBRARY` pointing at the release FFI library.

```sh
cargo test --locked --offline --release --features resource-audit,validation,llama-prompt-lookup --test lfm3_variants --no-run
# Set BIN to the absolute executable path printed above.
cd benches
python3 -B -m hosts.lfm3 --binary "$BIN" > native.jsonl
python3 -B -m hosts.lfm3_catalog > paired.jsonl
```

To reproduce the missing output separately, run `PIO_DISABLE_META_PROMPT=1 "$BIN" --ignored --nocapture --exact lfm3_text` and repeat with `lfm3_cpu`. The test fails if there is no visible delivery.
