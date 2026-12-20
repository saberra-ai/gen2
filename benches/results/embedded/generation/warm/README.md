# First inference after loading a model

Prepare a cleared context if the app expects an independent text request and has an idle worker. On the shared M4 Pro this moved about 42 ms of allocation out of the caller's wait. A synthetic prefill and decode gave no consistent additional benefit across both models and runs.

## First request in a fresh process

Each cell shows the median and range in milliseconds for six launches. The model was resident before the clocks started. First text starts at `stream()` and ends at the first nonempty text delta. Completion ends at `finish()` after four tokens. Serial time adds the worker duration to completion for each request before taking the median.

| Model | Preparation | Worker | First text | Completion | Serial time |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen 3 0.6B | On demand | 0 | 60.98 (60.39–64.44) | 70.78 (70.33–80.26) | 70.78 (70.33–80.26) |
| | Empty | 41.97 (41.19–47.94) | 19.24 (18.71–25.70) | 29.78 (29.04–35.17) | 72.44 (70.53–77.34) |
| | Compute | 66.75 (64.58–73.10) | 18.46 (17.81–22.97) | 28.51 (28.24–35.56) | 95.45 (92.82–108.66) |
| Llama 3.2 3B | On demand | 0 | 124.48 (121.53–128.93) | 156.22 (152.35–169.20) | 156.22 (152.35–169.20) |
| | Empty | 43.24 (41.63–45.83) | 77.90 (75.42–83.24) | 115.33 (113.62–119.27) | 158.00 (156.31–165.10) |
| | Compute | 134.79 (125.49–173.00) | 69.42 (68.65–74.26) | 102.04 (98.98–110.89) | 236.08 (226.66–271.99) |

The threshold for recommending compute over empty preparation was a median first-text saving of at least 5 ms and greater than the range of each arm on both models. Only Llama cleared it in this run. The extra work makes serial execution slower. Keep it opt-in and measure on the destination device.

## Repeat measurement

The [second series](repeat.json) used the same six orders and verified another 36 correct responses. Median first text and range in milliseconds follow.

| Model | On demand | Empty | Compute |
| --- | ---: | ---: | ---: |
| Qwen | 62.83 (60.57–69.68) | 20.12 (18.70–27.83) | 19.28 (18.21–30.97) |
| Llama | 120.39 (116.02–121.98) | 81.11 (71.99–82.70) | 72.95 (70.07–84.85) |

Llama's median gain over empty preparation was 8.48 ms in the first series and 8.16 ms in the repeat. The second difference was smaller than the variation in either arm. Qwen's gain stayed under 1 ms. Use empty preparation by default when the host has opted into preparation.

## Where the time went

The [native measurements](runs.json) put on-demand context creation at 41.85 ms on Qwen and 43.43 ms on Llama. Both prepared paths acquired an existing context. On Llama the synthetic work reduced median prefill submission from 2.86 to 1.39 ms. The four sampling calls, including waits for GPU results, took 109.49 ms with empty preparation and 97.68 ms after synthetic work. There was no separate final prefill wait. These clocks cannot isolate shader compilation, GPU execution or sampling of the first token alone.

The [release test](../../../../../tests/context_reuse/prepare.rs) used the pinned Q4_K_M weights, Metal offload, 4,096 tokens of context, one slot, a 4,096 MiB resident budget, greedy sampling, reasoning off and `FirstText`. The synthetic path submitted 64 copies of token zero and one decode before clearing KV. Each actual request processed its entire prompt in one batch, 38 tokens for Qwen and 61 for Llama. All 36 launches returned exactly `apple apple apple apple` with cold KV, four sampling calls, three decode calls and one report. The test checked context creation or acquisition, reset and slot release.

The [runner](../../../../prepare_inference.py) tried all six orders of the three paths and reversed model order each round. Normal driver caching stayed enabled. Other endurance tests shared the machine. The results cover one short prompt after loading. They leave cold device startup, long replies and sustained throughput unqualified.

## Replay or collect

From the repository root, replay the capture with Python 3.10 or later.

```sh
python3 benches/prepare_inference.py benches/results/embedded/generation/warm/runs.json
python3 benches/prepare_inference.py benches/results/embedded/generation/warm/repeat.json
```

To collect, set `PIO_TEST_MODEL` and `PIO_TEST_SECOND_MODEL` to the [pinned Qwen and Llama files](../../../../fixtures/embedded/models.json) respectively. Use the executable printed by Cargo for `TEST_BINARY` and a new output path.

```sh
cargo test --release --locked --features resource-audit --test context_reuse --no-run
python3 benches/prepare_inference.py /tmp/gen2-warm.json --record "$TEST_BINARY"
```
