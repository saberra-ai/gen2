# Forecast isolation across verified loads

On the same Apple M4 Pro, the planner at `6bf30900` returned a 32.678 ms p95 first-text estimate from the Q8 KV history for a request using F16 KV. Both profiles had 30 successes and used the same Qwen weights. The original test failed on the first mismatched pair. With the same harness, the planner at `0019cc9a` returned forecasts for the six matching one-shot cases and withheld all 12 mismatches.

The [expanded test](../../../../../tests/context_reuse/variants.rs) adds complete messages and streaming. [Run one](1.jsonl) and [run two](2.jsonl) used separate processes on macOS 26.3, arm64, Rust 1.98.0, release with validation. The native revision was `8642541b255bfb5dc39cd351a178be09013a55d6`. Each configuration used a separate runtime, 29 of 29 layers on Metal, a 2,048-token context and one active session. Only the variant fingerprint differed between the three base keys.

| Loaded weights | KV precision | Matching profiles returned per run | Mismatches withheld per run |
| --- | --- | ---: | ---: |
| Qwen3 0.6B Q4_K_M | F16 | 3 | 6 |
| Same Q4_K_M artifact | Q8 | 3 | 6 |
| Q8_0 test re-encoding | F16 | 3 | 6 |

Each run trained nine profiles with 30 successful one-token requests apiece. The harness exported and imported the table before testing all 27 combinations of loaded variant, source key and context path.

- Independent requests used a newly created context or a cleared allocation. The test trained on “apple” and checked “green” after the previews. Native operations confirmed the predicted allocation.
- Prepared messages retained 75 of 75 input tokens. Each training request checked the logits position once and skipped foreground prefill. For each pair the harness checked the hint preview, explicit retained counts, observer attachment and live prediction. All nine streams per run returned “apple”, including the six with no observer.

The Q8_0 file was derived from already quantized Q4 weights. Re-encoding twice with the same tool produced identical bytes. Use this file only to test artifact identity. This experiment measures forecast eligibility. It cannot establish quality, relative speed, or latency on another device. The host remains responsible for matching external workload and device labels.

## Replay

From the repository root, run `python3 -B benches/variant_forecast.py`. The [checker](../../../../variant_forecast.py) verifies the saved profiles, native work and decision matrix without a model or GPU. A fresh capture also runs the Rust assertions against actual replies and forecast values.

## Capture

Set `PIO_TEST_MODEL` to the [pinned Qwen file](../../../../fixtures/embedded/models.json). Use the llama.cpp 9000 quantizer and a fresh temporary directory. The test pins both input digests. Keep the two model paths distinct.

```sh
set -eu
work=$(mktemp -d)
export GEN2_VARIANT_MODEL="$work/qwen-q8-test.gguf"
llama-quantize --allow-requantize "$PIO_TEST_MODEL" "$GEN2_VARIANT_MODEL" Q8_0 2
for run in 1 2; do
  GEN2_LATENCY_OUTPUT="$work/$run.jsonl" cargo test --locked --release \
    --features validation --test context_reuse -- --ignored --exact \
    variants::verified_forecast_matrix --test-threads=1
done
python3 -B - "$work" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "benches")
from variant_forecast import read, verify
for run in ("1", "2"):
    print(run, verify(read(Path(sys.argv[1]) / (run + ".jsonl"))))
PY
```

The recorded expanded test executable had SHA-256 `e95d88746f1c9ea04b6d1baebb53d11328626c49a83854a3bb677d16368ca7cf`. The temporary Q8_0 fixture had SHA-256 `93144122b012cc924d8c5e19828b6ab90ba93d4dcf172f841f4e015a5c80ffac`.
