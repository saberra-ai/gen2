# Embedded runtime implementation and qualification

This is a development snapshot from the implementation branch based on `eddff569`. The [roadmap](embedded-inference-roadmap.md) defines release criteria. A working example or a passing fixture establishes only the behavior exercised. No Gen2 1.0 performance or platform claim is qualified yet.

## What works in the local checkout

| Area | Implementation and evidence | Outstanding verification or work |
| --- | --- | --- |
| M0 | Frozen admission previews, reports, opt-in bounded history and [paired native pilots](../../benches/results/embedded/README.md). Both optimized follow-ups matched 20 out of 20 greedy retained and rebuilt replies. | Decode overhead was −0.84% on Qwen and −0.11% on Llama across 102 pairs each on a shared host. Repeat on idle devices before accepting overhead or tail latency. |
| M1 | Capability preflight, explicit full-context request schemas, raw grammars, checked terminal responses under the validation feature and tool checks. Qwen3 passed adversarial enum, empty-domain, strict Lark and validation cases. | Validate other model families, backends, structured streaming and sustained failure workloads. A syntactically valid tool proposal still needs application authorization. |
| M2 | Local GGUF catalog, explicit loads, deterministic alternatives, quality floors, context and memory checks, runtime-bound plans and single-charge reuse. [Live scoring](../../benches/results/embedded/README.md#quality-fixture) covered all nine examples per model. Each missed one holdout. | Model quality on held-out tasks, trusted catalog distribution and additional backends. Host-supplied scores and costs are assertions. |
| M3 | Bounded admission, start deadlines, foreground priority, cooperative native text prefill and optional shared GPU permit. | Cancellation during setup and prefill misses the target. Measure long-run fairness, foreground interference, host frame timing and platform support before promising limits. |
| M4 | Scoped snapshots, miss reasons, warm append receipts and [persistent histories](../../tests/session_store.rs). CPU Qwen native restore matched live continuation and refused an edited assistant history. Two concurrent forks reused 512 input tokens in total and matched cold greedy output under aligned prefill. | Long-idle resumption, device-specific copy costs and broader native parity. |
| M5 | Pressure samples with expiry, idle eviction, active model pins, checked reservations and opt-in load recovery. Qwen embeddings and BGE reranking shared one ledger and released both charges. A live race forced one authorized smaller model. A separate Qwen run recovered from a 16,384-token refusal with a 2,048-token window covering the declared input and output. The defaults refused. | Optional LZ4 disk compression passed synthetic round-trip and budget tests. Check native compression costs, additional fault categories, every allocation and cleanup path, and [72-hour qualification](../../benches/soak/README.md). Two smoke cycles returned to zero owned charges. |
| M6 | Bounded device profiles, explicit import and export, separate cancellations and failures, and opt-in two-window comparisons with ranking tests. | The [held-out launch](../../benches/results/embedded/README.md#check-a-frozen-forecast) yielded 7.23% and 9.10% median absolute percentage error for repeated decode only. Measure energy and end-to-end error on held-out prompts and devices. The DFlash2 crossover test uses historical cost inputs. The required 27B pair has not been measured here. |
| M7 | [Rust example](../embedded-runtime.md), [offline bundle](../../examples/offline_bundle/README.md), [native package checks](../../tools/package/README.md) and [C ABI](../../bindings/gen2-ffi/README.md). Debug consumers linked for iOS arm64 26.5 and Android arm64 API 28. Two [Pio and Flock runs](../../tools/hosts/qualification.md) each matched 20 of 20 replies in-process. | Physical devices, socket and pairing coverage, registry-compatible fork distribution and five [independent developer integrations](../../tools/package/README.md). |

## Measurements and limits

Reference host for exploratory runs was a shared Apple M4 Pro with 64 GB of memory. The [pilot records](../../benches/results/embedded/) identify model digests, build fingerprints, run order, load and settings. Tool-enabled greedy continuation mismatches fell from 3/20 on Qwen3 0.6B and 17/20 on Llama 3.2 3B to 0/20 on both after verifying the actual token prefix. This is a correctness check on those transcripts.

On a separate exploratory Qwen run with 20 trials, foreground p95 was 230 ms idle and 245 ms with two background peers. Cancellation p95 was approximately 175 ms during setup, 85 ms during active prefill and 20 ms during decode. These shared-host measurements are sensitive to concurrent compilation and native batch duration. They cannot establish a release percentile. The planned scheduler needs earlier cancellation points in setup and a shorter native batch under load.

The [offline example](../../examples/offline_bundle/) returned a reply from LFM2.5 1.2B on macOS with networking denied, an empty cache and no source weights after installation. Interrupting staging preserved the active version. Retry and rollback succeeded. The [embedded example](../../examples/embedded_runtime.rs) recalled a preference after process restart and returned a cancelled report on its next invocation. Histories are private application data. Protect their directory.

The stripped debug consumers measured 34,383,192 bytes on iOS and 44,476,008 bytes on Android. These are cross-link checks. Android requires the shared C++ runtime and platform dependencies. Neither binary has run on a device. The source and prebuilt native packages matched on a macOS Qwen smoke run. Nine incompatible package cases were rejected. A registry dry run with stock wrappers failed to compile against the fork API. Use a checkout with its pinned dependencies while distribution is unresolved.

## Repeat the checks

Start with the pinned submodule and approved local files. Use the smaller Qwen artifact for `PIO_TEST_MODEL` and the larger Llama artifact for `PIO_TEST_SECOND_MODEL`. Tests that need a real model are opt-in. Do not count an ignored test as a pass.

```sh
git submodule update --init -- vendor/llama-cpp-sys-2/llama.cpp
features=tokio,validation,backend-external-api
cargo test --locked --features "$features" --lib \
  --test calibration --test dflash2_public --test execution_planner \
  --test host_pressure --test kv_cache --test offline_bundle \
  --test request_capabilities --test request_schema --test selection \
  --test session_store --test validated -- --test-threads=2
cargo test --locked --features "$features" --test selection --test request_schema \
  --test execution_planner --test kv_cache --test request_capabilities \
  -- --ignored --test-threads=1
python3 -B benches/embedded_check.py
python3 -B -m unittest discover -s benches -p test_quality.py
python3 -B -m unittest discover -s benches -p test_sampled.py
python3 -B -m unittest discover -s benches/soak -p test_check.py
python3 -B -m unittest discover -s tools/package -p test_onboarding.py
```

The pilot checker accepts historical negative controls for diagnosis. Its series mode requires fresh qualifying recordings. Use the [series instructions](../../benches/results/embedded/README.md) for that gate.
