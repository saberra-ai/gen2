# Gen2 priorities after the 1.0 API

For the current scope and ratings, use the [engineering matrix](engineering-matrix.md). This page records the earlier pass.

The [implementation plan](embedded-inference-roadmap.md) puts the execution
planner in charge of model selection, admission and scheduling. This pass
covers the work estimated at **difficulty 5/10 or below** against
`1a15f11a`. Impact estimates how much a change helps an application ship or
run local AI. Difficulty estimates implementation and verification effort.
Both use a ten-point scale. A 5 means one bounded change with tests on
existing backends. A 6 or higher involves new behavior across components,
new platform support or sustained qualification.

## Implemented and checked locally

| Work | Impact | Difficulty | Evidence or remaining limit |
| --- | ---: | ---: | --- |
| Trace first launch and resident turns separately | 10 | 3 | [Native phase trace](../startup-tracing.md) covers backend init, weights, projector, context, text and media prefill. |
| Skip unused startup work | 6 | 2 | Explicit CPU placement skips GPU discovery for reporting. CPU and Metal placement were checked separately. |
| Persist approved GGUF metadata across launches | 9 | 5 | [CatalogIndex](../embedded-runtime.md#index-an-approved-local-catalog) checks the index at open and the selected file before admission. The eager path remains available. |
| Use the same indexed catalog from C, Python and Node | 8 | 3 | [Installer and ABI probe](../../bindings/gen2-ffi/README.md#index-an-installed-catalog) compare selection, reject malformed input and stream a reply. |
| Version native artifacts and check offline Rust onboarding | 9 | 4 | [Distribution guide](../../tools/package/README.md) covers Apple silicon static libraries, checksums and matching toolchains. Source and prebuilt consumers both generated text. |
| Package a relocatable C and C++ SDK | 8 | 4 | C11 and C++17 consumers run after moving the SDK. |
| Install Python without a native build | 8 | 4 | [Platform wheel](../../bindings/gen2-python/README.md) installed offline in a clean environment. |
| Install Node without a native build | 8 | 4 | [Platform tarball](../../bindings/gen2-node/README.md) installed offline with scripts disabled. |
| Exercise compatibility in CI | 8 | 4 | [Workflow](../../.github/workflows/ci.yml) adds Ubuntu and macOS packaging checks. Local execution covered Apple silicon. Hosted CI is pending. |
| Give the existing performance probes one entry point | 8 | 4 | [Six suites](../../benches/README.md) ran locally. The smoke soak covers two cycles. |
| Repeat LFM3 cold, resident and raw-engine comparisons | 9 | 3 | Six workload traces and text throughput ran on an M4 Pro. These measure runtime behavior. Model quality is outside this comparison. |

## Next work above the cutoff

| Work | Impact | Difficulty | First acceptance check |
| --- | ---: | ---: | --- |
| Break down and reduce the first Metal context creation spike | 10 | 6 | Attribute time inside context creation across fresh processes. Reproduce tails with fixed model, context, device state and build. |
| Reuse compatible Metal pipelines across launches | 9 | 8 | Invalidate on a driver, kernel or device change. Compare uncached and cached first visible text. |
| Overlap independent native initialization work | 8 | 6 | Reduce cold wall time with no added peak budget violations, leaks or lost cancellation. |
| Unify memory reservations, measured residency and reclamation | 10 | 8 | Force simultaneous loads, cancellation and eviction under a hard budget. Reconcile every release. |
| Calibrate the execution planner on device | 10 | 9 | Use held-out traces to compare cold and resident choices. Reject stale evidence and bound calibration cost. |
| Adapt prefill and scheduling under host pressure | 9 | 7 | Keep foreground cancellation and tail latency within budget while background work progresses. |
| Predict when to prepare a context or prefix | 8 | 7 | Count useful hits, wasted work, extra memory and power on held-out traces. |
| Choose speculative decoding automatically | 8 | 8 | Include draft residency, switching cost, expected reply length, correctness and thermal state. |
| Qualify production reliability | 9 | 6 | Complete the 72-hour run and fault matrix. Audit owners, allocations, refusals and recovery. |
| Verify ten-minute onboarding with independent developers | 8 | 6 | Run the [timed trial](../../tools/package/README.md) with an existing app, including model acquisition. |
| Ship supported Swift and Kotlin integrations | 8 | 7 | Move from mobile examples to versioned packages with physical-device lifecycle and memory tests. |
| Choose among multiple local backends | 9 | 9 | Preserve capability constraints and explain fallback under equivalent workloads. |
| Share execution across active sessions | 8 | 9 | Compare batching against isolated decoding for latency, fairness, memory and cancellation. |

## Read the measurements

- A fresh process can still hit the OS file cache. Report process launch,
  catalog preview, selected-file verification, context creation, first visible
  text and completion separately. The native phase trace has nested timers.
- In one traced LFM3 1.7B Q4_K_M Metal text run, first visible text took
  6.43 s and context creation accounted for 6.01 s. The resident request
  reached visible text in 78 ms. A separate untraced CLI launch took 1.33 s.
  These runs used different probes. The slow run identifies where to look
  next. It does not establish a typical launch time or a cause inside Metal.
- A five-sample LFM3 decode comparison measured 137.3 tokens/s in Gen2 and
  136.6 in the pinned llama.cpp reference (`7b923e60`). The closing reference
  measured 135.8. Other processes were active. Use this as a functional
  check and repeat under controlled load before certifying the 3% target.
- The index probe alternated five pairs of fresh handles with LFM3 1.7B,
  Qwen3.5 0.8B, MiniCPM5 1B and Granite 4.0 350M, all Q4_K_M. Median open
  plus EXPLAIN measured 1,151 ms eager and 0.19 ms indexed. Both selected
  LFM3 using fixed fixture scores. A separate indexed load took 699 ms.
  Index creation, model loading and generation are outside the preview timer.
  A single approved file still needs a full first-use check.
