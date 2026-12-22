# Engineering matrix through difficulty 8

This tracks the 188 qualifying items in the 207-item matrix based on `1a15f11a`. The original IDs, impact, difficulty and priority are preserved. The 19 items rated 9 or 10 are outside this pass. Existing runtime behavior counts toward coverage.

**175 working** · **4 partial** · **0 open** · **8 external** · **1 held**

Working means the described path is available within the stated scope. Partial rows identify remaining implementation or measurement. Open rows need a new capability. External rows need another target or production environment. Publication is on hold. Each status describes feature coverage. Release qualification has separate gates.

## Reading the evidence

See [device and integration evidence](matrix-verification.md) and [native decoding and scheduling results](native-draft-and-scheduling.md) for the follow-up to the 58 partial and two open items.

- Treat cold start and warm turns separately. The CLI matrix uses fresh processes with a potentially warm filesystem. Strict Metal archive hits prove reuse. Source-only builds can still encounter first-use shader compilation.
- The local Apple silicon checks include installed clients, LFM3 Omni media, a standalone desktop app and 100 sequential village turns. They do not establish simultaneous capacity, sustained performance or results on small-memory machines.
- The three-day soak is a workflow with a dedicated runner requirement. A short smoke test cannot establish leak-free operation for 72 hours.
- The execution planner owns eligibility and choice. A saved explanation cannot authorize a load. A fresh admission must still check identity, resources and host restrictions.

## 1. Cold start and initialization

[Startup tracing](../startup-tracing.md), [Metal preparation](../metal-startup.md) and [prewarm tests](../../tests/model_prewarm.rs)

| ID | Improvement | Impact | Difficulty | Priority | State | Evidence or remaining work |
| ---: | --- | ---: | ---: | --- | --- | --- |
| 1 | Diagnose and eliminate Metal cold-start spikes | 10 | 8 | P0 | Working | Traced an 11.32 s source compile. Eligible Apple silicon release builds now avoid that path automatically. All 30 automatic launches used compiled shaders. Source fallback retains the risk. |
| 2 | End-to-end startup tracing | 10 | 4 | P0 | Working | Startup spans separate process, load, native setup and delivery. |
| 3 | Persistent verified model catalog | 10 | 5 | P0 | Working | CatalogIndex rechecks the winning artifact before loading. |
| 4 | Persistent GGUF metadata cache | 9 | 3 | P0 | Working | Index persists GGUF header data with the artifact identity. |
| 5 | Lazy subsystem initialization | 8 | 3 | P0 | Working | Install the native logger on first backend use. CPU-only placement skips Metal discovery. |
| 6 | Parallel independent initialization | 8 | 5 | P0 | Working | Optional Darwin read-ahead runs asynchronously during backend startup. Independent loads can also overlap. |
| 7 | Persistent Metal pipeline caching | 10 | 8 | P0 | Working | Opt-in Metal archive with strict replay and fallback. |
| 8 | Optimize memory mapping and page access | 9 | 7 | P1 | Working | Compare mapped-layer hints and bounded header read-ahead with the ordinary path in tune.py. Hints stay opt-in. |
| 9 | Eliminate unnecessary model file reads | 9 | 4 | P0 | Working | Indexed losers avoid repeat reads. The winner still needs verification. |
| 10 | Automatic native context pooling | 9 | 6 | P1 | Working | Opt-in one-shot context reuse with bounded ownership. |
| 11 | Background model prewarming | 9 | 5 | P1 | Working | ModelPrewarm lets a foreground request join a load. |
| 12 | Installation-time device preparation | 8 | 6 | P1 | Working | prepare_metal.sh captures a local workload and checks replay. |
| 13 | Persistent backend initialization artifacts | 8 | 8 | P2 | Working | Metal archives are keyed by device, OS and build. |
| 14 | Selective weight prefetching | 7 | 8 | P2 | Working | GEN2_PREFETCH_LAYERS limits mapped tensor hints by block. |

## 2. Raw inference performance

[Parity probes](../../benches/README.md) and [hardware defaults](../../src/planner/llama_profile.rs)

| ID | Improvement | Impact | Difficulty | Priority | State | Evidence or remaining work |
| ---: | --- | ---: | ---: | --- | --- | --- |
| 15 | Automated matched llama.cpp parity testing | 10 | 4 | P0 | Working | Parity suite matches llama.cpp configurations and reports results. |
| 16 | Remove unnecessary token-path allocations | 8 | 4 | P0 | Working | Stack token pieces and borrowed buffers cover common output. |
| 17 | Reduce token delivery and synchronization overhead | 8 | 5 | P1 | Working | Batched delivery and direct text paths reduce handoffs. |
| 18 | Adaptive prefill batch sizing | 10 | 7 | P0 | Working | Prefill windows adjust work to measured time and host pressure. |
| 19 | Automatic CPU thread selection | 8 | 5 | P1 | Working | llama_settings fills unset CPU thread counts. |
| 20 | Automatic GPU layer optimization | 9 | 6 | P1 | Working | The device sweep selects GPU placement by observed cold p95 and emits a runnable catalog. |
| 21 | Automatic flash attention selection | 8 | 4 | P1 | Working | Native attention selection respects explicit settings. |
| 22 | Sampling fast paths | 7 | 5 | P1 | Working | Direct greedy feature retains ordinary sampling fallback. |
| 23 | Tokenization and template caching | 8 | 4 | P1 | Working | Per-bundle templates and bounded token rows share repeated prompts. Token retention requires explicit opt-in. |
| 24 | Zero-copy internal buffer handling | 8 | 7 | P2 | Working | Initial prefill shares token storage. Streaming-only PCM transfers ownership without a second collected copy. FFI encoding still copies. |
| 25 | Native graph reuse optimization | 9 | 8 | P1 | Working | Native graph reuse checked with repeated decoding. |
| 26 | Backend-specific execution profiles | 9 | 6 | P1 | Working | Initial CPU, Metal and dedicated GPU profiles preserve overrides. |

## 3. Execution planner intelligence

[Profile implementation](../../src/planner/profile.rs), [selection tests](../../tests/selection.rs) and [CLI](../operations.md)

| ID | Improvement | Impact | Difficulty | Priority | State | Evidence or remaining work |
| ---: | --- | ---: | ---: | --- | --- | --- |
| 30 | Unified execution cost model | 10 | 7 | P0 | Working | LocalRouter ranks cold and resident variants by setup, first visible text, decode and comparable energy. |
| 31 | Continuous device-specific calibration | 10 | 8 | P1 | Working | Routed replies update separate power and residency estimates automatically within the device process. |
| 32 | Persistent hardware performance profiles | 10 | 5 | P0 | Working | Checksummed bounded device profiles with writer exclusion. |
| 33 | Automatic expected response length prediction | 9 | 6 | P1 | Working | Verified samples feed a response length estimate by workload. |
| 34 | Automatic backend selection | 10 | 8 | P1 | Working | Cold choices ran in both directions on Qwen3 GGUF and MLX. The runtime rechecks admission before loading. |
| 35 | Automatic quantization selection | 9 | 6 | P1 | Working | Choose among approved quantized variants under resource and quality constraints. |
| 36 | Cold versus resident execution cost comparison | 10 | 5 | P0 | Working | Separate cold and resident costs inform ranking. |
| 37 | Model switching cost prediction | 9 | 5 | P1 | Working | Track measured setup by previous and next variant, falling back to the destination estimate. |
| 38 | Confidence-aware execution estimates | 9 | 6 | P1 | Working | Forecasts report confidence and reject insufficient evidence. |
| 39 | Automatic workload classification | 8 | 6 | P1 | Working | classify uses declared requirements and preserves explicit tasks. |
| 40 | Deadline-aware execution planning | 10 | 7 | P1 | Working | Deadline estimates and admission include expected completion. |
| 42 | Automatic performance regression detection | 9 | 5 | P1 | Working | Compare matched device reports and fail on a configured regression. |
| 43 | Calibration invalidation on driver and model changes | 9 | 4 | P0 | Working | Profile includes host driver tag and calibration uses artifact identity. |
| 44 | Planner decision replay and simulation | 8 | 5 | P1 | Working | Versioned route snapshots rerank with changed memory, power, eligibility and length without loading. |
| 45 | Counterfactual execution explanations | 8 | 6 | P2 | Working | Compare memory and context independently or together and replay the selection change. |
| 47 | Hardware-specific optimization recommendations | 8 | 4 | P2 | Working | The tuner reports the hardware, model and library fingerprints alongside measured settings. |

## 4. Speculative decoding and generation acceleration

[Draft selection](../../tests/draft_selection.rs), [DFlash2 execution](../../src/backend/llama/dflash2.rs) and [lookup](../../tests/prompt_lookup.rs)

| ID | Improvement | Impact | Difficulty | Priority | State | Evidence or remaining work |
| ---: | --- | ---: | ---: | --- | --- | --- |
| 48 | Automatic ordinary versus speculative selection | 10 | 6 | P1 | Working | Compare qualified ordinary and DFlash2 pairs before dispatch. |
| 49 | Dynamic DFlash2 break-even calculation | 9 | 5 | P1 | Working | Measured startup and decode rates determine break-even by length. |
| 50 | Adaptive draft token count | 9 | 7 | P1 | Working | Standard draft proposals dropped from 27 to 11 under forced losses. Subsequent probes resumed. |
| 51 | Runtime speculation acceptance monitoring | 9 | 5 | P1 | Working | Draft statistics record verified and accepted work. |
| 52 | Automatic speculation fallback | 9 | 6 | P1 | Working | Fallback preserves ordinary continuation at safe boundaries. |
| 53 | Automatic prompt lookup decoding selection | 9 | 5 | P1 | Working | Prompt lookup has an opt-in measured selection policy. |
| 54 | Draft model residency management | 8 | 6 | P1 | Working | Idle external drafts release and reload independently. Active sessions prevent release. The charge stays reserved. |
| 55 | Standard draft-model speculative decoding | 9 | 8 | P2 | Working | Qwen3 4B with an external 0.6B draft matched greedy target text at four output limits. |
| 56 | Native multi-token prediction support | 9 | 8 | P2 | Working | A trained Qwen3.5 MTP head matched greedy target text at four output limits. |

## 5. Memory and resource management

[Admission](../../src/api/runtime/admission.rs), [load reservations](../../src/api/runtime/loading.rs) and [KV tests](../../tests/kv_cache.rs)

| ID | Improvement | Impact | Difficulty | Priority | State | Evidence or remaining work |
| ---: | --- | ---: | ---: | --- | --- | --- |
| 59 | Unified resource ledger across all modalities | 10 | 7 | P0 | Working | The ledger covers loading, resident weights, KV, utility work, speech, decision and diarization. |
| 60 | Atomic memory reservations before allocation | 10 | 6 | P0 | Working | Host and worker reservations charge before allocation and reject excess or overflow. Native usage is estimated. |
| 61 | Remove global admission lock around native work | 10 | 7 | P0 | Working | Teardown retains its charge while unrelated loads proceed. Blocked native copies also release admission. |
| 62 | Concurrent model load deduplication without global blocking | 9 | 6 | P0 | Working | Matching text loads and image restores join per-key work. |
| 63 | Improve memory estimation accuracy | 10 | 6 | P0 | Working | Five runs per model and KV configuration compared estimated charges to measured peaks on two models. |
| 64 | Real-time process and device memory accounting | 9 | 6 | P1 | Working | Runtime metrics report RSS, footprint, heap and Metal samples on Apple devices. Missing values stay unknown. |
| 65 | Cost-based model eviction | 9 | 6 | P1 | Working | Optional measured reload cost per MiB with LRU default. |
| 66 | Automatic KV cache quantization | 10 | 7 | P1 | Working | Approved Q8 wins under a tighter budget. Unreviewed windows and pinned F16 refuse. 160 checks passed. |
| 67 | Dynamic KV cache allocation | 9 | 8 | P1 | Working | Opt-in one-shot text contexts allocated 512 through 4096 native tokens. Admission reserves the ceiling. |
| 68 | Memory fragmentation reduction | 8 | 8 | P2 | Working | Large snapshot storage avoids heap churn. Five isolated 17–32 MiB churn runs grew the heap by under 1 MiB. |
| 69 | Memory pressure event integration | 10 | 5 | P0 | Working | Device monitor samples macOS and process pressure every two seconds. |
| 70 | Automatic cache shrinking under pressure | 9 | 6 | P1 | Working | Pressure releases eligible idle caches. Hosts can also trim hot histories. |
| 71 | Memory-mapped persistent KV cache | 9 | 8 | P2 | Working | Unix opt-in mapped snapshots require immutable published files. |
| 74 | Automatic model downshifting under resource pressure | 10 | 7 | P1 | Working | Degradation policy can move to a smaller approved candidate. |

## 6. Sessions, context and perceived latency

[Session residency](../session-residency.md), [persistent histories](../../tests/session_store.rs) and [prompt hints](../../tests/prompt_hint.rs)

| ID | Improvement | Impact | Difficulty | Priority | State | Evidence or remaining work |
| ---: | --- | ---: | ---: | --- | --- | --- |
| 75 | Automatic prefix reuse planning | 10 | 6 | P1 | Working | Prompt planning checks compatible verified prefixes. |
| 76 | Predictive conversation prewarming | 10 | 6 | P1 | Working | SessionStore learns repeated transitions in a bounded table. Prewarming respects epochs and priority. |
| 77 | Incremental prompt preparation while typing | 10 | 7 | P1 | Working | Replaceable prompt preparations accept incremental edits. |
| 78 | Revocable background inference hints | 9 | 5 | P1 | Working | Dropping background jobs requests cancellation. |
| 79 | Persistent session restoration optimization | 9 | 6 | P1 | Working | Checked RAM histories and prepared disk restores avoid full replay. |
| 80 | Automatic session residency management | 10 | 7 | P1 | Working | Bounded hot histories and separate active context limits. |
| 81 | Shared system prompt KV cache | 10 | 8 | P1 | Working | Verified shared prompt prefixes support system instructions. |
| 82 | Copy-on-write conversation forks | 9 | 8 | P2 | Working | Forked histories share storage until mutation. |
| 83 | Efficient management of 500+ logical sessions | 9 | 6 | P1 | Working | Restart test exercises 500 logical histories with bounded residency. |
| 84 | Automatic cache reuse versus recomputation decisions | 9 | 6 | P1 | Working | Resume plans weigh restore costs against replay. |
| 85 | Priority-based session eviction | 9 | 5 | P1 | Working | Hot histories use host priority and recency. |
| 86 | Application-controlled context compaction policies | 8 | 6 | P2 | Working | compact_recent preserves tool rounds and retains the event log. |
| 87 | Hierarchical RAM and disk session caching | 9 | 8 | P2 | Working | SessionStore provides bounded RAM over durable histories. |

## 7. Scheduling and concurrency

[Host pressure](../../tests/host_pressure.rs), [fairness](../../tests/fairness.rs) and [utilities](../../tests/utility_scheduling.rs)

| ID | Improvement | Impact | Difficulty | Priority | State | Evidence or remaining work |
| ---: | --- | ---: | ---: | --- | --- | --- |
| 89 | Single-pass scheduler optimization | 8 | 4 | P0 | Working | Controller scheduler handles ready work and priority in one scan. |
| 90 | Dynamic scheduling based on host contention | 10 | 7 | P1 | Working | Host contention defers opportunistic work. |
| 91 | Adaptive native execution time slices | 10 | 7 | P1 | Working | Measured interruptible prefill adapted its batch size from 4 to 2 to 1 and back on Metal. |
| 93 | Faster native cancellation boundaries | 10 | 8 | P0 | Working | Twenty trials per phase and policy measured cancellation through slot release. Native calls limit latency. |
| 94 | Explicit pause and resume of generation | 9 | 7 | P1 | Working | PriorityHandle pauses and resumes one turn. Peer progress, queue expiry and cancellation remain independent. |
| 95 | Background inference throttling | 9 | 5 | P1 | Working | Host and sampled pressure can suspend background work. |
| 96 | Fair scheduling across multiple models | 9 | 7 | P1 | Working | Twenty Qwen3 and Llama 3.2 foreground and background pairs passed with peer progress. |
| 97 | Concurrent utility and inference arbitration | 9 | 7 | P1 | Working | Utilities and generation coordinate permits and scheduling. |
| 98 | Host-provided execution time budgets | 10 | 6 | P1 | Working | Host signals expose execution windows and contention. |
| 99 | Deadline-aware admission and queueing | 9 | 6 | P1 | Working | Queue and admission distinguish expired work. |
| 100 | Lock contention and queue overhead reduction | 8 | 6 | P1 | Working | Blocked native operations allow unrelated admissions. Mixed retrieval probes count contended permits. |

## 8. Battery, power and thermal management

[Device sampling](../../src/api/runtime/host/device.rs) and [operating policy](../operations.md)

| ID | Improvement | Impact | Difficulty | Priority | State | Evidence or remaining work |
| ---: | --- | ---: | ---: | --- | --- | --- |
| 102 | Automatic macOS thermal state integration | 9 | 3 | P0 | Working | macOS thermal samples feed host policy. |
| 103 | Automatic battery and low-power mode detection | 9 | 3 | P0 | Working | macOS power source and low-power mode participate in policy. |
| 104 | Energy-aware execution profiles | 9 | 6 | P1 | Working | Saving mode compares measured energy for matched lengths. Timing handles incomplete energy data. |
| 105 | Automatic background work suspension | 9 | 4 | P1 | Working | Severe signals suppress opportunistic work until recovery. |
| 106 | Energy per generated token measurement | 8 | 6 | P1 | Working | Darwin process counters measure generation energy per completion token. Concurrent host work is included. |
| 107 | Dynamic thread and batch scaling under thermal pressure | 9 | 6 | P1 | Working | Responsive CPU prefill caps threads and batches on serious heat and restores thread settings. |
| 108 | Mobile thermal and power management | 10 | 7 | P2 | Working | Android device thermal and saver observations plus injected restrictive signals passed. iOS field runs tracked separately. |
| 109 | Sustained inference thermal optimization | 9 | 8 | P2 | Partial | Three minutes of real generation at Fair completed. Sustained heat and real recovery remain unmeasured. |
| 110 | Energy-aware backend switching | 8 | 8 | P2 | Working | Resident selection ranks supplied whole-turn energy costs in saving mode. |

## 9. Model management and portability

[Model store](../../tools/gen2_cli/models.py) and [offline bundles](../../examples/offline_bundle/README.md)

| ID | Improvement | Impact | Difficulty | Priority | State | Evidence or remaining work |
| ---: | --- | ---: | ---: | --- | --- | --- |
| 111 | Unified model metadata representation | 10 | 6 | P0 | Working | ModelDescriptor presents catalog and GGUF metadata alongside the same fields on loaded bundles. Placement stays distinct. |
| 112 | Versioned offline model manifests | 9 | 4 | P0 | Working | Versioned local approvals bind size, digest and license. |
| 113 | Automatic installed-model discovery | 9 | 4 | P1 | Working | Discovery lists local files separately from approval. |
| 114 | Stable model capability negotiation | 10 | 5 | P1 | Working | Request capabilities filter candidates before load. |
| 115 | Automatic hardware compatibility checks | 10 | 5 | P0 | Working | Fit and native eligibility checks run before execution. |
| 116 | Model installation and update lifecycle | 9 | 6 | P1 | Working | Install, list, verify, replace and roll back local models. |
| 117 | Resumable verified model downloads | 8 | 5 | P1 | Working | Explicit HTTPS range resume with final digest verification. Transport tested with fixtures. |
| 118 | Portable model bundles | 9 | 5 | P1 | Working | Offline bundle example assembles and checks approved local artifacts. |
| 119 | Model licensing and redistribution metadata | 8 | 3 | P1 | Working | Host supplies license metadata and decides redistribution rights. |
| 120 | Automatic selection among approved model families | 10 | 6 | P1 | Working | Rank approved task candidates across model families. |
| 121 | Model hot swapping between independent requests | 9 | 7 | P2 | Working | Independent requests can choose different resident models. |
| 122 | Atomic model updates and rollback | 9 | 6 | P1 | Working | Atomic activation retains the previous verified digest for rollback. |
| 123 | Hardware-specific recommended model configurations | 9 | 5 | P1 | Working | Seven launches per placement on M4 Pro selected a device-specific catalog. Verify again when the binary changes. |

## 10. Backend architecture and hardware acceleration

[Compatibility evidence](../site/compatibility.md) and [mobile builds](../../examples/embedded-mobile/README.md)

| ID | Improvement | Impact | Difficulty | Priority | State | Evidence or remaining work |
| ---: | --- | ---: | ---: | --- | --- | --- |
| 124 | Unified backend planning interface | 10 | 8 | P1 | Working | Cold planning uses one contract for registered local backends. Admission and native verification stay backend-specific. |
| 126 | MLX versus llama.cpp automatic comparison | 9 | 7 | P2 | Working | Matched Qwen3 benchmark selects between loaded MLX and llama.cpp handles. |
| 127 | Linux CPU qualification | 10 | 5 | P0 | External | Run native Linux CPU suite. |
| 128 | CUDA qualification and optimization | 10 | 7 | P1 | External | Run on a CUDA host and tune against measured baselines. |
| 129 | Windows x64 qualification | 10 | 6 | P1 | External | Run on native Windows x64. |
| 130 | Vulkan acceleration qualification | 9 | 8 | P2 | External | Qualify Vulkan driver and model combinations. |
| 131 | AMD ROCm qualification | 8 | 8 | P2 | External | Confirm ROCm build support and qualify on AMD hardware. |
| 134 | iOS native execution qualification | 10 | 8 | P1 | External | Cross-link evidence needs physical iOS runs. |
| 135 | Android native execution qualification | 10 | 8 | P1 | Working | Android 16 arm64 device ran the packaged Kotlin/JNA code and streamed eight SmolLM2 events. |
| 136 | Stable third-party backend extension contract | 9 | 8 | P2 | Working | Versioned Rust plugin contract rejects invalid registration, name and version. Downstream tests pass with and without built-ins. |

## 11. Reliability, correctness and diagnostics

[Resource audit](../../tests/resource_audit.rs), [ABI checks](../../tools/qualification/abi.py) and [schema tests](../../tests/request_schema.rs)

| ID | Improvement | Impact | Difficulty | Priority | State | Evidence or remaining work |
| ---: | --- | ---: | ---: | --- | --- | --- |
| 138 | Automated 72-hour soak testing | 10 | 4 | P0 | Working | Scheduled three-day runner is opt-in. Full soak result pending. |
| 139 | Automated memory leak detection | 10 | 5 | P0 | Working | Heap trend checks caught injected growth. Six-cycle smoke balanced owners. The 72-hour qualification remains separate. |
| 140 | Native resource lifetime auditing | 10 | 6 | P0 | Working | Resource audit tracks native ownership and release. |
| 141 | Comprehensive failure injection | 10 | 6 | P0 | Working | Three concurrent fault cases over eight barriers checked teardown, cancellation, corrupt files and recovery. |
| 142 | Concurrency race and deadlock testing | 10 | 7 | P0 | Working | Bounded race probes exercise overlapping native work and faults with timeouts and ownership checks. |
| 143 | Automatic backend failure recovery | 10 | 7 | P1 | Working | Recoverable cold load failure releases admission and selects a compatible approved alternative. Process crashes need isolation. |
| 144 | Corrupted cache detection and recovery | 9 | 4 | P0 | Working | Checksums and artifact revalidation reject damaged state. |
| 145 | Session persistence crash consistency | 10 | 6 | P1 | Working | Child exits at synced staging and after rename preserved readable history and allowed subsequent saves. |
| 146 | Strict structured output conformance suite | 10 | 5 | P1 | Working | Schema and validated stream tests exercise strict conformance and rejection. |
| 147 | Stable diagnostic export format | 9 | 4 | P1 | Working | Versioned CLI exports support offline inspection. |
| 148 | Unified runtime metrics | 9 | 5 | P0 | Working | Runtime metrics combine versioned admission, host, device and process observations without logging content. |
| 149 | Standalone execution plan inspector | 9 | 5 | P1 | Working | gen2 plan and replay inspect decisions without generation. |
| 150 | Cross-version ABI compatibility automation | 10 | 4 | P0 | Working | Historical C and C++ consumers link against the current ABI. |
| 151 | Deterministic execution regression suite | 10 | 6 | P1 | Working | Deterministic fixtures and greedy comparisons cover supported paths. |
| 153 | Automated dependency upgrade qualification | 9 | 5 | P0 | Working | Scheduled compatible dependency refresh tests both profiles and historical ABI clients in isolation. |

## 12. Developer experience and distribution

[Installation](../operations.md), [packages](../../tools/package/README.md) and [handbook](../site/index.md)

| ID | Improvement | Impact | Difficulty | Priority | State | Evidence or remaining work |
| ---: | --- | ---: | ---: | --- | --- | --- |
| 154 | Publish Gen2 to crates.io | 10 | 4 | P0 | Held | Prepare the three Rust packages. Public release requires a separate decision. |
| 155 | Precompiled native binary distribution | 10 | 6 | P0 | Working | Apple silicon SDK, native archive, wheel and Node package. |
| 156 | Single-command installation | 10 | 5 | P0 | Working | Checkout installer builds or takes an extracted local SDK. |
| 157 | Ten-minute integration experience | 10 | 4 | P0 | Partial | Two independent agent trials finished within one minute. Timed first integrations by human developers remain outstanding. |
| 158 | Simplified default model loading | 9 | 3 | P0 | Working | Load one local path or an approved candidate catalog. |
| 159 | Human-readable execution plan explanations | 9 | 4 | P1 | Working | CLI renders candidate fit, selection and refusals. |
| 160 | Interactive runtime diagnostic CLI | 9 | 5 | P1 | Working | Interactive shell exposes plans, loads, responses and metrics. |
| 161 | Unified benchmark CLI | 10 | 5 | P0 | Working | One checkout command dispatches six benchmark suites. |
| 162 | Automatic hardware diagnostics | 9 | 4 | P1 | Working | doctor reports OS, CPU, memory where available and ABI. |
| 163 | Actionable error messages with recovery suggestions | 9 | 3 | P0 | Working | CLI maps failure kinds to specific recovery suggestions. |
| 164 | Comprehensive examples repository | 9 | 4 | P1 | Working | Example index links runnable Rust and native applications. |
| 165 | Dedicated documentation website | 9 | 4 | P1 | Working | Offline, searchable static site and ZIP builder. No deployment. |
| 166 | Public API stability and compatibility policy | 10 | 3 | P0 | Working | Published-in-tree compatibility policy and migration guidance. |
| 167 | Binary size reduction | 8 | 7 | P1 | Working | Stripped local-only debug host measured 40.55 MB versus 61.88 MB with default features. |
| 168 | Compile-time reduction | 9 | 6 | P1 | Working | Prebuilt archive skips native compilation. See the [host measurements](../operations.md#compare-host-builds). |
| 169 | Minimal inference-only feature profile | 9 | 5 | P0 | Working | inference-only supports an explicit minimal dependency set. |
| 170 | Fully offline installation bundles | 9 | 5 | P1 | Working | SDK and offline bundles support local installation. |

## 13. Language and framework ecosystem

[Bindings](../../bindings/README.md) and [parity runner](../../tools/bindings/parity.py)

| ID | Improvement | Impact | Difficulty | Priority | State | Evidence or remaining work |
| ---: | --- | ---: | ---: | --- | --- | --- |
| 171 | Production Python wheels | 10 | 5 | P0 | Working | Installed and ran the wheel offline on macOS arm64 and Linux arm64 and x86-64. Intel Mac qualification pending. |
| 172 | Production Node native packages | 10 | 5 | P0 | Working | Installed and ran the npm package offline on macOS arm64 and Linux arm64 and x86-64. Intel Mac qualification pending. |
| 173 | Idiomatic C++ wrapper | 9 | 4 | P1 | Working | C++17 RAII wrapper and CMake consumer. |
| 174 | Native Swift package | 10 | 6 | P1 | Working | Swift package and executable consumer. |
| 175 | Native Kotlin/Android package | 10 | 7 | P1 | Working | Physical arm64 device ran a compact CPU AAR through DEX and JNA. The plan charged 350 MiB. |
| 176 | .NET and C# bindings | 9 | 5 | P1 | Working | .NET Standard library and .NET 8 consumer. |
| 177 | Go bindings | 8 | 5 | P2 | Working | Go module with cgo consumer. |
| 178 | Dart and Flutter bindings | 8 | 6 | P2 | Working | Standalone Dart inference and a debug Flutter Android APK build passed. Device execution of the APK remains unverified. |
| 179 | Godot extension | 8 | 5 | P2 | Working | Godot .NET node with asynchronous signals and runnable sample. |
| 180 | Unity integration | 9 | 6 | P2 | Partial | Packaged C# ran inference. Unity Editor and player checks need an installed engine. |
| 181 | Unreal Engine integration | 8 | 7 | P2 | Partial | Packaged C++ ran inference. Unreal BuildPlugin still needs an installed engine. |
| 182 | Shared binding generation infrastructure | 9 | 7 | P1 | Working | Generated declarations and drift checks for Kotlin, C# and Dart. |
| 183 | Cross-language feature parity | 10 | 7 | P1 | Working | Six clients matched text, image, ASR and 26,880 speech samples, including host signals and preparation. |
| 184 | Multimodal bindings over the C ABI | 10 | 7 | P1 | Working | Projector open and media turns available through C and Python. |

## 14. Multimodal inference

[Media tests](../../bindings/gen2-python/tests/test_media.py) and [Omni tests](../../tests/lfm3_omni_live.rs)

| ID | Improvement | Impact | Difficulty | Priority | State | Evidence or remaining work |
| ---: | --- | ---: | ---: | --- | --- | --- |
| 185 | Unified multimodal resource planning | 10 | 7 | P1 | Working | Projector charges, worker reservations and concurrent utility plans use shared headroom and limits. |
| 186 | Streaming speech synthesis latency reduction | 9 | 7 | P1 | Working | Optional idle preparation reduced first audio from 85 to 65 ms in 20 LFM3 pairs with identical PCM. Cold latency increased when preparation was included. |
| 187 | Streaming transcription optimization | 9 | 6 | P1 | Working | Python directly snapshots contiguous float32 audio. Matched LFM3 first and final transcript timings recorded. |
| 188 | Incremental audio processing | 9 | 7 | P1 | Working | Audio pipeline supports incremental processing. Python accepts a recorded turn. |
| 189 | Audio and vision projector caching | 8 | 5 | P1 | Working | Loaded model and projector shared by child sessions. |
| 190 | Image preprocessing optimization | 8 | 5 | P1 | Working | Small images reuse one validated snapshot. In 200 paired decodes median preparation fell from 720 to 709 µs with identical pixels. |
| 191 | Simultaneous speech recognition and generation | 10 | 8 | P2 | Working | Five LFM3 runs delivered partial and complete ASR while an independent writer continued producing text. |
| 194 | Embedding and reranking resource optimization | 9 | 6 | P1 | Working | Live text, embedding and reranking validated the joint budget, admission refusal and full release. |
| 195 | Shared multimodal execution scheduling | 9 | 8 | P2 | Working | Opt-in multimodal permits scheduled native retrieval and text. Image arbitration used a scripted driver. |

## 15. Benchmarks, demonstration and adoption

[Benchmark workflow](../../.github/workflows/embedded-performance.yml), [desktop](../../examples/gen2-desktop/README.md), [voice](../../examples/local_voice.py) and [village](../../examples/gen2-village/README.md)

| ID | Improvement | Impact | Difficulty | Priority | State | Evidence or remaining work |
| ---: | --- | ---: | ---: | --- | --- | --- |
| 196 | Automated cold and warm benchmark matrix | 10 | 5 | P0 | Working | Fresh processes and second turns paired by device, model and workload. |
| 197 | Hardware-specific performance reports | 9 | 4 | P0 | Working | Device-specific JSON includes identity, counts and timing samples. |
| 198 | Continuous performance regression CI | 10 | 6 | P0 | Working | Gated performance workflow compares against a reviewed local baseline. |
| 199 | Public model and hardware compatibility matrix | 9 | 4 | P1 | Working | Compatibility page distinguishes measured results from unqualified targets. |
| 200 | Constrained 8 GB and 16 GB device qualification | 10 | 6 | P0 | External | Run on physical 8 GB and 16 GB machines. |
| 201 | Independent offline desktop application demo | 9 | 4 | P1 | Working | Brook standalone macOS app streams, cancels and starts new chats. |
| 202 | Local voice assistant demonstration | 9 | 6 | P1 | Working | Local LFM3 Omni transcription, answer and speech synthesis. |
| 203 | Persistent 100-NPC Godot village demonstration | 9 | 8 | P2 | Working | Brookbell exercises 100 persistent residents with one model. |
| 204 | Live runtime performance visualization | 8 | 5 | P2 | Working | In-game overlay reports frames, memory and generation throughput. |
| 205 | Public benchmark reproducibility tooling | 9 | 4 | P1 | Working | CLI and benchmark documentation specify reproducible workloads. |
| 206 | Reference application migration guides | 8 | 4 | P1 | Working | Migration guide covers application integration and compatibility boundaries. |
| 207 | Production Pio integration qualification | 10 | 6 | P0 | External | Needs a production Pio build, workload and migration evidence. |
