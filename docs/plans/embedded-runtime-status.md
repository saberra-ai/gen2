# Embedded runtime implementation and qualification

This is a development snapshot from the implementation branch based on `eddff569`. The [roadmap](embedded-inference-roadmap.md) defines release criteria. A working example or a passing fixture establishes only the behavior exercised. No Gen2 1.0 performance or platform claim is qualified yet.

The [checked streaming tests](#checked-streaming-and-task-calibration) separate structural validation from task accuracy. The [pressure checks](#reversible-snapshot-suspension) cover scoped cache admission and live cancellation. The [catalog checks](#catalog-selection-across-hosts) cover the C, Swift, Java and Python catalog interfaces. [Recovery checks](#idle-release-and-load-outcomes) cover opt-in eviction and load reports. The [calibration checks](#verified-calibration-profiles) cover verified model selection. The [previous regression run](#regression-results-for-the-analysis-changes) covers execution analysis, load recovery and the mobile clients. The [five-minute Llama run](#five-minute-llama-run-at-5a86cbd0) is the longest instrumented cycle test recorded here.

## What works in the local checkout

| Area | Implementation and evidence | Outstanding verification or work |
| --- | --- | --- |
| M0 | Frozen admission previews, [execution analysis and replay](#execution-analysis-and-replay), opt-in bounded history and [paired native pilots](../../benches/results/embedded/README.md). Both optimized follow-ups matched 20 out of 20 greedy retained and rebuilt replies. | Decode overhead was −0.84% on Qwen and −0.11% on Llama across 102 pairs each on a shared host. Repeat on idle devices before accepting overhead or tail latency. |
| M1 | Capability preflight, full-context request schemas, raw grammars and [checked blocking and Tokio streams](#checked-streaming-and-task-calibration). Qwen, Llama and LFM2.5 retained partial JSON on interruption and enforced a fresh domain on retry. | Extend native coverage to more backends, model families and sustained failure workloads. Applications still authorize tool use. |
| M2 | [Completion targets](#choose-models-by-completion-time), [per-variant offload and KV settings](#select-a-configuration-for-the-same-weights), local GGUF catalog, explicit loads, deterministic alternatives, quality floors, context and memory checks, runtime-bound plans and single-charge reuse. [Live scoring](../../benches/results/embedded/README.md#quality-fixture) covered all nine examples per model. Each missed one holdout. The [reviewed workload test](../../benches/results/embedded/README.md#reviewed-workload-selection) selected Llama for extraction, Qwen for tools and refused assistant requests at an 80% floor. | Model quality on held-out tasks, trusted catalog distribution and additional backends. Host-supplied scores and costs are assertions. |
| M3 | Optional Metal [graph checkpoints](#metal-cancellation-inside-a-batch) reduced warm cancellation delay. [Warm first text](../../benches/results/embedded/latency/README.md#time-inside-the-first-token) took 28.8 ms p95 on Qwen and 104.8 ms on Llama over 102 groups each. [Attention modes](../../benches/results/embedded/latency/README.md#attention-and-warm-inference) were compared separately. Bounded admission, start deadlines, [optional faster prompt processing](#first-text-and-decode), [batch selection from measured turns](../../benches/results/embedded/latency/README.md#measured-prefill), [live priority changes and pressure-aware prefill](#host-pressure-and-live-priority), cooperative cancellation, [slow reader handling](#slow-stream-readers-at-5f522470) and [foreground priority across models](../../benches/results/embedded/latency/README.md#priority-across-two-models) with an optional shared GPU permit. [Embedding and reranking](#foreground-generation-during-retrieval) can join that permit. [Foreground completion](../../benches/results/embedded/latency/README.md#cancellation-at-foreground-completion) now gives queued background controllers a short window to process cancellation. | [Four-thread CPU polling](../../benches/results/embedded/latency/cpu/README.md) met 20 ms on all 240 measured early stops across Qwen and Llama. Repeat on idle devices and longer workloads. [Randomized Metal cancellation](../../benches/results/embedded/latency/README.md) improved during prefill. One Llama run missed 20 ms and Qwen decode regressed. With [two active prefills](../../benches/results/embedded/latency/README.md#foreground-latency-and-background-progress), visible foreground p95 was 1.34× idle on Llama and 1.32× on Qwen. Measure sustained fairness, host frame timing and platform support before promising limits. |
| M4 | [One-shot scheduling](../embedded-runtime.md#preview-an-independent-generation) now exposes the planner’s permission and the reason for a refusal. Optional [cleared context reuse](../../benches/results/embedded/decode/README.md#reuse-a-cleared-context) reduced 16-token caller p95 from 103.3 to 72.9 ms on Qwen and 262.2 to 241.8 ms on Llama. [One-shot cleanup](../../benches/results/embedded/decode/README.md#one-shot-session-lifetime) kept a reusable conversation warm across 21 temporary calls with two slots on both models. Scoped snapshots, miss reasons, verified token prefixes, [input-only preparation](#preparing-known-history), [revocable disk prewarming](#revocable-snapshot-preparation), and [persistent histories](../../tests/session_store.rs). CPU Qwen and Llama disk restores matched live text and prefix lengths. Both refused edited assistant histories. Two concurrent forks reused 512 input tokens in total and matched cold greedy output under aligned prefill. A [two-hour restart](#resuming-after-process-exit) recovered 600 history records on Qwen and exercised two native conversations. | Production host traces, longer gaps, device-specific copy costs and broader native parity. |
| M5 | Pressure samples with expiry, [reversible snapshot suspension](#reversible-snapshot-suspension), idle eviction, active model pins, checked reservations and [opt-in recovery with idle releases](#idle-release-and-load-outcomes). Qwen embeddings and BGE reranking shared one ledger and released both charges. A live race forced one authorized smaller model. A separate Qwen run recovered from a 16,384-token refusal with a 2,048-token window covering the declared input and output. The defaults refused. On [two native snapshots](../../benches/results/embedded/README.md#native-snapshot-compression), LZ4 saved 1.12% and 1.51% but increased median paired time. The measured policy declined it. Exact restoration and a cold budget fallback both matched retained replies. | Check more storage profiles, additional fault categories, every allocation and cleanup path, and [72-hour qualification](../../benches/soak/README.md). The [mixed probe](#temporary-requests-before-eviction) checks cleanup before eviction, including [cleared contexts](#cleared-context-ownership-at-f879cec0). |
| M6 | [Verified profiles distinguish decoder builds](../../benches/results/embedded/grammar/terminal/lookahead/forecast/README.md). [Live append forecasts](../../benches/results/embedded/latency/resident/forecast/README.md) distinguish prepared input from ordinary submissions. [One-shot forecasts](../../benches/results/embedded/generation/README.md) separate new native contexts from cleared allocations. [First text and completion from the same trials](../../benches/results/embedded/latency/README.md#choosing-prompt-batches-for-complete-replies), [measured decode work](#decode-work-and-sampling), [single-turn trials](#verified-single-turn-trials-at-bbda116c), bounded [verified profiles](#verified-calibration-profiles), [sampled memory limits](#sampled-memory-limits), explicit import and export, separate cancellations and failures, and opt-in two-window comparisons with ranking tests. | The [held-out launch](../../benches/results/embedded/README.md#check-a-frozen-forecast) yielded 7.23% and 9.10% median absolute percentage error for repeated decode only. [Unseen 16-token previews](../../benches/results/embedded/README.md#forecast-unseen-text-previews) had 8.30% and 3.07% median completion error. On [naturally stopped sentences](../../benches/results/embedded/README.md#forecast-short-replies-that-end-naturally), median completion errors ranged from 7.01% to 12.47% over two launches per model. Two [CPU energy runs](../../benches/results/embedded/energy/README.md) retained the static Qwen choice on checked extraction. Measure longer tasks, whole-device energy and additional devices. The [DFlash2 catalog tests](../../tests/draft_selection.rs) use synthetic headers and historical cost inputs. The required 27B pair has not been measured here. |
| M7 | [Rust example](../embedded-runtime.md), [offline bundle](../../examples/offline_bundle/README.md), [native package checks](../../tools/package/README.md), [C ABI](../../bindings/gen2-ffi/README.md), [Node.js package](#nodejs-consumer-at-5f723a36) and [Python wheel](../../bindings/gen2-python/README.md). [SwiftUI and Android apps](../../examples/embedded-mobile/) build for arm64 with the iOS 26.5 and Android 36 SDKs. The [Pio and Flock replay](../../tools/hosts/qualification.md#paired-local-sockets-at-0deebbd6) matched 20 replies in-process. Two paired socket runs passed on one Mac. A [two-process test](../../tools/hosts/qualification.md#abrupt-process-loss-on-loopback) exposed a missed cancellation after abrupt origin loss. The [v1 heartbeat experiment](../../tools/hosts/qualification.md#negotiated-generation-on-v1) preserved healthy calls in both upgrade orders and caught both losses with two upgraded peers. Both [mixed pairs](../../tools/hosts/qualification.md#abrupt-loss-during-a-rolling-upgrade) missed cancellation after losing the caller. The optional heartbeat requirement declined both combinations before generation. | Deployed peer loss, mixed-version cancellation, cross-device failures, physical devices, public distribution and five [independent developer integrations](../../tools/package/README.md). |

## Fresh process to checked completion

The [model inventory](../../benches/fixtures/embedded/gamut.json) pins eight primary configurations and eight extended configurations, including both files for DFlash2. The original controls remain separate. Four primary candidates loaded and generated text on CPU. None returned the exact spaced code on the single smoke case.

In [40 fresh Python processes](../../benches/results/embedded/hosts/windows/launch/README.md), opening four verified files instead of one added about 590 ms to median catalog opening with either fixed winner. Qwen3.5 0.8B returned two correct replies per ten attempts in each condition. Llama 3.2 3B returned ten per ten, all over 1,500 ms. The host clock includes process creation. Storage cache state is unknown. The proposed installation index remains unmeasured.

The [resident Metal deadline trials](../../benches/results/embedded/energy/replies/qualification/deadlines/metal/README.md) use separate timing. All 144 measured replies on the qualified arm were correct. Only 30 of 72 copies and none of 72 extractions met the 80 ms first-text and 100 ms completion targets together. Keep both timing origins explicit when comparing configurations.

## Natural one-shot replies

[Whole-reply forecasts](../embedded-runtime.md#forecast-a-naturally-stopping-one-shot-reply) now distinguish the output cap, prefill policy and observed allocation on independent calls. A [native withdrawal check](../../tests/verified_calibration.rs) invalidated a cleared context after preview. The trial recorded a created context and left the reuse profile untouched.

On the [shared M4 Pro](../../benches/results/embedded/energy/replies/independent/README.md), Qwen on Metal with a cleared context completed 29 of 30 new 11-token copies under 100 ms. Caller p95 was 79.6 ms. Llama on Metal took 373.4 ms at p95 on the same arm. All 240 held-out copies across both backends and allocation paths matched exactly after trimming. Only the two Llama CPU profiles cleared the 15% completion forecast error target. A different output distribution and shared machine load limit how well the predictions transfer.

The [input-size trial](../../benches/results/embedded/energy/replies/independent/size/README.md) measured a new set of nine- and sixteen-token copies. The [opt-in adjustment](../embedded-runtime.md#predict-completion-from-input-size) reduced median completion prediction error on six profiles. On Metal with a cleared context, the error fell from 27.36% to 4.43% for Qwen and from 18.45% to 7.10% for Llama. Earlier measurements predicted the next group poorly on both Llama CPU profiles, so both kept the ordinary median. These estimates leave decoding unchanged.

Qwen on Metal with a cleared context finished 24 of 30 calls in under 100 ms. Llama finished none. On 27 Llama turns the time after first text alone reached 100 ms. The two input size ranges predicted the exact answer lengths for this copy task. Check prediction accuracy and actual delivery times separately on other tasks.

On [open-ended title writing](../../benches/results/embedded/energy/replies/independent/titles/README.md), the ordinary and adjusted forecasts both met the error target on four of eight profiles. The adjustment improved three profiles, worsened two and left three unchanged. Qwen on Metal with a cleared context returned 27 of 30 single-line answers within 100 ms. Llama returned none within that time. All 240 held-out calls passed the format check. This does not measure relevance or originality.

One greedy Llama Metal title changed across allocation paths. In three follow-up launches, fresh allocations produced both answers in each launch. Cleared allocations produced both in two launches. All 144 requests submitted the full 59-token prompt. The [control](../../benches/results/embedded/energy/replies/independent/titles/README.md#can-the-same-prompt-give-different-answers) confirms variation between fresh allocations after the same prompt. The original pair lacks a record of the exact batch sizes.

In [360 native trials](../../benches/results/embedded/energy/replies/independent/titles/partitions/README.md), changing the split of the same 59 token IDs reversed the two leading scores at the second output token. Across 600 public calls, 43 returned the longer title. All 43 ended prefill with one or two tokens. With a cleared allocation and FirstText, 147 of 150 calls reached first text under 100 ms. No complete title finished under 100 ms in any arm. This single short prompt leaves the warm-session release target open.

## Checked one-shot inference

[Independent checked replies](../embedded-runtime.md#check-an-independent-json-answer) can reuse a cleared allocation with the existing runtime opt-in. The [two-model comparison](../../benches/results/embedded/grammar/context/README.md) verified the full prompt on every request and matched all 408 measured pairs. Qwen label p95 fell from 85.45 to 26.83 ms. Llama label p95 remained above 100 ms. This fixture measures constrained copying. The release target for a retained 2K history uses a different workload.

## Window-specific latency estimates

[Exact-window timing](../embedded-runtime.md#use-different-timings-for-each-window) applies to automatic selection, fixed sizes, retries and resident matches. An installed Python client reopened a reviewed candidate with the same output expectation, first-text target, completion comparison and costs. In a separate [CPU extraction probe](../../benches/results/embedded/hosts/windows/README.md), all 12 routed loads used the approved window's estimate. Nine answers matched and five correct responses reached their target after catalog verification and preview. Counting those stages, none reached the target. Three of four conditions failed the independent quality floor.

The [Metal startup check](../../benches/results/embedded/hosts/windows/startup/README.md) verified that an explicit CPU load skips the embedded kernel library and a later GPU load initializes it once. Median first text from catalog open stayed near 870 ms in both sets of four fresh CPU processes with a responsive driver cache. A separate repeat of the two-model probe returned eight correct answers out of 12. Every condition missed the quality floor.

A [review of both models at both windows](../../benches/results/embedded/hosts/windows/startup/review/README.md) excluded Qwen and retained Llama. The installed Python client got 12 of 12 new cold extractions right and zero within 1,500 ms. At 4,096 MiB and 8,192 tokens the planner refused the load. Across two warm runs all 48 prepared replies finished within 100 ms of submission. None met that deadline including preparation. Each run reused the same six new codes.

## Workload approvals and unseen tickets

The [workload tests](../../tests/workload_quality.rs) check independent task scores, static costs, calibration keys, resident reuse and recovery. The [shared catalog](../../bindings/gen2-ffi/README.md#scope-approvals-to-an-application-workload) uses the same planner. A verified Llama model scored 91 for each of two synthetic ticket workloads. The [independent check](../../benches/results/embedded/hosts/classify/routing/README.md) measured four correct letters and six correct category names out of six unseen tickets each. The letter workload failed its floor of 80. No approval was promoted.

The [consumer check](../../benches/results/embedded/hosts/classify/routing/README.md#consumer-check) exercised the exported word catalog. Both catalogs answered two of three further requests correctly and failed the floor. The installed Python client, Node package and C and C++ callers loaded the same candidate. The [development build comparison](../../benches/results/embedded/hosts/classify/routing/README.md#opening-a-verified-catalog) reduced single-model catalog open time from 10.25–10.26 s to 0.87–0.90 s in two pairs. Release builds, native decoding and the 1.0 gates remain unchanged.

## Whole replies under 100 ms

In the [Python ticket experiment](../../benches/results/embedded/hosts/classify/README.md), Llama returned 33 correct labels in 36 requests per format and launch. For letter labels, 20–27 correct replies finished in under 100 ms on ordinary warm turns. All 33 correct replies met the deadline with advance preparation. Including preparation in the same deadline left no correct letter replies below 100 ms. Qwen was faster and answered every letter prompt with A. These six repeated tickets cannot establish a general quality score. The [longer writing task](../../benches/results/embedded/latency/resident/forecast/live/README.md) still missed the 100 ms completion target on all 30 prepared Llama turns.

## Timed host deferral

[Timed deferral](../embedded-runtime.md#defer-background-work-until-a-deadline) lets the host pause optional work and running background text turns until a monotonic deadline. The planner preserves independent pressure and pause settings. Controller tests cover an expiring start deadline, foreground progress, a decoder running across the signal and automatic eligibility at expiry.

On the [shared M4 Pro](../../benches/results/embedded/latency/periodic/README.md), each of 16 pairs matched on text, token count and stop reason. During repeated 8 ms requests, background calls overlapped 89.1% of nominal requested time on Qwen and 83.5% on Llama under responsive sizing. Limiting batches to four tokens reduced Qwen overlap to 20.5% at substantial cost to completion. Llama overlap stayed at 84.0%. A separate one-second pause worked on both models. These probes exercise host policy. Real application frame times and device-specific scheduling still need qualification.

### Advance notice during inference

The planner now considers one upcoming interval alongside the current pause. The controller can limit a final background batch before the host needs the device. A timed pause preserves a published prefix or complete message on the active conversation. The [guide](../embedded-runtime.md#announce-the-next-busy-interval) describes revocation and backend limits.

In [20 paired foreground writing trials per model](../../benches/results/embedded/latency/periodic/advance/README.md), advance notice reduced first-text p95 to 6.8 ms on Qwen and 15.3 ms on Llama. All 20 prepared Qwen turns and no Llama turns completed 16 tokens in under 100 ms in each arm. Llama spent 250.5 ms at p95 after first text with advance notice. Input preparation finished before the background turn started. This comparison leaves the standard warm append, cold start and sustained host tests open.

In the [separate periodic test](../../benches/results/embedded/latency/periodic/advance/README.md#finishing-the-background-turn), one tick of advance notice cut overlap from 91.2% to 4.3% on Qwen and 86.3% to 34.9% on Llama. Median background completion grew from 0.51 to 2.15 seconds and 2.80 to 17.57 seconds respectively. Llama accumulated 11.78 seconds of total overlap across four turns with advance notice, up from 4.60 seconds at the tick.

### Repeated one-token overruns

[Spacing progress batches](../../benches/results/embedded/latency/periodic/spacing/README.md) reduced median Llama background release from 17.25 to 8.59 seconds on a fresh baseline and trial. Total time inside requested pauses fell from 10.80 to 4.46 seconds across four Llama turns. Qwen’s ranges overlapped. The [reverse-order repeat](../../benches/results/embedded/latency/periodic/spacing/README.md#check-the-replies-across-revisions) matched all 16 response fingerprints across revisions and reproduced the Llama release improvement. Qwen spent more aggregate time inside pauses in both comparisons. Both models honoured the interruptible cap, cancellation and foreground promotion. Actual application deadline and sustained device tests remain open.

In a separate [writing experiment](../../benches/results/embedded/latency/periodic/spacing/README.md#foreground-writing) both arms ran the new planner through repeated contention. With advance notice of the final pause, first text took 3.49 ms on Qwen and 11.53 ms on Llama at p95. Qwen completion p95 rose from 71.89 to 95.05 ms despite 17 of 20 pairs improving. Llama completion p95 fell from 229.57 to 216.74 ms. These timings exclude preparation.

## Long conversations and forks

In the [2K and 8K Metal checks](../../benches/results/embedded/long-context/README.md), the runtime kept a parent warm with two slots across three discarded forks. The test checks the submitted token counts separately from the text. With full continuation checkpoints, the first branch displaced the shared prefix at 8K in all four configurations. The opt-in `KvCachePolicy::prompts_only` retained it in the two 8K comparisons at the same reservation. The Qwen 8K edit returned 22 of 32 requested words. Both cache policies preserved that failure. At 32K, Qwen delivered only closing thinking tags and whitespace on all five paths in both layouts. Llama answered all five correctly in both layouts. The [same-binary 8K repeats](../../benches/results/embedded/long-context/README.md#repeat-on-one-executable) preserved the full prefix for both input-only second forks. Their time from first to last text was longer, even as completion time fell. The replay retains these failures and the live fixture rejects them.

These are sequential functional checks. Simultaneous forks, the 32-token addition used in the warm p95 target and production workloads need separate evidence.

## Match task approvals to context size

The [window selection tests](../../tests/context_quality.rs) use synthetic scores to exercise automatic sizing, memory limits, minimum sizes, explicit pins and retries. The [shared catalog](../../bindings/gen2-ffi/README.md) takes the same exact window approvals for the assistant task. The Python two-model test denied a retry without a smaller approval, then loaded at 2,048 tokens with a score of 80 after a 16,384-token memory refusal at 95.

The [Qwen](../../benches/results/embedded/quality/qwen.json) and [Llama](../../benches/results/embedded/quality/llama.json) scorecards reproduced all nine answer receipts each on the pinned artifacts. Each ranking score covers just two qualification cases per task. The remaining case per task is held out. With a floor of 80, an open size selected Llama for Assistant and Qwen for Tools. Both loaded at 2,048 tokens. Llama returned the expected word on the instruction case. Both tasks refused 8,192 tokens even with warm weights. This checks enforcement of host approvals. It does not qualify either model at larger sizes or establish a general quality floor.

```sh
# Set PIO_TEST_MODEL to the pinned Qwen and PIO_TEST_SECOND_MODEL to the pinned Llama.
cargo test --offline --locked --test context_quality -- --include-ignored --test-threads=1
```

## Select a configuration for the same weights

The [catalog API](../embedded-runtime.md#offer-multiple-ways-to-run-one-model) lets a host give different offload and cache choices independent task scores and measured costs. Request pins exclude conflicts before admission. The [selection fixtures](../../tests/catalog_variants.rs) cover ordering, runtime defaults, mismatches and a lower-quality option that meets the time target. A quality floor rules it out. In the [calibration test](../../tests/verified_calibration.rs), the same verified file keeps its name while the layer count or KV type changes. The two-window promotion no longer applies. Those timings are synthetic. [Header tests](../../tests/fit.rs) exclude Q8 when a known key or value head width is misaligned. A [CPU profile test](../../src/api/runtime/planning/recovery.rs) excludes GPU-only entries. A backend compiled into a build can still fail at load if the driver or device is unavailable.

The [native catalog test](../../tests/catalog_variants.rs) loaded three verified configurations of each [pinned GGUF](../../benches/fixtures/embedded/models.json) on the M4 Pro. Each runtime had a 12,288 MiB resident budget and one active session with 2,048 tokens. Each configuration generated a nonempty reply, reused its own handle without another reservation, evicted, and generated again after reload. The two Metal entries offloaded all 29 layers. The CPU entry offloaded zero.

| Model | Metal Q8 plan | Metal F16 plan | CPU F16 plan | Ledger with all three |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | 1,003 MiB | 1,108 MiB | 1,103 MiB | 3,214 MiB |
| Llama 3.2 3B | 2,545 MiB | 2,650 MiB | 2,650 MiB | 7,845 MiB |

Both models have 28 blocks with eight KV heads of width 128. The 2,048-token cache reservation was 119 MiB for Q8 and 224 MiB for F16. In separate runtimes with the resident budget set to the Q8 total, both models loaded and generated a reply. One MiB below that limit each load failed with no resident model or charge. A request pinned to F16 also failed planning at the Q8 limit. The figures are planner reservations. RSS, output quality and latency still need separate qualification by configuration.

Set `PIO_TEST_MODEL` to the matching GGUF and repeat for each model using `qwen3-0.6b` or `llama-3.2-3b-instruct`.

```sh
GEN2_FIRST_TEXT_MODEL=qwen3-0.6b cargo test --release --offline --locked \
  --features validation --test catalog_variants -- --ignored --nocapture --test-threads=1
```

### Short Metal prompt batches

The optional [short prefill kernel](../../benches/results/embedded/latency/short/README.md) improved Llama first text in 34 of 36 paired 16-token writing requests. Median first text fell from 93.7 to 79.8 ms. Completion p95 increased from 407.9 to 422.0 ms. All Qwen and Llama output digests matched their paired controls. In the separate 2K history workload Llama still missed the 100 ms first-text target, with 106.9 ms p95 under responsive scheduling and 158.5 ms with graph checkpoints. Both models released within 20 ms on every measured graph stop. The setting remains off by default.

### Metal cancellation inside a batch

[Graph checkpoints](../../benches/results/embedded/latency/stops/graph/README.md) brought p95 cancellation through slot release to 5.124 ms on Qwen and 13.647 ms on Llama in one shared-host run per model. All 60 stops using this policy released within 20 ms. Llama p95 first text rose from 132.396 to 176.702 ms. Keep this policy opt-in. The native probe confirmed a partial graph and a successful retry with both runtime-compiled and precompiled Metal. The CPU-only Node consumer saw `Unsupported` for graph checkpoints and completed the request.

### Cache precision on retained conversations

The [paired warm-cache experiment](../../benches/results/embedded/latency/resident/cache/README.md) checked all 408 measured answers across six processes. Q8 reduced a 4,096-token native cache from 448 to 238 MiB. First visible text p95 on Qwen was 43.1 ms with F16 and 40.6 ms with Q8. Llama took 136.2 and 142.6 ms respectively. The paired median favored F16 on both. These shared-host runs used ordinary unprepared turns. All three earlier CPU pilots were still running. Without energy samples or a broader quality score the planner keeps its existing policy.

The [verified reload test](../../tests/verified_calibration.rs) reproduced a mismatch after a direct file load. A later verified request reused the model without attaching its calibration fingerprint. The same model then accepted another cache format's cost profile. At `864f38d5`, successful verified admission binds the shared model on a resident hit or restore. Earlier snapshots remain frozen. The test checked live Qwen inference on CPU with synthetic costs. The [schedule explanation](../embedded-runtime.md#forecast-independent-generations) distinguishes verification, context, residency, power and sample limits. If the host disables flash attention, a Q8 load now also reports `Q8RequiresFlashAttention`.

## Measured foreground prompt batches

The [per-turn API](../embedded-runtime.md#choose-a-batch-size-from-measured-turns) compares responsive and larger batches on one resident model and workload. CPU and Metal profiles are separate. Explicit evaluation uses the existing two-window latency and energy check. A 20 ms step budget selected larger batches on Qwen and kept responsive sizing on Llama in the [repeat](../../benches/results/embedded/latency/README.md#measured-prefill). Both prefill and draft evidence expire on weight reload. Pressure, contention or an unexpected prompt shape can still stop larger batches at a boundary.

[Independent prompt calibration](../../benches/results/embedded/latency/independent/README.md) matches the expected and observed allocation for `generate()`. With a 100 ms step budget, the planner selected one larger Metal batch on Qwen and completed 31 of 34 held-out 16-token copies under 100 ms. The default completed 29. A repeat qualified for first text only, so the planner kept Responsive for completion. Llama kept Responsive and completed none under 100 ms. Both models kept Responsive at the 20 ms step limit. These single-host observations cover repeated exact answers.

In the [CPU-only trial](../../benches/results/embedded/latency/cpu-prefill/README.md) the planner chose a single Qwen batch for a 41-token prompt under a 250 ms step budget. Median completion on a separate one-word prompt fell from 114.2 to 97.6 ms. P95 remained 145.0 ms. Llama's 529.1 ms peak step ruled out the larger batch. Both models kept responsive sizing at 20 ms.

[Short prompt calibration](../../benches/results/embedded/latency/README.md#short-prompts-in-one-batch) now compares a single complete FirstText batch with multiple measured Responsive batches. Across two launches the median paired saving on Qwen was 9.1 ms through slot release. Llama's single batch exceeded the 20 ms step budget. In those runs the two warm arms used identical single batches, so neither comparison qualified.

For [warm appends of 33–48 tokens](../../benches/results/embedded/latency/resident/tiles/README.md), the opt-in measurement now compares a single Responsive call against 32 tokens followed by the remainder. In the two 60-pair launches the planner kept the control. The split cost more process energy in both windows on each model. Ordinary and fixed policies retain their previous behavior.

The [deadline report](../embedded-runtime.md#check-two-latency-targets-together) counts first-text and completion hits on the same turns. Of 30 prepared writing requests per model, Qwen met both 10 ms and 100 ms targets on all 30. Llama met only the first target. The dispatch times exclude preparation.

On a [second prompt](../../benches/results/embedded/latency/README.md#planned-turns-on-a-second-prompt), the planner admitted larger batches in one of six launches. All 34 Qwen answers in that launch completed through release under 100 ms. Neither of its other two launches did. Across launches, Qwen p95 rose from 180.4 to 187.0 ms. Llama missed the one-word instruction on every turn. The [checked label test](../../benches/results/embedded/latency/README.md#checked-labels) measures the same task with an explicit output domain and a model-owned grammar factory.

These results cover fresh conversations on a shared M4 Pro. The process meter leaves whole-device energy open. The [default cancellation run](../../benches/results/embedded/latency/README.md#responsive-cancellation-on-the-same-build) missed the 20 ms prefill target on Llama. Warm 2K histories, sustained contention, new prompt families and device qualification remain separate gates.

## Measurements and limits

Reference host for exploratory runs was a shared Apple M4 Pro with 64 GB of memory. The [pilot records](../../benches/results/embedded/) identify model digests, build fingerprints, run order, load and settings. Tool-enabled greedy continuation mismatches fell from 3/20 on Qwen3 0.6B and 17/20 on Llama 3.2 3B to 0/20 on both after verifying the actual token prefix. This is a correctness check on those transcripts.

On a separate exploratory Qwen run with 20 trials, foreground p95 was 230 ms idle and 245 ms with two background peers. Cancellation p95 was approximately 175 ms during setup, 85 ms during active prefill and 20 ms during decode. These shared-host measurements are sensitive to concurrent compilation and native batch duration. They cannot establish a release percentile. These earlier runs timed the observable end of the turn.

A separate instrumented run distinguished cancellation to terminal event from cancellation to controller release. The test used Qwen3 0.6B Q4_K_M, the debug test profile, 2048 tokens of context, one active session and 20 trials per phase. Setup cancellation was requested immediately after the controller started work. Prefill cancellation waited for the first cooperative step. Decode cancellation waited for visible text or reasoning.

| Phase | p95 to terminal | p95 to controller release |
| --- | --- | --- |
| Setup | 2.29 ms | 2.25 ms |
| Active prefill | 25.68 ms | 25.64 ms |
| Decode | 4.27 ms | 4.19 ms |

This is a different protocol and host load from the earlier trials. Prefill missed the 20 ms release target. Foreground p95 over 20 trials in the same build was 66.02 ms idle and 62.61 ms with two peers. The peers ran on separate conversations with three active sessions allowed. The difference does not establish an improvement.

The [offline example](../../examples/offline_bundle/) returned a reply from LFM2.5 1.2B on macOS with networking denied, an empty cache and no source weights after installation. Interrupting staging preserved the active version. Retry and rollback succeeded. The [embedded example](../../examples/embedded_runtime.rs) recalled a preference after process restart and returned a cancelled report on its next invocation. Histories are private application data. Protect their directory.

The stripped debug consumers measured 34,383,192 bytes on iOS and 44,476,008 bytes on Android. These are cross-link checks. Android requires the shared C++ runtime and platform dependencies. Neither binary has run on a device. The source and prebuilt native packages matched on a macOS Qwen smoke run. Nine incompatible package cases were rejected. The stock wrappers failed to compile against the fork API. The coordinated Gen2 fork archives passed a clean publish dry run. No packages were uploaded.

## Planning a fresh request against a warm catalog

On Unix the runtime keeps the parsed GGUF header with the approved file
identity, including the inode and change timestamp. Catalog entries for the
same approved file share the header. Other targets reparse the header on
every fresh request. Each new request
checks file metadata and reevaluates quality, compatibility, residency and
budget. Committing the plan checks the artifacts and memory plan again.
Use immutable, trusted storage for the catalog. A metadata check cannot
establish a new file digest.

The [catalog probe](../../tests/selection.rs) times `runtime.auto()` through
`plan()` with a 2,048-token context and an assistant quality floor of 15.
Each timed call creates a new request. The first plan includes header reads.
The next 500 calls per row use a warm catalog. Catalog registration, plan
destruction and loading weights fall outside the measured interval.

| Catalog on a shared M4 Pro, debug test profile | First plan | Warm median | Warm p95 |
| --- | ---: | ---: | ---: |
| 32 separate sparse GGUF files | 3.80 ms | 0.50 ms | 0.87 ms |
| 128 separate sparse GGUF files | 9.98 ms | 2.15 ms | 4.45 ms |
| 32 IDs for one Qwen3 0.6B Q4_K_M file | 51.10 ms | 0.29 ms | 0.75 ms |
| 128 IDs for the same Qwen file | 69.71 ms | 1.20 ms | 3.62 ms |

Before caching, the sparse 32-entry run had a p95 of 2.07 ms over 200 calls.
Caching headers individually produced 1.52 ms on the same fixture. The final
version also shares identical approved headers and uses known GGUF sizes for
weight estimates. The host load varied between runs. The two 32-entry probes
were below 1 ms at p95 in these sessions. Neither measures 32 different real
models, draft pairs, concurrent placement changes or device pressure.

```sh
export GEN2_PLANNER_TRIALS=500
features=snapshot-compression,tokio,validation,backend-external-api
env -u PIO_TEST_MODEL cargo test --locked --features "$features" --test selection warm_catalog_latency -- --ignored --nocapture
PIO_TEST_MODEL=/path/to/Qwen3-0.6B-Q4_K_M.gguf cargo test --locked --features "$features" --test selection warm_catalog_latency -- --ignored --nocapture
```

### Release catalog measurements

The runtime sorts the catalog once and shares it across requests. Recovery
copies it only when filtering candidates. Registration marks repeated input
paths. A fresh evaluation reads each repeated target path once and compares
that observation with each variant’s approval. Different symlink paths get
independent checks even when they originally pointed to the same file.
Draft files keep their own checks. Admission rechecks the selected canonical
artifact.

In [16 release launches](../../benches/results/embedded/warm-catalog.csv)
on the same M4 Pro, planning for 32 aliases of one Qwen file took 62 µs
at p95 on the updated build and 196 µs on the earlier build. For separate
files the ranges overlap. Both updated 32-entry fixtures stayed below
1 ms at p95 in each process. This measures planning before loading weights
or running inference.

Each cell reports microseconds. The two statistics are the median of the
four process medians and the median of the four process p95s. Parentheses
give the range of those p95s. Each process measured 500 fresh requests per
size after the first plan.

| Catalog | IDs | Earlier median | Earlier p95 (range) | Updated median | Updated p95 (range) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen aliases | 32 | 180.9 | 195.8 (191.5–203.1) | 54.2 | 61.8 (58.0–82.8) |
| Qwen aliases | 128 | 723.6 | 778.9 (772.1–816.8) | 202.6 | 225.0 (215.8–239.6) |
| Sparse files | 32 | 337.9 | 361.8 (353.2–674.8) | 334.7 | 365.1 (354.2–371.6) |
| Sparse files | 128 | 1354.5 | 1449.1 (1439.6–1490.5) | 1337.0 | 1428.3 (1419.8–1443.5) |

For each fixture the process order was A, B, B, A, B, A, A, B. A used a
saved release test executable from before catalog sharing. B also includes
other changes to planning and reporting. The comparison cannot isolate a
single change. The CSV records the executable hashes and first-plan timings.
These fixtures exercise approvals and ranking without loading models.
The first command after the export uses sparse files. The second uses
Qwen aliases.

```sh
export GEN2_PLANNER_TRIALS=500
env -u PIO_TEST_MODEL cargo test --release --offline --locked --features validation --test selection warm_catalog_latency -- --ignored --nocapture --test-threads=1
PIO_TEST_MODEL=/path/to/Qwen3-0.6B-Q4_K_M.gguf cargo test --release --offline --locked --features validation --test selection warm_catalog_latency -- --ignored --nocapture --test-threads=1
```

## Mobile text hosts

The [mobile examples](../../examples/embedded-mobile/) share ABI v1. On macOS the Swift actor and the Java 21 JNI probe ran Qwen3 0.6B Q4_K_M. Both checked embedded NUL rejection, a plan, streamed text, a report and cancellation. The SwiftUI app also passed the Swift probe inside a fresh iPhone 16 simulator running iOS 26.5. This included direct calls to suspend, resume and signal a memory warning. The test launched the installed app with a local GGUF. It did not drive the UI or provoke OS memory pressure.

| Device build | Target | Measured artifact |
| --- | --- | --- |
| SwiftUI | arm64, iOS 16 minimum, SDK 26.5 | 47,041,592-byte stripped executable linked to the static Gen2 library |
| Android | arm64-v8a, API 28 minimum, SDK 36, NDK 29 | 47,504,429-byte unsigned APK with JNI, Gen2 and the shared C++ runtime |

These builds at `4d993bf2` include [load reports](../../bindings/gen2-ffi/README.md). The desktop and simulator Swift probes rejected a corrupt file and read the refusal without exposing its filename. The desktop JNI probe observed a severe pressure refusal. Both hosts read a successful load report on Qwen. The [artifact checker](../../examples/embedded-mobile/check_device.py) verified all 14 current ABI functions on the device and simulator builds.

Both use the Rust debug profile. These sizes exclude model weights. Host checks inspected the target architectures, linked libraries and ABI symbols. The APK also passed the alignment check. The Android activity has yet to run. No physical device result is available.

## Package and host checks at 3ae6ff99

The [archive record](../../tools/package/archive-smoke.json) identifies the three staged packages and the Qwen3 0.6B Q4_K_M fixture. Cargo compiled each package in a clean checkout. The archive hashes matched a second offline packaging run. Cargo warned that the lockfile still includes yanked releases of serde, serde_core, serde_derive and pin-project-lite. These tests used the existing lock and cached dependencies. A separate offline resolution without the seeded lock selected serde 1.0.230 and pin-project-lite 0.2.19. The later [fresh-lock run](#package-and-wrapper-checks-at-8ac91c95) exercised those versions in a minimal local consumer.

| Standalone host | Cold debug build | Stripped bytes | Process launch through reply and shutdown |
| --- | ---: | ---: | ---: |
| Minimal local | 446 s | 34,789,120 | 13.43 s |
| Default | 438 s | 55,673,424 | 14.08 s |

Both clients built offline from the unpacked archives and returned the same greedy reply. Each ran the packaged streaming example twice, with a normal stop followed by a cancellation. The Rust and native revisions agreed. Link maps showed live model load, decode and MTMD audio symbols. These single observations on a busy host do not establish relative build speed or the ten-minute onboarding target.

The runtime regression suite at that checkpoint passed 1,467 tests with 44 ignored. A separate invocation passed 23 selected native tests from the ignored set. Gen2 passed all-target Clippy with warnings denied and `--no-deps`. The separate vendored wrapper scan reported 121 warnings. After adding host signals and reports, C11 and C++17 passed severe pressure denial, two distinct turn IDs, repeatable report reads and cancellation on macOS.

## Prefill batch experiment

The same debug workload ran 20 trials per phase in each launch. The cancellation case used 1,300 repetitions of a short word, cancelled immediately after the first cooperative batch. The completion case added a one-word question and measured first visible text, discarding one warmup. The first four launches alternated configuration in the order A, B, B, A. Configuration C ran twice afterward on the shared machine.

| Configuration | First batch limit | Subsequent time target | p95 prefill cancel to release | Median long prompt to visible | p95 long prompt to visible |
| --- | --- | --- | --- | --- | --- |
| A | 32 tokens | 16 ms | 30.15 and 26.65 ms | 522 and 540 ms | 545 and 555 ms |
| B | 32 tokens | 8 ms | 35.23 and 40.24 ms | 944 and 972 ms | 1,031 and 1,041 ms |
| C | 8 tokens | 16 ms | 12.10 and 16.46 ms | 537 and 615 ms | 556 and 642 ms |

For ordinary cooperative prefill, the implementation uses C when the prompt exceeds 32 tokens. Shorter prompts keep their existing batch limit. The shorter time target increased median batch counts from 30–31 to 111–116. The smaller initial batch used 32–36 steps. It traded a possible increase in long-prompt latency for a faster first cancellation opportunity. The measurements do not cover arbitrary cancellation offsets, other hardware or a sustained thermal load. A change in batch shape can affect greedy decoding. Shared prompt reuse retains its aligned batches.

At `4e9ba660`, controllers with ready foreground work gained priority on the optional shared GPU permit. [Controlled tests](../../src/controller/tests/soak.rs) verified actual prefill order and showed that a background turn could release its slot on cancellation while a different model still held the GPU. [Two-model Metal tests](../../benches/results/embedded/latency/README.md#priority-across-two-models) measured one background prefill on a different model from the foreground turn. With 20 pairs per configuration, competing foreground p95 fell from 633 to 326 ms on Qwen and from 2,546 to 1,617 ms on Llama. The background turn progressed during every measured foreground request. Its first observed progress came later. Cancelling the background turn immediately after foreground completion took 25.8 ms at p95 on Llama and 20.8 ms on Qwen to release the controller slot. Both exceeded the 20 ms target. The separate randomized cancellation probe remains necessary.

A separate two-model test compared greedy replies with and without the shared GPU permit. On Qwen and Llama together, three completion times were 576, 538 and 542 ms without the permit and 554, 537 and 490 ms with it. Replies matched. Three samples cannot establish a scheduling advantage. The permit remains optional.

Two subsequent release runs with permit counters recorded these times on the shared M4 Pro. Each group warmed both models before three measured completions. Counters include warmup.

| Run | Independent (ms) | Shared (ms) | Contended grants | Longest wait (ms) | Longest hold (ms) |
| --- | --- | --- | --- | --- | --- |
| 1 | 476, 471, 502 | 526, 537, 513 | 171 / 206 | 41.089 | 41.082 |
| 2 | 466, 483, 500 | 527, 509, 537 | 171 / 206 | 39.359 | 39.352 |

The shared policy took longer in all six comparisons. Both runs matched greedy replies and ended with no holder or waiters. The independent group ran first each time. These measurements show host contention, with no evidence of a latency benefit or a GPU utilization limit.

### Serving interactive turns during background traffic

At `6068243f` the controller bounds consecutive background receives even when
queued turns expire, lose their receivers or get cancelled. Previously, each
arrival could replace one retired turn without ever reaching the eight-job
threshold. In the [gated controller test](../../src/controller/tests/soak.rs),
64 such arrivals were ready between two foreground pulls. All 64 terminal
events preceded the second pull on the earlier controller. One preceded it
after the correction in each of the three cases. This measures command order.
The bound applies to batching arrivals, independent of native call duration.

At `8a10c845` the controller spaces promotions of aged background work while
foreground work is ready. [Paired Metal runs](../../benches/results/embedded/latency/README.md#foreground-latency-and-background-progress)
met the interim 1.5× target on both tested models. Both peers completed
additional prompt batches between foreground batches in all measured pairs.
The first peer's time to observed progress at p95 increased by 56 ms on
Llama and 61 ms on Qwen. Recheck this tradeoff for more peers and longer runs.

The combined library, selected integration and example suites passed 1,568
tests with 72 ignored. The default library passed 1,368 with 28 ignored.
The library with defaults off and `backend-external-api,tokio,agent` passed
1,425 with five ignored. Documentation tests passed 86 with four ignored.
All-target Clippy passed for the combined and default builds. Counts overlap
across configurations. The 11 Python checks include malformed progress,
timing, trial order and release evidence.

## Host pressure and live priority

The [host pressure tests](../../tests/host_pressure.rs) ran on the shared M4 Pro with Metal offloading all 29 layers. See the [model identities](../../benches/results/embedded/latency/README.md) and [36 raw observations](../../benches/results/embedded/latency/host-pressure.jsonl). The debug build included the controller changes before the disconnect counter correction. Release used default features at `4f762a4b`. Both used llama.cpp `8642541b`. Compilation and other work on the same machine were uncontrolled. These are functional probes, with no causal comparison between builds.

The first test sent a normal, serious, serious, normal sequence of synthetic thermal observations. Each turn pair started with a new conversation on loaded weights and continued with a verified warm append. Each cell for first visible text averages two observations in milliseconds. Each overrun count covers all cooperative calls in the corresponding four turns. The 16 ms target includes backend waits.

| Build and model | Host advice | Steps over 16 ms | Longest step (ms) | New conversation (ms) | Append (ms) |
| --- | --- | --- | --- | --- | --- |
| Debug Qwen | Normal | 19/48 | 19.6 | 265.8 | 110.7 |
| Debug Qwen | Up to 8 tokens | 3/162 | 23.5 | 476.6 | 181.2 |
| Debug Llama | Normal | 161/164 | 49.1 | 1293.5 | 511.4 |
| Debug Llama | Up to 8 tokens | 155/164 | 27.6 | 1096.7 | 425.9 |
| Release Qwen | Normal | 9/38 | 16.7 | 195.9 | 85.0 |
| Release Qwen | Up to 8 tokens | 0/162 | 6.6 | 292.0 | 129.3 |
| Release Llama | Normal | 123/160 | 24.1 | 1077.3 | 437.2 |
| Release Llama | Up to 8 tokens | 120/164 | 28.1 | 1098.8 | 438.9 |

All limited steps obeyed the token ceiling. Greedy replies matched the normal controls. Qwen paid for more frequent scheduling opportunities with slower first text. Llama often exceeded 16 ms even at eight tokens. These samples cannot establish a frame deadline, GPU utilization ceiling or actual thermal improvement. The local backend rejects requirements for hard utilization and completion limits.

In a separate test, a long background prompt stayed at two completed batches while two foreground turns ran. Promoting the original turn during the pause let it finish with the same reply as a fresh control. The old handle could not demote a subsequent turn. The four results are the rows with `paused_at`. Tests with a gated backend also covered priority changes during setup, GPU queue withdrawal and dropping a paused decoder when only one slot was available.

To repeat the release probe, set `PIO_TEST_MODEL` separately for each GGUF and run the following command.

```sh
cargo test --locked --release --test host_pressure -- \
  native_pressure_limits native_priority_updates --ignored --test-threads=1 --nocapture
```

### Refusal and cancellation under contention

Seven scripted cases ran 12 times with four test threads. All 84 checks passed. With a peer holding the permit, the controller expired a waiting turn, withdrew a dropped receiver and observed cancellation even if the stop command had already passed. A separate async retry preserved the original tool call, revision and next ID with execution history disabled.

With a simulated microphone holding the only session slot, a second request could enter the queue and then receive `Busy`. The refusal left the session log unchanged. A retained report included queue time and no slot start or release. Refusal during microphone setup also reported `Refused` before the caller had a reply stream. A separate overflow test exercised immediate queue rejection. These tests use controlled gates and scripted backends. They establish ordering and retry behavior.

```sh
cargo test --locked --features tokio --lib -- --test-threads=4 occupied_slot \
  queued_cancellation_without queued_deadline dropping_a_queued_stream host_limits_busy
```

### Emergency pressure during generation

With a peer holding the only shared GPU permit, a queued foreground turn previously waited past a one-second observation window. A background generation already in progress held its session slot past a second test's two-second limit. The [queue test](../../src/api/runtime.rs) now receives `Busy` while the peer still holds the permit, with no new grant and no backend session start. The turn leaves the serialized conversation unchanged with history enabled or disabled. The [active test](../../src/controller/tests/soak.rs) observes the release while the peer is still running and retains the first text fragment. A separate preview promoted before the next tick finishes normally. An explicitly configured [loopback provider](../../tests/remote_runtime.rs) remains usable.

The controller checks the live host observation before seeking a permit. [Execution analysis](../embedded-runtime.md) distinguishes a late `RefusedInQueue` from `RefusedAtSubmission`. An interrupted background turn records `CancelledBackground`. Ordinary user cancellation omits the field. A system job interrupted during execution returns a coded cancellation so a partial answer cannot be mistaken for a successful result. The twelve focused library tests passed in all twelve launches with four test threads.

The [native test](../../tests/host_pressure.rs) ran five times per GGUF, alternating model order across pairs. Each launch used a fresh runtime for each interruption point, one active session slot and a 2,048-token context. The host published synthetic emergency pressure after the first cooperative prompt step or after the first visible text. All [20 interruptions](../../benches/results/embedded/latency/emergency.jsonl) released the slot before the caller finished draining the stream and reported `CancelledBackground`. During prefill both models emitted zero text events. During decode both retained the observed prefix and reported two text events. An idle trim then released the model and returned the ledger to zero. The M4 Pro offloaded all 29 layers of both models. These are ordering and cleanup checks. They do not measure cancellation latency or real operating system memory pressure.

```sh
cargo test --offline --locked --no-default-features --lib -- --test-threads=4 \
  emergency_ cancelled_background_releases dropping_a_queued_stream_releases \
  a_queued_deadline_can_expire
cargo test --offline --locked --release --no-default-features --features backend-llamacpp \
  --test host_pressure -- --ignored --test-threads=1 --nocapture \
  native_emergency_releases_background_prefill_and_decode
```

## Speech admission and release

Local text turns and Bark share the planner's emergency pressure check. Bark checks each recording at submission and before worker activation. An active 60-second recording finished during pressure. New and queued work returned `SpeechError::ResourceLimit`. A new recording succeeded after recovery. The existing speech reservation covers bounded PCM inputs. A short clip now releases unused capacity from a caller's oversized vector.

In [eight mixed launches](../../benches/results/embedded/speech/README.md) speech shutdown released 4,096 MiB in each load order. With Laya English the total charge fell from 9,216 to 5,120 MiB. Each run restored the original chat reply after recovery and reached zero managed memory after cleanup. The Metal allocation after dropping the runtime remained 640 KiB above the initial sample. The [fresh-process controls](../../benches/results/embedded/speech/README.md#metal-allocation-after-unloading) reproduced the same increase in direct llama.cpp. Native allocation ownership and long-run stability remain open.

[Whisper and local generation](../../benches/results/embedded/speech/README.md#whisper-and-local-generation) ran together in four fresh processes with both load orders. Tiny and Base refused new inference through emergency pressure and recovery, then reproduced their transcripts. Both held 384 MiB after native close through finalization. The older base-only shim refused Tiny and released its reservation. These CPU speech tests used one English clip on macOS.

[Eight additional mixed runs](../../benches/results/embedded/speech/README.md#decision-and-diarization-workers) verified Laya and NeMo refusal on loaded handles and their recovery. A stream that started before emergency pressure finished with the expected duration, frame count and turns. Laya now drains queued inputs before releasing its reservation. Activation tests also changed pressure after queuing but before native execution.

## Foreground generation during retrieval

The default still permits independent execution. [Shared GPU scheduling](../embedded-runtime.md#inspect-shared-gpu-scheduling) can now include each managed GPU embedding batch and reranking document. The [native probe](../../tests/utility_scheduling.rs) checked three batches, three documents, invalid input and subsequent recovery.

In [ten paired M4 Pro launches](../../benches/results/embedded/latency/retrieval/README.md), each policy ran 100 four-token Qwen replies during retrieval. Sharing increased first-text p95 from 57.76 to 88.08 ms. Completion p95 fell from 151.26 to 137.45 ms. Reranking took longer in all ten pairs. These results support keeping the wider scope opt-in. They cover one short prompt and one shared host. Longer answers, mixed inputs and other devices remain open.

## Pending embedding and reranking requests

At `e0995a44` the [controller queue](../../src/controller/queue.rs) charges embedding and reranking requests through handoff to the utility worker. The [gated worker tests](../../src/utilities/acceptance_tests.rs) reproduced the earlier bypass of both the job and byte limits. With one active embedding and one pending rerank, the next request received `Busy` and the controller answered a status query. A later request succeeded after the worker drained the abandoned rerank.

The [native pressure test](../../tests/host_pressure.rs) declined oversized inputs and verified that Qwen3 Embedding and BGE reranking returned `ResourceLimit` with the 4,096 MiB ledger full. After releasing the filler reservation, invalid inputs produced generation errors and both handles recovered. The [batch comparison](../../benches/results/embedded/utility/README.md) checked the token limit inside the worker.

The [managed handles](../embedded-runtime.md#budget-embedding-and-reranking) reserve scratch once per active serial worker and data once per call. A [controlled worker](../../src/api/embed/memory.rs) filled a 578 MiB budget with 64 MiB of weights, 512 MiB of scratch and two 1 MiB requests. It refused the next request and also refused new work during severe pressure. The existing call completed. The [three-model comparison](../../benches/results/embedded/utility/README.md#memory-admission) found peak process RSS below the estimate in nine launches.

Previously Gen2 collected a bounded input batch before charging the runtime. A 513 MiB test budget now admits 512 MiB for scratch and one 768 KiB input. The second input triggers refusal and release before Gen2 asks for a third. The tests also check vector storage before reading any items, partial growth and pressure arriving during collection.

In [six concurrent native launches](../../benches/results/embedded/utility/README.md#concurrent-embedding-and-reranking), two embedding calls and one rerank reached the projected charge and refused a reservation 1 MiB beyond the limit. Process RSS and sampled Metal allocations are reported separately. Samples can miss transient allocations. Caller-owned iteration, conversions, allocator overhead and returned results still need host headroom. Wider device coverage remains open.

## Recovery from slow prefill at 92e6d544

The old controller rounded a fractional estimate down even when a batch finished below its 16 ms target. At one token per batch this could prevent growth indefinitely. The revised calculation rounds up below the target and down above it. Capacity, the eight-token probe and the maximum twofold change per step remain unchanged.

We used `live_long_prefill_first_visible` in the debug test profile, with one warmup and a fresh 1,300-word input per call. The shared M4 Pro was also compiling software. Each variant checked repeatable greedy text within its own run.

| GGUF | Trials per variant | Median steps before and after | Median first visible before and after |
| --- | ---: | ---: | ---: |
| Llama 3.2 3B Q4_K_M | 3 | 1,331 → 537 | 15.16 s → 8.68 s |
| Qwen3 0.6B Q4_K_M | 10 | 39 → 38 | 663 ms → 673 ms |

Cancellation to slot release **worsened in the first paired comparison**. After the first prefill step, p95 over 20 trials rose from 24.43 to 37.61 ms on Qwen and from 53.57 to 68.18 ms on Llama. The revised controller ran first in each cancellation pair. A separate 20-trial run measured two different prefill boundaries.

| GGUF | Setup | After one step | After six steps | Decode |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | 10.46 ms | 31.20 ms | 49.28 ms | 5.40 ms |
| Llama 3.2 3B | 8.95 ms | 50.26 ms | 39.39 ms | 19.16 ms |

These fixed cancellation points do not establish random-arrival latency. Neither model qualifies for the 20 ms target. Repeat under controlled load before attributing the difference to the policy. The regression run passed 1,469 tests, with 44 ignored and 23 selected native cases rerun successfully. Native incremental and synchronous greedy token parity passed.

## Verification at 8c6fe880

The selected library and integration suites passed 1,467 tests with 44 ignored. Two explicit GGUF runs passed 17 integration tests and six native library tests from that ignored set. The other 21 ignored library cases remain outside this count. The separate contention checks and quality scoring runs above are individual experiments. They do not qualify a release matrix.

Two further debug workload runs replayed 49 admission decisions each. The Qwen3 and Llama runs each matched all 20 greedy retained replies to rebuilt replies after the scheduler changes. These used the feature set below and supplement the earlier optimized pilots.

The all-target Clippy run with the features below passed with vendor warnings. A separate build with no default features compiled. The external API validation tests passed, and the C11 and C++17 external-backend consumers passed against the standalone ABI build.

## Catalog regression checks

After the catalog changes, 1,473 selected library and integration tests
passed and 46 were ignored by default. Separate runs passed six native
library tests and 18 integration tests from that set. The live preview
test above also ran separately on each model. The suite rejects a file
replacement even when length and modification time match. Budget changes
remain effective after a header becomes warm. Formatting and all-target
Clippy with `--no-deps` and warnings denied passed in the same configuration.

## First text and decode

The [FirstText policy](../embedded-runtime.md#favor-earlier-text-on-a-quiet-device) lets an uncontended foreground turn use larger adaptive Metal prompt batches. Responsive remains the default. The planner records the dispatch preference and counts actual requests for FirstText at live scheduling boundaries. Priority changes, newly queued work and severe host pressure all withdrew that advice in tests. The [release comparison](../../benches/results/embedded/latency/README.md#time-to-first-text) matched all 160 measured pairs on the M4 Pro. For a fresh session with resident weights and 512 repeated words, median first text fell from 292 to 197 ms on Qwen and from 1,389 to 750 ms on Llama. Short warm follow-ups fit in one batch under both policies.

The 64-token essay showed no sustained delivery gain. Llama prefill cancel-to-release p95 rose from 22.9 to 72.8 ms. These samples do not qualify either the 2,048-token warm-history target or the cancellation target. Keep the earlier [matched native decode controls](../../benches/results/embedded/README.md#matched-decode-control) separate from these measurements.

## Randomized cancellation and verified history reuse

The [release measurements and raw records](../../benches/results/embedded/latency/) cover four launches per model, each with 30 cancellations in each phase. On the shared M4 Pro, prefill cancel-to-release p95 fell from 46.2–51.4 to 16.7–17.7 ms on Qwen and from 53.3–53.7 to 18.0–20.3 ms on Llama. Qwen decode p95 rose from 5.0–5.9 to 6.4–10.1 ms. Llama decode p95 was 13.4–15.1 ms with the new batching policy. The 20 ms release goal remains open.

The initial retained Qwen probe reported 2,092 prompt tokens against 2,090 on rebuild and produced different text. The backend now checks the fully rendered token prefix against actual prefill and decode tokens. Version 4 snapshots add a sampled-token digest. Older snapshots require rebuilding from messages. The [manual cache API](../embedded-runtime.md#keep-shared-work-scoped) also checks the current decode position before replacing live state.

With a 2,048-token seed and a 32-token user addition, Qwen retained 2,043 tokens and Llama retained 2,048. Over 20 trials per model, caller p95 to first text was 32.3 ms on Qwen and 117.7 ms on Llama. With two local background turns it was 31.4 ms and 136.5 ms respectively. The 80 retained and contended comparisons matched rebuilt text and prompt counts. Each reply contained one completion token. The Llama result exceeds 100 ms.

The selected regression run passed 1,476 tests and ignored 48. Separate native runs passed seven library and 18 integration checks. All-target Clippy with the features below and a build without default features passed. The Metal measurements predate the v4 snapshot change and use no persistence.

## Stopping a warm append

[Four launches](../../benches/results/embedded/latency/stops/README.md) on a shared M4 Pro compared one ordinary batch with the [opt-in four-token limit](../embedded-runtime.md#stop-a-short-warm-request-sooner). Each used the same 2,048-token history and a 32-token addition. The first launch and repeat used different stop offsets. Qwen release p95 changed from 27.7 and 28.7 ms to 7.2 and 10.6 ms. First text p95 changed from 39.5 and 44.9 ms to 138.2 and 148.4 ms. Llama release p95 changed from 97.0 and 99.8 ms to 22.4 and 22.1 ms. First text p95 changed from 145.3 and 129.7 ms to 336.5 and 297.8 ms.

All 240 measured stops cancelled and 24 follow-up replies matched a fresh reconstruction. On the first Llama launch five limited requests took at least 20 ms to release. The caller's cancel operation alone took only 8 µs at p95. Keep Responsive as the default. Neither policy qualifies both latency targets across the launches.

Verified workload keys now include the runtime prefill policy. The [CPU generation test](../../tests/verified_calibration.rs) ran 30 Qwen turns per policy on a cleared context. The two forecasts each used 30 samples. FirstText had no forecast. The test checks isolation of the measured costs. No CPU performance target was evaluated.

## Preparing input on the current session

Before the host knows the text, Rust, C, Node and Python can request [the next user turn's opening](../embedded-runtime.md#prepare-the-opening-before-typing) on a warm session. In [130 measured pairs](../../benches/results/embedded/latency/resident/opening/README.md), Qwen moved six tokens and Llama five into idle time. Final first-text p95 went from 58.7 to 44.1 ms on Qwen and 146.0 to 119.0 ms on Llama. Charging the worker time raised p95 on both models in every launch. This is optional and the Llama result still misses 100 ms.

For a [live text session](../embedded-runtime.md#prepare-input-on-a-live-conversation), the caller can queue an authorized draft and submit the full turn without waiting for the worker. The planner limits preparation to eight tokens per step. The controller uses the original idle slot, retains the last committed token sequence and validates the rendered prefix again on submission. There is no snapshot copy. The default request path does no speculative input work.

On the [growing input writing workload](../../benches/results/embedded/latency/resident/growing/README.md), `extend()` reused the last published draft on one live slot. Matched updates saved a median 35.5 ms on Qwen and 136.9 ms on Llama compared with rebuilding. All 48 extended turns matched ordinary generation across two launches per model. The benefit comes from doing prompt work before submission. Median time after first text was still about 54 ms on Qwen and 171 ms on Llama for the remaining 15 tokens. This is a single-device observation with a fixed output cap.

In the [20-trial Metal comparison](../../benches/results/embedded/latency/resident/README.md), first visible text p95 fell from 26.8 to 15.0 ms on Qwen and 100.6 to 26.5 ms on Llama when the prediction was ready and matched. The same answer with an edited prediction took 20.8 and 63.3 ms respectively. Starting preparation at submission raised serial first-text p95 to 58.4 and 151.2 ms. Interrupted workers released the slot in 6.7 and 19.96 ms p95. One Llama interruption took 20.17 ms.

A [three-launch repeat](../../benches/results/embedded/latency/resident/series/README.md) after the continuation fix scored 102 paired trials per model. With a matching draft ready, first text p95 fell from 31.6 to 16.8 ms on Qwen and 126.0 to 29.4 ms on Llama. Completion p95 fell from 37.5 to 21.6 ms and 142.2 to 45.8 ms respectively. Including the worker raised first-text p95 to 67.6 and 172.3 ms. The synthetic one-word reply tests input reuse on a shared M4 Pro. Check varied output lengths, actual lead time, abandoned work and host contention before enabling automatic preparation.

With an optional `ready_by` deadline, the planner can decline an update before it rewinds the live conversation. In the [timed edit comparison](../../benches/results/embedded/latency/resident/deadline/README.md) both models declined both late hints in under 7 ms. The next turn used the ordinary number of retained tokens and returned the same answer. For 30 new edits per model, median absolute percentage error on remaining work was 2.51% on Qwen and 0.96% on Llama. Both were slightly worse than a frozen forecast. The comparison holds token lengths fixed.

## Preparing known history

An opt-in [prompt hint](../embedded-runtime.md#prepare-a-known-prompt-before-a-request) can prefill a stable conversation without sampling. The planner checks scope, residency, host availability and cache capacity. The controller runs it as background work in a free slot. The real request validates the input tokens and native position. A hint shares one revocable in-memory slot with disk preparation. Real work can reclaim its queue reservation or its active session slot.

In [20 four-way comparisons per model](../../benches/results/embedded/latency/README.md#preparing-a-known-prompt) on the M4 Pro, completed preparation lowered median first text from 236 to 67 ms on Qwen and from 916 to 92 ms on Llama. The complete, checked answers took a median 98 and 168 ms with preparation. The 704 repeated words in the fixture required median worker times of 289 and 993 ms. A cold request with sharing enabled took longer than an ordinary one on both models. The [native tests](../../tests/prompt_hint.rs) check unchanged caller history, withdrawal, edits, thermal pressure, foreground displacement, evicted weights and matched replies. Deployment-specific lead times and hit rates remain open.

With a [growing input](../../benches/results/embedded/latency/README.md#preparing-a-growing-input), a worker could restore its own earlier draft and process just eight more batches. The median time saved per update versus revoking and restarting was 94.7 ms on Qwen and 396.5 ms on Llama. Each of 102 extensions per model finished sooner than the corresponding restart. With preparation complete, p95 to first text was 62.6 and 93.1 ms. The same final checkpoint prepared from scratch had similar foreground latency. Both approaches need enough time before the user submits. The [API](../embedded-runtime.md#prepare-text-while-the-input-grows) keeps the old checkpoint available while extending it, so both buffers must fit. This test uses a new session and one-token answers.

On both models the [live Metal tests](../../tests/prompt_hint.rs) gave a foreground turn the earlier checkpoint when it interrupted an extension. With a 64 MiB cache the update returned `Budget` and the earlier checkpoint still served the request. Changing the system instruction prevented inheritance. CPU runs with zero offloaded layers also matched the cold answer and token counts after extension. The separate [CPU fork test](../../tests/kv_cache.rs) matched a cold reply on both concurrent branches.

A [timed hint](../embedded-runtime.md#decide-whether-a-hint-has-time-to-finish) can decline work before restoring a parent or evaluating prompt batches. In [two Metal runs](../../benches/results/embedded/latency/README.md#forecasting-the-time-left-for-input-preparation), each model declined an initial checkpoint and an extension with 50 ms of lead time after training. All four calls still spent 35–38 ms on the worker. The foreground turn reused the earlier checkpoint and matched the cold answer on each model. This tests repeated token lengths on a single device. It leaves mixed workloads, power cost and the full warm session target open.

## Revocable snapshot preparation

[`Model::prewarm`](../embedded-runtime.md#prepare-a-saved-conversation-on-a-worker) can stage a saved disk snapshot on a worker before execution. Its preview reports host eligibility, cache space and the most recent successful read cost. Preparation uses the loaded artifact's identity, one speculative slot and spare space in the runtime's scoped KV budget. The next eligible turn validates the snapshot. Only the execution report can confirm token reuse.

The [cache tests](../../src/kv/cache.rs) cover withdrawal with a busy lock, one-shot consumption after file removal, refusal under tight budgets, isolation, newer saves, corrupt input and generation changes. A [compression test](../../src/kv/cache/prewarm.rs) disables caching between read and expansion. It verifies that expansion cannot reclaim the released reservation. The selected run passed 1,479 tests with 48 ignored. Formatting and Gen2-only all-target Clippy with `--no-deps` and warnings denied passed.

At `3f734c69`, the [native restore test](../../tests/kv_cache.rs) passed separately on CPU Qwen3 0.6B and Llama 3.2 3B. It reopened a saved chat, tested pause and power-saving withdrawal, revoked another preparation, then prepared again and removed the disk files. Both models restored from memory and matched live text and prefix length. A build without default features and the existing macOS C11 and C++17 ABI consumers with Qwen passed. The hint API is currently Rust-only.

At `54ba6ce8`, the [resume planner](../../src/planner/resume.rs) compares cold prefill, exact restore and preparation before the next request. The [Rust API](../embedded-runtime.md#choose-a-reconstruction-path) combines supplied costs with observations scoped to the model, namespace and session. The controller checks residency, read cost and the memory limit again at dispatch. CPU Qwen and Llama tests exercised unknown costs, withdrawal, preparation, exact restore after disk removal and cold prefill on a tie. Supplied crossover inputs only verify routing. Automatic scheduling still needs production traces and typical rates of unused work. The hint cannot compute missing prefixes or load an evicted model.

The [CPU comparison](../../benches/results/embedded/README.md#reopening-a-saved-conversation) at `e30323a5` measured three routes and replayed the planner offline with known snapshot sizes. Across three held-out repetitions per model, median time to first visible text went from 123.7 ms on demand to 96.6 ms prepared on Qwen and from 212.8 to 184.1 ms on Llama. All six workers finished inside the modeled lead time. These runs used a single repeated prompt per model and fresh runtimes. The files were removed after preparation. This leaves sustained throughput, mixed prompts, spontaneous requests and interruption costs open.

### When a foreground request arrives during a read

At `2bee1602`, the [native interruption test](../../src/kv/cache/qualification.rs) ran on both CPU fixtures. It pauses each worker after reading 256 KiB. It separately injects pause, thermal, power-saving and background signals, explicit revocation, a foreground request and memory pressure. The host clears each transient signal before releasing the reader. The first four signals still interrupt the read and the pressure sample retains its cooldown. An eighth attempt prepares a snapshot that is deliberately dropped.

| Model | Snapshot bytes | Foreground with space for one copy | With space for two copies | Unused input bytes per run |
| --- | ---: | --- | --- | ---: |
| Qwen3 0.6B | 58,957,300 | Cold, budget miss | Restored 508 tokens | 60,792,308 |
| Llama 3.2 3B | 61,251,304 | Cold, budget miss | Restored 534 tokens | 63,086,312 |

The foreground turn completed while the worker was still blocked. Its memory remained charged until the worker exited. Both paths matched greedy text on each model. Each run counted seven interrupted chunks plus one discarded full snapshot. Disabling the cache released the working reservation. The [concurrency tests](../../src/kv/cache/interruptions.rs) also cover cross-session isolation, save followed by eviction, expiry while waiting for the cache lock and clearing or disabling during a read.

These are injected schedules with artificial costs that favor restore. They test accounting and ordering. They do not measure cancellation speed, typical wasted I/O or live device signals. An earlier Llama run exceeded the paused reader's 30-second test timeout during concurrent builds. The rerun used a 180-second harness timeout and ran separately from the other suites.

Set `PIO_TEST_MODEL` to each [pinned model](../../benches/fixtures/embedded/models.json) in turn.

```sh
cargo test --locked --release --features snapshot-compression --lib \
    native_interrupted_prewarm -- --ignored --nocapture
```

## Resuming after process exit

The [restart test](../../tests/idle_resume.rs) at `6d0fd9d2` saved 100 histories in one namespace and 500 in another. Each namespace reused the same opaque keys, held up to three idle histories in memory and loaded Qwen3 0.6B Q4_K_M on CPU with one active context. One history in each namespace had a native conversation. The rest held distinct user messages. A cold fork provided the reference reply before process exit.

The short check on the shared M4 Pro used separate release processes and reported three seconds between writing the final checkpoint and reading it in the next process. All 600 serialized history records matched by digest. The one-second snapshot expired and the other restored 58 tokens. Both replies matched the corresponding cold fork, advanced the session revision and survived another save and reopen. The [recorded restart runs](../../benches/results/embedded/idle-restart.txt) include a separate three-second control at `17bcc1d8` with the same outcomes.

The long run used a fixed release binary from `6d0fd9d2` for both processes. The first closed its checkpoint at 08:32:31 UTC on December 19, 2026. The second started at 10:32:33 UTC and measured 7,202 seconds since close. The digests covered all 600 histories. The 100-history namespace returned `Miss(Expired)` and the 500-history namespace returned `ExactRestore(58)`. Each active conversation matched its cold reference, advanced its revision and reopened with the newly saved state. This tests one native conversation per namespace on CPU. The long run predates later prewarming and scheduling changes.

To reproduce, set `PIO_TEST_MODEL` to the pinned Qwen file. Use a private parent directory. The fixture contains plaintext histories and model state. Each resume advances the stored conversations, so use a new seed directory for each run.

```sh
export GEN2_IDLE_ROOT="$(mktemp -d)/histories"
GEN2_IDLE_PHASE=seed cargo test --locked --release --features snapshot-compression \
  --test idle_resume -- --ignored --nocapture
sleep 7202
GEN2_IDLE_PHASE=resume cargo test --locked --release --features snapshot-compression \
  --test idle_resume -- --ignored --nocapture
```

For a short check, wait at least two seconds and use `GEN2_IDLE_PHASE=smoke`. The long check requires at least 7,200 seconds of wall time and expects the seven-day snapshot still to be valid. Both launches check the model digest and native revision. Keep the compiled test binary fixed and the system clock stable.

## Snapshot admission and reporting at 5ca755b6

[Measured disk costs](../../benches/results/embedded/README.md#native-snapshot-compression) favored raw snapshots for both models. The [compression preview](../embedded-runtime.md#compress-cold-snapshots) and save share the same scratch calculation. An in-flight read consuming the final required byte forced an uncompressed write. The same test released that byte and observed a compressed write. Execution reports preserve a disk miss during queued prefill and prefer a successful shared prompt when one is available. Capacity eviction and expiry have separate reasons.

The selected suite with resource auditing, compression, Tokio, validation and the external API passed 1,490 tests with 50 ignored. The default library passed 1,316 with 26 ignored. All 36 live tests ran and passed. The build without default features using `backend-external-api,tokio,agent` passed 1,542 with 19 ignored. These suites overlap. Both standalone consumer lockfiles reproduced their replies. The earlier archive and paired Pio records remain tied to `0deebbd6`.

## Cleared context ownership at f879cec0

The [public preview test](../../tests/context_reuse.rs) compared the schedule on the same request before and after dispatch. On Qwen and Llama, the first request created a context. Four previews consumed no request IDs and the following generation reused the allocation. A thermal warning changed the permission to `Host`, and a preview after eviction kept model charges at zero. The [single-slot test](../../tests/context_ownership.rs) checked disabled reuse, sampled requests and host pressure with history off, on both default placement and zero GPU layers.

Four independent smoke runs used the [ownership probe](../../benches/soak/README.md#check-cleared-contexts-under-pressure). Each completed two timed cycles after warmup. In the first three runs each cycle kept one conversation live, checked the spare after two different prompts, cancelled a third request and dropped the fourth stream. The control kept reuse off and ran three requests per cycle.

| Model | Reuse | Reports and pressure | Temporary calls | Shortest retained prefix | Peak charge MiB | Teardown RSS change KiB |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [Qwen](../../benches/results/embedded/soak/f879cec0-qwen-reuse.jsonl) | On | On | 8 | 73 | 1,461 | +49,584 |
| [Llama](../../benches/results/embedded/soak/f879cec0-llama-reuse.jsonl) | On | On | 8 | 90 | 3,003 | +45,072 |
| [Qwen](../../benches/results/embedded/soak/f879cec0-qwen-nohist.jsonl) | On | Off | 8 | 73 | 1,781 | +20,832 |
| [Qwen control](../../benches/results/embedded/soak/f879cec0-qwen-legacy.jsonl) | Off | On | 6 | 73 | 1,461 | +40,576 |

The 4,096 MiB budget held at the measured checkpoints. Every cycle returned to zero idle charges. Each process released all tracked owners. RSS ended above the warmed baseline on all four runs. This remains an open memory observation. The runs used different context settings with reports on and off. The checker rejected each run against both duration gates.

The release executable used the default features plus `resource-audit` on a shared 64 GB M4 Pro, macOS 26.3, Rust 1.98.0, with the [two pinned GGUFs](../../benches/fixtures/embedded/models.json). Native revision was `8642541b255bfb5dc39cd351a178be09013a55d6`. Executable SHA-256 was `0860bc9cea6120d8a1b4c78bd7b5c00265c9c253f0811738a46592fcd50b09e2`.

### The Qwen pilot failed the memory check

The 24-hour pilot on this same executable tripped the [growth check](../../benches/soak/README.md) at cycle 2,743, just over five hours in. The minimum idle RSS rose in four completed hours. The median fell in the fourth of those intervals. The original checker retains the failure even if later samples recover.

| Elapsed hours | Timed cycles | Minimum RSS KiB | Median RSS KiB | Maximum RSS KiB |
| --- | ---: | ---: | ---: | ---: |
| 0–1 | 577 | 208,480 | 229,344 | 236,608 |
| 1–2 | 540 | 164,176 | 191,456 | 245,024 |
| 2–3 | 549 | 191,456 | 203,936 | 208,672 |
| 3–4 | 534 | 194,272 | 207,264 | 209,616 |
| 4–5 | 542 | 196,144 | 196,184 | 208,496 |

The minimum thread count stayed at six, the minimum descriptor count at eight and every idle charge at zero. The prefix includes the baseline through the first checkpoint past five hours, SHA-256 `8e12a1458680c77e8b6e7f260339d33752245f707e90e16210afc2abead97a40`. The last checkpoint closes the previous interval. The table covers the first five hours.

The [completed 24-hour log](../../benches/results/embedded/soak/heap/README.md#completed-day-on-the-original-context-reuse-build) still failed this check. All tracked owners balanced after 13,239 timed cycles. RSS at shutdown was 16,768 KiB below the warmed baseline. Neither observation clears the earlier warning or the native leak found on this older build.

After the warning, four consecutive macOS heap samples taken during cooldown grew by seven 16-byte allocations per cycle. During cooldown after checkpoint 2,795, `leaks --noContent` reported 19,579 unreachable allocations totaling 313,264 bytes. This matches seven per cycle including warmup and the cycle in progress. That volume alone cannot explain the rise in hourly RSS minima. The runtime's owner counts reconciled at the checkpoints.

### Token buffer ownership

On the same Qwen fixture, the [macOS exit check](../../benches/soak/README.md#check-token-buffers-at-process-exit-on-macos) reported 21 leaks totaling 672 bytes in the [original run](../../benches/results/embedded/soak/token-buffer-old.jsonl). All four [stack groups](../../benches/results/embedded/soak/token-buffer-leaks.txt) point to `token_to_piece_bytes`. Each run created 21 sessions including warmup. Both logs passed the two-cycle ownership checker.

The [Rust wrapper](../../vendor/llama-cpp-2/src/model.rs) transferred a C string to a raw pointer and only reclaimed it on success. The first attempt to decode a long special token can return a negative size before retry. Both byte APIs now keep a Rust vector alive across the call and use the native byte count. This also preserves a zero byte inside the output. The pinned Qwen and Llama vocabulary tests exercised a single zero byte, a suppressed control token and a retry for a long token.

The [repaired smoke run](../../benches/results/embedded/soak/token-buffer-fixed.jsonl) reported zero leaks at exit. Its release executable had SHA-256 `8da6c1a3e4195b3cd2ed0d807f20eaa42c1abe515db33f638d8e4e4786880d01`. RSS after teardown remained 48,400 KiB above the warmed baseline. Allocation tracking changes the measured sizes. The original pilot cannot qualify this repair. The 24-hour and 72-hour gates remain open.

### The repaired Qwen pilot also failed the memory check

The [partial observation at 16dd3e75](../../benches/results/embedded/soak/16dd3e75-qwen-partial.json) used the same repaired executable with pressure, analysis and context reuse enabled. Cycle 2,194 closed the fourth hour and triggered the existing RSS rule. The retained failure prevents a passing result even if memory later falls. Teardown is still pending.

| Elapsed hours | Timed cycles | Minimum RSS KiB | Median RSS KiB | Maximum RSS KiB |
| --- | ---: | ---: | ---: | ---: |
| 0–1 | 566 | 203,984 | 222,912 | 232,896 |
| 1–2 | 542 | 222,832 | 224,720 | 225,152 |
| 2–3 | 524 | 225,120 | 225,136 | 241,824 |
| 3–4 | 561 | 231,808 | 231,824 | 231,840 |

All 10,975 tracked contexts, 15,365 native sessions and 4,390 native models had matching releases at the failure checkpoint. Idle managed charges and KV bytes were zero. Descriptors stayed at eight and threads varied between six and seven.

During cooldown after cycle 2,230, macOS `leaks --noContent` reported zero leaked bytes. Four successive `vmmap -summary` readings showed 57.7 MiB resident in `MALLOC_LARGE (empty)` and 52.9–56.9 MiB in `MALLOC_SMALL (empty)`. These samples show which regions were resident after the increase. They cannot establish what grew over the preceding four hours. Capture comparable region samples from warmup through teardown on the next diagnostic run.

### Saving a conversation in one buffer

On both CPU fixtures, [the restore test](../../tests/kv_cache.rs) recovered the exact saved prefix and matched the live greedy reply. Qwen restored 58 tokens with a 7,407,823-byte cache budget and Llama restored 78 with 9,013,638 bytes. Both budgets were smaller than two copies of the payload.

In [three Qwen comparisons](../../benches/results/embedded/soak/capture/README.md), the maximum idle RSS after two pressure trims fell by 44–49 MiB. The [new diagnostic](../../benches/soak/README.md#trace-allocator-regions-on-macos) sampled resident empty allocator pages from warmup to teardown in a separate short run. The 24-hour pilot at `9b1dba66` started on December 20 at 08:03 UTC on a shared host. The [first four hours](../../benches/results/embedded/soak/heap/README.md) failed the growth check at cycle 2,191. All three pilots now have a recorded RSS failure. None recorded the GPU layer count.

### Live allocations under pressure

Across [16 isolated load runs](../../benches/results/embedded/soak/reloads/README.md), the increase in empty large malloc regions appeared even with llama.cpp vocabulary-only loading. It reached 19,008 KiB on Qwen after two reloads and 9,584 KiB on Llama after one. The same metric stayed flat during admission inspection. Each managed eviction left zero managed charges. This finding covers the early increase. The later rise in empty small regions during the pressure pilots remains open.

On macOS, [mapped vocabulary tables](../../benches/results/embedded/soak/reloads/mapped/README.md) reduced idle RSS after eight managed CPU reloads by 20,064–20,672 KiB in four comparisons. Both models kept their full token tables byte-compatible. In 13 mixed cycles with the new Qwen build, empty large page counts stayed at zero but empty small regions grew 12,896 KiB. Teardown RSS was still 17,504 KiB above warmup. The longer memory and duration checks remain open.

Mapping [token and BPE index storage](../../benches/results/embedded/soak/reloads/indexes/README.md) reduced idle RSS by another 22–23 MiB on Qwen and about 32 MiB on Llama after eight managed reloads. Median preload through eviction took 4–120 ms longer across the four comparisons on this shared Mac. In two 13-cycle Qwen pressure runs, maximum idle RSS fell from 89,744 to 70,464 KiB. Growth from warmup to teardown increased from 14,944 to 20,368 KiB. Long-term growth remains unresolved.

The old token leak added seven 16-byte allocations per cycle while RSS stayed flat across six cooldown samples. Two later builds held their allocation counts steady in six samples each. The [soak checker](../../benches/soak/README.md#compare-live-heap-and-rss-at-a-known-placement) now checks hourly minima for live allocation counts and bytes whenever heap data is available. It continues to check raw RSS. The [explicit CPU and Metal probes](../../benches/results/embedded/soak/heap/README.md#explicit-placement) exercised the two placements separately. They are short diagnostics on a shared host. The CPU pilot at `abf0ca9e` [failed during cancellation](../../benches/results/embedded/soak/heap/README.md#cancellation-in-the-longer-cpu-pilot) after 389 completed cycles.

The [second heap sample](../../benches/results/embedded/soak/heap/README.md#later-cooldown-samples) found growth in live 16-byte allocations on the original build despite a 9,744 KiB drop in RSS. A [pinned CPU smoke](../../benches/results/embedded/soak/heap/README.md#pinned-process-at-f69e562c) passed on the revised probe. The separate 72-hour diagnostic on this earlier build [triggered the RSS check after four hours](../../benches/results/embedded/soak/heap/README.md#four-hour-warning-on-the-pinned-cpu-process). The last three hourly minima for live heap bytes were identical. Both duration gates remain open.

## Temporary requests before eviction

The [mixed soak](../../benches/soak/README.md#check-temporary-requests-before-eviction) held one conversation open with two available session slots in total. Before evicting anything, it checked three temporary calls. One hit a one-token limit, one was cancelled after visible text and one lost its reader after visible text. At each checkpoint only the conversation's session and context remained. The continuation reused 73 tokens on Qwen and 90 on Llama. The probe allows five seconds for asynchronous cleanup. These counts cannot establish how quickly cancellation released compute.

| Model and log | Analysis | Pressure | Timed cycles | Temporary calls | Peak managed MiB | Teardown RSS change (KiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [Qwen](../../benches/results/embedded/soak/0454f6fe-qwen-plain.jsonl) | Off | Off | 2 | 6 | 1,781 | +9,584 |
| [Llama](../../benches/results/embedded/soak/0454f6fe-llama-plain.jsonl) | Off | Off | 2 | 6 | 3,323 | +6,928 |
| [Qwen](../../benches/results/embedded/soak/0454f6fe-qwen-analysis.jsonl) | On | Off | 2 | 6 | 1,333 | +13,280 |
| [Qwen](../../benches/results/embedded/soak/0454f6fe-qwen-cache.jsonl) | Off | On | 2 | 6 | 1,909 | +39,776 |
| [Qwen](../../benches/results/embedded/soak/0454f6fe-qwen-pressure.jsonl) | On | On | 2 | 6 | 1,461 | +41,552 |
| [Llama](../../benches/results/embedded/soak/0454f6fe-llama-pressure.jsonl) | On | On | 2 | 6 | 3,003 | +44,096 |
| [Qwen, 304 s](../../benches/results/embedded/soak/0454f6fe-qwen-300.jsonl) | On | On | 47 | 141 | 1,461 | +59,408 |

Across seven processes, all 177 temporary calls released their owners. All 59 cycles returned to zero idle charges. The longer Qwen run trimmed snapshots 47 times and readmitted the cache 46 times. Descriptors returned to eight and thread count fell from five to four. RSS was 169,200 KiB after warmup, ranged from 199,808 to 229,312 KiB at idle and ended at 228,608 KiB after shutdown. The extra 59,408 KiB remains unexplained. Five minutes cannot establish a long-term memory trend or rule out leaks inside native code.

The release binary used source at `0454f6fe`, defaults off and features `backend-llamacpp,resource-audit`. Its SHA-256 was `12571b1cef398b1ff2d0d68c3cea16338f57ce3a5f4f291fb1bafa597b08194f`. The [host and model digests](#native-owner-checks-at-b91b45fa) were unchanged. Other builds and probes overlapped on this Mac. The analysis runs used a 2,048-token context. Plain loads used the model defaults. Pressure runs reserved 128 MiB for snapshots and signalled severe pressure **after** the temporary calls, eviction and reload. No run simulates an OS reclaiming memory during a turn.

To check sensitivity, we built the same probe against `6eceb9de`, before the [session lifetime change](../../benches/results/embedded/decode/README.md#one-shot-session-lifetime). On Qwen with history and pressure off, the [control failed during warmup](../../benches/results/embedded/soak/6eceb9de-qwen-control.txt). Five seconds after the capped call, the stream and puller were gone but two native sessions and two contexts were still live. The control stopped there, before the explicit cancellation or reader disconnect.

### What stayed resident after shutdown

We ran two additional Qwen processes with pressure, analysis and the same two-cycle workload. During each five-second wait after runtime drop we sampled `ps -o rss=` and `vmmap -summary -pages`. These diagnostic runs are separate from the table above.

| Diagnostic run | RSS change after shutdown | Resident change in regions labelled empty |
| --- | ---: | ---: |
| [First](../../benches/results/embedded/soak/0454f6fe-qwen-maps1.jsonl) | +51,968 KiB | +51,168 KiB |
| [Second](../../benches/results/embedded/soak/0454f6fe-qwen-maps2.jsonl) | +53,008 KiB | +52,624 KiB |

The [region counts](../../benches/results/embedded/soak/0454f6fe-qwen-regions.json) sum the changes in resident pages for `MALLOC_LARGE (empty)` and `MALLOC_SMALL (empty)`, multiplied by 16 KiB per page. In both short runs, these regions grew by almost the entire observed increase in RSS. The tools sampled at slightly different times. The longer run has no region samples, so its residual memory still needs investigation.

## Native owner checks at b91b45fa

The [soak probe](../../benches/soak/README.md) ran in two separate processes on the shared M4 Pro with 64 GB, macOS 26.3 and Rust 1.98.0. Both used the debug profile with defaults off, `backend-llamacpp,resource-audit`, a 4096 MiB budget and an eight-second minimum. Each process ran one extra warmup cycle before starting its clock. Counts below exclude that cycle.

| Model | Timed cycles | Time | Contexts released | Model bundles released | Peak charge | Descriptors before → after | Threads before → after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen3 0.6B Q4_K_M](../../benches/results/embedded/soak/b91b45fa-qwen.jsonl) | 9 | 9.002 s | 27 | 18 | 2229 MiB | 8 → 8 | 5 → 4 |
| [Llama 3.2 3B Instruct Q4_K_M](../../benches/results/embedded/soak/b91b45fa-llama.jsonl) | 4 | 8.426 s | 12 | 8 | 3771 MiB | 8 → 8 | 5 → 5 |

The SHA-256 digests were `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a` for Qwen and `6c99cc00ae910f6a532a80022cb4bc1939094527a089c29294b841c0bd87f74d` for Llama. The checker reconciled ten kinds of Gen2 owners and zero idle KV bytes. Both logs failed the 72-hour duration requirement as expected. The pilot and release soaks, backend-internal allocations and GPU lifetime checks remain open.

```sh
for record in benches/results/embedded/soak/*.jsonl; do
  python3 -B benches/soak/check.py "$record" || exit 1
done
```

### Recheck after scheduler changes at cb300f02

Two more debug processes used the same host, models, budget and instrumentation with a 20-second minimum. Every tracked owner balanced after shutdown. Both processes returned to eight descriptors. Qwen went from seven threads to five, and Llama from five to five.

| Model | Timed cycles | Active time | Peak managed charge | Idle RSS range (KiB) | Teardown RSS minus warm baseline (KiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen3](../../benches/results/embedded/soak/cb300f02-qwen.jsonl) | 23 | 20.622 s | 2229 MiB | 173776–185760 | +16304 |
| [Llama 3.2](../../benches/results/embedded/soak/cb300f02-llama.jsonl) | 11 | 21.885 s | 3771 MiB | 174112–179264 | +6416 |

A [longer Qwen run](../../benches/results/embedded/soak/cb300f02-qwen-120s.jsonl) completed 136 timed cycles in 120.702 seconds. Over the last 95 checkpoints, starting 40 seconds into the run, idle RSS stayed between 180336 and 180640 KiB. All 25 checkpoints from 100 seconds onward measured 180640 KiB. Teardown RSS was 17936 KiB above the warmed baseline. All tracked owners balanced, descriptors returned to eight and threads fell from six to five. These observations cover two minutes on one host. They cannot establish the cause of retained memory or rule out slower leaks.

### Five-minute Llama run at 5a86cbd0

The [Llama 3.2 3B log](../../benches/results/embedded/soak/5a86cbd0-llama-300s.jsonl) contains 148 timed cycles over 301.695 seconds on the same shared Mac. The debug build used `--no-default-features --features backend-llamacpp,resource-audit` and the same model digest. Other builds were active. The runtime charged at most 3,771 MiB against 4,096 MiB. Each idle checkpoint recorded zero managed charges and zero cached KV bytes. Excluding warmup, 444 native contexts and 296 model bundles were released. All ten tracked owner types balanced after teardown. Descriptors returned to eight and threads fell from six to five.

The warmed baseline was 175,408 KiB of process RSS. Idle readings ranged from 177,808 to 187,664 KiB. Each of the 67 checkpoints from 180 seconds onward measured 187,584 KiB. Teardown RSS was 187,360 KiB, or 11,952 KiB above baseline. No further growth appeared in those final two minutes. The reason for the retained memory remains unknown.

The [checker](../../benches/soak/README.md) accepted this run as a smoke test and rejected it under both `--require-24h` and `--require-72h`. A separate synthetic boundary test accepts exactly one continuous audited day for the pilot and rejects a log one millisecond short. The duration checks require one run ID with a warmed baseline and final teardown.

## Tool checks at 042421a7

Before the fix, six of 35 live tests failed when LFM2.5 1.2B Q4_K_M was the tool fixture. One answer contained a literal `<|tool_call_start|>` command that the tool handler never received. The planner chose that same GGUF over Qwen for a native-tool requirement. Its template lists the available tools but omits the assistant's prior calls. The [planner and loaded model](../embedded-runtime.md) now check for references to both declarations and call history. The broad compatibility summary still reports tools for that file. This filter can exclude custom templates and cannot prove correct dispatch.

The [native regression](../../tests/live_inference.rs) observed automatic selection of Qwen, rejection of explicit LFM for the same requirement before loading and a matching refusal on a loaded LFM. Ordinary LFM loading still worked. A separate unseeded run with Qwen missed one deferred search. Five interaction tests now use greedy sampling. The swap test uses the separate chat artifact when available so sharing a tool and chat model cannot silently skip the swap.

With Qwen3 0.6B Q4_K_M for chat and tools, Llama 3.2 3B Instruct Q4_K_M for swaps, Qwen3 Embedding 0.6B Q8_0 for embedding and LFM2.5 1.2B Q4_K_M for the negative control, all 36 default-feature live tests ran and passed. The selected suite with resource auditing, compression, Tokio, validation and external API support passed 1,481 tests with 48 ignored. Gen2 Clippy passed with `--no-deps --all-targets --features resource-audit -- -D warnings`.

The earlier clean checkout of `1188c06a` passed the default library tests (1,312 passed, 26 ignored), fit, admission, schema and grammar tests (22 passed, four ignored), DFlash2 API tests (three passed) and doctests (78 passed, four ignored). The benchmark table was current with two rows. At that revision, the full roadmap lint command reported 121 findings in the vendored llama.cpp Rust wrapper. The next [wrapper check](#package-and-wrapper-checks-at-8ac91c95) resolved them.

To repeat the live checks, set `PIO_TEST_MODEL`, `PIO_TEST_SECOND_MODEL`, `PIO_TEST_EMBEDDER` and `GEN2_TEST_LFM2` to those files. Scan the output for skip messages before counting passes.

```sh
PIO_TEST_TOOL_MODEL="$PIO_TEST_MODEL" cargo test --locked --test live_inference -- \
  --include-ignored --test-threads=1 --nocapture
```

## Package and wrapper checks at 8ac91c95

The full `cargo clippy --locked --all-targets -- -D warnings` check passed on the shared M4 Pro with Rust 1.98.0. CI now runs that command and the wrapper tests. All 22 wrapper tests passed, including invalid PCM alignment, partial samples, schema conversion recovery, log continuation and the GGUF vocabulary fixture in the pinned llama.cpp submodule. Run these tests in a checkout with that submodule initialized. The standalone packaged Rust wrapper lacks the sibling fixture.

The default library suite passed 1,312 tests with 26 ignored. Doctests passed 78 with four ignored. Fit, admission, schema, grammar, selection and DFlash2 API tests passed 41 with 11 ignored. The full live replay passed 36 with no ignored tests or skip messages.

Three [standalone consumers](../../tools/package/local-smoke.json) returned the same greedy Qwen3 0.6B reply offline. Each linked Gen2 by path with `backend-llamacpp` and defaults disabled. Each used a populated Cargo cache on macOS 26.3. The first source run exported the native package. The second reused the local target. The third used `--fresh-lock` and a new target. Other builds overlapped. These timings include different cache states and cannot establish a speedup or an independent developer's onboarding time.

| Native code | Consumer dependencies | Build | Stripped bytes | Launch through shutdown |
| --- | --- | ---: | ---: | ---: |
| Source | Seeded, new target | 137.70 s | 34,788,016 | 12.99 s |
| Prebuilt | Seeded, reused target | 4.38 s | 34,788,016 | 1.24 s |
| Prebuilt | Fresh offline resolution, new target | 91.80 s | 35,992,608 | 1.42 s |

The importer rejected a missing manifest, seven incompatible manifest fields and changed bindings. The fresh consumer resolved serde, serde_core and serde_derive 1.0.230 plus pin-project-lite 0.2.19. The checkout lockfile still pins the four yanked versions listed above.

## Optional tools and replay

The host check caught a regression after the live suite passed. At `8ac91c95`, the Pio worker offered tools during a full-context turn. Requiring native tool history for that offer caused the rebuilt turn to return `Unsupported`. At `8da6d352`, the same host matched 20 of 20 rebuilt replies and reused 16 turns. Two fresh paired profiles also completed the socket checks. Both standalone consumers reproduced the same reply with their original lockfiles.

- `TOOL_DECLARATIONS` lets a turn offer tools and accept ordinary text. `ToolChoice::Auto` checks that capability when the turn has declarations.
- `NATIVE_TOOLS` also checks for assistant tool-call history. A required or named call still needs the corresponding enforcement capability.
- A template with declarations but no reference to `tool_calls` could turn a historical assistant call into empty text. At `ebf7f9ee`, the [template test](../../src/backend/common/chat_template.rs) verifies that the prior name, arguments, ID and result appear in message content with or without a fresh offer. This preserves the input history. It does not implement a parser for LFM's native output format.
- At `2fec16c6`, literal `</think>` and `<|im_end|>` markers inside the serialized history no longer reach the template as control text. A regression test parses the rendered JSON and compares the original argument, call ID and result.
- At `0deebbd6`, a new tool instruction follows the completed JSON object when the last message is a tool result. The regression test decodes the original result and ID separately from the instruction.

## Release replay at 0deebbd6

Cargo compiled all three [staged archives](../../tools/package/local-smoke.json) in a clean checkout. The dry run stopped before upload. The two offline prebuilt consumers returned the same answer with unchanged lockfile hashes. The [Pio checks](../../tools/hosts/qualification.md#paired-local-sockets-at-0deebbd6) used the same native manifest and wrapper. With the historical call visible, both conversation paths counted 9,086 prompt tokens in this run. At `8da6d352` they counted 7,680 each. The invocation IDs vary across runs.

The default library suite passed 1,314 tests with 26 ignored, doctests passed 78 with four ignored, and the selected interface suites passed 41 with 11 ignored. All 36 default-feature live tests ran and passed. With resource auditing, snapshot compression, Tokio, validation and the external API, 1,485 selected tests passed and 49 were ignored. Strict all-target Clippy passed with and without resource auditing. With default features disabled and `backend-external-api,tokio,agent` enabled, 1,540 tests passed with 19 ignored. The two-row benchmark table passed the 90-day check. These suites overlap.

## Per-turn waits and calibrated lengths

The controller exposes [disjoint waits](../embedded-runtime.md#explain-where-an-admitted-turn-waited) after slot release. A deterministic test partitions a simulated schedule into 33 µs of host deferral, 10 µs of permit contention and 37 µs of other work. Repeated polling adds no time. With an injected pause signal, two single-model Metal probes at `910c3f91` attributed 122,137 µs on Qwen and 275,519 µs on Llama to the host. Each recorded zero permit time and zero competing-turn time. Both paused while serving two local requests, then resumed on promotion. Host deferral takes precedence when another turn runs during a pause. These observations measure scheduling behavior under uncontrolled load.

At the same revision, nine gated or deterministic tests ran 20 times with two test threads. All 180 invocations passed. They covered priority updates, prompt abandonment, host suspension, GPU waits and a foreground request submitted during a background batch. A prior run exposed a test that assumed the nonblocking host publisher always succeeded. The test now retries a current observation with a bounded timeout.

The [forecast replay](../../tests/latency_forecast.rs) at `f553b345` uses the public estimator with 30 matched successful observations. All four archived natural-reply forecasts reproduced their original lengths and completion estimates. The lower medians were 18 tokens on Qwen and 24 on Llama with a ceiling of 64. This estimator assumes one visible token per delivery. A separate [calibration test](../../tests/calibration.rs) checks the two energy thresholds with exact window totals. Rounding before comparison had accepted 3,152 µJ against 3,001 µJ, just above the allowed 5% increase. The energy inputs are synthetic.

The selected combined suite at `f553b345` passed 1,517 cases with 54 ignored. The external API, Tokio and agent configuration with default features disabled passed 1,566 with 19 ignored, including the previously failed host publication case. Strict all-target Clippy passed with resource auditing. Two independently locked consumers matched the expected Qwen reply. The controller regression at `910c3f91` also passed all 36 live inference cases, 1,338 default library cases with 28 ignored, 78 doctests with four ignored and 42 interface cases with 11 ignored. The suites overlap. The archived workload checker verified all 11 latency files and reproduced the eight pressure rows above.

## Slow stream readers at 5f522470

On `f82ee08a`, a [four-slot local stream](../../src/controller/tests/soak.rs) lost 13 of 16 text fragments and its terminal event while another conversation finished normally. The same test at `5f522470` delivered the entire reply with zero drops. [Local streams](../embedded-runtime.md#slow-stream-readers) now stop pulling from the backend when the data queue fills. Separate control capacity lets the controller terminate a full stream. The turn keeps its context slot. Applications supplying a raw controller channel still own its delivery policy.

Ten targeted tests passed 25 consecutive times with four test threads. They exercised cancellation before reading, reuse after cancellation, disconnect, timeout, mixed output with a decoder error, both Tokio buffers, context notices, the original reproducer and raw compatibility. The Tokio case checked all 1,536 text fragments in order before accepting a single finish event. In the [priority check](../../src/controller/tests/lifecycle.rs), a background reader consumed a queued event during a gated foreground pull. After an 80 ms hold, the waiting background turn ran before the next foreground pull. This exercises the 64 ms aging rule at one decision boundary.

The [native test](../../tests/live_inference.rs) uses a single local model with two active sessions, automatic GPU offload, a 2,048-token context and a shared GPU permit. It withholds reads from a checked JSON turn until the permit counters stop changing for 50 ms. It finishes a second request before reading and validating the exact 720-character string. The two quotes account for the extra output tokens in these runs.

| Model | GPU grants at pause → after peer | Text events / decoded tokens | Consumer wait |
| --- | ---: | ---: | ---: |
| Qwen3 0.6B Q4_K_M | 512 → 526 | 722 / 722 | 152,236 µs |
| Llama 3.2 3B Instruct Q4_K_M | 512 → 538 | 722 / 722 | 494,878 µs |

Both recorded zero host, permit and other-turn wait during the full-queue interval. Consumer wait includes the deliberate pause and the peer request. These are individual functional checks on a shared 64 GB M4 Pro running macOS 26.3. Other builds and pressure checks overlapped the runs. They establish neither a latency bound nor sustained fairness.

To repeat with each model, set `PIO_TEST_MODEL` to its local path and run the following in the debug profile.

```sh
features=snapshot-compression,tokio,validation,backend-external-api,resource-audit
cargo test --locked --features "$features" --lib -- \
  an_aged_background_reader full_stream a_slow_public_reader a_one_slot_stream \
  unpolled_async_output a_slow_receiver_does the_bridge_is_bounded microphone_acceptance
cargo test --locked --features "$features" --test live_inference -- \
  a_stalled_checked_stream --ignored --nocapture
```

In separate [pressure checks](../../benches/soak/README.md), each process requested at least 20 seconds of activity with `GEN2_SOAK_ANALYSIS=1` and `GEN2_SOAK_PRESSURE=1` in the instrumented debug build. Each completed two timed cycles after warmup, validated six analyses, trimmed the cache twice, readmitted it once and balanced all ten tracked owner categories at shutdown. Every idle sample recorded zero managed charges, KV bytes and active sessions. Both processes returned to eight descriptors. The resident memory changes below warrant a longer observation.

| Run | Active time | Peak managed charge of 4,096 MiB | RSS change from warm baseline to teardown |
| --- | ---: | ---: | ---: |
| [Qwen](../../benches/results/embedded/soak/5f522470-qwen-pressure.jsonl) | 23.147 s | 1,685 MiB | +23,392 KiB |
| [Llama](../../benches/results/embedded/soak/5f522470-llama-pressure.jsonl) | 58.824 s | 3,227 MiB | +7,296 KiB |

Both logs passed the smoke checker and failed the 24-hour duration check as expected. The 24-hour pilot and 72-hour release observations remain open.

At this revision the combined library and selected integration suites passed 1,556 tests with 64 ignored. All 41 live inference tests ran and passed with local models. The default library suite passed 1,363 with 28 ignored. The external API and validation build with defaults disabled passed 1,265 with five ignored. Documentation tests passed 86 with four ignored. Strict all-target Clippy passed for the default and combined features. The suites overlap.

## Node.js consumer at 5f723a36

The [Node.js package](../../bindings/gen2-node/README.md) builds a Node-API bridge against the v1 header. Supply a matching Gen2 shared library and approved local GGUFs. One worker holds one conversation handle. The Rust planner owns selection and recovery. Slow readers pull one event at a time. During a live stream, 32 of 512 simultaneous report queries succeeded and the abort signal stopped the turn. On an idle handle, 480 of 512 queries returned busy. Closing with outstanding queries rejected them all.

On macOS 26.3 arm64, the [consumer test](../../bindings/gen2-node/tests/consumer.test.cjs) ran from an offline npm install in a fresh directory. The package and header came from a clean Git archive. Node 22.16.0 and 25.9.0 each passed all ten cases with the local llama.cpp ABI. Qwen3 0.6B supplied the live replies. Llama 3.2 3B Instruct supplied the larger approved candidate. On 22.16.0 with the external-only build, seven passed and three local-model tests were skipped. The Linux CI step uses the external-only build without model files. Its commands ran locally using the macOS library name. A Linux result is still outstanding.

A Qwen candidate scored 10 was refused at a quality floor of 80. Boxed non-finite numbers and invalid dates once bypassed that check during JSON serialization. The binding now rejects them before the planner sees the catalog.

The tests cover ABI mismatch, failed loads, catalog verification, busy and stale handles, pressure denial, context recovery, cancellation before and after output, interrupted reads and session reuse. Timers ran on the main thread during model load. This observation establishes no latency bound. A strict TypeScript 5.9.3 consumer compiled and ran the declined-load path. The C11, C++17 and Python consumers also passed against the same default library. The guide returned `B-219` on Qwen in a temporary app. This automated run supplies no independent onboarding time.

Two local launches used the same [five orders](../../bindings/gen2-node/examples/check-orders.mjs) in one conversation per model. The first was an exploratory script and the second ran the checked-in example. All 30 generations stopped normally. The host required the trimmed reply to equal the order reference.

| Model, Q4_K_M | Exact matches on first launch | Exact matches on second launch |
| --- | ---: | ---: |
| Qwen3 0.6B | 5/5 | 5/5 |
| Llama 3.2 3B Instruct | 5/5 | 5/5 |
| LFM2.5 1.2B Instruct | 2/5 | 3/5 |

The second LFM2.5 run exited with status 1 as designed. The cases share context and repeat the same inputs. They cannot establish a model quality floor. The Node interface streams ordinary text. The Rust checks below use explicit output contracts.

## Checked streaming and task calibration

At `9d0a7970` the optional `validation` feature binds a JSON schema or the effective tool choice before dispatch. [Prepared streams](../embedded-runtime.md#stream-a-checked-result) expose provisional events and withhold the raw `Finished` event. Consuming `finish` checks the assembled response once. Ordinary streams keep their existing events. The [example](../../examples/validated_stream.rs) introduced in `1f7600d6` returned `B-219` with Qwen, Llama and LFM2.5 and printed only the accepted value to stdout.

With execution history enabled, an analysis can show `Pending` between generation and validation. Read it again after finishing to see the outcome. A previous snapshot stays unchanged. Dropping an unchecked stream or encountering a generation error leaves the check `Skipped`. The report omits content and records preparation and check time separately. The host decides whether the result solves the task and whether to execute a proposed tool.

The [interruption test](../../tests/request_schema.rs) at `fb6e535c` ran on CPU with a 2,048-token context. It covered Qwen3 0.6B, Llama 3.2 3B Instruct and LFM2.5 1.2B Instruct, each in Q4_K_M. The two-token cutoff and cancellation after the first text fragment each preserved partial text and the original finish reason. Gen2 rejected both interruptions. After the host removed the rejected replies, all three models returned the newly constrained value. On Qwen, the [Tokio tool test](../../tests/live_inference.rs) validated one weather proposal for Paris without executing it. [Local mock tests](../../tests/validated.rs) cover missing calls, cancellation and dropping a stream after draining it.

The [copy fixture](../../tests/calibration_matrix.rs) repeated the [ten-phrase comparison](../../benches/results/embedded/README.md#check-a-structured-answer-on-the-same-phrases) with a 64-token cap, greedy sampling and reasoning disabled. All 40 responses passed structural checks. With an unrestricted string field, Llama copied 10 of 10 correctly and Qwen copied 6 of 10. When the schema listed all ten phrases, both models copied 10 of 10 correctly. The repeat run on this host reproduced those counts.

`Measurement::validated_json` produced 36 successful timing samples and four failures using the host verdict. The cost includes synchronous preparation and Gen2’s terminal check. The helper checks that text-event and completion-token totals match and rejects reasoning or tool events. One token per delivery is a modeling assumption. Matching totals cannot establish the boundaries of each token. Time spent waiting for the caller, running host rules and scheduling the async check needs separate measurement. This run supplied no memory peak or energy observations and promoted no policy.

At `fb6e535c`, the combined library and integration selection passed 1,549 tests with 64 ignored. A separate serial run of `live_inference` passed all 40 cases with no skips. All three models passed all eight request-schema tests, strict capability preflight and the ordinary no-draft check. The schema runs share three model-independent tests. Counts from different runs overlap. The Gemma 270M grammar ownership check and pinned phone admission check remain unverified here. The desktop LFM2.5 file (SHA-256 `856aeee6d85ac684b1db8dee48795b44fc06731ecda03aee36ece682413a9b9a`) is 730,895,584 bytes. The [phone fixture](../../tests/local_admission.rs) requires 730,895,168 bytes and a different digest.

Set the [two pinned model paths](#repeat-the-checks) and point `GEN2_TEST_LFM2` at the desktop LFM2.5 file. The copy test compares only Qwen and Llama and verifies both hashes. Keep Qwen in `PIO_TEST_MODEL` for the weather tool test.

```sh
features=tokio,validation,backend-external-api,snapshot-compression,resource-audit
for model in "$PIO_TEST_MODEL" "$PIO_TEST_SECOND_MODEL" "$GEN2_TEST_LFM2"; do
  PIO_TEST_MODEL="$model" cargo test --locked --offline --features "$features" \
    --test request_schema --test request_capabilities --test dflash2_public \
    -- --include-ignored --test-threads=1
done
cargo test --locked --offline --features "$features" --test live_inference \
  prepared_tool_stream -- --ignored --test-threads=1
cargo test --locked --offline --features "$features" --test calibration_matrix \
  validate_copy -- --ignored --nocapture --test-threads=1
```

## Reversible snapshot suspension

Since `93d69f70`, workers can release scoped KV memory under host pressure and reserve it again after cooldown. A blocked disk read kept its rounded staging charge through suspension. Clearing while suspended still removed the disk files. A scripted admission race checked that resuming and a competing reservation cannot spend the same capacity.

At `7298ed63` the planner began proposing the same release for a load under an explicit `Degradation::SuspendSnapshots` policy. The [recovery tests](../../src/api/switching_tests.rs) cover stale approval, cancellation, deadlines, insufficient relief, ordering against model eviction and a failed load after release. See the [worker guide](../embedded-runtime.md#release-snapshot-memory-under-pressure).

At `3ebed04b` a constrained host signal stopped optional scoped saves and preloads of evicted text and image models before the worker ran. A pressure notification during a simulated capture prevented publication to memory or disk. Existing scoped prompt entries still served concurrent requests under a serious thermal sample. At `c5c1b303` a lower-level idle unload followed by a refused preload also reconciled the model charge. The [scripted test](../../src/api/runtime/host.rs) reproduced 512 MiB still charged after unload, then verified zero after refusal and 512 MiB after a foreground restore.

The [cache tests](../../tests/kv_cache.rs) and [prefill test](../../tests/host_pressure.rs) ran on Qwen3 0.6B Q4_K_M and Llama 3.2 3B Instruct Q4_K_M with CPU execution and 2,048-token contexts on the reference Mac.

- A 1 MiB admission shortfall caused a 128 MiB suspension with no context change. After readmission and model eviction, each model restored one saved snapshot and matched an independent greedy continuation. The first version of the test got the same Qwen answer with zero restores because it had replaced the snapshot. The test now checks the counter too.
- Severe pressure after the first text delta kept the streaming model pinned. Cancellation allowed a subsequent trim to unload it. A normal sample still deferred preloading during cooldown. After cooldown both models answered a new turn in the same session. Both tests ended with zero managed charges.
- Severe pressure after the first cooperative prompt step applied the new batch limit to later prefill steps. Cancellation occurred before any text event. The retained dispatch schedule matched the original preview. Both cases reached zero managed charges after slot release and trim.

At `c5c1b303` the combined suite passed 1,543 tests with 62 ignored. The default library passed 1,357 with 28 ignored. Strict all-target Clippy passed with snapshot compression and resource auditing. The live prefill check ran separately on both models. These counts overlap.

The [pressure soak](../../benches/soak/README.md) used the same debug binary for both [model digests](#native-owner-checks-at-b91b45fa) on the shared M4 Pro, macOS 26.3, Rust 1.98.0. Source and checker hashes match `852fd4e6`. The build disabled default features and enabled `backend-llamacpp,resource-audit`. All runs set `GEN2_SOAK_PRESSURE=1`. The first two used `GEN2_SOAK_ANALYSIS=1` and checked six turn analyses each. The third disabled history and used the default load. Each log contains a warmed baseline, two timed cycles, two trims, one cache readmission and teardown. Each idle checkpoint recorded zero KV bytes, active sessions and managed charges. The Qwen run without history overlapped the Llama run. Use these logs to check behavior only.

| Model and log | Time across both cycles | Bytes before first and second trims | Peak managed charge | RSS change from warmed baseline to teardown |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3 0.6B](../../benches/results/embedded/soak/852fd4e6-qwen-pressure.jsonl) | 20.621 s | 17,666,798 and 17,666,806 | 1,685 MiB | +23,856 KiB |
| [Llama 3.2 3B](../../benches/results/embedded/soak/852fd4e6-llama-pressure.jsonl) | 58.373 s | 19,731,415 and 19,731,419 | 3,227 MiB | +19,120 KiB |
| [Qwen3 0.6B without history](../../benches/results/embedded/soak/852fd4e6-qwen-plain-pressure.jsonl) | 21.272 s | 17,666,817 and 17,666,817 | 2,357 MiB | +18,672 KiB |

The checker reconciled instrumented owners and rejected all three short logs for 24-hour and 72-hour qualification. The RSS deltas warrant a longer observation across many cycles. A zero ledger alone cannot establish leak freedom.

These tests inject host observations. They do not measure physical memory reclamation, OS pressure delivery or cancellation latency.

## Idle release and load outcomes

[ARM prompt batch parity](../../benches/results/embedded/README.md#arm-prompt-batch-parity) resolved the observed Qwen variation across adaptive prompt splits. Both Qwen and Llama matched all reference logits within the tested 8×4 and 8×8 CPU builds on an M4 Pro. All 96 Qwen replies matched across four thread combinations and eviction. The ten isolated recovery reruns passed with four prompt threads. Latency under controlled load, other architectures and additional model families remain open.

On macOS, [fixed-width packing for CPU weights](../../benches/results/embedded/soak/reloads/repack/README.md) lowered median preload through eviction from 347.5 to 178.6 ms for Qwen and 1,732.1 to 618.5 ms for Llama. The median wait from preload through an eight-token answer fell from 522.8 to 340.7 ms and from 2,667.7 to 1,896.4 ms respectively. P95 preload improved on both models while p95 time through the answer increased on both. Generation alone was slower on Llama in the pooled comparison. All 168 packing cases matched the pinned source byte for byte. The planner separates the optimized build's calibration profiles. The ongoing memory pilot at `4848a810` predates this optimization.

At `fe7964c4`, a [scripted backend](../../src/api/runtime/planning/recovery.rs) failed to restore an evicted 4,096-token configuration. A typed allocation failure switched to the approved resident 2,048-token configuration once. A corrupt-file error containing “out of memory” stopped immediately. Cancellation at the point of allocation failure also stopped recovery. [Controller tests](../../src/controller/commands.rs) checked the refused charge before allocation and the legacy error message on restore. The [llama.cpp loader](../../src/backend/llama/loader.rs) can report an ambiguous native failure. Only a backend that identifies the allocation failure explicitly qualifies for that retry.

At `b5cc6aa1`, a backend that explicitly returned `ExecError::Cancelled` during a planned restore produced one cancelled attempt and no retry. The same [scripted tests](../../src/api/runtime/planning/recovery.rs) verified that ordinary restore failures kept their previous error text.

The [Qwen3 0.6B Q4_K_M pressure smoke test](../../benches/results/embedded/soak/fe7964c4-qwen-pressure.jsonl) ran on the shared M4 Pro in the debug profile with `GEN2_SOAK_ANALYSIS=1` and `GEN2_SOAK_PRESSURE=1`. Six cycles in 69.020 seconds checked 18 analyses, six cache trims and five readmissions. The peak managed charge was 1,685 of 4,096 MiB. Tracked owners balanced at teardown. Idle RSS rose across all six samples, from 220,272 to 226,960 KiB. After teardown RSS was 24,304 KiB above the warmed baseline. The [checker](../../benches/soak/README.md) rejected this run for both duration gates.

At `13f461f6`, both preloading a planned handle and generating after eviction [preserved an explicit allocation failure](../../src/api/runtime/planning/recovery.rs). Neither started a session. A [second pressure test](../../benches/results/embedded/soak/13f461f6-qwen-pressure.jsonl) with the same setup completed 11 cycles and checked 33 analyses in 129.596 seconds. Idle RSS rose from 211,248 to 221,728 KiB, then held at that level from cycle 5 through cycle 11. Teardown RSS remained 28,512 KiB above baseline. All tracked owners balanced. These short observations on a shared host leave the 24-hour pilot and 72-hour release check open.

At `944cb99f`, the [load cancellation test](../../tests/load_cancellation.rs) set the cancellation flag when the native weight load finished, before the controller returned the result. The original Qwen3 0.6B CPU load returned success and left 1,103 MiB on the ledger. After the fix, Qwen and Llama 3.2 3B each cancelled a fresh load and an evicted handle restore, both directly and during the authorized retry from 16,384 to 2,048 tokens. The four cases per model left zero charged MiB. Tracked owners returned to their prior counts. A subsequent load generated text with a fresh trace and preserved the restored handle’s ID. A sparse fixture also exercised cancellation on a failed native load.

These debug runs used Q4_K_M weights, one active session and `resource-audit`. Run `cargo test --locked --features resource-audit --test load_cancellation -- --include-ignored` with `PIO_TEST_MODEL` set to a local model. The test checks publication and cleanup. It cannot measure native interruption latency or detect leaks inside a backend.

At `55507172`, the [native Qwen test](../../tests/selection.rs) froze a 4,096-token CPU plan, loaded a different 2,048-token configuration and then committed the original plan. Default admission refused the extra charge. With `EvictIdle` enabled, the retry kept the full 4,096 tokens. Its trace recorded one completed unload and the lower committed total. Committing a previously approved preview when the model already fit caused no further eviction. The original handle restored and reproduced its greedy reply. A second refusal at preview also recovered, and final teardown left the managed ledger at zero.

The [scripted tests](../../src/api/switching_tests.rs) caught an early retry that reduced an automatically selected context to 2,048 tokens. The fix preserved 4,096. The tests also pinned a victim after preview, invalidated a plan by touching a handle and blocked the first of two unloads. During teardown all 200 MiB remained charged. Cancellation stopped the second release and left 100 MiB. A separate load failure retained its completed release in the report.

A [busy image job](../../src/image/tests.rs) survived an attempted text admission. After the image job finished, the same policy could unload its idle context, and the image handle could restore it. A [process-limit test](../../src/api/runtime/admission.rs) refused without eviction when the ledger alone could have fit. These are scripted checks. They establish neither a process footprint bound nor native GPU teardown timing.

At the same revision the default library passed 1,350 tests, the combined feature build passed 1,534 and the external-only build passed 1,573. The run also passed 78 documentation tests, 45 interface checks, 59 external KV tests, 36 live tests and three all-target lint builds. Two historical consumer locks still resolved offline.

The [load report checks](../../tests/selection.rs) cover failed selection, expiration before the first attempt and a file changed after preview, all with history disabled. JSON and display output omit raw errors and file paths. Unknown quantization labels no longer echo caller input. The follow-up run passed 1,468 library tests, 26 integration tests and 15 live checks. The native recovery report matched the load ID, attempts and admission measurements on the subsequent turn.

The [C11 and C++17 consumers](../../bindings/gen2-ffi/tests/consumer.c) read load refusals and retried missing files with both the external-only and llama.cpp libraries. With Qwen they also tested severe pressure and stable successful reports across turns, including cancellation. That revision used one installed file per conversation. [Catalog support](#catalog-selection-across-hosts) followed.

### Regression results for load reports

The runtime and tests matched `e408f48d` during the regression run. The bindings at `51995dd2` ran separately. These Rust configurations overlap.

| Configuration | Passed | Ignored |
| --- | ---: | ---: |
| Default library | 1,350 | 28 |
| Rust documentation | 78 | 4 |
| Selected default interfaces | 46 | 15 |
| Combined library and selected interfaces | 1,535 | 59 |
| External API, Tokio and agents without defaults | 1,573 | 20 |
| External-only KV with compression | 59 | 0 |
| Native inference with local fixtures | 36 | 0 |
| Selected DFlash2, calibration and selection tests | 32 | 18 |

The combined build enabled snapshot compression, Tokio, validation, the external API and resource auditing. Strict Clippy passed with defaults, resource auditing, auditing plus compression and the four selected DFlash2 test targets. The six live Saluki and DFlash2 tests still need the paired models. Two offline consumers kept their lockfiles and reproduced their original Qwen replies. This run reused the existing package controls.

The [instrumented Qwen smoke test](../../benches/soak/README.md) ran two cycles per configuration. Managed idle charges returned to zero after each cycle. All tracked owners balanced at teardown, and open descriptors and threads returned to their warmed counts. Teardown RSS remained 8,480 KiB above baseline with default loading and 8,080 KiB above baseline with history enabled. The latter verified six turn analyses and used a fixed 2,048-token context. The different context settings preclude comparing history overhead. The short runs leave long-term growth unresolved.

## Catalog selection across hosts

JSON previews at `4fd55fb8` include `selected`, the same ID used by Rust, or null on refusal. The first seven rows of the [load report regression table](#regression-results-for-load-reports) reproduced their previous counts, including ignored cases. Both historical lockfiles and Qwen replies matched. The separate DFlash2 configuration was outside this rerun.

The [C ABI at `4d993bf2`](../../bindings/gen2-ffi/README.md#approve-a-local-catalog) accepts host-approved local files, optional digests and scores, and an ordered recovery policy. The [Python tests at `3055a4a2`](../../bindings/gen2-python/tests/test_gen2.py) used CPU placement, Qwen3 0.6B and Llama 3.2 3B, both Q4_K_M. The scores of 80 and 90 are test inputs. The budgets below are managed charges, not process RSS.

| Budget | Requested context | Quality floor | Decision |
| --- | ---: | ---: | --- |
| 8,192 MiB | 2,048 | 80 | Preview chose Llama, estimated at 3,098 MiB |
| 1,551 MiB | 2,048 | 80 | Preview chose Qwen at its estimated charge |
| 1,551 MiB | 2,048 | 85 | Neither candidate met both constraints |
| 1,551 MiB | 16,384 | 80 | Default load refused after one attempt |
| 1,551 MiB | 16,384 | 80 | With 1,536 prompt and 512 output tokens reserved, the retry loaded Qwen at 2,048 and generated a reply |

The last case rejected a 513-token start. The completed turn referenced the load ID from the successful retry. The tests derive the smaller budget from the local preview so it can change across platforms. The live catalog test exercised context reduction. Live CPU fallback and late switching to a smaller file through the ABI remain unverified.

The Swift probe selected the available file over a higher-scoring missing one on macOS and in the simulator. The macOS JNI probe checked two missing candidates with insufficient or absent quality evidence. It used a separate single-file handle for generation. Both device builds passed [artifact inspection](#mobile-text-hosts).

The [Python wheel](../../bindings/gen2-python/README.md) installed offline in an empty CPython 3.14 environment on macOS arm64. Five repeated runs each passed five tests, including cancellation of a task, early stream exit and a subsequent reply on the same conversation. The README example returned a Brazilian city. The wheel requires a separately built matching native library and local weights. C11 and C++17 passed with both library configurations. The installed wheel passed three tests against the external-only library with the two live tests skipped. It passed all five after rebuilding the default library. The Linux CI job uses the source tree and remains unverified.

## Prepare an empty context for independent text

An eligible [one-shot generation](../embedded-runtime.md#prepare-an-empty-context-before-the-first-request) can ask a resident controller to allocate the empty context before first use. The opt-in reuses the existing spare, scheduling policy and session limit. The [native tests](../../tests/context_reuse/prepare.rs) checked that the next compatible request could use a different input, a thermal veto invalidated preparation, shared prompts refused it and an evicted handle stayed unloaded.

On [three launches per model plus six on-demand first-use controls](../../benches/results/embedded/generation/README.md#prepare-the-empty-context-before-submission), all 420 replies matched. Excluding preparation from the caller’s wait saved a median of 31.1 ms per paired completion for Qwen and 31.5 ms for Llama. Counting it left less than 0.4 ms of median paired difference on each model. Preparation is explicit and needs idle time. These four-token independent calls do not qualify the 2K retained-history target.

The [GPU warmup comparison](../../benches/results/embedded/generation/warm/README.md) measured a separate first request after a synthetic prefill and decode. When input is unknown, prefer empty preparation. Additional GPU work reduced Llama's median wait by about 8 ms in both series, within the variation of the second series. Qwen's difference stayed below 1 ms. Both paths use the same spare. The [ownership test](../../tests/context_ownership.rs) verified one allocation, repeated calls, CPU rejection of synthetic work and disposal after a transient thermal warning on both models.

## Complete replies across text deliveries

A [reply trial](../embedded-runtime.md#measure-replies-with-merged-text-or-reasoning) records elapsed time when several tokens produce one visible event or reasoning precedes visible text. Live appends and complete messages use their verified retained boundaries. The planner will not infer a token rate from these timings. Matched Metal prefill trials can also compare elapsed times across merged text events. Their reasoning exclusion still applies.

In the [writing experiment](../../benches/results/embedded/latency/resident/writing/README.md), the planner could forecast Qwen with Korean instructions using 40 accepted turns per arm. The one-token-per-event check would have kept 20. With English instructions Qwen had only 20 accepted turns even after including merged events. Gen2 withheld that forecast. Llama had enough evidence in both cases. First text arrived within 1.53 ms at p95 after complete preparation on all four workloads. Counting preparation, every total p95 exceeded the corresponding ordinary turn. These are short, repeated writing samples on one M4 Pro. Broader quality, device, energy and hidden-reasoning measurements remain open.

## Verified independent generations

A [trial](../embedded-runtime.md#forecast-independent-generations) can issue a one-shot generation or a conversation turn. It keeps its original planning key and records the exact observation key after a write. The [CPU tests](../../tests/verified_calibration.rs) on Qwen and Llama covered a later unrelated conversation, missing history, preview without execution, cancellation and single use. No report was substituted for a missing request.

The [Metal experiment](../../benches/results/embedded/generation/README.md) used 600 training calls and 300 held-out four-token responses across ten launches. All outputs matched. With the allocation path known, the median across launches of the completion prediction error fell from 34.85% to 2.77% on Qwen and from 15.47% to 2.49% on Llama. One Llama launch missed the ten-point improvement target. These estimates describe the tested prompts on a shared device. Permission to try reuse alone cannot establish availability.

With reuse enabled, [the scheduling preview](../embedded-runtime.md#preview-an-independent-generation) now reports whether the controller has published a spare. A [second experiment](../../benches/results/embedded/generation/README.md#forecast-before-dispatch) scored forecasts saved before execution. All 270 stable previews matched. All 30 deliberate revocations changed the prediction at dispatch and the controller created a new context. The original predictions remained in the score. Across five launches per model the median completion error fell from 29.37% to 2.49% on Qwen and from 11.85% to 2.46% on Llama. Only Qwen met the ten-point improvement criterion on every launch. The forecast cannot reserve a spare or override load and admission policy.

## Verified single-turn trials at bbda116c

The [trial API](../embedded-runtime.md#record-a-verified-trial) in `89c7bbce` binds a verified planner choice to its own load, turn and execution history. The host marks task success and can supply measured peaks and energy. The trial records once or explains why it skipped. Ordinary timing helpers remain available for deliberately contended profiles.

The [invoice example](../../examples/validated_stream.rs) at `bbda116c` checks a single allowed field. In an earlier Qwen run, the model supplied an invented amount and date alongside the correct order reference. Closing the schema excluded those fields during generation and decoding. The plain and digest-verified invocations then emitted only `{"reference":"B-219"}` as provisional JSON and `B-219` on stdout. The wrong digest produced an error and empty stdout. In the combined-feature verified run, setup was 444,224 µs for the load plus 3,630 µs for schema preparation. The terminal check took another 46 µs.

The [CPU checks](../../tests/verified_calibration.rs) exercise fresh and resident planned loads, export and import, sampled memory, one cancellation during generation and an application-rejected answer. The last two count separately from successful timing. A pre-dispatch cancellation, a changed power observation, a missing report, a cold preview followed by a resident hit, an intervening eviction and a disabled table all left the profile untouched. A second turn or record call on a finished trial returned an error. Checked JSON included the actual preparation and validation times. A one-token limit that left JSON incomplete recorded a failure even when the application supplied a positive verdict.

The [GPU test](../../tests/live_inference.rs) withheld reads, completed a peer turn and recovered all 722 text events. The trial returned `Skipped(Consumer)` and the serialized table was unchanged. This confirms that a known full queue cannot inflate a clean decode cost. It cannot detect every short delay below the queue limit.

| Model | Cold CPU setup | Resident CPU setup | GPU consumer wait in separate stalled turn |
| --- | ---: | ---: | ---: |
| Qwen3 0.6B Q4_K_M | 1,957,808 µs | 41,690 µs | 152,489 µs |
| Llama 3.2 3B Instruct Q4_K_M | 2,964,544 µs | 57,724 µs | 416,025 µs |

Each cell describes a single functional check with a 2,048-token context on a shared M4 Pro with 64 GB and macOS 26.3. Runs used the debug profile and overlapped other builds. No energy was supplied. These samples do not qualify a switch or establish a latency target. The application still labels device builds, sampling and cache regimes. Transient changes between host observations may escape detection.

Set `PIO_TEST_MODEL` to each local GGUF and use the following commands. The second requires GPU offload and strict JSON support.

```sh
features=snapshot-compression,tokio,validation,backend-external-api,resource-audit
cargo test --offline --locked --features "$features" --test verified_calibration -- \
  native_trials --ignored --test-threads=1 --nocapture
cargo test --offline --locked --features "$features" --test live_inference -- \
  a_stalled_checked_stream --ignored --nocapture
```

With the combined features, 1,564 library, selected integration and example tests passed and 70 were ignored. With default features, the library and verified calibration suites passed 1,369 with 31 ignored. The external API and validation build with defaults off passed 1,265 with five ignored. Documentation tests passed 86 with four ignored. Both default and combined all-target Clippy passed with warnings denied. These counts overlap. The native checks above ran separately, including the original Qwen profile test. Both commands in the [example guide](../embedded-runtime.md#record-a-verified-trial) ran with the validation feature and returned `B-219`.

## Verified calibration profiles

For a qualified load comparison with a first-visible target, the [planner](../../src/planner/selection.rs) uses p95 from each variant's retained observations to compare how far each prediction exceeds the target. The [boundary test](../../tests/verified_calibration.rs) holds quality equal, gives the challenger a better median and faster completion, and makes the baseline alone meet 100 ms p95. At 110 ms both meet the goal. These are synthetic costs. The [warm measurements](../../benches/results/embedded/latency/README.md#time-inside-the-first-token) include no whole-device energy observations and do not authorize automatic promotion.

At `2311646d` the [profile checks](../../tests/verified_calibration.rs) tied held-out comparisons to verified GGUFs and planner settings. Replacing a challenger under its existing catalog ID dropped a synthetic promotion. Changing a verified draft or its width produced a separate profile. A plain draft override removed verification. Unknown comparison IDs no longer enter diagnostics through the manual API.

The live CPU test loaded Qwen3 0.6B Q4_K_M at 2,048 tokens, generated twice and checked both load commits. The first was cold and the second reused the same resident model. After eviction the original cold key matched again. Both observations survived export and import without raw scope labels, prompts, paths or catalog IDs. A preview can go stale before commit. [Collection guidance](../embedded-runtime.md#bind-a-comparison-to-approved-files) covers the required host checks.

The [paired CPU trial](../../benches/results/embedded/README.md#compare-two-warm-policies-on-unseen-instructions) exposed a task failure. Both models repeated all ten unseen phrases correctly with the original instruction. When asked to copy the words inside brackets, Llama passed two cases and Qwen passed none. All failures preserved the brackets. Static selection chose Qwen. Missing energy measurements prevented a learned switch. Neither model passed the new instruction. Keep these results out of production recommendations.

In the [structured follow-up](../../benches/results/embedded/README.md#check-a-structured-answer-on-the-same-phrases), Qwen produced ten valid string fields with six correct values. Both models selected all ten correct values when the schema limited the field to the same ten phrases. The follow-up reused the cases and changed the task, prompt and token cap. Host validation remains necessary.

The runtime regression at `2311646d` passed the following checks. Counts overlap across builds. The matrix test was added and run separately.

| Configuration | Passed | Ignored |
| --- | ---: | ---: |
| Default library | 1,342 | 28 |
| Documentation | 78 | 4 |
| Selected default interfaces | 45 | 14 |
| Combined features and selected interfaces | 1,526 | 58 |
| External-only suite | 1,573 | 20 |
| External-only KV tests with compression | 59 | 0 |
| Native inference with local fixtures | 36 | 0 |
| DFlash2 selection, profiles and public tests | 31 | 17 |

Strict all-target Clippy passed with defaults, resource auditing, and auditing plus snapshot compression. The two previous consumer lockfiles reproduced their replies. Package and mobile evidence remains tied to the earlier revisions below.

## Sampled memory limits

The [planner tests](../../tests/selection.rs) inject peak measurements to check both sides of a calibrated comparison. A managed total one byte above the request limit or a process total exactly at the ceiling excludes the matching variant. A fresh plan, `generate` and a smaller-model retry all respected a recorded overrun when a late working reservation ruled out the other model. After the high observation expired, a new request loaded Qwen and generated text. These checks use injected costs and make no claim about relative speed or energy.

The [native sampling test](../../tests/latency_forecast.rs) ran in separate debug processes on a shared M4 Pro. Both [fixtures](../../benches/results/embedded/latency/README.md) offloaded 29 of 29 layers to Metal. The test sampled after load, at the first nonempty text event and after 16 greedy tokens. It exported and reimported each successful observation and verified the two maxima. All values are bytes.

| Fixture | Managed maximum | Process after load | Process maximum through first text | Process maximum through finish |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | 1,631,584,256 | 597,409,792 | 848,969,728 | 849,149,952 |
| Llama 3.2 3B | 3,248,488,448 | 2,231,746,560 | 2,482,716,672 | 2,482,733,056 |

These three samples per model can miss brief spikes. Managed charges represent reservations across the runtime. Process RSS includes unrelated host memory and does not measure all device allocations. An isolated 128 MiB mapping check also confirmed that the live process estimate declined after unmapping. To repeat with each model, set `PIO_TEST_MODEL` and run the following commands separately.

```sh
cargo test --locked --test latency_forecast -- native_sampled_memory --ignored --nocapture
cargo test --locked --lib -- snapshot_tracks_released_pages --ignored --test-threads=1
```

## Choose models by completion time

The optional [completion target](../embedded-runtime.md#choose-a-model-for-a-completion-target) ranks eligible models by lateness before quality and cost. A first-visible target takes precedence. The detailed preview and load commit show the target and the source of each estimate. [Static tests](../../tests/selection.rs) exercise missing data, overflow, power saving, candidate ordering, recovery and quality floors. [Calibration tests](../../tests/verified_calibration.rs) check whole-turn p95 with one and eight tokens, including validation. The native resident-handle check uses synthetic costs and verifies the decision through EXPLAIN ANALYZE.

The [CPU extraction experiment](../../benches/results/embedded/energy/deadlines/README.md) checks actual routing, exact JSON answers and time through validation. A profile measured with a different prompt template missed the 600 ms target on 24 of 30 requests in one process. Keep per-template measurements separate. The application still supplies the workload label.

### Measured replies with a fixed output cap

[Fresh-session reply selection](../../benches/results/embedded/energy/replies/README.md) compared two CPU models at a 32-token limit with 10- and 16-token answers. Both launches chose Qwen over the static Llama choice. Caller p95 fell from 1,590 to 269 ms and from 1,916 to 331 ms. Each model passed 68 checks across six copying inputs withheld from calibration. Neither model completed one within 100 ms. The live test checked the text and committed load decisions. Offline replay verified the recorded outcomes, both comparison windows, pooled p95s and energy. Free-form answers and other devices remain unqualified.

### Catalog advice before promotion

[`review_verified_replies`](../embedded-runtime.md#preview-every-eligible-model-for-a-complete-reply) compares each eligible challenger with the static winner of one frozen plan. It preserves the original request. In [two CPU launches](../../benches/results/embedded/energy/replies/catalog/README.md), the static choice was Llama 3.2 3B and the recommendation was Qwen3 0.6B with F16 KV. With 18 held-out copies per configuration per launch, the Q8 cache gave Qwen a slightly faster median and a slower worst case. Both measured comparisons matched independent two-model plans. Reviews on a frozen preview took 11.7 and 12.7 microseconds at the median. The six held-out inputs use a single copy task. Different devices, other prompt families and deployment remain unqualified.

### Opt-in qualification for one feature

[Qualified reply plans](../embedded-runtime.md#require-an-independent-check-before-switching-models) freeze the training suggestion and test only that model against the original control on a separate workload. The [shared M4 Pro runs](../../benches/results/embedded/energy/replies/qualification/README.md) selected Qwen F16 for copying and retained Llama for status extraction. In two dispatch launches per feature, each qualified arm passed 18/18 each time. Forcing the faster model on extraction passed 0/18 both times. Copy medians fell from 916.6 to 116.3 ms and from 843.6 to 113.5 ms. Qualified copy p95 varied from 1,387.1 to 146.5 ms. No measured dispatch finished under 100 ms. These are small, fresh-session CPU tests on one shared device. Separate device profiles, application-level quality checks and independent live runs remain open before wider use.

With [both deadlines set](../embedded-runtime.md#protect-both-deadlines-when-switching-models), each challenger must match or exceed the control’s same-turn hits in both training windows and again on the holdout. A test with synthetic timings forced a holdout veto and verified the reason after a real Qwen CPU load and reply. In the [native replay](../../benches/results/embedded/energy/replies/qualification/deadlines/README.md), Gen2 again chose Qwen for copying and Llama for extraction. The selected models returned 108/108 correct answers across three dispatch runs, including a [new copy holdout](../../benches/results/embedded/energy/replies/qualification/deadlines/README.md#collect-the-copy-holdout-with-both-targets). No measured call met both 80 ms to first text and 100 ms to completion. These CPU trials verify the choices and expose the missed targets. Neither live workload triggered a deadline veto.

## Calibrated placement through a complete reply

At `b1604ff5`, a qualified balanced pair ranks by measured completion p95 for every matched output bucket after first-visible lateness and quality. [Verified planner tests](../../tests/verified_calibration.rs) cover a case where a linear estimate and p95 prefer different variants, a binding first-text target, quality, power saving and a changed output length. Qualification checks two windows separately, then the planner ranks using the pooled 60 observations. Static requests keep their supplied costs.

On a shared M4 Pro, [two fresh processes](../../benches/results/embedded/energy/placement.md) loaded Qwen3 0.6B Q4_K_M on CPU and Metal, imported verified evidence from prior launches and executed the catalog choice on 30 packing lists each. The static policy chose CPU. Calibrated planning chose Metal. P95 time through the correct checked result fell from 113.14 to 81.65 ms and from 114.85 to 81.30 ms. All 120 values were correct. Both linear and p95 forecasts preferred Metal, so the speedup measures calibration against static placement. The task used warm weights, a ten-choice JSON field and repeated inputs across launches. Whole-device energy, cold placement and other device profiles remain open.

### One resident placement

A [mixed-residency test](../../benches/results/embedded/energy/mixed/README.md) kept the CPU placement resident and evicted Metal before every request. The two verified comparisons correctly kept the original control. Speed improved on CPU, but its measured process energy exceeded the allowed increase. In a separate comparison, supplying the old warm costs only for resident models selected CPU and cut caller p95 from 518 to 208 ms and from 497 to 180 ms. Process energy rose 25% and 32%. All 120 receipt values matched their expected items. The workload, power measurement and hardware limit these results to an explicit deployment choice.

[`Request::explain_detailed`](../embedded-runtime.md#inspect-a-calibration-decision) and the corresponding load commit expose both 30-turn windows. The [replay](../../tests/calibration_matrix/residency.rs) checks all four p95 gains and energy vetoes from the recorded trials. The [boundary tests](../../tests/calibration.rs) cover one microjoule over the allowed total and improvements on different metrics across the windows.

## Retained conversation forecasts

The [live append forecast](../../benches/results/embedded/latency/resident/forecast/README.md) distinguishes ordinary from prepared input by observed native work. Across 60 held-out turns per model, median absolute percentage error for completion from dispatch fell from 20.07% to 5.54% on Qwen and 28.87% to 5.64% on Llama. Both sets include ten drafts withdrawn after preview. Those stale estimates missed the 15% target on both models. The application still supplies a comparable workload and expected input shape. The planner skips conflicting native evidence and keeps the prior setup interval available for load-inclusive forecasts. The [guide](../embedded-runtime.md#forecast-a-live-conversation) shows how to collect an observation and use it on a later turn.

The [streaming follow-up](../../benches/results/embedded/latency/resident/forecast/live/README.md) refreshed the forecast from actual prefix reuse before first text on 120 of 120 held-out turns. For the ten withdrawals per model in these new runs, median absolute completion error fell from 37.87% to 5.92% on Qwen and 51.73% to 5.22% on Llama. A separate partial edit on each model returned text without an estimate for the unseen input size. The [opt-in API](../embedded-runtime.md#refresh-the-forecast-during-a-live-turn) needs execution history and a verified workload key.

On the same 30 prepared requests per model, first-text p95 from dispatch was 11.4 ms on Qwen and 30.3 ms on Llama. Completion p95 for 16 tokens was 85.8 and 246.5 ms respectively. Preparation moved prompt work ahead of submission. Long responses, the reference 32-token prompt addition, cold loads and unattended selection still need independent evidence.

## Complete messages on a live session

The [complete-message measurements](../../benches/results/embedded/latency/resident/message/README.md) cover two launches each on Qwen and Llama. All 120 measured groups preserved the same greedy output across a warm append, a stable prefix and a full match. At the verified boundary, a full match retained 190/190 or 204/204 rendered tokens. The report requires a native position check and zero foreground prefill for this calibration profile.

First-text p95 was 1.71–1.83 ms on Qwen and 1.65–3.55 ms on Llama after preparation. The worker consumed 83–304 ms at p95. Against the stable prefix, 16-token completion p95 improved on Llama and regressed on Qwen. All 60 measured cancellations after visible text released the slot in under 20 ms. The [2K warm append and stops during prefill](../../benches/results/embedded/latency/stops/README.md) remain separate release checks.

### Predict a prepared reply before submission

The [complete-message forecast](../../benches/results/embedded/latency/resident/message/forecast/README.md) used a live hint and the original verified workload key. With four-token batches on the worker and the foreground turn, both launches on each model matched greedy text across all 180 pairs. A polling observer received the refreshed prediction before first text on all 120 held-out turns. Median absolute completion error as a percentage of elapsed time fell from 8.03% to 6.32% on Qwen and from 6.43% to 5.52% on Llama. The forecast changed only on the ten late withdrawals per model.

Two preliminary Qwen runs gave different text between ordinary and prepared execution. The separate diagnostic also observed differing ordinary replies with no preparation. The tested fixed batch limit requires explicit runtime opt-in. The evidence covers a single writing family and excludes worker time from dispatch latency.

## Forecasts across model configurations

The [verified variant matrix](../../benches/results/embedded/generation/variants/README.md) reproduced a one-shot forecast from the wrong KV precision. The planner now checks the fingerprint and context from the verified load. Two Metal runs each trained nine profiles, returned all nine matching predictions and withheld all 18 mismatches. All prepared streams completed, including the six per run without a forecast. The Q8 weight file was re-encoded from Q4 solely to exercise artifact identity. Quality and speed comparisons between these files remain untested.

## One-token completion

The [whole-turn forecast](../embedded-runtime.md#forecast-a-complete-reply) includes work after a one-token answer. For a qualified pair in balanced mode, the planner ranks one-token completion by measured p95 after first-visible lateness and quality. A [verified catalog test](../../tests/verified_calibration.rs) checks the selected plan, the first-text override, power saving and EXPLAIN using synthetic measurements.

[Eight live Metal launches](../../benches/results/embedded/latency/README.md#first-text-and-completion-for-one-token-replies) repeated four unseen digit prompts. Llama answered every check correctly. Its median caller completion ranged from 217 to 220 ms with Gen2's built-in prompt and 135 to 141 ms without it. Qwen answered half correctly with the prompt and none without. The [runtime setting](../embedded-runtime.md#choose-the-applications-prompt-context) is opt-in. Verified keys now isolate the effective setting, including the legacy process override. Previously generated verified keys require fresh evidence. Energy and live variant promotion remain untested here.

## Generation before submission

The [background generation comparison](../../benches/results/embedded/generation/lead-time/README.md) timed 400 checked 16-token replies across two launches per model. With 500 ms of requested lead time and an exact prompt, 40 of 40 Qwen replies and 34 of 40 Llama replies passed validation within 100 ms of submission. With 75 ms the counts were 36 and zero. All 160 edited requests discarded the obsolete preview and returned correct fresh text. None met 100 ms. This uses host-supplied predictions on one copy task. Automatic selection still needs evidence on real match rates, contention, abandoned requests and power.

## Decode work and sampling

[Greedy sampling inside the inference graph](../../benches/results/embedded/decode/README.md#greedy-selection-inside-the-inference-graph) reproduced all 64 token IDs on 60 paired story continuations. Qwen reached token 16 in a median 83.4 ms with host sampling and 85.9 ms with backend sampling. Llama took 358.1 and 340.3 ms respectively. The clock includes the prompt pass and excludes delivery. Longer replies still required 63 single-token passes after prefill. The shared-host results do not support a default change.

`ReplyForecast` now reports `after_first_p50` and `after_first_p95` from each reply's remaining generation, delivery and validation time. The [prepared writing replay](../../benches/results/embedded/latency/resident/message/forecast/README.md#what-remains-after-first-text) measured p95 of 71.3 ms after first text on Qwen and 228.9 ms on Llama. All 30 prepared continuations on Qwen and none on Llama finished under 100 ms from dispatch. [Extending a partial draft](../../benches/results/embedded/latency/resident/growing/README.md#which-replies-finished-within-100-ms) showed the same split across 24 turns each. The diagnostic leaves selection and the stored calibration format unchanged.

The [first-sample measurements](../../benches/results/embedded/latency/README.md#time-inside-the-first-token) include every measured group from three processes per model. On Llama the first sampling call took a median 87.4% of the wait for text. It includes waiting for outstanding prompt logits. Advancing the context took a median 1.14 ms. Even subtracting that interval on every turn left first-text p95 at 102.4 ms. Gen2 still advances the context before delivering a token. The 100 ms target remains open on the reference Llama model. The launches shared a machine with other workloads.

The [direct greedy scan](../../benches/results/embedded/decode/README.md#complete-generations-with-direct-greedy-selection) remains behind `llama-direct-greedy`. It reduced CPU selection time on a fixed row of logits. In the larger M4 Pro comparison, 64-token median completion improved by 1.3% on Qwen but worsened by 3.1% on Llama. Llama p95 also rose by 37.4% as host load increased. The original native sampler remains the default. Replay verified 192 measured pairs across both comparisons. The comparison checks output equality on capped replies. Task success and a general latency improvement remain unproven.

With execution history enabled, `explain_analyze` publishes backend call timings and optional DFlash2 block totals on controller release. In [paired runs on the M4 Pro](../../benches/results/embedded/decode/README.md), the controller spent a median 83.9% of total time inside backend calls on Qwen and 80.2% on Llama for 64-token output. Every measured reply matched across the 72 pairs. The measurements do not isolate GPU time. The cost of enabling history was inconclusive under changing host load.

The [native control](../../src/backend/llama/session/control.rs) originally repeated an acceptance already performed by the native sampler. Gen2 made the same mistake. Once the control accepted each token once, a 64-token frequency penalty window with a 0.8 penalty exposed output differences at byte 210 on Qwen and 165 on Llama. After `2d0959ae` both 128-token greedy outputs matched native sampling with and without the penalty. The masked grammar path explicitly accepts its chosen token after applying the sampler. A rejected draft leaves a sampled correction outside the verified KV prefix. Unit tests cover mismatch after two accepted proposals, end of generation, full acceptance and clipping to the output budget. A live target and draft are still required to qualify this path.

### Prompt lookup on retained conversations

On [fully prepared copies](../../benches/results/embedded/lookup/message/README.md), the controller checked native scores and selected a width without a foreground prompt batch. Qwen's 16-token completion p95 fell from 81.67 to 31.01 ms under the 20 ms policy. Llama stayed on ordinary decoding at 20 ms. At 100 ms its completion p95 fell from 212.60 to 80.77 ms, while cancellation to release rose from 15.59 to 22.80 ms. Preparation happened before submission. The [runtime guide](../embedded-runtime.md#finish-a-prepared-copy-faster) covers the two independent profiles and unfinished verification counts. The measurements cover one shared device and one copy task.

[Measured proposal widths](../../benches/results/embedded/lookup/retained/README.md) now apply to a single [retained turn](../embedded-runtime.md#measure-lookup-on-a-retained-conversation). Two scored runs per model compared a fixed 16-token copy after a warm seed. Both Qwen runs selected four proposals under the 20 ms responsiveness limits. The higher completion p95 across two windows per run fell from 111.3 to 47.9 ms and from 143.5 to 65.5 ms. Both Llama runs kept ordinary decoding because individual lookup blocks exceeded 20 ms. With the experimental 100 ms limits both selected four. All matched held-out copies succeeded. A changed batch, prepared prefix or cold session suppressed proposals. The application supplies task equivalence and opts in for each request.

The [four-way comparison](../../benches/results/embedded/lookup/turn/README.md) measured a 22-token copy 108 times per setting on each model. With no advance preparation, lookup reduced median completion from 94.9 to 47.8 ms on Qwen3 0.6B and from 304.5 to 165.4 ms on Llama 3.2 3B. With the prompt ready before submission, lookup finished in a median 39.2 and 112.6 ms respectively. The target accepted 16 proposed tokens per reply. Gaps between updates grew. All copies matched and the next ordinary turn reused the same prefix. Qwen missed the direction question in every mode. The result supports opt-in copying on this host. General writing and automatic selection remain open.

The [turn API](../embedded-runtime.md#speed-up-a-copy-inside-a-conversation) keeps lookup local to the requested turn. Native checks on both models verified rollback of accepted tokens still in the queue. Dropping a reader during decoding now releases the session even on ordinary primary turns. Cancellation and reader loss both rebuilt the next prompt from the committed messages in the [release tests](../../tests/prompt_lookup/turn.rs).

The [two-profile trial](../../benches/results/embedded/lookup/prefixes/README.md) supplies separate measurements for a seeded conversation and a prepared copy. The [planner](../embedded-runtime.md#choose-lookup-after-prefix-preparation) freezes both reviews and chooses by actual prefix reuse and native prefill work. On the first Qwen run with 20 ms limits, prepared completion p95 for a held-out 16-token copy fell from 76.9 to 50.4 ms and completion after withdrawal fell from 98.5 to 58.9 ms. In the 100 ms experiment the same model switched from two proposals on a prepared input to four after withdrawal. A partial preparation, cold start or edited batch used ordinary decoding. Llama exceeded the 20 ms block limit with both profiles at both widths. With 100 ms limits its prepared completion p95 fell from 329.6 to 146.1 ms, with longer pauses between updates. These results concern verbatim copies on a shared M4 Pro. The host still opts in, validates task equivalence and supplies responsiveness limits.

On the Qwen repeat with 20 ms limits, the shorter prefix failed the gap check while the prepared profile selected four proposals. Prepared completion p95 fell from 91.1 to 37.2 ms. Withdrawals used ordinary decoding with 20 ms limits and four proposals with 100 ms limits. Under the stricter policy, previewing the two profiles took 35.6 µs at p95 across 90 held-out requests. Neither the faster width nor the qualification of the shorter prefix was stable across launches. All 540 held-out pairs completed. Cancellation measurements cover calibration only.

The [held-out interruption runs](../../benches/results/embedded/lookup/cancellation/README.md) paired ordinary and planner-selected decoding on a new input. Under the 20 ms policy, all 720 stops released their slots in under 20 ms across both models and both launches. The maximum was 17.924 ms. Qwen selected four proposals on both paths. Llama declined both widths because verification exceeded the block limit. These runs exercised decode after four to six visible events on one short copy. They leave prefill cancellation and general writing open.

The repeats also measured complete replies with the same frozen decisions. On prepared Qwen, completion p95 fell from 85.03 to 36.56 ms and planner-arm cancellation to release was 8.08 ms at p95. Llama's prepared p95 was 225.48 ms at the same settings with lookup disabled. The [schedule](../embedded-runtime.md#explain-a-rejected-lookup-width) now preserves the separate streaming verdict for each width even if runtime conditions later veto the choice.

### Prompt lookup for independent replies

The planner now [checks verification time during decoding](../../benches/results/embedded/lookup/live/README.md) on calibrated requests. On 24 held-out Qwen copies, calibrated lookup cut completion p95 from 93.3 to 47.5 ms and increased longest-gap p95 from 10.3 to 12.8 ms. These calls stayed under the 20 ms block limit. A separate forced overrun on Qwen and Llama stopped new proposals after one block at both tested widths and preserved the answer.

In the [variable-length comparison](../../benches/results/embedded/lookup/replies/README.md), all 48 planned Qwen copies finished under 100 ms, compared with 39 ordinary copies. The two prompts required 13 or 16 output tokens under a cap of 24. Both launches selected four proposals at a 20 ms gap limit and kept ordinary decoding at 10 ms. Llama exceeded the 20 ms block limit. The [retained-session test](../../tests/prompt_lookup/retained.rs) also rejected a mismatched group on both models. These results cover copying on a single Mac.

The experimental [request policy](../embedded-runtime.md#speed-up-copying-and-small-edits) allows a resident llama.cpp controller to verify up to four continuations after the first token. The backend shares the DFlash2 verification loop. The runtime excludes lookup requests from ordinary calibration and checks live host and queue state before allowing more proposals.

Across [90 paired generations](../../benches/results/embedded/lookup/README.md), both pins reproduced the same visible output, token counts and stop reasons as their controls. Copying took six target decode calls in place of 22. Editing took ten. Free writing saved one call and seven of the 18 pairs finished later. The longest measured Llama verification block was 24.9 ms. Automatic selection remains open pending broader quality, cancellation and contention measurements. This test does not qualify DFlash2.

The [additional copy trials](../../benches/results/embedded/lookup/stops/README.md) reproduced all 36 pairs exactly. Qwen median completion fell from 153 to 64 ms. Llama fell from 550 to 274 ms. Lookup raised cancellation p95 from 4.76 to 6.54 ms on Qwen and from 11.51 to 18.70 ms on Llama. One Qwen request finished normally. One Llama cancellation exceeded 20 ms. A [separate recheck](../../benches/results/embedded/lookup/stops/README.md#recheck-after-the-scheduling-change) kept the copy gains but missed the 20 ms release target on Llama lookup at 21.18 ms p95.

[One-shot requests](../embedded-runtime.md#change-the-priority-of-one-turn) now share priority, live promotion and start deadlines with conversation turns. The [two-request Metal test](../../tests/prompt_lookup/interrupt.rs) checked that lookup yielded while another request was active and resumed on a later request. On each pin a background generation resumed during a host pause when promoted. That establishes functional behavior. Multi-controller contention and automatic lookup selection still need separate qualification.

A [soft budget per block](../../benches/results/embedded/lookup/stops/budget/README.md) lets the planner reduce lookup work for the rest of a request after a slow verification. At `ecbbefca`, all 72 new full copy pairs matched. On Llama, standard and limited lookup had 21.86 and 15.43 ms cancellation p95 respectively. Median paired savings fell from 52.61% to 10.67%. One limited launch saved only 7.96%. On Qwen, cancellation p95 was 8.44 and 15.72 ms respectively. Both limited series still had individual cancellations over 20 ms. A separate [two-proposal experiment](../../benches/results/embedded/lookup/stops/budget/README.md#fixed-two-proposal-comparison) saved 37% on Llama and 44% on Qwen. Its slowest release took 19.915 ms. Controls varied across processes. Shared-host measurements provide no basis for a default or a hard deadline.

The [three-arm comparison](../../benches/results/embedded/lookup/matrix/README.md) at `7ed618d1` measured 1,440 correct 16-token repetitions in one release binary. The [planner review](../embedded-runtime.md#compare-prompt-lookup-widths) favored four proposals for Qwen and kept ordinary decoding for Llama in both launches. Both Llama widths exceeded the 20 ms maximum completed block limit. The [sentence copy and edit checks](../../benches/results/embedded/lookup/matrix/README.md#do-the-same-choices-hold-for-a-sentence) at `8dd7179c` reproduced those choices in another 1,440 generations. Both tasks have high overlap with the prompt. Automatic use still requires broader task families, host loads and devices.

The [delivery probe](../../benches/results/embedded/lookup/delivery/README.md) at `c43951f8` paired 720 exact 16-token copies with 720 interrupted turns. On Qwen, four proposals cut the slower window’s completion p95 from 89 to 48 ms and from 115 to 56 ms on a second launch. Both launches kept ordinary decoding at a 10 ms gap limit. Llama declined both widths even at 20 ms. Ordinary decoding also missed targets under load.

The [one-request opt-in](../embedded-runtime.md#apply-a-measured-lookup-width) requires matching foreground work and cancellation evidence. In a separate release run on a changed sentence, Qwen accepted 12 proposals for the matching copy, then skipped lookup when the edit used a different prompt batch. Llama chose ordinary decoding at the same limits. This probe checks selection and correctness on a narrow task. It leaves free writing and production latency open.

### Greedy grammar selection

For sparse constraints the llama.cpp backend now builds candidates in vocabulary order for the allowed tokens and the initial token-zero position. It retains the native sampler and its accepted-token history. Broad masks, mismatched row widths, non-greedy requests and unsupported penalties keep the full candidate list. The [native comparison](../../benches/results/embedded/grammar/README.md) measures caller time through checked JSON and separates backend calls after the first pull. These tests use three short labels and three identifiers per model. They do not qualify unconstrained generation or energy use.

The [strict completion comparison](../../benches/results/embedded/grammar/terminal/README.md) counts native samples and submitted tokens for each answer. When the parser accepts the complete output and rules out every extension, the strict greedy text path can end without another model pass. A valid prefix with a longer possible answer still goes through the model. [Native request tests](../../tests/request_schema.rs) exercise exact limits, interruption and non-greedy sampling.

[Alternating requests on the same Qwen model](../../benches/results/embedded/grammar/terminal/README.md#alternate-requests-on-one-resident-qwen-model) reduced identifier p95 from 139.26 to 123.46 ms across 204 pairs. It rose in the subset with control first and in the earlier separate-process test. Both orderings showed positive median savings. These results support less native work per reply and leave tail latency open.

The opt-in [16-token grammar preview](../../benches/results/embedded/grammar/terminal/lookahead/README.md) records preview work and forced tokens in EXPLAIN ANALYZE. On Qwen identifiers, native submissions after prompt processing fell from 15 to one. On Llama identifiers they fell from ten to nine. [The CPU check](../../tests/request_schema.rs) submits all 24 fixed prefix tokens before a genuine choice, then skips the 12 fixed ending tokens and the advance for the choice. Both models selected 1 when the prompt requested 7, with preview on and off. This leaves semantic accuracy, other grammars and device qualification open.

### First structured answer

[`Model::prepare_grammar`](../embedded-runtime.md#prepare-the-vocabulary-before-the-first-structured-request) gives an idle worker a way to build the vocabulary before a request arrives. The [first-answer comparison](../../benches/results/embedded/grammar/README.md#first-checked-answer-after-load) covered 24 fresh processes. Across 12 paired launches on each model, median time after submission fell from 322 to 82 ms for Qwen and from 486 to 279 ms for Llama. All labels and disjoint follow-ups passed. Counting preparation removes most of the apparent saving. Concurrent foreground stalls during a factory build, process energy and peak memory remain unqualified.

### Cancellation while waiting for vocabulary setup

On the shared M4 Pro, [240 forced waits](../../benches/results/embedded/grammar/README.md#cancellation-during-vocabulary-preparation) released the sole controller slot before the worker finished. Cancellation to release p95 was 4.722 ms on Qwen and 4.528 ms on Llama. In each of 20 fresh processes, a subsequent checked turn claimed the same factory under power saving. No second build occurred. The test forces the wait at the final host check. Time inside the indivisible factory build, ordinary decode cancellation and broader device qualification remain separate.

### Serial drafting with a smaller model

The [native Qwen3 comparison](../../benches/results/embedded/draft-pair/README.md) used the same 4B target for all 96 requests. A 0.6B model proposed up to one, two or four tokens. One proposal preserved every answer but missed the speed threshold. Wider batches changed 18 of the 72 drafted replies. A target-only replay of ordinary prefixes reproduced both first differences without drafting or removing cache entries. These results exclude the tested pair from automatic selection and provide no DFlash2 qualification.

## DFlash2 selection

The [resident profile](../embedded-runtime.md#qualify-a-fixed-length-workload-on-a-resident-pair) collects paired turns on one loaded model. The application verifies task success, output equivalence and memory use and supplies energy readings. Gen2 checks the recorded decisions, controller release, output length, cache status and draft work. A request that needs a reload is ineligible even when the runtime still accounts for the weights. This profile covers fixed-length greedy text with one visible token per event.

The [synthetic history test](../../src/planner/report.rs) exercises two windows of 30 pairs. A window with no accepted proposals kept the control. Rolling in productive work permitted drafting. A first-text target between the median and p95 blocked it. A later power-mode change also blocked it. Missing energy prevented promotion and a rejected pair cleared the profile. These measurements test the decision rules. Live qualification requires an approved target and draft.

The [whole-reply profile](../embedded-runtime.md#plan-for-replies-that-can-stop-early) also handles early stops, hidden reasoning and batched text. In a [scripted 60-pair workload](../../src/planner/report.rs), 40 replies stopped at one token and 20 reached four. The planner kept four as the cap, estimated one token and chose drafting on completion p95 of 120 µs versus 210 µs. A 19 µs first-text target vetoed the draft. Lowering the cap to the observed median invalidated the forecast. These are synthetic timings. A [native comparison](../../tests/dflash2_public.rs) checks a sentence that should finish before the cap. The target and draft GGUFs remain unavailable on this host.

On both pinned ordinary GGUFs, a turn with the new profile kept proposals off with `NoPair` and produced a visible reply. The [release planner probe](../../benches/results/embedded/draft-decisions/README.md) measured p95 preview cost of 167 ns with an unchanged profile and 4,042 ns on the first preview after recording another pair. Both use synthetic history on a shared Mac.

The [optional decode step limit](../embedded-runtime.md#bound-the-observed-cost-of-a-draft-step) tests the longest full backend pull in the drafted arm. A scripted turn with 20 µs inside a block and 31 µs in the full pull declined a 30 µs budget. When the outlier expired, a fresh turn accepted the 30 µs maximum. The pending turn kept its original decision through dispatch. These synthetic observations test planner behavior only.

With `llama-dflash2` enabled, the historical timing inputs selected the ordinary entry at 14 tokens and its paired alternative at 15. Adding 500 ms of setup moved the boundary to 35 and 36. A first-visible target of 800 ms favored the ordinary entry at 100 tokens. A budget fitting only the target rejected the draft. Schema, grammar, cooperative prefill and snapshot requirements also kept the ordinary option. The test registered both variants against a sparse target and a separate sparse draft without running generation. Another test replaced a verified draft and checked the fresh preview and frozen load both refused it.

The [resident pair policy](../embedded-runtime.md#choose-whether-to-draft-on-a-loaded-pair) also has a scripted backend check. The same model kept its ledger charge through a short call, a longer call and a call where pressure rose after preview. The backend received proposals disabled, allowed and disabled respectively. A second test held the shared GPU permit while host pressure increased. The queued request switched to ordinary pulls when the controller received the permit. The tests also cover an inherited four-token cap, an explicit override and a suppressed tool set. Separate ordinary Qwen and Llama runs retained `NoPair` and reported zero drafted tokens. The live switch test compares 64-token greedy replies with pulls disabled, enabled and disabled again on a single pair. It has only compiled here.

Run `cargo test --locked --features llama-dflash2 --test dflash2_public --test draft_selection --test selection`. The ignored Saluki tests require the actual pair for output parity, acceptance, cancellation and recovery. The crossover and admission tests cannot establish those properties.

## Execution analysis and replay

[Runtime::explain_analyze](../embedded-runtime.md#explain-a-completed-turn) at `d83bdc90` reads a single terminal entry. The analysis preserves the original report, including a partial result after refusal or receiver loss. It also carries the final admission check for each attempted commit, the frozen alternatives, recognized failure codes, dispatch and rechecked draft decisions, scheduling waits and available controller timings. A later read can pick up slot release. The existing report has the same layout. History remains opt-in. Catalog IDs and model digests can appear in diagnostic output.

The [generation measurements](../../benches/results/embedded/decode/README.md#where-generation-waits) separate native context submissions from sampling. One Qwen comparison failed output parity. A complete repeat and the Llama run passed. [Forcing specific prompt splits](../../benches/results/embedded/decode/README.md#replaying-prompt-batches) without execution history reproduced both digests on the pinned model. The original batch sizes were unavailable.

The [native timing check](../../tests/native_phases.rs) compares the longest call in each phase with the corresponding debug events. It exercises a planned weight load, a resident hit, automatic and explicit reloads, schema validation and two sessions sharing a model. [Load cancellation](../../tests/load_cancellation.rs) covers a failed native load with history disabled. [Grammar contention](../../src/backend/llama/engine/grammar_overlap.rs) checks for one interrupted setup and zero decode calls before slot release. To repeat the Metal check, set `PIO_TEST_MODEL` to each pinned GGUF and run `cargo test --locked --offline --release --features validation --test native_phases -- --ignored --test-threads=1`.

In the [selection tests](../../tests/selection.rs), the planner preferred Llama 3.2 3B Q4_K_M. A later reservation put it one MiB over budget. The original preview remained eligible. The commit recorded `MemoryLimit` and Gen2 loaded the approved fallback, Qwen3 0.6B Q4_K_M. In a separate context recovery, only the 2,048-token retry reached admission. Loading two catalog entries for the same file produced one resident model with distinct parent load IDs. A cloned handle kept its load ID. Reading an evicted request returned no analysis.

The [admission fixture](../../benches/fixtures/embedded/admission-v1.json) contains only the preview and commit checks from a real Qwen execution on the shared Mac. Both reported a 1,332 MiB estimate and 128 MiB committed against a 4,096 MiB quota. The [replay tests](../../tests/admission_replay.rs) reproduce these two decisions, then vary the quota, process limit, residency and pressure. A separate synthetic pinned request preserves its pending capability check when the file changes. Run `cargo test --locked --test admission_replay` without weights. The pure replay also passed with only the external backend, Tokio and agent features.

The [C ABI](../../bindings/gen2-ffi/README.md) at `3d054825` adds `gen2_v1_explain_analyze`. A short read holds the same serialized bytes for the retry. C11 and C++17 consumers on macOS compared the embedded report with the original for completion and cancellation. They tested pending, idle, stale and undersized reads. The external-only build passed the model-free checks. Swift and JNI clients at `b1776709` also compared the reports. The updated Swift probe passed in the iOS simulator with SDK 26.5. The stripped arm64 iOS device executable measured 46,755,600 bytes. The unsigned Android arm64 APK measured 47,323,613 bytes. Neither contains weights. No physical device was exercised.

### Planning response time from a host

The [catalog comparison](../../bindings/gen2-ffi/README.md#rank-models-by-response-time) used Qwen3 0.6B and Llama 3.2 3B Q4_K_M on CPU. C11, C++17, Python 3.13 and 3.14 and Node 25.9 selected Qwen for a 100 ms goal at ten expected tokens. The [Python](../../bindings/gen2-python/tests/test_gen2.py) and [Node](../../bindings/gen2-node/tests/consumer.test.cjs) tests also selected Llama with a 15 ms first-text target and checked that the generation limit survived dispatch. Python checked that a denied 16K preview had no estimates and only the 2K retry committed. These timings are synthetic ranking inputs. The tests measure selection and reporting.

### Accelerating copies through installed clients

The [per-turn C extension](../../bindings/gen2-ffi/README.md#copy-or-edit-text-on-one-turn) passed C11 and C++17 tests on the default and lookup builds. The feature build passed 15 Python 3.13 and 18 Node 25.9 tests on macOS arm64 with both pinned files available. A [Python comparison](../../benches/results/embedded/hosts/lookup/README.md) measured eight paired warm copies per model at a 16 ms block budget. Median completion dropped from 104.5 to 51.2 ms on Qwen and from 321.9 to 277.7 ms on Llama. One Llama pair finished later. These are short greedy copies on a shared machine.

### Preparing complete input from a host

The [ABI v1 extension](../../bindings/gen2-ffi/README.md#prepare-the-next-message) at `742f70a9` transfers a single queued hint from the idle conversation to a successfully started worker. The previous report survives preparation. C11 and C++17 consumers on Qwen and Llama checked exact reuse, edits, withdrawal, a rejected start, immediate submission, power saving and shutdown. Older v1 libraries can still serve the existing Python and Node methods.

The [installed client measurements](../../benches/results/embedded/hosts/README.md) used the handoff indicator added at `6ef72d03`. All 120 prepared turns in the final four runs reused the scores and all 120 ordinary turns appended to live history. Prepared first nonblank text arrived in 2.73–2.80 ms at p95 after submission. Preparation itself took 41–138 ms at p95. These short conversations on a shared machine do not qualify the 2K warm append target.

One Node slow-reader run observed natural completion before cancellation during a 100 ms pause. Both the original prompt and an explicit copy request passed ten subsequent cancellation checks. At `0cb57777` the test uses the copy request and still requires cancellation. Three independent installations passed all 12 tests each. A model can still finish before an interruption. The Python wheel passed nine tests.

### Waiting for native output in Python

The optional v1 wait lets the Python client receive events without a fixed polling interval. Only poll consumes output. Cancellation drains independently of the Python executor. With the earlier library at `68266431`, ordinary streaming still uses timers.

Across [800 installed-wheel turns](../../benches/results/embedded/hosts/wait/README.md), the median gap to first text on fresh conversations fell from 2.77 to 0.28 ms on Qwen and 3.36 to 0.31 ms on Llama. Prepared first text reached Python in 1.92 and 1.78 ms at the median after submission. Preparation took 28.55 and 73.61 ms at the median. Qwen's prepared p95 finish rose from 53.05 to 71.73 ms. The results cover a ten-token copy on a shared Mac.

### Regression results for the analysis changes

These configurations overlap. The Rust runtime was unchanged from `d83bdc90` through the package checks at `c2b69e4b`. The replay tests added at `34275ede` ran separately.

| Configuration | Passed | Ignored |
| --- | ---: | ---: |
| Default library | 1,342 | 28 |
| Rust documentation | 78 | 4 |
| Selected default interfaces | 44 | 14 |
| Combined library and selected interfaces | 1,525 | 58 |
| External-only suite | 1,572 | 20 |
| External-only KV tests with compression | 59 | 0 |
| Native inference with local fixtures | 36 | 0 |
| DFlash2 and selection with llama-dflash2 | 26 | 16 |

The combined run used snapshot compression, Tokio, validation, the external API and resource auditing. The external-only suite enabled Tokio and agent support. Five additional real-model tests covered handle identity, both recovery paths, output parity and cancellation. Strict Clippy passed with defaults, resource auditing, auditing plus compression, and the selected DFlash2 tests. Rust documentation built with warnings denied. The DFlash2 runs still lack the live 27B pair.

### Bounded history during eviction and recovery

The [soak probe](../../benches/soak/README.md) now supports `GEN2_SOAK_ANALYSIS=1`. A shared M4 Pro ran debug builds with the local llama.cpp backend, resource auditing, a 2,048-token context and a 4,096 MiB runtime budget. Each timed cycle checked three reports in a two-entry history. An additional warmup cycle and its runtime ended before the baseline sample.

| Model | Timed cycles | Analyses | Active seconds | Peak managed MiB | Teardown RSS above baseline KiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B Q4_K_M | 9 | 27 | 8.392 | 1,557 | 15,664 |
| Llama 3.2 3B Q4_K_M | 4 | 12 | 8.274 | 3,099 | 4,416 |

Both runs returned to zero idle charges, sessions and cached KV bytes. The ten tracked owner classes balanced at teardown. RSS remained above the warmed baseline. A separate two-cycle Qwen control used the original loading path and recorded zero analyses. These short observations cannot establish leak freedom. The 24-hour and 72-hour checks rejected the short Qwen log.

### Package verification after the lockfile update

`810e0a8a` updated serde, serde_core and serde_derive to 1.0.230 and pin-project-lite to 0.2.19 in the runtime and C ABI lockfiles. Only their versions and checksums changed. The versions matched an independently resolved host. Both historical consumer locks still built and matched their previous Qwen responses. Ten Python unit tests and nine negative native package checks passed.

The [archive consumers at c2b69e4b](../../tools/package/archive-smoke-c2b69e4b.json) used separate clean debug targets, a populated Cargo cache and seeded locks. Both returned the same greedy Qwen text. Each ran the packaged example in two processes and verified that the analysis contained the exact standalone report, successful admission and expected outcomes of `Stop` and `Cancelled`. The stripped local-only client measured 34,924,256 bytes and the default client 55,786,640 bytes. These are Mac clients, separate from the mobile apps.

Two offline packaging runs and the three-crate publish dry run produced identical archive digests. The dry run verified the three crates with no yanked dependencies reported. The wrapper still warned about an unused `Mtmd` variant. No package was uploaded. Public registry installation remains unverified.

The [isolated host replay](../../tools/hosts/paired-c2b69e4b.json) used the same clean revision with the local LFM2.5 1.2B Q4_K_M and speech fixtures. Both protocol checks passed. All 20 replies matched the reconstructed path, 16 turns retained state and each path processed 9,203 prompt tokens. These are within-run comparisons. The earlier replay had a different prompt total. Two loopback runs produced identical receipts for concurrent foreground chat and dictation, peer cancellation, receiver loss, permission revocation and shutdown. They used one Mac. This candidate predates the later mobile probe changes, admission replay fixture and soak option.

## Regression checks at f040bfb1

These runs overlap. Counts include only tests that executed in the listed configuration. The combined suite enabled snapshot compression, Tokio, validation, the external API and resource auditing. The external-only suite enabled Tokio and agent support with defaults disabled.

| Configuration | Passed | Ignored |
| --- | ---: | ---: |
| Default library | 1,341 | 28 |
| Rust documentation | 78 | 4 |
| Selected default interfaces | 44 | 13 |
| Combined library and selected interfaces | 1,524 | 57 |
| External-only suite | 1,571 | 20 |
| External-only KV tests with compression | 59 | 0 |
| Native inference with local fixtures | 36 | 0 |

Strict all-target Clippy passed with defaults, with resource auditing and with both auditing and compression. The two-row benchmark table passed the 90-day check. The seeded and independently resolved offline consumers matched their previous Qwen replies with unchanged lockfile hashes. A separate feature-enabled run of the DFlash2 and selection tests passed 26 cases and skipped 15. The three scripted drafting checks passed in 60 consecutive processes after the tests began waiting for a nonblocking host signal to be accepted.

A clean checkout compiled all three staged packages during `cargo publish --dry-run --locked`. Cargo stopped before each upload. Two offline packaging runs reproduced the [three archive SHA-256 digests](../../tools/package/archives-f040bfb1.json). Cargo warned about yanked lockfile entries for serde, serde_core and serde_derive 1.0.229 and pin-project-lite 0.2.17. The unseeded consumer uses a separate dependency resolution. Public registry installation remains unverified.

The SwiftUI arm64 device executable measured 46,637,848 bytes after stripping. The unsigned arm64 Android APK measured 47,323,509 bytes and passed alignment and ABI checks. Both builds used the same targets and SDKs as the [earlier builds](#mobile-text-hosts) and exclude the weights. The installed Swift app passed its offline Qwen smoke in a fresh iPhone 16 simulator on iOS 26.5. These runs do not exercise a physical phone.

The [isolated Pio and Flock replay](../../tools/hosts/paired-f040bfb1.json) used the same clean Gen2 revision. Both protocol tests passed. All 20 replies matched the reconstructed path, including 16 retained turns, with 9,193 prompt tokens on each path. A revision gap caused reconstruction and a profile mismatch was denied. Two paired socket runs on one Mac produced identical receipts. They exercised foreground chat, dictation, permission revocation, cancellation after partial output, receiver loss and shutdown. These results apply to the [isolated host fixture](../../tools/hosts/README.md). Cross-device failures and production rollout are still open.

## Repeat the checks

Start with the pinned submodule and approved local files. Use the smaller Qwen artifact for `PIO_TEST_MODEL` and the larger Llama artifact for `PIO_TEST_SECOND_MODEL`. For the utility ledger check, set `GEN2_TEST_EMBEDDER` to the Qwen3 Embedding 0.6B Q8_0 GGUF and `GEN2_TEST_RERANKER` to the BGE reranker v2 M3 Q4_K_M GGUF. Tests that need a real model are opt-in. Do not count an ignored test as a pass.

```sh
git submodule update --init -- vendor/llama-cpp-sys-2/llama.cpp
features=tokio,validation,backend-external-api,snapshot-compression
cargo test --locked --features "$features" --lib \
  --test calibration --test calibration_matrix --test verified_calibration --test latency_forecast --test dflash2_public --test execution_planner \
  --test host_pressure --test kv_cache --test offline_bundle \
  --test request_capabilities --test request_schema --test selection \
  --test session_store --test validated --test responsiveness --test warm_history -- --test-threads=2
cargo test --locked --features "$features" --test selection --test verified_calibration --test request_schema \
  --test execution_planner --test host_pressure --test kv_cache --test request_capabilities \
  -- --ignored --test-threads=1
PIO_TEST_MODEL="$PIO_TEST_SECOND_MODEL" cargo test --locked --features "$features" --test kv_cache \
  -- native_restore_matches_live_append --ignored
cargo test --locked --features "$features" --lib -- kv_cache_persist_and_reload native_two_controller_compute_permit_comparison \
  native_prefill_cancel strict_controller_pause incremental_prefill_matches strict_native_preparation \
  --ignored --test-threads=1 --nocapture
PIO_SCHEDULER_TRIALS=20 cargo test --locked --features "$features" --test execution_planner \
  -- live_cancel_to_release_by_phase live_long_prefill_first_visible --ignored --nocapture --test-threads=1
PIO_SCHEDULER_TRIALS=20 cargo test --locked --features "$features" --test live_inference \
  foreground_turn_progresses_with_two_background_peers -- --nocapture
python3 -B benches/embedded_check.py
python3 -B -m unittest discover -s benches -p test_controller.py
python3 -B -m unittest discover -s benches -p test_quality.py
python3 -B -m unittest discover -s benches -p test_sampled.py
python3 -B -m unittest discover -s benches/soak -p test_check.py
python3 -B -m unittest discover -s tools/package -p test_onboarding.py
```

The pilot checker accepts historical negative controls for diagnosis. Its series mode requires fresh qualifying recordings. Use the [series instructions](../../benches/results/embedded/README.md) for that gate.
