# Live heap under repeated memory pressure

Four Qwen pilots crossed the four-hour RSS growth threshold. The allocator samples help separate live allocations from resident pages. The raw RSS rule still applies in full.

## First growth warning with region samples

The [compressed log prefix](9b1dba66-prefix.jsonl.gz) contains the warmed baseline and every checkpoint through cycle 2,191 of the `9b1dba66` pilot. The process had run for 14,403,727 ms. The first four hourly RSS minima were 174,800, 198,624, 198,640 and 199,696 KiB. All 10,960 tracked contexts and 15,344 backend sessions had matching releases. Every idle managed charge was zero. The log ends before teardown, so the [checker](../../../../soak/check.py) must reject it as incomplete.

The 14 allocator observations from cycle 409 through 2,191 show where most of the later increase appeared. RSS rose by 6,432 KiB. Resident pages in empty small malloc regions increased from 2,914 to 3,315 at 16 KiB each, a gain of 6,416 KiB. Empty large regions stayed at 1,198 resident pages. From cycle 1 to 409, empty regions accounted for 20,080 KiB of the 23,840 KiB change. The samples do not identify the allocating code. The RSS and region reads occurred at different times.

The executable used default features with `resource-audit`, analysis, pressure, context reuse and region sampling. The original log lacks placement data. Its uncompressed prefix has SHA-256 `88578a3a6141ebb70a89181c1322d3421c35151c331d31eed6d7b520eb84c5b3`. The binary had SHA-256 `7b618b099abc720c78ac15b355bcf77782d30a3bd172d570153e5f48677c07e8`.

## Six cooldown samples per pilot

The [external samples](cooldown.json) use `heap -s --noContent --showSizes` on each running process, starting 3 to 4.25 seconds after a checkpoint. The cycle number identifies the preceding idle record. The sampler required that the record remain current and process RSS stay within 2,000 KiB of that reading before and after the command. The file contains the idle RSS, total heap blocks, live bytes and count in the 16-byte size class. Earlier unsynchronized samples sometimes caught model loading and were discarded.

| Build | Checkpoints | Live blocks, first to last | Live bytes, first to last |
| --- | ---: | ---: | ---: |
| Original `f879cec0` | 7,505–7,510 | 84,551 → 84,586 | 36,058,080 → 36,058,640 |
| Token buffer repair `16dd3e75` | 4,650–4,655 | 29,561 → 29,561 | 35,058,848 → 35,058,848 |
| Single-buffer capture `9b1dba66` | 2,231–2,236 | 31,161 → 31,161 | 36,814,800 → 36,814,800 |

At all six original checkpoints RSS was 213,568 KiB. Each step added seven 16-byte blocks, consistent with the [token buffer leak](../../../../../docs/plans/embedded-runtime-status.md#token-buffer-ownership). The other two builds held their block counts steady in this brief sample. The samples cover different stages of three runs. A stable block count cannot establish leak freedom.

## Later cooldown samples

The [second window](cooldown-later.json) uses the same sampling rules. Changes below compare the last sample of each window in the same process.

| Build | Cycles | Idle RSS change (KiB) | Live blocks | Live bytes | Live 16-byte blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original `f879cec0` | 7,510 → 8,663 | −9,744 | +8,082 | +140,240 | +8,073 |
| Token buffer repair `16dd3e75` | 4,655 → 5,808 | +64 | +15 | +12,192 | +2 |
| Single-buffer capture `9b1dba66` | 2,236 → 3,386 | +64 | +18 | +91,760 | +1 |

The original process gained about seven 16-byte allocations per cycle even as RSS fell. The later builds did not repeat that pattern. These snapshots cannot explain every live allocation or clear any of the three RSS warnings.

## Explicit placement

Fresh processes on a shared 64 GB M4 Pro running macOS 26.3 exercised the same Qwen3 0.6B Q4_K_M file and a 4,096 MiB runtime budget. Each requested 120 seconds of activity. All timed cycles checked four temporary requests, three analyses, cancellation, eviction, reload, cache suspension and owner reconciliation. All tracked owners balanced at teardown. The loader confirmed the requested layer count before and after reloading. Both logs passed as smoke tests and failed the 24-hour and 72-hour duration checks.

Changes below compare teardown with the warmed baseline in that process. The live heap includes the host and native libraries. Its totals exclude some device and mapped memory. Empty regions, live bytes and RSS have separate accounting and sampling times.

| Placement | Cycles | Time | RSS change KiB | Empty region change KiB | Live bytes change | Live blocks change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Metal, 29 layers](metal.jsonl) | 20 | 123.581 s | +23,584 | +21,632 | +5,824 | +28 |
| [CPU, zero layers](cpu.jsonl) | 17 | 121.574 s | +19,280 | +18,960 | +10,176 | +31 |

The Metal run overlapped the end of a short smoke test. The CPU run overlapped startup of the new pilot. These runs investigate memory accounting. They cannot rank backend performance. Neither establishes why all the remaining allocations survived teardown.

## Cancellation in the longer CPU pilot

A separate [incomplete zero-layer run](abf0ca9e-incomplete.jsonl.gz) at `abf0ca9e` recorded 389 cycles in 2,924.047 seconds. The [next cycle](abf0ca9e-stderr.txt) observed `Stop` where the probe required `Cancelled`. The process exited with status 101 before teardown. The probe waited 25 ms after the first text delta before requesting cancellation. The trace lacks controller timing for the failed turn, so it cannot establish when completion won the race. This pilot failed qualification.

The revised probe requests cancellation on the first text delta and reports controller timing on failure when available. The [two-cycle replay](first-event.jsonl) used the same Qwen file, zero GPU layers, analysis, context reuse, pressure, region sampling and heap tracking. It passed six analyses, eight temporary generation checks and two pressure trims in 14.652 seconds. The teardown heap delta was +10,176 bytes across 31 allocations. The smoke test cannot establish long-term reliability.

## Pinned process at f69e562c

The [CPU smoke](qualified-smoke/summary.json) used the release example with default features and `resource-audit` on an M4 Pro running macOS 26.3. The [profile](qualified-smoke/profile.json) pins Qwen and the executable. The [process](qualified-smoke/process.json) exited successfully after [33,781 ms](qualified-smoke/exit.json), including warmup and teardown. The [timed portion](qualified-smoke/run.jsonl) lasted 14,528 ms with six analyses, eight temporary calls and two trims. The checker rejected this log at both duration thresholds.

A separate 72-hour run with that executable started at 14:11:52 UTC on December 20, 2026. Three older pilots shared this host. This is a diagnostic run. Qualification on an isolated host remains open. See the [runner](../../../../soak/README.md#record-a-pinned-process) for replay.

### Four-hour warning on the pinned CPU process

The [first 1,844 cycles](f69e562c-prefix.jsonl.gz) triggered the RSS growth rule at 14,401,687 ms. This disqualifies the shared-host run. The [replay](../../../../soak/test_heap.py) also checks that this partial log cannot pass without teardown. The uncompressed prefix including the warmed baseline has SHA-256 `712e98b5c07333c7cb38ba122e506f2d17cc70f1c8740fcd9629b82e58371133`.

| Elapsed hours | Cycles | Minimum RSS KiB | Minimum live blocks | Minimum live bytes |
| --- | ---: | ---: | ---: | ---: |
| 0–1 | 494 | 161,552 | 28,380 | 34,330,672 |
| 1–2 | 485 | 178,160 | 28,438 | 34,333,392 |
| 2–3 | 453 | 181,888 | 28,438 | 34,333,392 |
| 3–4 | 411 | 184,128 | 28,438 | 34,333,392 |

Cycle 1,844 closes the fourth interval. At that point RSS was 32,576 KiB above the warmed baseline. Across 18 region samples, resident pages in empty allocator regions ended 28,256 KiB above baseline. The range of live heap bytes across timed checkpoints was only 2,784 bytes. These measurements are consistent with allocator retention. They cannot rule out a leak. The gate uses the full RSS measurements.

All 9,225 tracked llama contexts and 12,915 backend sessions had matching releases at the last checkpoint. Each idle charge was zero. The controller, runtime, model handle and utility worker were still live.

## Reproduce

Use the [heap and placement instructions](../../../../soak/README.md#compare-live-heap-and-rss-at-a-known-placement) with `nice -n 12` before the executable. Set the requested and required layer counts to 29 for Metal and 0 for CPU. The runs used Rust 1.98.0, native revision `8642541` and the source of `abf0ca9e`, built before commit on `e07bd42e` with the example changes. Model SHA-256 was `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`. Executable SHA-256 was `974d994a5c93f965b7ad3fab2599e714f0eaf3af519dae1b75e430cdbaf07dd6`.

Run `python3 -B -m unittest discover -s benches/soak` from the repository root to replay the warning, cooldown comparisons, placement and duration checks without a model.

## Completed day on the original context reuse build

The [complete Qwen log](f879cec0-failed.jsonl.gz) **failed** the growth check. The process completed 13,239 timed cycles over 86,404,559 ms and exited successfully. Both the checker from `f879cec0` and the current checker returned exit code 2. The first four rising hourly idle RSS minima were 164,176, 191,456, 194,272 and 196,144 KiB during hours 1 through 4, counting from zero. The fifth hour boundary exposed the warning. All 13,239 pressure trims, 13,238 cache readmissions and 39,717 analyzed turns remained in the log.

| Observation | Warm baseline | After shutdown |
| --- | ---: | ---: |
| RSS in KiB | 174,880 | 158,112 |
| Threads | 6 | 5 |
| File descriptors | 8 | 8 |

The highest managed charge at a checkpoint was 1,461 MiB against a 4,096 MiB budget. All instrumented owners balanced at shutdown, including 66,200 native contexts and 105,920 token pullers across warmup and timed work. Those counters do not capture all native allocations. The [token buffer investigation](../../../../../docs/plans/embedded-runtime-status.md#token-buffer-ownership) found a leak during this run. The final decrease in RSS cannot establish leak freedom. Later fixes need separate observations.

This shared Apple M4 Pro had 64 GiB RAM and macOS 26.3. The release example used Rust 1.98.0, default features and `resource-audit` at `f879cec06566fd54599ceae12e1da56b3975d7f3`, with native revision `8642541b255bfb5dc39cd351a178be09013a55d6`. The run began on December 19, 2026 at 22:28 UTC with analysis, context reuse and pressure checks enabled. This build did not record layer placement.

| File | SHA-256 |
| --- | --- |
| Qwen3 0.6B Q4_K_M | `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a` |
| Release executable | `0860bc9cea6120d8a1b4c78bd7b5c00265c9c253f0811738a46592fcd50b09e2` |
| Original uncompressed log | `a0721c8614de848332436f183b6ad39b773358eb3fe4afdc4e63f6bfda149352` |

Replay from the repository root. The test expects the rejection. The direct checker command below it should fail with the four RSS minima.

```sh
python3 -B -m unittest discover -s benches/soak -p test_heap.py
log=$(mktemp)
gzip -dc benches/results/embedded/soak/heap/f879cec0-failed.jsonl.gz > "$log"
python3 -B benches/soak/check.py --require-24h --require-context-reuse --require-pressure --require-analysis "$log"
```
