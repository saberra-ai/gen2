# A soft time limit on prompt lookup

On this M4 Pro, the 16 ms setting cut Llama's median paired copy saving from 53% to 11%. Cancellation p95 was lower for Llama and higher for Qwen in the limited series. **Leave lookup off by default.** Try the [request setting](../../../../../../docs/embedded-runtime.md#speed-up-copying-and-small-edits) when the input contains most of the reply and the app can tolerate occasional long blocks.

## What the app waits for

All 72 full pairs reproduced the expected passages exactly, including punctuation. Each row covers 18 pairs from three processes. Times are medians in milliseconds, ordinary generation first and lookup second. Savings use the median of the 18 individual fractions of ordinary time saved. Calls count native decode submissions across all 18 replies in each arm.

| Model | Lookup limit | First visible text | Complete reply | Longest gap per reply | Decode calls | Paired saving |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | None | 19.38 → 19.98 | 169.84 → 74.02 | 8.34 → 10.54 | 702 → 162 | 57.98% |
| Qwen3 0.6B | 16 ms | 20.50 → 20.91 | 200.18 → 72.00 | 10.32 → 10.55 | 702 → 162 | 59.82% |
| Llama 3.2 3B | None | 120.15 → 120.52 | 592.72 → 285.70 | 25.60 → 29.86 | 702 → 162 | 52.61% |
| Llama 3.2 3B | 16 ms | 117.17 → 112.76 | 537.18 → 482.13 | 24.29 → 27.95 | 702 → 578 | 10.67% |

Gen2 checks the elapsed time after each completed proposal and verification block. A slow block of three or four proposals lowers the ceiling to two. A slow block of one or two stops further proposals on that request. Every limited full Qwen reply retained four and every limited full Llama reply ended at zero. Llama accepted 124 proposed tokens with the limit and 540 without. On both models the first token took the ordinary path.

## Cancellation

The [paired stop protocol](../README.md#cancellation-during-decode) used the same six passages and seeded interruption points for both series. After dropping the first pair per launch, each arm had 72 attempts. Five Qwen lookups reached a normal stop. We excluded those from cancellation times. Each cancelled reply was a valid prefix and left no reusable context. The release clock measures time from the controller cancellation signal to slot release. The terminal clock measures time from the caller's cancellation attempt to receipt of the partial reply. P95 uses nearest rank. All times below are milliseconds.

| Model | Series | Ordinary release p95 | Lookup cancelled | Lookup release p95 | Lookup terminal p95 | Lookup release max | Lookup release ≥20 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | Standard | 8.457 | 70 | 8.444 | 8.922 | 12.672 | 0 |
| Qwen | Limited | 8.051 | 69 | 15.718 | 18.165 | 22.888 | 1 |
| Llama | Standard | 15.836 | 72 | 21.860 | 22.993 | 24.891 | 8 |
| Llama | Limited | 14.880 | 72 | 15.429 | 15.559 | 22.105 | 1 |

The 16 ms experiment allowed 4 ms of the 20 ms cancellation target for other work. Both limited series still had a release over 20 ms. Timing starts after the caller receives 8 to 18 text events and waits a randomized interval. A slow initial block can end before this point. We cannot identify the operation in flight at cancellation.

The Llama limited series missed the 10% median paired completion saving target on seed 7835. Its three launches saved 12.09%, 7.96% and 11.27%. Standard lookup missed the 20 ms release p95 target on seed 7836 at 24.172 ms. Ordinary controls also varied between processes. The shared 64 GB host ran a separate endurance pilot, and these measurements do not isolate the effect of the limit. There is no energy or general writing qualification here.

## Reproduce

Use the [same pins and runtime configuration](../README.md#reproduce) at `ecbbefca`. All twelve launches used one release executable with SHA-256 `b7048f71354108ed0aa4f0f416cd77d91f45235222198029b62e2be0ed91dbd5`. Read each row left to right for launch order.

| Seed | First | Second | Third | Fourth |
| --- | --- | --- | --- | --- |
| 7834 | [Qwen limited](qwen-limited-5.json) | [Llama limited](llama-limited-5.json) | [Qwen standard](qwen-standard-5.json) | [Llama standard](llama-standard-5.json) |
| 7835 | [Llama standard](llama-standard-6.json) | [Qwen standard](qwen-standard-6.json) | [Llama limited](llama-limited-6.json) | [Qwen limited](qwen-limited-6.json) |
| 7836 | [Qwen limited](qwen-limited-7.json) | [Llama limited](llama-limited-7.json) | [Qwen standard](qwen-standard-7.json) | [Llama standard](llama-standard-7.json) |

The [replay](../../../../../../tests/prompt_lookup/interrupt.rs) in this checkout checks the original archives and both new series offline. It checks the recorded budgets, longest block against the overrun count, allowed final proposal limits, seeded order, text, counters and release outcomes. It prints paired savings per launch and release distributions.

```sh
cargo test --locked --offline --features llama-prompt-lookup --test prompt_lookup \
  interrupt::replay_paired_stops -- --exact --nocapture
```

For a live capture, set `PIO_TEST_MODEL` to the pinned model. Omit `GEN2_LOOKUP_BUDGET_US` for the standard run and choose a fresh output file each time.

```sh
GEN2_FIRST_TEXT_MODEL=qwen3-0.6b GEN2_LOOKUP_SEED=7834 \
  GEN2_LOOKUP_BUDGET_US=16000 GEN2_LOOKUP_OUTPUT=qwen-limited-5.json \
  cargo test --release --locked --offline --features llama-prompt-lookup \
  --test prompt_lookup interrupt::paired_stops -- --ignored --exact --test-threads=1
```

## Checks with competing work and edits

The [two-request test](../../../../../../tests/prompt_lookup/interrupt.rs) ran on both pins with standard lookup and again with a 16 ms budget. With an active peer the foreground request made no proposals. The initial peer and a subsequent unopposed request both accepted verified text. Only the time-limited requests reported budget feedback. A separate [edit test](../../../../../../tests/prompt_lookup.rs) checked a 1 µs budget and the maximum representable budget. Both models retained the two requested substitutions, token count and stop reason even when the small budget stopped new proposals within two blocks. These are functional checks.

```sh
GEN2_FIRST_TEXT_MODEL=qwen3-0.6b cargo test --release --locked --offline \
  --features llama-prompt-lookup --test prompt_lookup -- --ignored --exact \
  interrupt::lookup_yields_to_a_second_generation lookup_backoff_preserves_edits --test-threads=1
```

## Fixed two-proposal comparison

One exploratory Llama run at seed 7833 met both thresholds at two proposals, with 37.30% median paired saving and 18.17 ms release p95. To check that result, we reran the same experimental build on both models with the three seeds above. The planner experiment aimed to retain four proposals on fast devices and react to slow blocks on other devices. A fixed ceiling tests whether that extra decision helps.

This is a separate build and time window on the shared host. The 18 full pairs per model used the same ordinary controls, prompts, order rules and validation. The table reports the median of the individual savings, then cancellation p95 over actual cancellations after excluding the first pair of each launch.

| Model | Median paired saving by launch | Overall saving | Ordinary release p95 | Lookup release p95 | Lookup release ≥20 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen | 43.63%, 43.18%, 43.87% | 43.83% | 5.829 ms | 6.338 ms | 0 of 72 |
| Llama | 37.66%, 37.48%, 36.01% | 37.07% | 12.073 ms | 17.800 ms | 0 of 72 |

All 36 full pairs were correct. Every launch saved at least 10% at the median and had release p95 under 20 ms. The slowest Llama release took 19.915 ms. On the same passages the ordinary Llama control had release p95 of 12.073 ms here, 14.880 ms alongside limited lookup and 15.836 ms alongside standard lookup. Those differences show how much the host varied. Fixed two is a candidate for a matched comparison across load levels before the planner chooses an initial width automatically. No public width setting or default changed.

The benchmark-only executable at `9ca6ce39` had SHA-256 `a68a9230bdb3adadf0211c1842f86d20eac9c26de3fd67c7f639d8783db84024`. To repeat it, in a separate checkout at that commit add this line immediately after the `let rows = LOOKUP_ROWS.min(...)` line in `prepare_prompt_lookup` in [lookup.rs](../../../../../../src/backend/llama/puller/lookup.rs). The extra row allows the anchor. The runtime memory estimate stays unchanged.

```rust
let rows = rows.min(1 + std::env::var("GEN2_PROBE_WIDTH").unwrap().parse::<usize>().unwrap());
```

Use the standard command above with `GEN2_PROBE_WIDTH=2` set in the environment. Only the experimental binary reads this variable. The archived runs were [Qwen](qwen-fixed-5.json) then [Llama](llama-fixed-5.json) at seed 7834, [Llama](llama-fixed-6.json) then [Qwen](qwen-fixed-6.json) at 7835, and [Qwen](qwen-fixed-7.json) then [Llama](llama-fixed-7.json) at 7836.
