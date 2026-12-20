# Forecast a complete message from a live hint

[Gen2 can preview the wait](../../../../../../../docs/embedded-runtime.md#forecast-from-a-complete-message) without the caller remembering an earlier token count. On this M4 Pro, the biggest correction came after the host withdrew a hint. The preview assumed a full match. The live forecast picked up the additional prompt work before the first visible token on all 20 withdrawals.

## Results on held-out prompts

Each row combines two launches. Errors are median absolute percentage errors for the first visible text and for completion, in that order. Smaller values are better. Each pair of estimates uses the same observed turn. The preview was frozen before withdrawal. The live estimate used the observed retained boundary and the same frozen calibration table.

| Model and case | Turns | Preview error | Live error | First text p95 | Completion p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen, all | 60 | 6.39% / 8.03% | 5.67% / 6.32% | 137.636 ms | 207.448 ms |
| Qwen, complete | 30 | 5.52% / 6.77% | 5.52% / 6.77% | 2.474 ms | 72.903 ms |
| Qwen, ordinary | 20 | 5.76% / 5.33% | 5.76% / 5.33% | 156.099 ms | 223.524 ms |
| Qwen, withdrawn | 10 | 98.54% / 67.35% | 5.76% / 5.41% | 135.835 ms | 205.084 ms |
| Llama, all | 60 | 4.32% / 6.43% | 4.13% / 5.52% | 455.231 ms | 671.667 ms |
| Llama, complete | 30 | 3.49% / 3.92% | 3.49% / 3.92% | 1.578 ms | 230.243 ms |
| Llama, ordinary | 20 | 4.61% / 5.62% | 4.61% / 5.62% | 482.119 ms | 688.729 ms |
| Llama, withdrawn | 10 | 99.67% / 70.47% | 8.53% / 7.67% | 498.822 ms | 682.039 ms |

The dispatch clock includes queue time. It excludes loading and earlier preparation. On the matched turns, preparation through worker release took 148.229 ms p95 on Qwen and 446.104 ms on Llama. The preview call itself took 5 µs and 3 µs at p95. An observer polling the live estimate every 100 µs obtained it before first visible text on 120 of 120 held-out turns. This includes the 60 matches that skipped foreground prefill. The replay keeps late reads in all error statistics.

Median error can hide individual misses. For the ten Llama withdrawals, the live completion error reached 137.655 ms at p95. These measurements support a better estimate when reuse changes. They provide no evidence of faster decoding from prediction alone.

| Launch | Live first-text error | Live completion error | Read before first text |
| --- | ---: | ---: | ---: |
| [Qwen 1](qwen-1.jsonl) | 5.82% | 6.64% | 30/30 |
| [Qwen 2](qwen-2.jsonl) | 5.52% | 5.13% | 30/30 |
| [Llama 1](llama-1.jsonl) | 3.45% | 5.89% | 30/30 |
| [Llama 2](llama-2.jsonl) | 9.37% | 5.42% | 30/30 |

## What remains after first text

The [deadline report](../../../../../../../docs/embedded-runtime.md#check-two-latency-targets-together) checks the same 30 fully prepared held-out turns per model against a 10 ms first-text target and a 100 ms completion target, both from dispatch. First text met the target on every turn. Qwen met both deadlines on all 30 turns. Llama met both on none. Even if the first text had arrived immediately, the remaining wait alone would have exceeded the budget in every Llama trial.

| Model | First text p95 | After first text p50 | After first text p95 | Completion p95 | Completed under 100 ms including preparation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen | 2.474 ms | 56.082 ms | 71.287 ms | 72.903 ms | 0/30 |
| Llama | 1.578 ms | 170.952 ms | 228.915 ms | 230.243 ms | 0/30 |

The [Rust replay](../../../../../../../tests/calibration.rs) feeds the observed costs into a separate calibration table per model. It checks the resulting distribution without changing the earlier predictions. The [Python replay](../../../../../../message_forecast.py) checks the saved replies and counts turns strictly below 100 ms. For the final column it adds the preparation and dispatch intervals from each turn before comparing against the budget. This assumes no overlap. The other four columns exclude preparation.

Each response ran to the 16-token limit. The interval after first text includes delivery of the next 15 tokens and stream completion. For example, subtracting the two Qwen p95 values gives 70.429 ms. Ranking the actual intervals gives 71.287 ms. These observations cover one writing task. [Copying text from the prompt](../../../../lookup/message/README.md) allows different optimizations.

## What the comparison controls

The [fixture](../../../../../../../tests/warm_history/forecast.rs) uses one resident Metal slot, no shared snapshots, automatic attention, 4096 context, greedy text, reasoning off and a 16-token cap. The same short fruit history starts each arm. Its two `FirstText` batches are 64 and 30 tokens for Qwen or 64 and 44 for Llama. The runtime uses `Interruptible` for the new user message in the worker and in the foreground. This is an explicit choice. The default stays `Responsive`.

- Thirty training pairs alternate order across three roles in a ship story. Each arm has a distinct measured profile. The test exports and imports the table before scoring. Held-out observations go to a separate table.
- Fifteen held-out pairs combine three different light colors with five unseen roles. The host withdraws the hint on the ordinary side of every third pair after obtaining a preview. Other ordinary turns use a previous observed boundary. The test requires the preview from the hint to match the one from the measured full boundary.
- Qwen processes 100 new prompt tokens in 25 steps. Llama processes 95 in 24 steps. Each full match reports all 190 or 204 rendered tokens retained, one native position check and no new prefill. The paired greedy text matched in all 180 training and held-out pairs across launches.
- The fixture populates a separate table under an incompatible variant and verifies refusal. It also tests consumed hints, edits of the same byte length, extra messages, named senders and late withdrawal. The backend always checks the actual submitted tokens.

This is one prompt family on a shared 64 GB Apple M4 Pro during builds and reliability probes. The test varies input content within a fixed shape. Other devices, longer histories, actual user acceptance and energy require separate measurements.

## Why the batch sizes matter

Two preliminary Qwen runs failed exact output comparison. A green light and a sailor produced two endings. Fixing the history alone still gave [different replies for a blue light and a journalist](qwen-divergence.jsonl). In that pair the worker used up to eight tokens per step while ordinary evaluation used 8, 16, 27, 25 and 24. These two rows are the failed pair from the second exploratory run. They are excluded from the separately configured matched-batch experiment.

The [Qwen diagnostic](qwen-batch.jsonl) repeated the green sailor prompt under five conditions and two history policies. Ordinary warm runs produced both texts even without preparation. All six resident-message runs matched the six ordinary runs with the eight-token host cap. The [Llama diagnostic](llama-batch.jsonl) returned the same text on all 30 turns. These controls show sensitivity to execution conditions. They cannot isolate a particular floating-point operation or guarantee greedy parity. The diagnostic checks native totals when an adaptive seed takes more than the eight batch sizes retained in the report.

## Reproduce

Run `python3 -B benches/message_forecast.py` from the repository root to replay the saved measurements. To collect new data, set `QWEN` and `LLAMA` to the [pinned GGUF files](../../../../../../fixtures/embedded/models.json).

```sh
set -eu
out=$(mktemp -d)
export GEN2_WARM_ATTENTION=auto
measure_forecast() {
    GEN2_FIRST_TEXT_MODEL=$1 PIO_TEST_MODEL="$2" GEN2_LATENCY_OUTPUT="$out/$3.jsonl" \
    cargo test --release --locked --offline --features validation --test warm_history \
        -- --ignored --exact "forecast::$4" --test-threads=1
}
measure_forecast qwen3-0.6b "$QWEN" qwen-1 live_message
measure_forecast llama-3.2-3b-instruct "$LLAMA" llama-1 live_message
measure_forecast llama-3.2-3b-instruct "$LLAMA" llama-2 live_message
measure_forecast qwen3-0.6b "$QWEN" qwen-2 live_message
measure_forecast qwen3-0.6b "$QWEN" qwen-batch batch_parity
measure_forecast llama-3.2-3b-instruct "$LLAMA" llama-batch batch_parity
python3 -B benches/message_forecast.py "$out"
```

The four forecast launches used executable SHA-256 `1b45cb11f1cd306359f3b941656ea9679ced3bf60032eaaf67cfd0e7f03d6693`. The separate batch diagnostic initially assumed all step sizes were retained. After correcting that test, both diagnostics ran on `73160230b9ba228576d8afab7cbf306989b8fd5fee63e0297bfd18d1e76c9699`. Both builds used the same runtime sources at `c24dcd7c`.
