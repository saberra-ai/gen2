# One Metal call or two on a warm conversation

Keep one call on the tested M4 Pro. Dividing a short append at token 32 cost more process energy in both 30-pair windows for each model. The longest split step also exceeded the 20 ms budget on each model. The planner kept the ordinary policy in all six follow-up checks.

## Time after submission

Each model contributed 102 paired comparisons across three fresh processes. Times are milliseconds. First text ends at the first nonempty text event received by the caller. Completion ends when the caller receives the reply. The paired change subtracts the one-call time from the split time on each pair before taking the median. Negative values favor splitting.

| Model | Trial | First p50 | First p95 | First under 100 ms | Completion p95 | Process mJ per turn | Paired change | Split faster |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | One call | 26.997 | 41.235 | 102/102 | 49.651 | 18.533 | — | — |
| Qwen | Split | 34.505 | 50.777 | 102/102 | 58.474 | 23.401 | +6.871 | 12/102 |
| Llama | One call | 107.395 | 127.640 | 31/102 | 149.398 | 7.976 | — | — |
| Llama | Split | 106.376 | 134.039 | 38/102 | 155.308 | 10.378 | -1.712 | 54/102 |

Both trial arms synchronize Metal through their last prompt call. The [ordinary warm benchmark](../cache/README.md) measures a different path. These trials test prompt processing before a one-token reply. See the [16-token writing test](../message/forecast/README.md#what-remains-after-first-text) for the time spent generating a longer answer.

| Launch | Pairs | One call first p95 | Split first p95 | Longest split step | Review |
| --- | ---: | ---: | ---: | ---: | --- |
| [Qwen 1](qwen1.jsonl) | 60 | 37.769 | 45.088 | 30.921 | `KeepControl` |
| [Qwen 2](qwen2.jsonl) | 21 | 42.599 | 44.714 | 30.388 | `InsufficientEvidence` |
| [Qwen 3](qwen3.jsonl) | 21 | 40.217 | 50.777 | 30.843 | `InsufficientEvidence` |
| [Llama 1](llama1.jsonl) | 60 | 127.631 | 134.039 | 102.924 | `KeepControl` |
| [Llama 2](llama2.jsonl) | 21 | 128.721 | 131.921 | 106.573 | `InsufficientEvidence` |
| [Llama 3](llama3.jsonl) | 21 | 127.029 | 126.527 | 90.264 | `InsufficientEvidence` |

## Planner decision

Only launch 1 for each model supplied two complete windows. Each window compares report time to first visible text at p95 and mean process energy per successful turn. The same metric must improve by at least 10% in each window with at most 5% regression on the other. Completion remains visible in the evidence. The [replay](../../../../../warm_tiles.py) checks both windows and the final live turn. The tables above use caller clocks. The planner uses report clocks.

| Model | Window | Report first p95, one → split (ms) | Process energy total, one → split (µJ) |
| --- | ---: | ---: | ---: |
| Qwen | 1 | 41.229 → 53.888 | 567,684 → 711,606 |
| Qwen | 2 | 37.765 → 43.026 | 565,720 → 726,138 |
| Llama | 1 | 125.815 → 151.704 | 173,862 → 212,955 |
| Llama | 2 | 128.211 → 133.313 | 239,237 → 319,451 |

Each later launch started with an empty profile. Its 21 measured pairs suffice for a fallback check only. Every process ended with an ordinary turn and a turn requesting the measured policy under a 20 ms step budget. Each requested turn reported `Unqualified` and executed one Responsive call. All warmups and final checks are excluded from the timing summaries.

## Method

The [fixture](../../../../../../tests/warm_history/tiles.rs) seeds an independent conversation for each arm, ending at 2,048 tokens. The repeated fruit input adds 32 content tokens. Template rendering and reuse leave 47 new tokens after 2,043 retained on Qwen3 0.6B, and 42 after 2,048 on Llama 3.2 3B Instruct. The split trials submit 32 then 15 or 10. The test alternates arm order, checks the same greedy text and retained prefix within a process, and requires a one-token apple answer followed by a natural stop. It uses a four-token cap, reasoning off, one slot, 4,096 context, automatic attention and no shared snapshots. One repeated input cannot establish general output quality.

The process meter samples macOS resource usage around submission through slot release. Gen2 rounds each energy delta to microjoules before summing. These process estimates exclude the seed turn and cannot establish whole-device or GPU energy savings. Compare within a launch. Run order was Qwen 1, Llama 1, Llama 2, Qwen 2, Qwen 3, Llama 3. Three CPU reliability probes were active on this shared 64 GiB M4 Pro. Repeat on idle hosts for qualification.

These records used the working tree based on `137fe883`, rustc 1.98.0, macOS 26.3, and the native revision in each profile. The release test binary SHA-256 was `d0eb3d5793e2a0fe689ec1000820c615f465dc49268bb45692565b177ce8c8cc`. Later edits named the split limits, simplified the calibration checks and added a separate deadline report. The timing series belongs to the earlier build.

## Reproduce

Set `PIO_TEST_MODEL` to the [pinned GGUF](../../../../../fixtures/embedded/models.json) for each model and `GEN2_FIRST_TEXT_MODEL` to `qwen3-0.6b` or `llama-3.2-3b-instruct`. From the repository root, choose a fresh directory and run once per model with the matching stem.

```sh
out="${out:?Set out to a fresh output directory shared by both runs}"
mkdir -p "$out"
export GEN2_WARM_ATTENTION=auto
stem=qwen
for launch in 1 2 3; do
    pairs=21
    if [ "$launch" = 1 ]; then pairs=60; fi
    PIO_SCHEDULER_TRIALS="$pairs" GEN2_LATENCY_OUTPUT="$out/$stem$launch.jsonl" \
        cargo test --release --offline --locked --features validation --test warm_history \
        -- --ignored --exact tiles::warm_append --test-threads=1
done
```

Use `python3 -B benches/warm_tiles.py` for the checked-in runs. Pass the directory containing all six new files as the first argument to replay them.
