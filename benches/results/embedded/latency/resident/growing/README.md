# Growing a draft on one idle conversation

When the host can process a draft before submission, keep the last completed hint alive and [extend it](../../../../../../docs/embedded-runtime.md#prepare-text-while-the-input-grows) on the same conversation. This saved a median **35.5 ms on Qwen** and **136.9 ms on Llama** per update compared with revoking and rebuilding. The update was faster in all 24 pairs on each model. Both preparation methods reached the same token boundary before submission.

## How much did the caller wait?

Times are medians in milliseconds on an Apple M4 Pro. Each row covers two launches with 12 paired writing tasks per launch. First text starts at submission and ends at the first nonempty text event. Finish ends when the stream returns its response. The last column measures the interval between those events on each turn before taking the median.

| Model | Path | First draft | Update | First text | Finish at 16 tokens | After first text |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B | Ordinary | — | — | 43.7 | 98.4 | 54.7 |
| Qwen3 0.6B | Rebuild | 44.8 | 54.7 | 9.4 | 63.2 | 53.7 |
| Qwen3 0.6B | Extend | 43.8 | 18.9 | 9.6 | 64.2 | 54.5 |
| Llama 3.2 3B | Ordinary | — | — | 232.2 | 395.9 | 168.6 |
| Llama 3.2 3B | Rebuild | 146.7 | 195.9 | 22.9 | 201.5 | 173.0 |
| Llama 3.2 3B | Extend | 149.7 | 56.5 | 23.9 | 195.5 | 171.3 |

The worker ran to completion before the simulated submission. The caller saw similar waits after both preparation methods. Extension needed less idle time. If the host waits for both preparation steps in series, the median sum through first text is 71.8 ms on Qwen and 230.1 ms on Llama. Submit directly when the user is already waiting. The final 15 generated tokens still account for most of the remaining wait on a prepared turn.

## Which replies finished within 100 ms?

The [replay](../../../../../resident_growing.py) counts strict matches and computes nearest-rank p95 from each set of 24 trials. First text and completion start at submission. The final column measures the remaining time on each individual response.

| Model | Route | First text under 100 ms | Complete under 100 ms | Completion p95 | After first text p95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen | Ordinary | 24 | 15 | 134.4 ms | 66.8 ms |
| Qwen | Rebuild | 24 | 22 | 149.5 ms | 128.4 ms |
| Qwen | Extend | 24 | 24 | 71.6 ms | 60.3 ms |
| Llama | Ordinary | 0 | 0 | 426.0 ms | 193.8 ms |
| Llama | Rebuild | 24 | 0 | 318.2 ms | 290.0 ms |
| Llama | Extend | 24 | 0 | 288.1 ms | 261.8 ms |

Adding the first draft and update time to each matching submission left zero prepared replies below 100 ms on either model. These small samples show how much the result depends on available lead time. The [complete-message study](../message/forecast/README.md#what-remains-after-first-text) used a different preparation policy and recorded dispatch time separately.

## What ran

The [writing fixture](../../../../../../tests/warm_history/growing.rs) starts each case with an equivalent committed conversation. The first draft describes a research ship. The update asks for a story continuation. The submitted text adds a character's perspective. Each trial rotates the order of ordinary, rebuild and extend. All 144 foreground turns used greedy sampling with thinking off and hit the 16-token cap. Each of the 96 prepared responses matched its ordinary control on text, prompt and output counts, and finish reason. The fixture records the comparison without retaining generated text. These are partial story continuations. They provide no evidence about whole-story quality.

| Model | Committed prefix | First draft boundary | Final boundary | Rebuild work | Extension work | Tokens left at submission |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | 90 | 155 | 178 | 88 | 23 | 12–14 |
| Llama | 109 | 173 | 196 | 87 | 23 | 8–10 |

Each update had a 10-second publication deadline. The planner recorded zero rewind on extension. The worker evaluated batches of 8, 8 and 7 tokens. The two models ran separately with a 4,096-token context, one slot, snapshot caching disabled, Q4_K_M weights and all 29 layers offloaded to Metal. There was no draft model or speculative output. Two CPU soak pilots ran concurrently. This small repeated workload includes the first scored turn of each launch. It does not qualify a latency percentile, a power saving or a sustained decode improvement.

## Replay

From the repository root, run `python3 -B benches/resident_growing.py`. The [checker](../../../../../resident_growing.py) validates model pins, device, rotation, plan boundaries, worker batches, foreground reuse, clocks, decode counts and the recorded comparison. The trace stores at most eight batch sizes. For a longer foreground prefill, the checker bounds unlisted tokens using the number of remaining batches and the maximum batch size.

The measured release executable had SHA-256 `41d34e05d9fba8eec0889e6768ddde462c44198bc33a6c279c0681e8a0f9cd29`. Its source patch from `bd52b953` under `src` and `tests` had SHA-256 `6b70b3c2d15286cfab35fecadd71121df97cd9b9bdd23e0886f29d6b875510ab` from `git diff bd52b953 acfe6827 -- src tests`.

A follow-up takeover check set a 250 ms publication deadline on a 3,072-repetition update. The worker ran 49 steps on Qwen and 14 on Llama before reporting `DeadlineExceeded`. The controller reported slot release at 253.7 and 262.7 ms, respectively. Neither attempt trained the successful work estimate. The real turn reused the previous draft and matched the control. This window was chosen to expire during active work on these models and can miss that interval on other hosts. The deadline bounds publication. An in-flight batch can delay release.

To collect another series, set `PIO_TEST_MODEL` and `PIO_TEST_SECOND_MODEL` to the [pinned local GGUFs](../../../../../fixtures/embedded/models.json) for Qwen and Llama, respectively. Use a fresh output directory. The takeover test covers early submission, cancellation, dropping work, cache clear, revocation, deadline expiry, an edited prefix, stale siblings and successive updates.

```sh
set -eu
out=$(mktemp -d)
qwen=$PIO_TEST_MODEL
export GEN2_WARM_ATTENTION=auto
for name in qwen llama; do
    if [ "$name" = qwen ]; then
        export GEN2_FIRST_TEXT_MODEL=qwen3-0.6b PIO_TEST_MODEL="$qwen"
    else
        export GEN2_FIRST_TEXT_MODEL=llama-3.2-3b-instruct PIO_TEST_MODEL="$PIO_TEST_SECOND_MODEL"
    fi
    cargo test --locked --offline --release --test warm_history -- \
        --ignored --exact growing::takeover resident_prefix_lifecycle --test-threads=1
    GEN2_LATENCY_OUTPUT="$out/$name-deadline.jsonl" cargo test --locked --offline --release \
        --test warm_history -- --ignored --exact resident_prefix_deadline
    for launch in 1 2; do
        GEN2_LATENCY_OUTPUT="$out/$name-$launch.jsonl" cargo test --locked --offline --release \
            --test warm_history -- --ignored --exact growing::writing
    done
done
python3 -B benches/resident_growing.py "$out"
```
