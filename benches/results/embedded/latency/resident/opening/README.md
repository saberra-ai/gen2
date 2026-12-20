# Time to first text when only the chat template is known

On a warm chat, [preparing the opening](../../../../../../docs/embedded-runtime.md#prepare-the-opening-before-typing) moved six Qwen tokens or five Llama tokens to an idle worker. Both still needed one batch at submission. Waiting for the worker at submission increased first-text p95 in every launch. Keep the feature opt-in and submit immediately when input arrives.

## What changed at submission

The [test](../../../../../../tests/warm_history/opening.rs) compared an ordinary turn with a turn after the opening completed. Each case started with a separate 2,048-token conversation. The submitted text contained 32 repetitions of a word. With the template, each prompt had 2,090 tokens. The worker had no user text, sampled nothing and copied no snapshot.

| Model | Ordinary retained | With opening | Foreground tokens before and after |
| --- | ---: | ---: | ---: |
| Qwen3 0.6B | 2,043 | 2,049 | 47 → 41 |
| Llama 3.2 3B | 2,048 | 2,053 | 42 → 37 |

The caller measured from turn construction to the first nonempty text event and to the finished response. The worker clock spans hint construction through receipt. Serial adds the worker and caller times **within each trial** before computing p95. It estimates the cost without overlap. The paired median is the median of opening minus ordinary first-text times. Wins count earlier first text. All times are milliseconds. Other timing columns use nearest-rank p95.

| Launch | Ordinary first | Opening first | Paired median | Worker | Serial first | Ordinary finish | Opening finish | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [first-qwen](first-qwen.jsonl) | 46.722 | 40.446 | -2.171 | 25.684 | 66.130 | 56.685 | 51.344 | 3 / 5 |
| [first-llama](first-llama.jsonl) | 116.328 | 97.077 | -9.021 | 40.778 | 137.855 | 138.349 | 114.440 | 4 / 5 |
| [series1-qwen](series1-qwen.jsonl) | 43.130 | 39.229 | -2.330 | 30.209 | 69.438 | 55.196 | 51.256 | 15 / 20 |
| [series1-llama](series1-llama.jsonl) | 144.724 | 126.730 | 0.500 | 53.315 | 180.194 | 158.838 | 147.718 | 9 / 20 |
| [series2-qwen](series2-qwen.jsonl) | 45.644 | 34.451 | -2.377 | 20.849 | 54.528 | 54.037 | 45.071 | 17 / 20 |
| [series2-llama](series2-llama.jsonl) | 172.897 | 166.102 | -8.336 | 71.203 | 237.305 | 206.683 | 203.802 | 12 / 20 |
| [confirmed-qwen](confirmed-qwen.jsonl) | 58.665 | 44.054 | -0.890 | 35.462 | 82.660 | 73.513 | 51.458 | 15 / 20 |
| [confirmed-llama](confirmed-llama.jsonl) | 145.977 | 118.990 | -15.389 | 53.310 | 172.899 | 164.325 | 145.307 | 15 / 20 |

The final launch delivered first text in under 100 ms for 20 of 20 prepared Qwen turns and 17 of 20 prepared Llama turns. Llama lost more pairs than it won in series 1. The small sample and concurrent work limit what these tail measurements establish. Every pair matched on greedy reply and token counts. The fixture checks the answer in memory and stores a correctness flag.

In the final run, median time inside the first sample with an opening was 21.084 ms for Qwen and 82.040 ms for Llama. This includes outstanding GPU work. The [greedy path](../../../../../../src/backend/llama/puller.rs) reads [the logits](../../../../../../vendor/llama-cpp-2/src/context.rs) through `llama_get_logits_ith`, which synchronizes the context at the pinned native revision. The foreground batch submission alone understates the time needed to get scores. If the host already knows the full message, [preparing that message](../message/README.md) can move this wait out of the foreground. That experiment uses a different workload.

## Reproduce

One shared 64 GB Apple M4 Pro ran macOS 26.3. Three soak processes were running. Builds and host checks overlapped parts of the early measurements. Release builds used [pinned Q4_K_M files](../../../../../fixtures/embedded/models.json), llama.cpp `8642541b`, all 29 layers on Metal, automatic attention, one slot, 4,096 context tokens and no shared snapshots. The seed used `FirstText`. The measured turn used `Responsive`, thinking off, greedy decoding, a four-token cap and a one-token answer followed by stop. This workload measures neither cold start nor sustained decode.

Each process ran one unscored pair and alternated case order thereafter. The first five-pair pilot and series 1 and 2 used the prototype executable with SHA-256 `877cc14accf21be25cb7635936edba2b29a0b6c5530c3243a63ccdbc10587c9c`. The confirmation used the source at `504acc72` with additional assertions about the receipt and retained tokens, and no diagnostic print between worker and turn. Its executable SHA-256 was `091f918126731ccbdc8377629385527eaa68fe0769ddd64af1cddecba32970f7`.

From the repository root, run `python3 -B benches/opening.py` to check all 276 archived rows, including warmups. For new measurements, set `QWEN` and `LLAMA` to the two local model paths.

```sh
out=$(mktemp -d)
export GEN2_WARM_ATTENTION=auto
for launch in first series1 series2 confirmed; do
    export PIO_SCHEDULER_TRIALS=20
    if [ "$launch" = first ]; then export PIO_SCHEDULER_TRIALS=5; fi
    for tag in qwen llama; do
        case "$tag" in
            qwen) export GEN2_FIRST_TEXT_MODEL=qwen3-0.6b PIO_TEST_MODEL="$QWEN" ;;
            llama) export GEN2_FIRST_TEXT_MODEL=llama-3.2-3b-instruct PIO_TEST_MODEL="$LLAMA" ;;
        esac
        GEN2_LATENCY_OUTPUT="$out/$launch-$tag.jsonl" \
            cargo test --release --locked --features validation --test warm_history \
            -- --ignored --exact opening::unknown_input --test-threads=1
    done
done
python3 -B benches/opening.py "$out"
```
