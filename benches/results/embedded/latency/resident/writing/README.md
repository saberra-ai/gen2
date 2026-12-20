# First text and completion for open-ended writing

On the M4 Pro, precomputing a completed user message reduced the foreground wait for text. Waiting for that preparation after submission took longer overall in all four runs. The backend still had to generate the reply.

## Paired measurements

Each cell is a p95 in milliseconds over 30 held-out turns per arm, including rejected outputs. Each arrow goes from ordinary live append to a fully prepared message. Backend time sums iterator calls on each turn and can include waits for prompt logits. It overlaps the foreground interval. Total time starts immediately before preparing the message and includes the forecast call and foreground generation through stream finish. The preceding exchange and planning the verified load are outside both clocks. Percentiles are computed independently.

| Model and instruction language | First text | Foreground completion | Backend | Preparation | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen, English | 16.407 → 1.454 | 86.067 → 75.478 | 84.579 → 75.151 | 31.132 | 86.074 → 106.179 |
| Qwen, Korean | 21.654 → 1.527 | 77.345 → 74.156 | 75.762 → 73.796 | 41.362 | 77.355 → 110.465 |
| Llama, English | 58.658 → 0.933 | 289.476 → 230.211 | 287.716 → 229.771 | 79.427 | 289.488 → 300.504 |
| Llama, Korean | 83.750 → 1.347 | 294.636 → 218.523 | 293.136 → 218.040 | 104.575 | 294.645 → 325.214 |

## Forecast coverage

Each model wrote the beginning of a Korean poem from an English topic. The host accepted output containing at least one Hangul syllable and no Unicode replacement character. This checks basic text delivery. A single syllable can pass. No human graded the language, subject or poetry. The limit was 16 output tokens and natural stops were allowed.

Training counts are per arm. The second count includes accepted turns whose text-event count differed from the completion count. The ordinary per-token estimator would have dropped those observations. Each forecast needs 30 successes. Error is median absolute percentage error of the predicted median, scored on every held-out turn with a forecast, including failures. Each pair of errors gives first visible text and completion on the dispatch clock.

| Model and instructions | Accepted of 60 | Merged among accepted | Held-out accepted of 30 | Forecasts of 30 | Ordinary error | Prepared error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen, English | 20 | 20 | 25 | 0 | — | — |
| Qwen, Korean | 40 | 20 | 20 | 30 | 3.01% / 4.72% | 6.78% / 4.60% |
| Llama, English | 50 | 10 | 30 | 30 | 4.37% / 7.71% | 8.46% / 8.78% |
| Llama, Korean | 60 | 10 | 30 | 30 | 3.03% / 5.86% | 2.49% / 6.25% |

All 120 held-out pairs matched by text hash. Ten of 60 Llama training pairs with English instructions differed on the same repeated topic. Both arms failed the text check on those ten attempts. Greedy sampling alone did not establish equality across preparation paths. The [replay](../../../../../writing_forecast.py) uses the archived host verdict and output digest. It cannot grade the omitted text.

## Reproduce

The [Rust harness](../../../../../../tests/reply_completion.rs) used the pinned Q4_K_M models, full Metal offload, 2,048 tokens of context, FirstText prefill, greedy selection, reasoning off and no built-in meta prompt. Every arm starts with a fresh session and the same short exchange. The resident weights are shared. The arm order alternates. Each run discards one warm-up pair, repeats six training topics ten times, exports and imports the table, then repeats six other topics five times. Held-out results go to a separate table. Input and output text stay out of the traces.

Earlier 36-pair exploratory runs used the same topics. With Korean instructions Qwen produced 24 accepted training replies per arm. The recorded experiment uses the full 60-attempt history for both models and instruction languages. These repeated examples on one shared host measure timing and profile handling. They cannot establish generalization, quality, energy savings or a release latency guarantee. Two CPU reliability runs and build work overlapped the measurements.

Run from the repository root. Use a fresh directory and supply local model paths through `QWEN` and `LLAMA`. The final command without a directory replays the checked-in results.

```sh
set -eu
out=$(mktemp -d)
for language in en ko; do
  unset GEN2_KOREAN_INSTRUCTIONS
  if [ "$language" = ko ]; then export GEN2_KOREAN_INSTRUCTIONS=1; fi
  for name in qwen llama; do
    if [ "$name" = qwen ]; then
      export GEN2_FIRST_TEXT_MODEL=qwen3-0.6b PIO_TEST_MODEL="$QWEN"
    else
      export GEN2_FIRST_TEXT_MODEL=llama-3.2-3b-instruct PIO_TEST_MODEL="$LLAMA"
    fi
    GEN2_REPLIES="$out/$name-$language.jsonl" cargo test --release --locked \
      --features validation --test reply_completion -- --ignored --exact multilingual_writing
  done
done
python3 -B benches/writing_forecast.py "$out"
python3 -B benches/writing_forecast.py
```
