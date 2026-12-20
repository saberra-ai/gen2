# Finishing strict JSON without another model pass

When a strict greedy answer is complete and the grammar permits no extension, Gen2 delivers its final text and ends on the next pull. A three-token label takes two single-token decode calls after prompt processing. The previous implementation submitted the third token to the model to predict the only legal next token, EOS.

The optional [forced token preview](lookahead/README.md) extends the final skip to a proven sequence of up to 16 more token IDs. Its control includes the single-pass optimization measured here.

A valid prefix alone cannot trigger this path. For example, after reading `a` under `ab?`, the model can still choose `b`. The [matcher tests](../../../../../src/backend/common/grammar.rs) cover this ambiguity and a failed match. The [native tests](../../../../../tests/request_schema.rs) check token limits, interruption, checked streaming and non-greedy requests. Reaching the output limit still reports a length stop even when the bytes form valid JSON.

## What the experiment measures

Each two-model series on the shared Apple M4 Pro has three pairs of release processes per [pinned model](../../../../fixtures/embedded/models.json), with all 29 layers on Metal. The [workload](../../../../../tests/grammar_decode.rs) creates a fresh session per request on a resident model. It rotates among three labels or three inventory identifiers with the correct value repeated in the prompt. Reasoning is off, context is 2,048 tokens and the output cap is 48. This tests constrained copying. It cannot establish general classification accuracy.

Discard one warmup per workload in each process. Pair the 34 remaining trials by launch, prompt and position, giving 102 pairs per row. The process order alternates. The caller clock starts before building the turn and ends after the checked result returns. It excludes model loading, schema construction and waiting for the controller to release its slot after return. The decode clock after the first pull sums later backend pulls. Its change helps separate the saved step from noise in prompt processing and first sampling.

Replay checks launch order, file digests, model and executable identities, native revision consistency, device, exact answers, token counts, validation and finish reasons. It requires one fewer native sample, one fewer decode call and one fewer submitted token for every candidate response, including warmups. Both builds deliver the same number of pulls.

## Final comparison

The [repeat](final/launches.jsonl) matched all 408 measured pairs byte for byte. Every answer passed independent validation, matched the requested value and stopped normally. Each of the 12 workload and process pairings had a positive median saving. All times are milliseconds. The two paired columns show median savings within matching trials, first for the entire request and then for the backend pulls after the first pull.

| Workload | Median before → after | p95 before → after | Paired total | Paired later pulls | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen label | 42.41 → 39.09 | 49.69 → 45.84 | 3.40 | 3.48 | 87/102 |
| Qwen identifier | 99.29 → 96.49 | 118.81 → 130.76 | 3.33 | 3.16 | 67/102 |
| Llama label | 129.34 → 116.08 | 191.35 → 151.77 | 14.74 | 12.13 | 88/102 |
| Llama identifier | 259.38 → 251.07 | 349.60 → 347.46 | 14.46 | 10.84 | 70/102 |

Label medians fell 7.8% on Qwen and 10.3% on Llama. The saving applies to completion. The first prediction still requires prompt evaluation. On Qwen labels, median time to first text moved from 32.14 to 32.27 ms.

**Qwen identifier p95 worsened in both series.** In each series, two of three process pairs saw higher p95 on this workload. In the repeat, p95 for the later pulls alone increased from 73.33 to 83.36 ms. The counters establish less work per response. They cannot explain the slower tail. One-minute load ranged from 8.6 to 26.1. Clippy overlapped the first Qwen pair. CPU checks were running during the wider experiment. The [one-process comparison](#alternate-requests-on-one-resident-qwen-model) below narrows the gap between paired requests. These results do not qualify a latency target for open-ended text or a warm conversation.

## Reverse the Qwen launch order

The [additional Qwen run](reverse/launches.jsonl) reversed the order in each process pair using the two final executables. Load ranged from 5.0 to 5.8. All 204 measured responses matched their controls and passed validation. This follow-up was prompted by the slower identifier tail. Each pooled row combines the final and reverse trials with equal counts of each launch order. To reproduce the pooled percentiles, concatenate the nonzero trials from both folders by workload and build, take the median and select the 194th smallest of 204 elapsed times for p95.

| Qwen workload | Median before → after (ms) | p95 before → after (ms) | Faster pairs |
| --- | ---: | ---: | ---: |
| Reverse label | 42.29 → 38.03 | 65.91 → 55.01 | 88/102 |
| Reverse identifier | 98.43 → 94.12 | 167.04 → 158.35 | 76/102 |
| Pooled label | 42.38 → 38.52 | 52.58 → 52.02 | 175/204 |
| Pooled identifier | 98.53 → 95.00 | 127.26 → 149.26 | 143/204 |

Reversing order changed the sign of the identifier p95 difference. The pooled identifier p95 still rose 22.0 ms. These observations leave tail performance unresolved. We kept the change because it eliminates an unnecessary inference step on every eligible answer and improves typical completion in all three series. This accepts a risk on longer identifiers. No p95 improvement is claimed for that workload.

## Alternate requests on one resident Qwen model

The [one-process trace](interleaved-qwen.jsonl) tests whether the higher identifier p95 persists when matching requests are adjacent. The model, executable, runtime, prompt and schema stay the same within each pair. A test-only switch selects the ordinary final advance or the shortcut before submitting each request. Each call starts a fresh session. The test waits for the controller slot to be released after stopping the caller clock. Every measured answer and both warmup pairs matched exactly, including the validation outcome and stop reason.

After one warmup pair per workload, 204 pairs remain for each task. Each arm went first 102 times per task. Each of the three expected answers occurred 34 times in each order. Each shortcut saved one native sample, one decode call and one submitted token. The number of pulls stayed constant. All times are milliseconds.

| Qwen workload | Median before → after | p95 before → after | Median paired saving | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| Label | 42.57 → 38.27 | 53.64 → 48.47 | 4.11 | 195/204 |
| Identifier | 98.00 → 94.00 | 139.26 → 123.46 | 3.77 | 172/204 |

Identifier p95 rose from 128.58 to 135.29 ms when the control ran first and fell from 147.44 to 120.53 ms when the shortcut ran first. The median paired saving was positive in both orders. The median saving in backend pulls after the first pull was 3.47 ms. First-text p95 rose from 47.56 to 48.86 ms.

Five CPU endurance processes shared the M4 Pro. The experiment reduces the time between matched observations, but shared device state can carry over to the second request. The separate-process regression and the mixed results by order leave a tail latency guarantee open.

Run the ignored library test alone to keep its switch isolated. The [workload](../../../../../tests/support/grammar_decode.rs) is shared with the separate-process test. The [replay](../../../../grammar_pairs.py) checks order, build metadata, prompts by token count, output bytes, native work and timing consistency. The archive test also pins the trace and executable digests.

```sh
GEN2_FIRST_TEXT_MODEL=qwen3-0.6b PIO_TEST_MODEL="$QWEN" \
  GEN2_GRAMMAR_OUTPUT="$(mktemp -d)/pairs.jsonl" \
  cargo test --release --locked --offline --lib --features validation -- \
  --ignored --exact backend::llama::puller::paired::alternating_grammar_end --test-threads=1
python3 -B benches/grammar_pairs.py benches/results/embedded/grammar/terminal/interleaved-qwen.jsonl
python3 -B -m unittest discover -s benches -p 'test_grammar_pairs.py'
```

## Initial comparison

The [initial run](initial/launches.jsonl) used the same logic before a private method rename and comment cleanup. One-minute system load ranged from 15.0 to 55.0. Five CPU endurance tests and other applications shared the host. The table uses milliseconds and nearest-rank p95. Positive paired savings favor skipping the model pass.

| Workload | Output tokens | Median before → after | p95 before → after | Median paired saving | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen label | 3 | 47.15 → 41.90 | 73.61 → 55.52 | 5.14 | 91/102 |
| Qwen identifier | 16 | 105.30 → 98.99 | 156.27 → 177.63 | 7.08 | 82/102 |
| Llama label | 3 | 134.16 → 117.95 | 174.43 → 147.96 | 12.91 | 79/102 |
| Llama identifier | 11 | 267.17 → 250.56 | 378.10 → 334.37 | 9.73 | 66/102 |

The Qwen identifier p95 increased by 21.36 ms. All three process pairs improved the median for each workload. Individual calls can still take longer.

## Reproduce

Use separate checkouts for the control at `e89b30a4` and the implementation with this report. Copy the current `tests/grammar_decode.rs` to the control checkout to record native counters in both builds. Build each test with the same toolchain and copy the executable reported by Cargo to a distinct path. Set `CONTROL` and `TERMINAL` to those paths and supply the pinned GGUF paths in `QWEN` and `LLAMA`.

```sh
cargo test --locked --offline --release --features validation --test grammar_decode --no-run
python3 -B benches/grammar_decode.py "$(mktemp -d)/series" --end \
  --control "$CONTROL" --terminal "$TERMINAL" --qwen "$QWEN" --llama "$LLAMA"
```

For the reverse capture, add `--reverse-qwen` to the collection command and omit `--llama` and its path. Replay the saved measurements without a device or model.

```sh
python3 -B benches/grammar_decode.py benches/results/embedded/grammar/terminal/initial --end
python3 -B benches/grammar_decode.py benches/results/embedded/grammar/terminal/final --end
python3 -B benches/grammar_decode.py benches/results/embedded/grammar/terminal/reverse --end --reverse-qwen
python3 -B -m unittest discover -s benches -p 'test_grammar_decode.py'
```
