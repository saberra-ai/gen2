# Previewing forced tokens in checked replies

The optional `llama-grammar-lookahead` feature lets Gen2 stop running the model when a strict greedy reply has only one possible token sequence left. A grammar can fix the remaining string while leaving several token sequences possible. Gen2 needs a model prediction at each such choice.

## What was measured

The [same-process workload](../README.md#alternate-requests-on-one-resident-qwen-model) alternates two requests on the same resident model. Both paths already skip the final call to predict EOS. In a dedicated test process the control disables the preview queue at request setup. The second request uses the same prompt and allowed values. Each arm goes first 102 times per workload, with an equal number of prompts for each of three possible answers in each order.

The [Qwen](qwen.jsonl) and [Llama](llama.jsonl) traces use [pinned GGUFs](../../../../../fixtures/embedded/models.json) with all 29 layers on the shared Apple M4 Pro. Each trace includes one warmup pair and 204 measured pairs per workload. Five CPU endurance processes and other applications shared the machine. The caller clock includes constructing the turn and checking the completed JSON. It excludes model loading, schema construction and waiting for slot release after return. Warmups are checked and omitted from timings.

## Completion time

Times are milliseconds. The first two columns compare total caller time. First text ends at the first visible output. Paired savings use the median of the 204 differences. P95 uses nearest rank.

| Task | Median before → after | p95 before → after | First text p95 before → after | Median paired saving | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen label | 38.21 → 34.50 | 44.70 → 40.34 | 35.55 → 35.68 | 3.54 | 199/204 |
| Qwen identifier | 94.08 → 43.85 | 121.82 → 50.67 | 46.22 → 46.17 | 50.21 | 204/204 |
| Llama label | 126.47 → 114.08 | 168.51 → 150.28 | 130.31 → 133.79 | 12.77 | 193/204 |
| Llama identifier | 273.29 → 257.47 | 350.48 → 336.48 | 169.80 → 166.26 | 12.88 | 158/204 |

All 816 measured pairs matched on raw bytes and validation. Each produced the expected value and a normal stop. Preview reduced median identifier completion by 53.4% on Qwen and 5.8% on Llama. Both models showed positive median paired savings in each order. On Qwen the median time in backend pulls after the first fell from 53.45 to 3.14 ms. First text barely moved. On Llama labels, first-text p95 rose 3.48 ms even as completion improved.

In a preliminary run before adding the two reporting counters, the median Llama identifier improvement was 3.7%, below the 5% screening target used for the Qwen optimization. The final Llama result also varied by order, from 4.1% to 7.5%. One-minute host load was 5.35 at the beginning of the Qwen measurement and 24.74 at the end of Llama. Use within-model comparisons and measure on the intended host.

The prompt repeats the correct value four times. The benchmark checks constrained copying and the cost of a complete answer. It cannot establish accuracy for unseen classifications, speed for arbitrary prose, or the warm history latency target.

## Work per answer

| Task | Output tokens | Model samples before → after | Native decode submissions before → after | Forced tokens |
| --- | ---: | ---: | ---: | ---: |
| Qwen label | 3 | 3 → 2 | 2 → 1 | 1 |
| Qwen identifier | 16 | 16 → 2 | 15 → 1 | 14 |
| Llama label | 3 | 3 → 2 | 2 → 1 | 1 |
| Llama identifier | 11 | 11 → 5 | 10 → 9 | 6 |

The first sample uses prompt logits. Samples and submissions count different operations. On a Llama identifier, Gen2 still needs to supply forced tokens to the model before later choices. On a Qwen identifier, the model chooses the opening and then the value. The grammar determines the remaining 14 tokens. Each is still accepted into the sampler history and passes through the ordinary output filter. A caller can still cancel or reach the token limit. The final result must pass the same checks.

The [CPU test](../../../../../../tests/request_schema.rs) inserts a free digit between 24 fixed prefix tokens and 12 fixed suffix tokens. It checks model submissions at the choice and separately tests a limit two tokens beyond the prefix. The fixed prefix is longer than the 16-token preview limit. The [cross-build check](../../../../../grammar_branch.py) compares the chosen digit on the same pinned weights with the feature disabled and enabled. In this diagnostic the prompt requested 7. Both models returned 1 in both builds. A grammar that accepts any digit cannot enforce which digit is correct.

## Reproduce

The [guide](../../../../../../docs/embedded-runtime.md#preview-forced-tokens-in-a-strict-reply) describes the finite-score assumption and the conditions that disable preview. Keep the test isolated. The flag that switches the control arm exists only in library tests. Set `QWEN` and `LLAMA` to the pinned model paths. Run from the repository root.

```sh
out="$(mktemp -d)"
for model in qwen llama
do
    name=qwen3-0.6b
    pin="$QWEN"
    if [ "$model" = llama ]
    then
        name=llama-3.2-3b-instruct
        pin="$LLAMA"
    fi
    GEN2_FIRST_TEXT_MODEL="$name" PIO_TEST_MODEL="$pin" \
      GEN2_GRAMMAR_OUTPUT="$out/$model.jsonl" \
      cargo test --locked --offline --release --lib --features validation,llama-grammar-lookahead -- \
      --ignored --exact backend::llama::puller::paired::alternating_grammar_end --test-threads=1
    python3 -B benches/grammar_pairs.py "$out/$model.jsonl" --lookahead
done
```

Check the choice separately on CPU. These commands rebuild both configurations as needed.

```sh
python3 -B benches/grammar_branch.py qwen "$QWEN"
python3 -B benches/grammar_branch.py llama "$LLAMA"
```

Replay the archived traces without hardware or model files.

```sh
for model in qwen llama
do
    python3 -B benches/grammar_pairs.py \
      "benches/results/embedded/grammar/terminal/lookahead/$model.jsonl" --lookahead
done
python3 -B -m unittest discover -s benches -p 'test_grammar_pairs.py'
```
