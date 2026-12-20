# Copying text on a warm conversation

See [measured proposal widths](../retained/README.md) for a fixed-length comparison that includes cancellation and a held-out copy.

With no advance preparation, lookup reduced median completion from 94.9 to 47.8 ms on Qwen3 0.6B and from 304.5 to 165.4 ms on Llama 3.2 3B. The models copied 22 tokens from the prompt and kept the conversation for an ordinary follow-up. Each lookup reply needed six native decode calls. Ordinary replies needed 22. The target checked 20 proposed tokens across five blocks and accepted 16 in every lookup reply.

## Time from submission

Each row covers 108 scored replies on a shared M4 Pro. All times are milliseconds. First text, completion and the longest gap between updates show median / p95. Paired change is the median completion difference from ordinary decoding in the same trial. Worker and serial total show medians. The last column counts replies completed in less than 100 ms after submission.

| Model | Mode | First text | Complete | Paired change | Worker | Serial total | Longest gap | Below 100 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen | Ordinary | 17.4 / 18.7 | 94.9 / 120.0 | — | — | 94.9 | 7.1 / 9.8 | 97 |
| Qwen | Lookup | 17.4 / 19.2 | 47.8 / 58.9 | −46.9 | — | 47.8 | 9.1 / 10.6 | 108 |
| Qwen | Prepared | 8.3 / 10.8 | 85.5 / 108.8 | −9.2 | 27.7 | 113.2 | 7.0 / 9.7 | 98 |
| Qwen | Both | 8.4 / 10.5 | 39.2 / 50.3 | −56.0 | 27.6 | 66.7 | 9.2 / 12.2 | 108 |
| Llama | Ordinary | 70.4 / 81.5 | 304.5 / 375.6 | — | — | 304.5 | 21.4 / 28.1 | 0 |
| Llama | Lookup | 70.4 / 82.6 | 165.4 / 194.6 | −138.4 | — | 165.4 | 27.5 / 34.2 | 0 |
| Llama | Prepared | 17.9 / 21.4 | 251.5 / 310.2 | −52.5 | 79.7 | 331.4 | 21.3 / 28.3 | 0 |
| Llama | Both | 17.7 / 21.5 | 112.6 / 133.4 | −191.3 | 79.7 | 192.5 | 27.4 / 32.5 | 0 |

Preparation works best when the host already has the input and can overlap the worker with other activity. On both models, adding worker time to lookup gave a higher median total than starting lookup immediately. Lookup alone saved time after first text but left longer gaps between updates. The [independent reply comparison](../README.md) found little benefit on free writing. Lookup stays opt-in.

## Does lookup help after preparing the input?

For each pair with the same preparation setting, compute 100 × (1 − completion with lookup / completion without lookup). Each cell is the median percentage saved within one process. Both models cleared the 10% threshold in every process, with or without preparation. A separate exploratory run of 24 trials per setting is excluded.

| Model | Preparation | Run 1 | Run 2 | Run 3 |
|---|---|---:|---:|---:|
| Qwen | No | 49.2% | 49.3% | 49.5% |
| Qwen | Yes | 54.3% | 54.3% | 55.1% |
| Llama | No | 45.1% | 45.5% | 46.1% |
| Llama | Yes | 54.9% | 55.3% | 55.4% |

## What the models got right

All 864 scored replies copied the passage exactly and stopped normally. The four modes agreed on the following answer and retained 58 tokens on Qwen or 107 on Llama. Asked which direction the bridge was, Llama answered `North` every time. Qwen always answered `bridge`. The checks establish that the next turn behaved the same as ordinary decoding for this input. Qwen failed the direction question even with ordinary decoding.

## What changed in the session

The [turn API](../../../../../docs/embedded-runtime.md#speed-up-a-copy-inside-a-conversation) can verify proposed output with the target model while keeping the conversation for another turn. The first token uses ordinary sampling. The controller checks for other work before permitting new proposals. The native session keeps the anchor and the verified tokens consumed by the decoder. It removes any unconsumed suffix before restoring the context.

The [native test](../../../../../src/backend/llama/session/control.rs) stopped after the first verification block with zero or one of the accepted tokens consumed. On both models the retained token IDs and native position matched the consumed prefix. An ordinary pull from the new position completed the same 16-token sequence as the uninterrupted control. The existing test for withdrawing permission also passed.

The [public tests](../../../../../tests/prompt_lookup/turn.rs) exercised limits of 4, 9 and 16 tokens with standard lookup and a one-microsecond soft block budget. Both pins matched the ordinary reply and next turn at each cap. A separate 128-token repetition test stopped after receiving at least six words. Cancellation retained the partial assistant message. Dropping the reader kept only the input. Both released the session and rebuilt from history with the same prompt length and reply as a new session.

## Method

These measurements used the code in `7e6f0c1b`, before the [token buffer repair](../../../../../docs/plans/embedded-runtime-status.md#token-buffer-ownership). The release executable had SHA-256 `ace640fc5bc2b3763884fe088e560d050e7ec9fcfa9e5c59a90d212480a2895a`. The [launch log](launches.txt) records AC power and load on one shared Apple M4 Pro with 64 GB and macOS 26.3. A resource pilot ran throughout. Both [Q4_K_M pins](../../../../fixtures/embedded/models.json) used llama.cpp `8642541b`, 29 of 29 layers on Metal, greedy text, reasoning off, a 4,096-token context, one slot, a 4,096 MiB model budget and `FirstText`. Both controls paid the feature's memory reservation.

Each arm starts a new conversation with the same short exchange. Turn two asks for a literal copy of a 22-token passage from the prompt with a 32-token cap. Turn three asks which direction the bridge is. It uses ordinary decoding and the same live session. The prepared arms give Gen2 the copy request before submission, wait for a published prefix, and keep the hint alive. Preparation increases the number of input tokens retained from 13 to 52 on Qwen and from 42 to 79 on Llama. No output tokens are generated during preparation.

Each process rotates the starting arm once per trial. Exclude the first group of four as warmup. Score the next 36 groups per process. The [replay](../../../../turn_lookup.py) checks the pinned profile, complete rotations, exact passage, prompt counts, stop condition, verified work, clock order, retained tokens and following answer. It pools individual samples across three launches for medians and nearest-rank p95. Timing starts before constructing the copy turn and stops at the first nonempty text or stream completion. Submission excludes model load, the seed turn, preparing the draft and the follow-up. Serial completion adds the worker to each request before taking the median. The gap is the longest interval between nonempty text updates in one reply.

## Reproduce

Point `PIO_TEST_MODEL` and `PIO_TEST_SECOND_MODEL` at the pinned Qwen and Llama files. Use an empty destination for each run. From the repository root, replay the checked-in measurements or collect new ones.

```sh
python3 -B benches/turn_lookup.py
out=$(mktemp -d)
qwen_path=$PIO_TEST_MODEL
run_copy() {
    PIO_TEST_MODEL="$2" GEN2_FIRST_TEXT_MODEL="$3" PIO_SCHEDULER_TRIALS=36 \
        GEN2_LOOKUP_OUTPUT="$out/$1.jsonl" \
        cargo test --offline --locked --release --features validation,llama-prompt-lookup \
        --test prompt_lookup -- --ignored --exact turn::conversational_copy --test-threads=1
}
for i in 1 2 3; do
    mkdir "$out/$i"
    if [ "$i" = 2 ]; then
        run_copy "$i/llama" "$PIO_TEST_SECOND_MODEL" llama-3.2-3b-instruct
    fi
    run_copy "$i/qwen" "$qwen_path" qwen3-0.6b
    if [ "$i" != 2 ]; then
        run_copy "$i/llama" "$PIO_TEST_SECOND_MODEL" llama-3.2-3b-instruct
    fi
done
python3 -B benches/turn_lookup.py "$out"
```

Raw launches in order are [Qwen 1](1/qwen.jsonl), [Llama 1](1/llama.jsonl), [Llama 2](2/llama.jsonl), [Qwen 2](2/qwen.jsonl), [Qwen 3](3/qwen.jsonl) and [Llama 3](3/llama.jsonl).
