# Cleared contexts for independent JSON replies

The [one-shot API](../../../../../docs/embedded-runtime.md#check-an-independent-json-answer) can use the same cleared llama.cpp allocation as an ordinary greedy generation. Each call builds its own grammar, tokenizes the entire prompt, checks the full output budget against the actual native capacity and validates the answer. No previous prompt tokens count toward the new request.

## What changed on an M4 Pro

Each row compares 102 pairs of checked replies. Entries show milliseconds with a fresh allocation → a cleared allocation. The first-text clock starts at dispatch after validator preparation. The first text can be an opening quote. Both other clocks start before building the request and compiling the validator. The answer clock ends after successful completion and validation. The release clock also includes waiting for the controller to report that the slot is free. These intervals overlap.

| Q4_K_M model and task | Median first text | Median checked answer | p95 checked answer | p95 through release | Faster completions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 0.6B label | 33.92 → 14.49 | 37.05 → 17.76 | 85.45 → 26.83 | 85.46 → 28.41 | 101/102 |
| Qwen3 0.6B ID | 42.65 → 23.66 | 45.95 → 27.00 | 79.35 → 38.15 | 89.44 → 41.27 | 101/102 |
| Llama 3.2 3B label | 97.20 → 77.66 | 109.15 → 88.94 | 135.51 → 112.44 | 141.39 → 113.62 | 94/102 |
| Llama 3.2 3B ID | 134.95 → 114.67 | 253.22 → 232.09 | 329.46 → 286.80 | 331.80 → 292.56 | 70/102 |

Creating a context took 18.93–22.26 ms at the median across the four workloads. Clearing a completed context took 1.29–1.37 ms. The saving includes other effects of keeping the allocation, such as avoiding destruction. The median of paired completion savings was 17.75 ms and 17.62 ms for Qwen labels and IDs, then 18.54 ms and 12.51 ms for Llama. The median of pairwise savings was positive in every round. The third Llama ID round illustrates how much the result depends on the statistic. Matching each prompt by index yielded a median saving of 4.145 ms, while the two independent medians went from 218.66 ms fresh to 241.95 ms cleared.

The [release test](../../../../../tests/grammar_decode.rs) ran on macOS 26.3 with 29 of 29 layers on Metal. Five CPU endurance probes shared the machine. Both arms enabled `validation` and [grammar lookahead](../terminal/lookahead/README.md). The same executable ran in separate processes. Each of three rounds alternated the order of the two processes per model. The [launch log](traces/launches.jsonl) records timings, one-minute system load, the executable digest and uncompressed trace digests. Process scheduling and changing contention limit any claim about the exact speedup. The timed build preceded the addition of the public schedule preview.

Within each launch the [workload](../../../../../tests/support/grammar_decode.rs) alternated labels and identifiers, discarding one warmup of each. It used the [pinned models](../../../../fixtures/embedded/models.json), a 2,048-token context, greedy sampling, a 48-token cap and reasoning off. Timing excludes loading, constructing the schema object and the initial vocabulary build. It includes compiling the validator. P95 uses nearest rank. The [replay](../../../../grammar_context.py) verifies the prompts' full native token counts, cleared allocation, fresh grammar, exact answers and terminal outcomes, including warmups.

All 408 measured pairs matched on output bytes and produced the expected value. Each prompt repeated the intended answer four times. This checks constrained copying. In a separate informal run of the documentation example, both models chose `billing` for a duplicate charge and `delivery` for a late package. For “I forgot my password.” Qwen chose `other` and Llama chose `billing`. Both passed the schema check. Test application accuracy separately.

The [ownership test](../../../../../tests/context_ownership.rs) also ran on CPU and Metal with history disabled. After an ordinary request prepared the spare, three independent checked requests needed no new context with reuse enabled. Disabling reuse required three allocations. A pressure signal released the idle spare. Every tracked owner count balanced at shutdown.

## Reproduce

Replay from the repository root without weights.

```sh
python3 -B benches/grammar_context.py benches/results/embedded/grammar/context/traces
python3 -B -m unittest discover -s benches -p test_grammar_context.py
```

To collect another series, set `QWEN` and `LLAMA` to the pinned files. Set `BINARY` to the executable Cargo prints and `OUTPUT` to an unused directory.

```sh
cargo test --release --locked --offline --features validation,llama-grammar-lookahead \
  --test grammar_decode --no-run
python3 -B benches/grammar_context.py "$OUTPUT" --capture "$BINARY" "$QWEN" "$LLAMA"
```

Exercise new schemas, rejection, pressure and the ordinary generation path on CPU. Repeat with the lookahead feature to check both configurations.

```sh
for weights in "$QWEN" "$LLAMA"
do
    PIO_TEST_MODEL="$weights" cargo test --locked --offline --release --features validation \
        --test context_reuse -- --ignored --exact \
        checked_one_shot_rebuilds_each_contract_and_obeys_host_limits --test-threads=1
done
```

The ownership check uses a single Qwen process with resource counters and execution history disabled.

```sh
PIO_TEST_MODEL="$QWEN" cargo test --locked --offline --release \
    --features validation,resource-audit,llama-grammar-lookahead \
    --test context_ownership -- --ignored --exact cleared_allocation_is_bounded_and_released \
    --test-threads=1
```
