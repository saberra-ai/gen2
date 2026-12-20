# Preparing a draft on a retained conversation

An application can use [one idle conversation](../../../../../docs/embedded-runtime.md#prepare-input-on-a-live-conversation) to process part of an authorized user draft before submission. The caller still sends the complete message. This moved work earlier on both models. Waiting until submission to start preparation made the caller wait longer.

See the [102-trial confirmation](series/README.md) for first text, completion and a held-out check of worker lead time on the corrected continuation path.

For unprepared turns, see [one Metal call versus two](tiles/README.md) and [F16 versus Q8 cache precision](cache/README.md).

## First visible text and completion

Each row covers 20 requests after a warmup. All times are **milliseconds**. First text and completion start at submission, before constructing the turn. The worker column includes hint creation, eligibility preview and waiting for preparation. Serial first text adds each request's worker, withdrawal and first-text times before taking p95. Median change compares first text with the ordinary request in the same trial.

| Model | Case | Tokens left | First median | First p95 | Median change | Complete p95 | Worker p95 | Serial first p95 | First below 100 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen](capped/qwen.jsonl) | ordinary | 47 | 25.588 | 26.755 | 0 | 31.256 | 0 | 26.755 | 20/20 |
| Qwen | prepared | 12 | 14.069 | 14.957 | -11.351 | 18.949 | 44.627 | 58.387 | 20/20 |
| Qwen | revoked | 47 | 24.390 | 25.596 | -1.027 | 30.410 | 45.602 | 71.084 | 20/20 |
| Qwen | edited | 29 | 19.456 | 20.807 | -5.830 | 25.330 | 46.553 | 67.360 | 20/20 |
| [Llama](capped/llama.jsonl) | ordinary | 42 | 92.021 | 100.557 | 0 | 112.158 | 0 | 100.557 | 18/20 |
| Llama | prepared | 8 | 22.723 | 26.500 | -67.507 | 38.493 | 125.639 | 151.185 | 20/20 |
| Llama | revoked | 42 | 83.430 | 92.799 | -7.947 | 106.123 | 122.110 | 212.103 | 20/20 |
| Llama | edited | 25 | 52.120 | 63.317 | -38.965 | 76.655 | 121.941 | 178.542 | 20/20 |

The foreground always evaluated one batch. All four cases used the same 2,090-token rendered prompt, returned the same one-token answer within each model and stopped on the next pull. Across the 20 matched submissions per model, preparation won 20 times on Qwen and 20 times on Llama. The [growing input comparison](growing/README.md) measures a separate 16-token writing task and isolates time after first text.

- Qwen retained 2,043 tokens from history. The worker added 35, leaving 12 for submission. Llama retained 2,048 and added 34, leaving eight. Chat formatting accounts for tokens beyond the 32-token addition.
- An edit left 2,061 reusable tokens on Qwen and 2,065 on Llama. Both discarded 17 tokens of work. Withdrawal after publication discarded the entire addition. The previous conversation stayed usable. Device activity before submission can affect the withdrawn case even with the same retained token count.
- The first sampling call includes waiting on the final Metal batch. Its p95 changed from 21.381 to 10.946 ms on Qwen and 86.603 to 22.272 ms on Llama. This clock includes backend work still pending when sampling began. It cannot isolate sampler arithmetic.

## What happens during preparation

The planner limits resident preparation to eight tokens per scheduling step. The controller checks for cancellation or foreground work between native calls. A new request can take over the conversation before a hint finishes. There is no prepared response and the worker samples no output.

In a separate launch, the [interruption fixture](../../../../../tests/warm_history.rs) reused the same idle 2K conversation. After the first completed step it waited `(131 × trial) mod 2500` microseconds before revoking a hint, collected its result, then prepared the same prefix to completion with a fresh hint. Each pair ended by dropping the prepared hint except the last, which supplied the foreground turn. The test excluded one warmup pair and scored 20 pairs per model.

| Model | Release median | Release p95 | Maximum release | Below 20 ms | Caller wait p95 | Complete worker p95 | Longest step p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen](capped/qwen-interrupt.jsonl) | 5.337 | 6.694 | 6.707 | 20/20 | 6.708 | 44.016 | 7.815 |
| [Llama](capped/llama-interrupt.jsonl) | 16.672 | 19.962 | 20.165 | 19/20 | 19.974 | 108.799 | 22.096 |

Release runs from revocation to controller slot release. Caller wait ends when the caller collects the result. Longest step is the maximum per completed worker. The final Metal step also waits for the GPU. Llama exceeded 20 ms once. These targeted interruptions do not qualify ordinary generation cancellation or cover arbitrary arrival times.

## Earlier single batch

The [Qwen](qwen.jsonl) and [Llama](llama.jsonl) captures at `81ec9ede` used one worker batch on this input. Qwen first-text p95 changed from 28.282 to 16.350 ms and Llama from 104.886 to 27.616 ms. The matched worker p95 was 33.929 and 108.335 ms respectively. A single noninterruptible batch leaves little opportunity for the scheduler to yield. The later build took five steps on both models. Compare ordinary and prepared requests **within** a launch. The two builds ran at different times and also differ in how they restore an abandoned draft.

## Method and reproduction

One shared Apple M4 Pro, 64 GB, macOS 26.3, release profile, [pinned Q4_K_M files](../../../../fixtures/embedded/models.json), llama.cpp `8642541b`, all 29 layers on Metal, automatic attention, greedy sampling, reasoning off, 4,096 context, one slot, no snapshot cache. A separate resource pilot ran on this host. Thermals and other work were uncontrolled. One launch per model per experiment falls short of the [interim replication requirement](../../../../../docs/plans/embedded-inference-roadmap.md#05-establish-interim-regression-checks).

The capped timing and interruption runs used the same release test executable, SHA-256 `acd780a912ff119cbf64c9f7fec0de2a99370911c37c952e0cecee79183efb44`. They precede a correction to output reservation when continuing without a new user message. Every scored foreground request here has a new user message. At `271ef3d1` the corrected build passed the four cases again on both pins with one warmup and one scored trial. This was a functional check only. Repeat the full matrix on the release candidate before making a latency claim.

The [test](../../../../../tests/warm_history.rs) builds an independent 2,048-token conversation for each case. It rotates the starting case by one every trial. The draft contains 30 repetitions of a fruit name. The submitted message has 32. The edited prediction starts with 12 matching repetitions then 18 of a different fruit. This synthetic task exercises token reuse. It does not measure edit probability, actual typing time, energy savings or task quality. The matched case assumes preparation finished before submission. Percentiles use nearest rank, excluding trial zero.

From the repository root, set `PIO_TEST_MODEL` and `PIO_TEST_SECOND_MODEL` to the matching Qwen and Llama GGUF paths. Use a new output directory. Run each process separately.

```sh
out=$(mktemp -d)
export GEN2_WARM_ATTENTION=auto PIO_SCHEDULER_TRIALS=20
run_trial() {
    GEN2_FIRST_TEXT_MODEL="$1" PIO_TEST_MODEL="$2" GEN2_LATENCY_OUTPUT="$out/$3.jsonl" \
        cargo test --release --locked --features validation --test warm_history \
        -- --ignored --exact "$4" --test-threads=1
}
run_trial qwen3-0.6b "$PIO_TEST_MODEL" qwen-interrupt resident_prefix_interruptions
run_trial llama-3.2-3b-instruct "$PIO_TEST_SECOND_MODEL" llama-interrupt resident_prefix_interruptions
run_trial qwen3-0.6b "$PIO_TEST_MODEL" qwen resident_prefix
run_trial llama-3.2-3b-instruct "$PIO_TEST_SECOND_MODEL" llama resident_prefix
python3 benches/resident_prefix.py --directory "$out"
python3 benches/resident_prefix.py --directory "$out" --interruptions
```

Omit `--directory` to replay the checked-in inputs. Use `--single-batch` for the earlier build. The [replay](../../../../resident_prefix.py) checks model and native identities, rotation, work, answer equality and clock ordering. The lifecycle test uses the same environment and the name `resident_prefix_lifecycle`. It needs no output file.

## Additional correctness checks

With each pinned model in `PIO_TEST_MODEL`, the [native checks](../../../../../src/backend/llama/session/prefix.rs) rejected saving and loading during staging, preserved an existing snapshot byte for byte and reserved room for a larger continuation in a 512-token context. The [multi-token comparison](../../../../../tests/prompt_hint.rs) checked a list and a follow-up turn against an untouched chat after both an accurate draft and an edit. These tests use the default debug profile.

```sh
cargo test --locked --lib session::prefix:: -- --ignored --test-threads=1
cargo test --locked --test prompt_hint edited_resident_input -- --ignored --test-threads=1
```
