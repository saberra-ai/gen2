# Long conversations on Metal

An 8K prefix was useful twice when the cache held only prompt checkpoints. Saving full continuations displaced that prefix after the first fork. A live parent stayed warm in both cases. The two policies served the same text in all six matched runs, including one incomplete answer.

## Second fork at 8K

Each row compares the same 32-word answer on the same model, cache layout and memory reservation. Both policies allow verified input prefixes. The continuation policy also saves the native state at the end of each eligible turn.

| Target and cache | Save continuations | Positions retained | New prefill positions | First text | Last minus first text | Caller finished |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen3 0.6B F16](both-qwen-f16-8192.json) | Yes | 0 | 8,353 | 5,620 ms | 300 ms | 6,354 ms |
| [Qwen3 0.6B F16](prompts-qwen-f16-8192.json) | No | 8,192 | 161 | 289 ms | 315 ms | 604 ms |
| [Llama 3.2 3B Q8](both-llama-q8-8192.json) | Yes | 0 | 8,376 | 17,848 ms | 668 ms | 19,369 ms |
| [Llama 3.2 3B Q8](prompts-llama-q8-8192.json) | No | 8,192 | 184 | 516 ms | 451 ms | 966 ms |

The first fork restored 8,192 positions in all four controls. Its continuation checkpoint needed space for both the native and framed copies. The first eviction removed the prefix before the second fork. The new policy removes that competition. It also gives up exact continuation after eviction. A later call can still use an eligible prefix and rebuild the suffix.

The Qwen F16 second fork finished prefill sooner but delivery from first to last text took 15 ms longer. A fast start alone cannot make these replies finish within 100 ms.

## Returning to the parent at 2K

The parent used 88 new positions on Qwen and 52 on Llama. Both branches reused 2,048 positions, and the edit reused zero. Each cell compares full continuation storage with input prefixes alone, in that order. Values are in milliseconds.

| Target | First text | First to last text | Last text to caller finish | Total |
| --- | ---: | ---: | ---: | ---: |
| Qwen F16 | 71.7 / 84.8 | 144.1 / 151.0 | 112.174 / 0.057 | 328.0 / 235.9 |
| Qwen Q8 | 102.7 / 125.4 | 159.7 / 195.8 | 63.178 / 0.061 | 325.6 / 321.3 |
| Llama F16 | 78.6 / 99.9 | 347.9 / 377.7 | 120.706 / 0.073 | 547.1 / 477.7 |
| Llama Q8 | 80.9 / 124.8 | 365.2 / 508.5 | 70.106 / 0.056 | 516.1 / 633.4 |

All six input-only parent returns recorded zero copy time. Llama Q8 at 2K took longer overall. Treat these single measurements as functional observations on shared hardware. The trial does not qualify a percentile, an automatic cache choice or a decode speedup.

## Output failures at 32K

[Qwen3 0.6B Q8](both-qwen-q8-32768.json) submitted 32,845 positions in the first request. The left fork reused 32,768 and evaluated 129. All five replies contained only one or two closing thinking tags and whitespace. None earned credit. The parent and left fork produced the same invalid reply. A successful backend stop and a correct prefix match are insufficient to qualify a model.

## Work and correctness

Each fresh process loads a [pinned Q4_K_M model](../../../fixtures/embedded/models.json) with 29 layers on an Apple M4 Pro running macOS 26.3. The native revision is `8642541b255bfb5dc39cd351a178be09013a55d6`. Other builds and an endurance run overlapped measurements. The clock starts after model load, before constructing each turn. The caller measures first and last nonempty text deltas and the return from `finish()`. Copy time can include prefix work before first text. Do not add it to total time.

The [fixture](../../../../tests/long_context.rs) uses a repeated word for the history, a short assistant acknowledgement, greedy sampling, reasoning off, no meta prompt and a 32-token output cap. The configured window adds 512 positions for formatting, the request and reply. The total admission cap is 24 GiB with two mutable contexts. The cache allowance budgets three context payloads plus 128 MiB. The ledger includes the entire allowance. For these layouts the two contexts cost 560 MiB F16 or 298 MiB Q8 at 2K, and 1,904 MiB F16 or 1,012 MiB Q8 at 8K. These are planned charges. The recorded cache bytes count stored snapshots. Neither measures peak process RSS.

The five requests are sequential. Seed the parent, ask two independent forks for different words, edit the opening of a third fork, then repeat the first fork's request on the parent. Drop each branch before opening the next. The runtime prefers a discarded branch when reclaiming an idle slot. Its weak session reference carries no transcript. A restored session with the same ID has its own lifetime.

The replay checks artifact identity, counts, clocks, cache charges, output and parent isolation. Each prompt must exceed the requested history depth. The submitted and retained positions must sum to that prompt. The live run also checks zero shed messages. At 8K, Qwen produced 22 of the requested 32 copies of `white` on the edit in all three trials. Replaying this known failure verifies the evidence. It earns no quality credit. Repeating words tests delivery and accounting. A separate recall task must check whether the model can use distant information.

## Reproduce

Set `PIO_TEST_MODEL` to the matching local model file. Choose `qwen3-0.6b` or `llama-3.2-3b-instruct`, a depth of 2048, 8192 or 32768, and `f16` or `q8`. Use a fresh output file each time. Leave `GEN2_LONG_PROMPTS_ONLY` unset for the continuation control.

```sh
export GEN2_FIRST_TEXT_MODEL=qwen3-0.6b GEN2_LONG_DEPTH=8192 GEN2_LONG_KV=f16
unset GEN2_LONG_PROMPTS_ONLY
GEN2_LONG_OUTPUT=control.json cargo test --release --locked --test long_context \
  -- --ignored --exact live_long_context --nocapture --test-threads=1
GEN2_LONG_OUTPUT=prefix.json GEN2_LONG_PROMPTS_ONLY=1 \
  cargo test --release --locked --test long_context \
  -- --ignored --exact live_long_context --nocapture --test-threads=1
```

The live test writes the capture before checking all five answers. It fails if any requested sequence is incomplete or wrong. In particular, expect the Qwen 8K edit and Q8 32K run to fail on the measured build. The archived binaries collected these failures before the live assertion was added.

Run `cargo test --locked --test long_context` to check the archived results without loading weights. In these captures the older control binary omitted `prompts_only`. The reader treats an absent field as false.
