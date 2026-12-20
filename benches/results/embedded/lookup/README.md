# Target-verified prompt lookup on Metal

On one M4 Pro, copying the same 22-token passage finished about 49% sooner on Qwen3 0.6B and 45% sooner on Llama 3.2 3B. The target needed six decode calls instead of 22. Editing two words saved about 30%. The free-writing prompt saved one call and showed no consistent completion benefit.

All 90 pairs matched in visible text, token count and termination. Repetition, copying and editing also matched the expected strings. Free writing was a control for low overlap. Qwen answered in one sentence and Llama reached the 32-token limit. Agreement on that control says nothing about instruction quality.

For a workload that stops before its output cap, the [variable-length comparison](replies/README.md) tests whether the planner can select a width across two different answer lengths and preserve each answer on changed inputs.

The [conversation comparison](turn/README.md) tests the same passage on a warm second turn, including preparation before submission and the next ordinary reply.

## What a caller waited for

Each cell shows ordinary generation followed by [prompt lookup](../../../../docs/embedded-runtime.md#speed-up-copying-and-small-edits). Times are pooled medians in milliseconds. Gap is each reply's longest interval between nonempty text events. The last column counts completed replies strictly below 100 ms per arm.

| Model and workload | Pairs | First text | Completion | Gap | Below 100 ms |
|---|---:|---:|---:|---:|---:|
| Qwen repeat | 18 | 18.3 → 18.2 | 73.2 → 44.3 | 4.5 → 9.6 | 18 → 18 |
| Qwen copy | 9 | 18.4 → 18.4 | 99.7 → 50.3 | 7.8 → 9.0 | 6 → 9 |
| Qwen edit | 9 | 18.2 → 18.5 | 96.5 → 66.4 | 7.4 → 9.8 | 8 → 9 |
| Qwen free | 9 | 14.1 → 14.6 | 85.7 → 85.6 | 6.5 → 9.4 | 9 → 9 |
| Llama repeat | 18 | 69.3 → 70.0 | 229.2 → 145.4 | 12.0 → 27.1 | 0 → 0 |
| Llama copy | 9 | 84.9 → 83.2 | 326.1 → 177.5 | 22.0 → 26.9 | 0 → 0 |
| Llama edit | 9 | 92.5 → 94.0 | 323.1 → 236.7 | 21.4 → 29.1 | 0 → 0 |
| Llama free | 9 | 68.9 → 69.4 | 395.5 → 404.1 | 21.3 → 28.1 | 0 → 0 |

The timer starts immediately before `stream()`. It includes prefill, sampling and delivery through `finish()`. Loading, warmup, preview and the subsequent controller barrier are outside that interval. `settled_us` includes the barrier. Qwen copy reached the barrier at a median 101.9 → 52.5 ms and Llama at 328.3 → 179.6 ms.

## How often it helped

The check set before measurement was at least 10% lower median paired completion time on exact copies in every process. Compute each saving as `100 × (1 − lookup_us / ordinary_us)` before taking a median. Launch columns show percentages. Ranges cover individual completion times in milliseconds. Calls count native target decode batches after prefill. Acceptance divides accepted proposals by positions submitted to verification, including the suffix discarded on a miss.

| Workload | Ordinary range | Lookup range | Launch 1 | 2 | 3 | Calls | Accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen repeat | 70.1–80.9 | 43.0–55.5 | 39.6 | 37.6 | 38.9 | 15 → 5 | 11/11 |
| Qwen copy | 94.2–101.8 | 48.1–55.1 | 49.4 | 49.4 | 49.2 | 22 → 6 | 16/20 |
| Qwen edit | 93.8–100.1 | 65.5–68.8 | 32.2 | 30.1 | 31.0 | 22 → 10 | 12/20 |
| Qwen free | 82.9–93.9 | 82.6–95.1 | 0.2 | 0.1 | 2.4 | 20 → 19 | 1/4 |
| Llama repeat | 224.2–281.6 | 143.2–166.5 | 36.6 | 36.7 | 36.3 | 15 → 5 | 11/11 |
| Llama copy | 313.1–399.8 | 173.8–220.6 | 44.6 | 44.2 | 45.8 | 22 → 6 | 16/20 |
| Llama edit | 322.2–402.0 | 225.1–276.4 | 33.9 | 28.2 | 29.3 | 22 → 10 | 12/20 |
| Llama free | 392.6–443.6 | 387.1–493.0 | 0.1 | 0.5 | −2.3 | 31 → 30 | 1/4 |

All 72 high-overlap pairs finished sooner. Three Qwen and four Llama free-writing pairs finished later. The longest completed proposal and verification block took 7.8 ms on Qwen and 24.9 ms on Llama. A block can delay the next scheduling decision. These clocks do not establish cancellation latency. The [separate cancellation experiment](stops/README.md) measures actual release after the caller signals the decoder.

## Reproduce

The [worker and replay](../../../../tests/prompt_lookup.rs) use the [pinned Q4_K_M files](../../../fixtures/embedded/models.json), llama.cpp `8642541b255bfb5dc39cd351a178be09013a55d6`, 29 offloaded layers and a shared 64 GB Apple M4 Pro running macOS 26.3. A separate Qwen endurance test was active. The release executable from `754acbcc` had SHA-256 `a2fa0edb585dc1de8c27ccc3d20cac0d7d3dce701c81719459f5e5e347e9ce55`. The archive replay test was added afterward.

Both arms used one binary, the same resident model, one slot, a 4,096-token context, a 4,096 MiB budget, greedy sampling, reasoning off, execution history and `FirstText`. Each call reused a cleared context with cold KV. Both arms therefore paid the feature's extra reservation. This comparison isolates the request option. It does not measure enabling the build feature against a default binary.

Run from the repository root. Set `PIO_TEST_MODEL` to Qwen and `PIO_TEST_SECOND_MODEL` to Llama. The first command checks the archives without loading a model. The loop writes new results under a fresh directory.

```bash
cargo test --release --locked --offline --features llama-prompt-lookup \
  --test prompt_lookup replay_prompt_lookup -- --nocapture

out=$(mktemp -d)
for n in 1 2 3; do
  models="qwen llama"
  if [ "$n" = 2 ]; then models="llama qwen"; fi
  for m in $models; do
    name=qwen3-0.6b
    path=$PIO_TEST_MODEL
    if [ "$m" = llama ]; then
      name=llama-3.2-3b-instruct
      path=$PIO_TEST_SECOND_MODEL
    fi
    GEN2_FIRST_TEXT_MODEL="$name" GEN2_LOOKUP_OUTPUT="$out/$m-$n.json" \
      PIO_TEST_MODEL="$path" cargo test --release --locked --offline \
      --features llama-prompt-lookup --test prompt_lookup \
      -- --ignored --exact live_prompt_lookup --test-threads=1 || exit 1
  done
done
```

Each process warmed both paths, then alternated arm order across 15 pairs. Six prompts repeat different words with a cap of 16. The next nine cycle through one copy, one edit and one free-writing prompt three times with a cap of 32. These are repeated timings on nine distinct prompts per model. Answer parity can change with different prompts or [batch shapes](../decode/README.md#replaying-prompt-batches). Test unseen inputs, streaming gaps, cancellation and concurrent requests before considering automatic routing.
