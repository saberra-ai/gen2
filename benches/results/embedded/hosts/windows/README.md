# Context-specific costs on short extraction

The planner used the estimate for the actual window on all 12 held-out requests. **The task failed the quality gate.** Both models copied six active codes correctly at each window during training. The selected Qwen model later returned `LAX` for `L A H X` in three of the four conditions. Each condition needs at least 80% exact matches, so only one passed.

## What the host measured

The [installed Python client](../../../../../bindings/gen2-python/README.md) opened a fresh catalog for every request on a shared Apple M4 Pro. The host requested CPU execution with zero GPU layers. Training used one model per catalog, a budget of 8,192 MiB and six synthetic records per model and window. The [probe](../../../../hosts/window_costs.py) reversed the order of the four variants on alternate records. The prompt asks for the four space-separated letters in the active field, with an expired field as a distractor. A pass requires a natural stop and exact text after trimming surrounding whitespace.

For [training](fit.jsonl), timing starts immediately before loading and ends after the stream finishes. The host records verification and preview separately. All 24 outputs had four tokens. Each estimate adds the lower median time to first text to three increments. Each increment is the lower median remaining wait divided by three, rounded up to a microsecond. These increments include stopping and delivery. Use them only for this four-token task. Six cases do not measure a tail percentile or establish reliable accuracy.

| Model | Context | First text | Estimated finish |
| --- | ---: | ---: | ---: |
| Qwen3 0.6B | 2,048 | 576.335 ms | 589.226 ms |
| Qwen3 0.6B | 8,192 | 619.106 ms | 632.102 ms |
| Llama 3.2 3B | 2,048 | 2,742.094 ms | 2,791.951 ms |
| Llama 3.2 3B | 8,192 | 2,674.709 ms | 2,723.777 ms |

## Held-out results

The host supplied the [workload](../../../../../docs/embedded-runtime.md#use-different-timings-for-each-window) with the frozen scores and timings to both models in one catalog. It compared preview and committed load before archiving the [execution traces](route.jsonl). Qwen had the smaller predicted miss at 300 ms and was the only model predicted to meet 1,500 ms. At 8,192 tokens and 4,096 MiB the planner also excluded Llama on memory. Its estimate was 5,114 MiB and Qwen's was 3,567 MiB.

| Context | Target | Budget | Correct | Correct in time from load | Correct in time from open |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 300 ms | 8,192 MiB | 2/3 | 0/3 | 0/3 |
| 2,048 | 1,500 ms | 8,192 MiB | 3/3 | 3/3 | 0/3 |
| 8,192 | 300 ms | 4,096 MiB | 2/3 | 0/3 | 0/3 |
| 8,192 | 1,500 ms | 8,192 MiB | 2/3 | 2/3 | 0/3 |

The first routed load took 11,822 ms. The native weight loader accounted for 361 ms. A separate slow Qwen launch showed the controller waiting for Metal library compilation while initializing the backend registry, even at zero GPU layers. We retained the first observation. Different deadlines and budgets shared the same three held-out inputs. The test cannot isolate their effect on answer variation. No task approval follows from this run.

## Replay

Run from the repository root. The last command must reject this archive.

```sh
cd benches
dir=results/embedded/hosts/windows
python3 -B -m hosts.window_costs "$dir/fit.jsonl" --replay "$dir/route.jsonl"
python3 -B -m hosts.window_costs "$dir/fit.jsonl" --replay "$dir/route.jsonl" --require-floor
```

For fresh collection, install the current wheel, point `GEN2_LIBRARY` at the matching native library and set `PIO_TEST_MODEL` and `PIO_TEST_SECOND_MODEL` to the [pinned Qwen and Llama files](../../../../fixtures/embedded/models.json). From `benches`, use the same installed client for both phases.

```sh
set -eu
out=$(mktemp -d)
python3 -B -m hosts.window_costs >"$out/fit.jsonl"
python3 -B -m hosts.window_costs "$out/fit.jsonl" >"$out/route.jsonl"
python3 -B -m hosts.window_costs "$out/fit.jsonl" --replay "$out/route.jsonl" --require-floor
```

Both phases used development library SHA-256 `7492a18e7c7faec232021c570ecd45c93bd00bb03dab26ea979f023468f059f7`. The training wheel was `195be768ede1dffabf1cf3e2b459936f4a717ae4f963ff165af861f238b18960`. Routing used `44ab1aaec5c6dc56763730db6bfadeb8900857022c033523dccb48936eaadb2b` after the review helper gained timing support. The streaming and loading paths were unchanged.
