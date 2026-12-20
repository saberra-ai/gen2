# First text through installed clients

Preparing a confirmed draft while the application waits for the user reduced the delay **after submission**. Starting that work at submission would have increased p95 time to text in all four final runs. The scripts wait for the receipt to measure the two intervals separately. An application should submit immediately when the user is ready.

The [native wait comparison](wait/README.md) measures the current Python client against its timer fallback on fresh and prepared inputs. The timer measurements below predate that extension.

For time to the last token, the [warm copy comparison](lookup/README.md) measures target-verified prompt lookup in the installed Python package.

For unrelated inputs, [share the loaded model across fresh conversations](sessions/README.md). Each turn processes a full prompt and keeps its own report.

The [prompt batching comparison](prefill/README.md) measures the effect of larger or smaller batches on time to first text, completion and cancellation through slot release.

For slow first contexts on macOS, [compare precompiled kernels with source compilation](metal/README.md). The comparison separates the Metal library from first-turn execution.

## What the application saw

Times are p95 milliseconds from the final [Python wheel](../../../hosts/message.py) and [Node package](../../../hosts/message.cjs). Each row includes 30 ordinary and 30 prepared turns. The first two columns measure time from submission to the first nonblank fragment. Preparation includes waiting for the receipt. The next column measures first text from the start of preparation on each turn, before taking p95. The last column measures the prepared stream through completion from submission.

| Client and model | Ordinary first | Prepared first | Preparation | First including preparation | Prepared finish |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Python Qwen](handed-qwen.jsonl) | 31.668 | 2.739 | 66.414 | 69.053 | 116.853 |
| [Python Llama](handed-llama.jsonl) | 109.714 | 2.733 | 137.508 | 139.989 | 411.588 |
| [Node Qwen](final-node-qwen.jsonl) | 24.835 | 2.748 | 41.369 | 44.107 | 67.894 |
| [Node Llama](final-node-llama.jsonl) | 78.626 | 2.802 | 88.506 | 91.308 | 282.331 |

Each process opened six conversations. A seed turn established history. Ten numbered fruit requests per conversation alternated preparation and ordinary submission, reversing order for the next conversation. Each request had a 16-token cap with reasoning off. Each stream produced nonblank text and its report matched the analysis. The [replay](../../../hosts/replay.py) requires every prepared token count to match `PreparedMessage` and every ordinary turn to show a positive `WarmAppend`.

These are short, sampled replies in changing conversations. The prompts at each position are balanced across arms. The generated histories, output lengths and host loads can differ. This experiment measures delivery. It does not assess answer quality, energy, native decoding throughput or the proportion of real drafts a user confirms. A delay between the runtime's first visible event and the client's first nonblank fragment can include leading whitespace, queueing and event-loop scheduling.

## Why the Python client checks sooner

The initial [Qwen](python-qwen.jsonl) and [Llama](python-llama.jsonl) wheel runs reached prepared first text in 6.662 and 6.475 ms at p95. The runtime reported 2.738 and 2.149 ms. The client slept for 5 ms on every empty poll. The initial Node runs used a 2 ms interval and delivered in [5.655 ms](node-qwen.jsonl) and [3.409 ms](node-llama.jsonl).

The prototype polled after three short 1 ms sleeps before reverting to 5 ms. Each trial used a fresh Python process for each policy. The second pair reversed the order. The gap is the median difference between client and runtime times on individual prepared turns. All values below are milliseconds.

| Model and pair | First p95, fixed | First p95, early | Gap, fixed | Gap, early |
| --- | ---: | ---: | ---: | ---: |
| Qwen 1 | [6.482](base-1-qwen.jsonl) | [2.735](early-1-qwen.jsonl) | 4.415 | 0.690 |
| Qwen 2 | [6.471](base-2-qwen.jsonl) | [3.943](early-2-qwen.jsonl) | 4.360 | 0.754 |
| Llama 1 | [6.465](base-1-llama.jsonl) | [2.694](early-1-llama.jsonl) | 4.532 | 1.027 |
| Llama 2 | [6.486](base-2-llama.jsonl) | [2.725](early-2-llama.jsonl) | 4.546 | 0.890 |

Ordinary first text varied in both directions, including a Llama increase from 72.429 to 90.269 ms. The timer client in these trials only checked sooner when the native worker takes a hint. Ordinary starts, later deltas and cancellation drains keep the original interval. A handoff can still result in a miss. Read the execution report to see what ran.

## Reproduce

The shared 64 GB M4 Pro ran macOS 26.3, Python 3.14.7, Node 25.9.0 and a debug library built with Rust 1.98.0 and llama.cpp `8642541`. Other builds and reliability probes ran on the machine. Placement used the runtime default and was not recorded per turn. The initial library at `742f70a9` had SHA-256 `6de45683e7e0395ce1ca84718b6a050866cb8930818d1810e32aa03d6bed4c7c`. The final build at `6ef72d03` had SHA-256 `44dd61f1b0768ca60da8c19191315b22411441891331d2da9e133991abab098a`.

| GGUF | SHA-256 |
| --- | --- |
| Qwen3 0.6B Q4_K_M | `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a` |
| Llama 3.2 3B Instruct Q4_K_M | `6c99cc00ae910f6a532a80022cb4bc1939094527a089c29294b841c0bd87f74d` |

Replay all 960 saved turns from the repository root with `python3 -B benches/hosts/replay.py benches/results/embedded/hosts/*.jsonl`. The output is in microseconds. Run `python3 -B -m unittest discover -s benches -p test_host_message.py` for archive and rejection checks.

For new measurements, install the [Python](../../../../bindings/gen2-python/README.md) and [Node](../../../../bindings/gen2-node/README.md) packages with the matching native library. Set `GEN2_LIBRARY` to its absolute path and `PIO_TEST_MODEL` to either GGUF. Run the Python script from the repository root. Copy the Node script into the application that installed the package before running it. Use separate files for each launch.

```sh
python3 -B benches/hosts/message.py > python.jsonl
cp benches/hosts/message.cjs "$app/"
node "$app/message.cjs" > node.jsonl
python3 -B benches/hosts/replay.py python.jsonl node.jsonl
```
