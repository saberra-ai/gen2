# Choosing a prompt lookup width on a retained conversation

On a shared M4 Pro, the planner chose four proposals on Qwen3 0.6B in both scored runs. The slower window's completion p95 fell from 111.3 to 47.9 ms in the first run and from 143.5 to 65.5 ms in the second. This was a 16-token copy after one warm turn. A separate exploratory run with immediate cancellation chose two proposals. The best width can change with measured costs.

Llama 3.2 3B also copied the sentence faster with lookup. Both widths exceeded the 20 ms block limit on both launches. They also missed the gap and cancellation limits. The planner kept ordinary decoding. Ordinary decoding still missed the gap limit, so that choice cannot guarantee smooth delivery.

## Measurements

Times are milliseconds. First text and completion run from dispatch through the first visible text and terminal report respectively. Gap is the longest pause between text events in a complete reply. Release runs from the cancellation signal to controller slot release on a separate interrupted request. Each cell shows the higher of two nearest-rank p95s from consecutive windows of 30 groups. Longest block uses the maximum across all 60 completed requests for that width.

| Model and run | Proposals | First text | Completion | Gap | Release | Longest block |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen 1](qwen.jsonl) | 0 | 22.885 | 111.305 | 10.185 | 6.312 | — |
| Qwen 1 | 2 | 21.165 | 60.226 | 13.397 | 6.979 | 8.923 |
| Qwen 1 | 4 | 21.148 | 47.911 | 12.583 | 7.511 | 9.122 |
| [Qwen 2](qwen-repeat.jsonl) | 0 | 26.327 | 143.532 | 18.720 | 4.807 | — |
| Qwen 2 | 2 | 27.759 | 91.839 | 18.260 | 7.937 | 18.668 |
| Qwen 2 | 4 | 24.152 | 65.518 | 19.847 | 8.888 | 14.313 |
| [Llama 1](llama.jsonl) | 0 | 88.525 | 349.300 | 38.414 | 17.803 | — |
| Llama 1 | 2 | 89.567 | 225.113 | 44.087 | 24.161 | 29.094 |
| Llama 1 | 4 | 84.020 | 173.762 | 43.092 | 23.880 | 28.746 |
| [Llama 2](llama-repeat.jsonl) | 0 | 89.506 | 364.940 | 37.985 | 17.990 | — |
| Llama 2 | 2 | 86.759 | 215.415 | 41.003 | 23.295 | 26.344 |
| Llama 2 | 4 | 86.681 | 182.227 | 42.513 | 22.980 | 28.344 |

| Model and run | Choice with 20 ms limits | Choice with 100 ms limits |
| --- | ---: | ---: |
| Qwen 1 | 4 | 4 |
| Qwen 2 | 4 | 4 |
| Llama 1 | Ordinary | 4 |
| Llama 2 | Ordinary | 4 |

## What ran

The [probe](../../../../../tests/prompt_lookup/retained.rs) used one resident model at a time on a shared M4 Pro. It checked each [model digest](../../../../fixtures/embedded/models.json), selected a 4,096-token context with one active session and verified Metal offload. The managed limit was 4,096 MiB. Two memory pilots and other work shared this machine. These observations do not qualify an idle-device target.

Each arm started a fresh conversation and completed the same seed turn. The timer covers the next request. It excludes seeding. We copied a sentence with a 16-token cap, greedy sampling and thinking off. We discarded one complete group per process. Every scored group rotated the order of ordinary decoding, two proposals and four proposals. Each completion had to match the sentence exactly. The ordinary arm submitted 16 decode calls. Two proposals took six calls with ten accepted tokens. Four took four calls with twelve accepted tokens. Each arm advanced all 16 positions for the next turn.

A second set of three fresh conversations tested cancellation. Each group used the same randomly chosen trigger for all three arms, after four to six text events plus a delay of zero to 2,500 microseconds. The replay checks that visible text is a prefix of the expected sentence. A cancelled turn can lose its terminal usage counts. Visible events and native work still have to agree. A normal completion racing cancellation requires another interrupted triple. All attempts stay in the logs.

Each process scored two consecutive 30-group windows. The planner requires a 10% improvement in completion p95 or process energy in both windows, with at most 5% regression on the other measure. Energy is the change in the macOS process counter through slot release, rounded to microjoules per observation. This excludes whole-device power. The planner also checks actual acceptance, first visible text p95 at most 100 ms, each completed verification block at most 20 ms, gap p95 at most 20 ms and release p95 strictly below 20 ms. It prefers the lower worst-window completion p95, breaking ties toward two. A second review of the same samples raises the block, gap and cancellation limits to 100 ms to exercise a different host policy.

The [two-profile follow-up](../prefixes/README.md) trains the prepared path separately. It compares the planner against ordinary decoding after the hint succeeds or is withdrawn, and checks that unknown prefixes still fall back.

## Held-out checks

We changed “market” to “castle” after freezing each review. The ordinary control and all four checked cases had to return the edited sentence. In the matching case, Qwen reused 13 tokens and processed 42. Llama reused 42 and processed 36. When a width qualified, the following three changes withdrew it before the first proposal.

| Input change | Qwen reused / processed | Llama reused / processed | Reason |
| --- | ---: | ---: | --- |
| Prepare the new input before submission | 45 / 10 | 72 / 6 | Context |
| Use an empty session | 0 / 38 | 0 / 61 | Context |
| Add “Please” to the instruction | 13 / 43 | 42 / 37 | Prefill |

An independent generation rejected the conversation profile at preview. The independent profile also rejected every retained training group. These checks cover a single copy workload. They do not establish a benefit for free writing, arbitrary histories or a different cap.

## Reproduce

Set `PIO_TEST_MODEL` to the pinned Qwen GGUF and `GEN2_FIRST_TEXT_MODEL=qwen3-0.6b`, or use the pinned Llama GGUF with `GEN2_FIRST_TEXT_MODEL=llama-3.2-3b-instruct`. Run each in a fresh process with a new output path. The first pass ran Qwen then Llama. The repeat reversed the model order. Both used interruption seed 9217.

```sh
GEN2_LOOKUP_OUTPUT=/absolute/path/to/new.jsonl cargo test --locked --offline --release \
  --features validation,llama-prompt-lookup --test prompt_lookup -- \
  --ignored --exact matrix::retained::retained_delivery --test-threads=1 --nocapture
python3 -B benches/lookup.py benches/results/embedded/lookup/retained/*.jsonl
python3 -B -m unittest discover -s benches -p test_lookup.py
```

The [replay](../../../../lookup.py) recomputes both windows, selections and vetoes from individual trials. The first executable had SHA-256 `a358a5c26b164dc76713321e7f6e128bb240fb366be7844963a66e06eb31b42f`. The repeat used `1839f4218be203cced3fe3f55cf476a48f01c04c2f9b688b77934bd575f45234`. Both used the same runtime source. The second test executable adds explicit assertions for the cold and prepared prefix identities. Replay checks both captures against the same identities.
