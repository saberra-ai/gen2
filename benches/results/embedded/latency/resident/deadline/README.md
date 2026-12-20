# Declining late edits on a live conversation

A [timed hint](../../../../../../docs/embedded-runtime.md#decide-whether-a-hint-has-time-to-finish) can avoid modifying a session if recent measurements show that preparation is likely to miss submission. On both models the planner declined two consecutive 20 ms hints before any rewind or prompt batch. The next foreground request matched an independent ordinary turn in text, token counts and retained positions.

## What the planner could predict

The worker measured the interval from its decision at the verified token boundary through publication. The caller also waited for dispatch, rendering, token checks and cleanup. The [whole-worker lead experiment](../series/README.md#how-much-lead-time-to-allow) uses that longer clock. All times below are milliseconds.

| Model | Frozen prediction | Median observed work | Median caller wait | Frozen error | Rolling error |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen](qwen.jsonl) | 34.032 | 34.308 | 41.792 | 2.22% | 2.51% |
| [Llama](llama.jsonl) | 86.944 | 86.805 | 91.165 | 0.63% | 0.96% |

The frozen prediction is the lower median of 60 earlier publications. Each of 30 new drafts moved a single word change to a different position while preserving token counts. The rolling prediction uses only the preceding 60 measurements for that draft. Errors are median absolute percentage errors against observed work. Rolling predictions were slightly worse than freezing on both models. These short runs do not establish that continuous updates improve accuracy or generalize to other input lengths.

| Model | Earlier 30 p95 | Later 30 p95 | First refusal | Second refusal | Tokens retained on next turn |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen | 35.782 | 41.689 | 6.631 | 6.311 | 2,043 |
| Llama | 104.992 | 89.758 | 4.532 | 4.511 | 2,048 |

Each refusal time is caller wall time. Both window estimates exceeded the time remaining by more than 10%. Neither refusal trained the next prediction. Even the fastest refusal here needed setup. The cutoff is cooperative and cannot guarantee a release time.

## Reproduce

The [fixture](../../../../../../tests/warm_history.rs) runs on the same shared M4 Pro with the [same pins and configuration](../README.md#method-and-reproduction). It checks the first rewind, a second staging with a different rewind, a history reset, 90 timed publications, two refusals and the next real turn. There is one launch per model. The release binary had SHA-256 `b8a96d4e5816fb644498adef8fdc1a4c45bb48b4f43ac6655c7b5464b2ee0270`. The separate resource pilot remained active.

Use the parent page's `run_trial` function with an empty output directory and `GEN2_WARM_ATTENTION=auto`. The [replay](../../../../../resident_deadline.py) recomputes both windows for each decision and checks the reset, worker clocks, absence of prompt work on refusal and the next turn.

```sh
run_trial qwen3-0.6b "$PIO_TEST_MODEL" qwen resident_prefix_deadline
run_trial llama-3.2-3b-instruct "$PIO_TEST_SECOND_MODEL" llama resident_prefix_deadline
python3 -B benches/resident_deadline.py "$out"
python3 -B benches/resident_deadline.py benches/results/embedded/latency/resident/deadline
```
