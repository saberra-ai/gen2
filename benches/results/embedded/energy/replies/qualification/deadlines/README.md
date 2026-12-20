# Does the faster model meet both deadlines?

Gen2 kept the [original CPU choices](../README.md). Qwen3 0.6B with F16 KV won on copying. Llama 3.2 3B kept the extraction task because Qwen returned incorrect answers on the independent workload.

## What the planner compared

We requested first text within 80 ms and completion within 100 ms. Both clocks include setup and queue time. Completion includes any measured validation. One hit requires a correct answer that met both targets on the same request. Each cell gives the counts in the first and second windows of 30 trials each.

| Workload and model | First text | Completion | Both |
| --- | ---: | ---: | ---: |
| Training, Llama F16 | 0 / 0 | 0 / 0 | 0 / 0 |
| Training, Qwen F16 | 8 / 13 | 0 / 1 | 0 / 1 |
| Training, Qwen Q8 | 11 / 18 | 0 / 3 | 0 / 3 |
| Copy holdout, Llama F16 | 0 / 0 | 0 / 0 | 0 / 0 |
| Copy holdout, Qwen F16 | 27 / 29 | 0 / 0 | 0 / 0 |

The [two-target check](../../../../../../../docs/embedded-runtime.md#protect-both-deadlines-when-switching-models) rejects a drop against the control in either window. Among the remaining options, first-text p95 lateness still ranks before completion lateness. Qwen F16 won despite fewer training hits than Q8. A tie at zero cleared the additional check on the copy holdout. Qwen F16 missed 58 of 60 extraction answers, which prevented a reliable timing comparison on that task.

The [public regression test](../../../../../../../tests/verified_calibration.rs) isolates a case absent from these captures. Two variants each meet the individual targets 24 times out of 30. The faster variant meets both only 18 times. A perfect second window brings its pooled count even with the control at 48 of 60. The first window still vetoes the switch.

## What ran

Each process imported the saved CPU profiles, froze a request and timed 100 planning calls. Planning p95 on that frozen catalog took 23.1 and 24.2 µs for copying, 57.8 and 19.1 µs for extraction. The measurements exclude catalog inspection, model loading and generation.

The [copy](copies.jsonl) and [extraction](decisions.jsonl) launches each rotated three choices. Static used the original Llama winner. Suggested forced Qwen. Qualified used the planner after the independent check. The [extraction repeat](repeat/decisions.jsonl) and [copy repeat](repeat/copies.jsonl) reversed the launch order and used the same profiles and inputs. One warmup per choice was excluded in each process.

| Task | Choice | Correct per run | Caller median ms, first / repeat | Caller p95 ms, first / repeat | Mean process J per attempt, first / repeat |
| --- | --- | ---: | ---: | ---: | ---: |
| Copy | Static | 18/18 | 1441.8 / 1037.3 | 1927.5 / 1265.9 | 16.76 / 14.45 |
| Copy | Suggested | 18/18 | 212.2 / 152.5 | 535.6 / 200.1 | 2.19 / 1.65 |
| Copy | Qualified | 18/18 | 238.8 / 147.4 | 640.5 / 257.9 | 2.36 / 1.61 |
| Extraction | Static | 18/18 | 1888.0 / 1169.3 | 2312.5 / 1431.0 | 19.94 / 18.16 |
| Extraction | Suggested | 0/18 | 311.0 / 192.0 | 681.2 / 351.3 | 2.94 / 2.26 |
| Extraction | Qualified | 18/18 | 1812.3 / 1148.2 | 2506.9 / 1823.8 | 20.15 / 17.53 |

Zero of 216 measured calls returned a correct reply within both limits. The combined check uses the load commit plus the runtime's first-visible and elapsed clocks. The longer caller interval includes planning, load, generation and checking the answer. With 18 attempts, nearest-rank p95 is the slowest attempt. The two extraction arms using Llama show substantial timing differences on the same model. Builds and endurance runs shared the M4 Pro. This comparison supports the routing decisions on these tasks. It cannot establish the cost of the deadline check in isolation.

## Collect the copy holdout with both targets

The two dispatch comparisons above reused a holdout collected under a completion target alone. That is valid here because training proposed Qwen F16 with either policy. On a different machine the first-text target could change the proposal. The collector now uses the same request as dispatch to choose the challenger.

For this check, we kept the original training and extraction measurements, then collected [30 new pairs](refresh/library-1.jsonl) and [another 30 pairs](refresh/library-2.jsonl) on the original copy prompts. The new collection chose Qwen F16 again. All 120 answers were correct. Qwen reached first text by 80 ms on all 60 trials and never finished within 100 ms. Llama missed both targets on every trial.

In a [separate copy dispatch](refresh/copies.jsonl), the qualified arm returned 18/18 correct answers. Sixteen met the first-text target. None met both targets. Caller median was 120.3 ms for the qualified arm and 878.0 ms for the static choice. In [extraction](refresh/decisions.jsonl), the planner kept Llama and all 18 answers passed. Forcing Qwen failed all 18. No arm met both deadlines on any measured turn in this run.

The refreshed collection and dispatch used executable SHA-256 `e5570b45546068af6c6fe0aeca54a96af958a52a024c8658e6bf7bc5e5d726bf`.

## Replay

From the repository root, replay either pair of dispatch logs against the same training and holdout records.

```sh
root=benches/results/embedded/energy/replies/qualification
python3 -B benches/reply_qualification.py "$root" --joint --decisions "$root/deadlines"
python3 -B benches/reply_qualification.py "$root" --joint --decisions "$root/deadlines/repeat"
python3 -B benches/reply_qualification.py "$root/deadlines/refresh" --joint --training "$root"
python3 -B -m unittest discover -s benches -p test_reply_selection.py
```

To collect new measurements, follow the [CPU procedure](../README.md#reproduce) through the two `collect_reply_window` calls. Set the first-text target before collecting the library windows so collection and dispatch select the same challenger. Keep the two exported tables and use new output paths. The [native harness](../../../../../../../tests/calibration_matrix/replies.rs) verifies model handles, exact text, saved qualification and the presence of qualification in EXPLAIN ANALYZE. The replay checks submitted correctness flags and recorded measurements. It has no access to the generated text.

```sh
profiles="$GEN2_QUALIFICATION_DIR"
export GEN2_JOINT_DEADLINES=1
for n in 1 2
do
  GEN2_WINDOW="$n" run_reply_probe collect_library_window
done
for first in library reply
do
  GEN2_QUALIFICATION_DIR=$(mktemp -d)
  cp "$profiles/window-2.table" "$profiles/library-2.table" "$GEN2_QUALIFICATION_DIR"
  if [ "$first" = library ]; then
    run_reply_probe apply_library_qualification
    run_reply_probe apply_reply_qualification
  else
    run_reply_probe apply_reply_qualification
    run_reply_probe apply_library_qualification
  fi
  python3 -B benches/reply_qualification.py "$profiles" --joint --decisions "$GEN2_QUALIFICATION_DIR"
done
```

The first executable had SHA-256 `e22b9f1d84bf36aede8f34203b2a3453cf35a39b0e76e79c205978644c3304a3`. The repeat used `77ddde953d97cba7e43936094065ed1e16c2ce55165f1215082c52e98ad68f0e` after refining EXPLAIN text. Both used native revision `8642541b255bfb5dc39cd351a178be09013a55d6` with Q4_K_M weights and four CPU threads on the same 64 GiB M4 Pro.
