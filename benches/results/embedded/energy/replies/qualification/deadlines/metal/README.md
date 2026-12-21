# First text and completion on Metal

The planner chose Qwen3 0.6B for copying and Llama 3.2 3B Instruct for extraction under both policies. Responsive chose Q8 KV for copying. FirstText chose F16 KV. Extraction retained Llama after the independent quality check. The native probe checked 29 of 29 layers on the shared M4 Pro using Metal.

Each cell counts correct replies in two separate launches, each with 18 measured requests on the qualified arm. The probe starts a fresh session with resident weights. It excludes round zero. The deadlines use setup plus the corresponding turn interval. Both targets must hold on the same reply. Cold process startup is outside these intervals.

| Policy | Workload | Correct | First text within 80 ms | Completion within 100 ms | Both |
|---|---|---|---|---|---|
| Responsive | Copy | 18, 18 | 18, 18 | 10, 3 | 10, 3 |
| FirstText | Copy | 18, 18 | 18, 17 | 11, 6 | 11, 6 |
| Responsive | Extraction | 18, 18 | 0, 0 | 0, 0 | 0, 0 |
| FirstText | Extraction | 18, 18 | 0, 0 | 0, 0 | 0, 0 |

The two copy runs differed even within each policy. The KV variants also differed across policies. These samples do not justify changing the default. Five endurance jobs remained active. Other work on the shared machine included model downloads during the resumed dispatch runs.

## Replay

Run from the implementation checkout. The [replay](../../../../../../../metal_replies.py) validates the decisions and recomputes both deadline counts from individual records. The [native probe](../../../../../../../../tests/calibration_matrix/replies.rs) checks text during collection. The records retain correctness flags.

```sh
python3 -B benches/metal_replies.py benches/results/embedded/energy/replies/qualification/deadlines/metal
```

Follow the [joint deadline procedure](../README.md#replay) with `GEN2_JOINT_DEADLINES=1` before any collection. Use separate directories for `GEN2_QUALIFICATION_METAL=Responsive` and `GEN2_QUALIFICATION_METAL=FirstText`. Reverse the policy order between windows. Save the second dispatch in each policy's `repeat` directory and reverse the task and policy order. Keep native tables local.

The original FirstText second library window was interrupted. A fresh process collected that full window again using the same release runner and saved first window. The seven completed input windows were preserved. The runner SHA-256 was `003a8467233233c5df39f53bd2d4c8b09a3039a422221414cd6c7f597ac0b603`.
