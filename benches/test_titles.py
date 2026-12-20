from collections import Counter
from pathlib import Path
import unittest

from resident_prefix import MODELS, NATIVE, PINS
from titles import check, prompt, read, replay

ROOT = Path(__file__).parent / "results/embedded/energy/replies/independent/titles"


class Titles(unittest.TestCase):
    def test_frozen_profiles(self):
        self.assertEqual(len({prompt(i) for i in range(91)}), 91)
        results = replay(ROOT)
        self.assertEqual(set(results), {"qwen", "llama", "metal-qwen", "metal-llama"})
        for profiles in results.values():
            for context in ("Created", "Reused"):
                result = profiles[context]
                self.assertEqual(result["coverage"], 30)
                self.assertEqual(result["scored"] + result["held_failures"], 30)
                self.assertEqual(sum(result["output_lengths"].values()), 30)
                self.assertLessEqual(result["distinct_titles"], result["scored"])
                if not result["applied"]:
                    self.assertEqual(result["baseline_error"], result["forecast_error"])

    def test_greedy_title_control(self):
        original = [r for r in read(ROOT / "metal-llama.jsonl") if r.get("round") == 80]
        self.assertEqual({r["context"] for r in original}, {"Created", "Reused"})
        outputs = {r["text"] for r in original}
        self.assertEqual(len(outputs), 2)
        variants = Counter()
        less_common = next(r["text"] for r in original if r["context"] == "Created")
        conditions = [(n, c) for n in (79, 81) for c in ("Created", "Reused")]
        for launch in (1, 2, 3):
            rows = read(ROOT / "control" / f"{launch}.jsonl")
            self.assertEqual(len(rows), 48)
            for index, row in enumerate(rows):
                group = index // 4
                prior, intended = conditions[(group + index) % 4]
                self.assertEqual((row["group"], row["predecessor"], row["intended"]),
                                 (group, prior, intended))
                self.assertEqual((row["model"], row["cap"], row["native"]), ("llama", 32, NATIVE))
                self.assertEqual(row["file"], PINS[MODELS["llama"]]["sha256"])
                gpu = row["offload"]
                self.assertEqual((gpu["backend"], gpu["layers"], gpu["total"]), ("MTL", 29, 29))
                for turn, n, context, count in ((row["prior"], prior, "Created", 47),
                                                (row["target"], 80, intended, 59)):
                    self.assertEqual((turn["round"], turn["prompt"], turn["context"]), (n, prompt(n), context))
                    self.assertEqual((turn["kv"], turn["outcome"]), ("Cold", "Stop"))
                    self.assertTrue(turn["text"].strip() and 0 < turn["tokens"] <= 32)
                    self.assertEqual(turn["prompt_tokens"], count)
                    self.assertEqual(turn["prefill"]["submitted_tokens"], count)
                    used, other = ("create", "reuse") if context == "Created" else ("reuse", "create")
                    self.assertEqual(turn[used]["calls"], 1)
                    self.assertIsNone(turn[other])
                answer = row["target"]["text"]
                self.assertIn(answer, outputs)
                variants[launch, prior, intended, answer] += 1
        for launch, expected in enumerate(((1, 1, 0, 0), (2, 0, 1, 0), (0, 2, 1, 0)), 1):
            self.assertEqual(tuple(variants[launch, n, c, less_common] for n, c in conditions), expected)

    def test_failure_disables_size_but_keeps_ordinary_forecast(self):
        rows = read(ROOT / "metal-qwen.jsonl")
        last = rows[120]
        last.update(text="One\rTwo", correct=False, measurement="Failed")
        after_59_successes = last["forecast"]
        for row in rows[122:-1]:
            if row["context"] == last["context"]:
                row["forecast"] = after_59_successes.copy()
                row["forecast"]["outcome"] = {"Ok": dict(after_59_successes["outcome"]["Ok"], failures=1)}
                row["prediction"] = last["prediction"]
        result = check(rows, "qwen", True)[last["context"]]
        self.assertEqual(result["training_failures"], 1)
        self.assertEqual(result["size_estimates"], 0)
        self.assertEqual(result["coverage"], 30)
        self.assertEqual(result["baseline_error"], result["forecast_error"])
        rows[181]["forecast"]["outcome"]["Ok"]["failures"] = 0
        with self.assertRaisesRegex(ValueError, "forecast"):
            check(rows, "qwen", True)

    def test_held_successes_cannot_fill_a_short_training_window(self):
        rows = read(ROOT / "metal-qwen.jsonl")
        after_29_successes = {r["context"]: r["forecast"] for r in rows[60:62]}
        for row in rows[60:-1]:
            row.update(prediction=None, forecast=after_29_successes[row["context"]])
            if row["round"] <= 60:
                row.update(text="", tokens=0, correct=False, measurement="Failed")
        for result in check(rows, "qwen", True).values():
            self.assertEqual(result["training_failures"], 31)
            self.assertEqual(result["held_failures"], 0)
            self.assertEqual(result["coverage"], 0)
            self.assertIsNone(result["forecast_error"])

    def test_held_failures_keep_caller_cost_but_have_no_completion_error(self):
        rows = read(ROOT / "metal-qwen.jsonl")
        context = rows[122]["context"]
        original = check(rows, "qwen", True)[context]
        held = [r for r in rows[122:-1] if r["context"] == context]
        held[0].update(text="\t\n ", correct=False, measurement="Failed")
        held[1].update(outcome="Length", tokens=32, correct=False, measurement="Failed")
        held[2].update(text="\nTitle\r\n")
        result = check(rows, "qwen", True)[context]
        self.assertEqual(result["held_failures"], 2)
        self.assertEqual(result["scored"], 28)
        self.assertEqual(result["output_lengths"][32], 1)
        for key in ("coverage", "caller_p95_us", "caller_under_100"):
            self.assertEqual(result[key], original[key])
        held[0]["reading"]["elapsed_us"] = 1
        with self.assertRaisesRegex(ValueError, "caller clock"):
            check(rows, "qwen", True)

    def test_reject_changed_inputs_verdicts_clocks_and_forecasts(self):
        for index, path, value in (
            (-1, "workload", "copy"),
            (-1, "file", "other"),
            (-1, "offload.layers", 0),
            (-1, "expected", 32),
            (0, "prompt", prompt(1)),
            (2, "round", 0),
            (13, "kv", "Warm"),
            (15, "input_bucket", 0),
            (24, "prefill.submitted_tokens", 1),
            (32, "create.calls", 2),
            (43, "forecast.outcome.Err.InsufficientEvidence.successes", 21),
            (60, "forecast_ns", 0),
            (70, "measurement.Success.energy_microjoules", 1),
            (111, "forecast.outcome.Ok.successes", 55),
            (121, "measurement.Success.first_visible_us", 0),
            (122, "prediction", None),
            (125, "forecast.size_estimate.samples", 1),
            (140, "forecast.size_estimate.forward_error_bps", -1),
            (149, "forecast.outcome.Ok.failures", 1),
            (158, "tokens", 33),
            (161, "correct", False),
            (168, "text", "One\nTwo"),
            (170, "text", "  "),
            (172, "outcome", "Length"),
            (174, "measurement", "Failed"),
            (181, "context", "Reused"),
        ):
            with self.subTest(index=index, path=path):
                rows = read(ROOT / "metal-qwen.jsonl")
                target = rows[index]
                *keys, field = path.split(".")
                for key in keys:
                    target = target[key]
                target[field] = value
                with self.assertRaises(ValueError):
                    check(rows, "qwen", True)
