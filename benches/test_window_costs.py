from pathlib import Path
import unittest

from hosts.window_costs import read, replay


class WindowCosts(unittest.TestCase):
    def setUp(self):
        folder = Path(__file__).parent / "results/embedded/hosts/windows"
        self.fit = read(folder / "fit.jsonl")
        self.routed = read(folder / "route.jsonl")

    def test_independent_results_include_every_miss(self):
        data = replay(self.fit, self.routed)
        self.assertEqual([g["correct"] for g in data["groups"]], [2, 3, 2, 2])
        self.assertEqual([g["correct_on_time"] for g in data["groups"]], [0, 3, 0, 2])
        for result in data["groups"]:
            self.assertEqual(result["selected"], "qwen3-0.6b")
            self.assertEqual(result["correct_from_open"], 0)
        with self.assertRaisesRegex(ValueError, "quality floor"):
            replay(self.fit, self.routed, require_floor=True)

    def test_deferred_metal_repeat_has_an_independent_scorecard(self):
        folder = Path(__file__).parent / "results/embedded/hosts/windows/startup"
        fit = read(folder / "fit.jsonl")
        routed = read(folder / "route.jsonl")
        self.assertNotEqual(fit[0]["binary"], self.fit[0]["binary"])
        with self.assertRaisesRegex(ValueError, "binary"):
            replay(self.fit, routed)
        data = replay(fit, routed)
        self.assertEqual([g["correct"] for g in data["groups"]], [2] * 4)
        with self.assertRaisesRegex(ValueError, "quality floor"):
            replay(fit, routed, require_floor=True)

    def test_cannot_borrow_timing_from_another_window(self):
        def choices(row):
            return row["trace"]["attempts"][0]["explanation"]["candidates"]
        choices(self.routed[0])[0]["costs"] = choices(self.routed[2])[0]["costs"]
        with self.assertRaisesRegex(ValueError, "timing"):
            replay(self.fit, self.routed)

    def test_cannot_drop_a_trial_or_modify_a_commit(self):
        with self.assertRaises(ValueError):
            replay(self.fit, self.routed[:-1])
        with self.assertRaises(ValueError):
            replay(self.fit[:-1], self.routed)
        self.routed[0]["trace"]["commits"][0]["completion"]["estimates"] = {}
        with self.assertRaisesRegex(ValueError, "comparison"):
            replay(self.fit, self.routed)
