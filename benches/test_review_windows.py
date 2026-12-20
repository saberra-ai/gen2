import copy
from pathlib import Path
import unittest

from hosts.review_windows import check_refusal, warm_results
from hosts.window_costs import check_plan, profiles, read


FOLDER = Path(__file__).parent / "results/embedded/hosts/windows/startup"
REVIEW = FOLDER / "review"
LLAMA = "llama-3.2-3b-instruct"
QWEN = "qwen3-0.6b"


class ReviewWindows(unittest.TestCase):
    def setUp(self):
        training = read(FOLDER / "fit.jsonl")
        self.binary = training[0]["binary"]
        self.models = profiles(training, self.binary)
        self.survivors = {LLAMA: self.models[LLAMA]}
        self.refusal, = read(REVIEW / "reject.jsonl")
        self.records = read(REVIEW / "warm.jsonl")

    def test_partial_approval_does_not_supply_costs_at_an_unreviewed_window(self):
        self.models[QWEN] = [r for r in self.models[QWEN] if r["context"] == 2048]
        good, refused = read(REVIEW / "partial.jsonl")
        for plan, budget in [(good, 8192), (refused, 4096)]:
            self.assertEqual(plan["completion"], check_plan(plan, self.models, 8192, 1500, budget))
            missing, = [c for c in plan["candidates"] if c["id"] == QWEN]
            self.assertEqual(missing["reasons"], ["UnqualifiedContext"])
            missing["quality"] = 100
            with self.assertRaises(ValueError):
                check_plan(plan, self.models, 8192, 1500, budget)

    def test_refusal_must_cover_the_approved_configuration(self):
        check_refusal(self.refusal, self.binary, self.survivors)
        for key, value in [("verified_sha256", "a" * 64), ("quality", 99), ("costs", None)]:
            row = copy.deepcopy(self.refusal)
            for plan in [row["plan"], row["trace"]["attempts"][0]["explanation"]]:
                plan["candidates"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_refusal(row, self.binary, self.survivors)

    def test_speed_and_correctness_use_different_clocks(self):
        results = warm_results(self.records, self.binary, self.survivors)
        for arm, fast in [("ordinary", 0), ("prepared", 24)]:
            self.assertEqual(results[arm]["correct"], 24)
            self.assertEqual(results[arm]["correct_under_100ms"], fast)
            self.assertEqual(results[arm]["including_preparation"], 0)
        self.records[1]["turns"][0]["reply"] = "wrong"
        edited = warm_results(self.records, self.binary, self.survivors)
        self.assertEqual(edited["prepared"]["correct_under_100ms"], 23)

    def test_repeat_does_not_inherit_the_first_result(self):
        refusal, = read(REVIEW / "reject-repeat.jsonl")
        check_refusal(refusal, self.binary, self.survivors)
        repeat = warm_results(read(REVIEW / "warm-repeat.jsonl"), self.binary, self.survivors)
        self.assertEqual(repeat["prepared"]["correct_under_100ms"], 24)
        self.assertEqual(repeat["ordinary"]["correct"], 24)
        self.assertEqual(repeat["prepared"]["including_preparation"], 0)

    def test_no_missing_arm_or_unconsumed_preparation(self):
        with self.assertRaises(ValueError):
            warm_results(self.records[:-1], self.binary, self.survivors)
        self.records[1]["turns"][0]["receipt"]["tokens"] += 1
        with self.assertRaises(ValueError):
            warm_results(self.records, self.binary, self.survivors)
