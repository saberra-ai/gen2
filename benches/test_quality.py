import json
from statistics import median
import unittest
from quality import FIXTURE, score


class Scorecard(unittest.TestCase):
    def setUp(self):
        cases = [json.loads(line) for line in FIXTURE.read_text().splitlines()]
        self.run_data = dict(
            variant=dict(sha256="0"*64, template_sha256="1"*64,
                         quantization="Q4_K_M", reasoning="off",
                         backend="llamacpp", native_revision="fixture"),
            answers={case["id"]: {"status": "completed", "value": case["expected"]}
                     for case in cases},
        )

    def test_negative_cases_and_incomplete_answers(self):
        base = score(self.run_data)
        self.assertEqual(base["ranking"], dict(Assistant=100, Extraction=100, Tools=100))
        answers = self.run_data["answers"]
        answers["abstain"] = {"status": "refused"}
        answers["absent"] = {"status": "invalid"}
        answers["edit"] = {"status": "cancelled"}
        result = score(self.run_data, base)
        self.assertEqual(result["ranking"], dict(Assistant=50, Extraction=50, Tools=50))
        self.assertCountEqual(result["review_required"], ["abstain", "absent", "edit"])
        del answers["lookup"]
        with self.assertRaises(ValueError):
            score(self.run_data)

    def test_holdouts_never_influence_ranking_but_still_require_review(self):
        base = score(self.run_data)
        self.run_data["answers"]["missing_id"]["value"] = {"name": "lookup", "arguments": {"id": 1}}
        result = score(self.run_data, base)
        self.assertEqual(result["ranking"], base["ranking"])
        self.assertEqual(result["stats"]["holdout"]["Tools"]["score"], 0)
        self.assertEqual(result["review_required"], ["missing_id"])

    def test_live_review_decisions_match_independent_scorecards(self):
        directory = FIXTURE.parents[2] / "results" / "embedded" / "quality"
        review = json.loads((directory / "reviewed.json").read_text())
        self.assertRegex(review["executable_sha256"], r"^[a-f0-9]{64}$")
        floor = review["min_quality"]
        self.assertEqual(floor, 80)
        self.assertCountEqual(review["models"], ["llama", "qwen"])
        cases = [json.loads(line) for line in FIXTURE.read_text().splitlines()]
        expected = score(self.run_data)["receipts"]
        self.assertEqual(len(expected), len(cases))
        tasks = {case["task"] for case in cases}
        self.assertCountEqual([plan["task"] for plan in review["plans"]], tasks)
        cards = {}
        for model, run in review["models"].items():
            card = json.loads((directory / f"{model}.json").read_text())
            self.assertEqual(run["offload"]["layers"], 29)
            self.assertEqual(run["offload"]["backend"], "MTL")
            self.assertEqual(run["receipts"], card["receipts"])
            self.assertCountEqual(run["receipts"], expected)
            for split in ("qualification", "holdout"):
                for task in tasks:
                    ids = [case["id"] for case in cases
                           if case["split"] == split and case["task"] == task]
                    correct = sum(run["receipts"][key] == expected[key] for key in ids)
                    counts = card["stats"][split][task]
                    self.assertEqual(counts["submitted"], len(ids))
                    self.assertEqual(counts["score"], 100 * correct // len(ids))
            cards[model] = card
        for plan in review["plans"]:
            task = plan["task"]
            self.assertCountEqual([a["id"] for a in plan["alternatives"]], cards)
            eligible = []
            for alt in plan["alternatives"]:
                stats = cards[alt["id"]]["stats"]
                ranking = stats["qualification"][task]["score"]
                self.assertEqual(alt["score"], ranking)
                reasons = []
                if ranking < floor:
                    reasons.append("BelowQualityFloor")
                if stats["holdout"][task]["score"] < floor:
                    reasons.append("HoldoutBelowQualityFloor")
                self.assertCountEqual(alt["reasons"], reasons)
                if not reasons:
                    eligible.append(alt["id"])
            self.assertEqual(eligible, [] if plan["selected"] is None else [plan["selected"]])

    def test_cpu_replay_covers_both_sides_of_eviction(self):
        path = FIXTURE.parents[2] / "results" / "embedded" / "quality" / "cpu-repeat.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(len(rows), 96)
        reference = rows[0]["result"]["sha256"]
        for prefill, decode, before, after, distinct, warm_ms in [
            (1, 4, 12, 12, 1, 434.5), (4, 1, 6, 8, 3, 202.2),
            (1, 1, 12, 12, 1, 481.3), (4, 4, 12, 4, 3, 153.8),
        ]:
            group = [r for r in rows if (r["prefill"], r["decode"]) == (prefill, decode)]
            self.assertEqual([r["index"] for r in group], list(range(24)))
            self.assertEqual({r["result"]["finish"] for r in group}, {"Length"})
            hashes = [r["result"]["sha256"] for r in group]
            self.assertEqual(hashes[:12].count(reference), before)
            self.assertEqual(hashes[12:].count(reference), after)
            self.assertEqual(len(set(hashes)), distinct)
            warm = [r["elapsed_us"] for r in group if r["index"] not in (0, 12)]
            self.assertEqual(round(median(warm) / 1000, 1), warm_ms)

    def test_arm_prompt_partitions_and_recovery(self):
        directory = FIXTURE.parents[2] / "results" / "embedded" / "quality"
        report = json.loads((directory / "arm-batch.json").read_text())
        self.assertEqual(report["widths"][:2], [[1] * 60, [60]])
        self.assertEqual(len({tuple(s) for s in report["widths"]}), 5)
        for widths in report["widths"]:
            self.assertTrue(all(n > 0 for n in widths))
            self.assertEqual(sum(widths), 60)
        layouts = {"original": 4, "release": 4, "archive": 4, "i8native": 8,
                   "llama-archive": 4, "llama-i8": 8}
        self.assertCountEqual(report["partitions"], layouts)
        for name, run in report["partitions"].items():
            self.assertEqual(run["scores"], 128256 if name.startswith("llama") else 151936)
            self.assertEqual(run["kernels"], [f"q{n}_K_8x{layouts[name]}" for n in (4, 6)])
            self.assertEqual(run["different"], [0, 151936] if name == "original" else [0] * 5)
        prior = (directory / "cpu-repeat.jsonl").read_text().splitlines()
        self.assertEqual(report["text_sha256"][0], json.loads(prior[0])["result"]["sha256"])
        self.assertEqual(len(set(report["text_sha256"])), 3)
        for phase, count in [("before", 90), ("after", 96)]:
            groups = report["replies"][phase]["groups"]
            self.assertCountEqual([(g["prefill"], g["decode"]) for g in groups],
                                  [(1, 1), (1, 4), (4, 1), (4, 4)])
            for group in groups:
                self.assertRegex(group["replies"], "^[012]{24}$")
            self.assertEqual(sum(g["replies"].count("0") for g in groups), count)
        timings = {}
        for phase, count in [("old", 51), ("new", 60)]:
            runs = report["comparison"][phase]["runs"]
            self.assertEqual(len(runs), 6)
            for run in runs:
                self.assertEqual(len(run["elapsed_us"]), 10)
                self.assertGreater(min(run["elapsed_us"]), 0)
                self.assertRegex(run["replies"], "^[012]{10}$")
            self.assertEqual(sum(r["replies"].count("0") for r in runs), count)
            timings[phase] = [median(r["elapsed_us"][1:]) for r in runs]
        pairs = list(zip(timings["old"], timings["new"]))
        self.assertEqual(sum(old < new for old, new in pairs), 3)
        self.assertEqual(sum(new < old for old, new in pairs), 3)

    def test_no_credit_for_refusal_or_unknown_variant(self):
        for case in self.run_data["answers"]:
            self.run_data["answers"][case] = {"status": "refused"}
        self.assertEqual(score(self.run_data)["ranking"], dict(Assistant=0, Extraction=0, Tools=0))
        del self.run_data["variant"]["template_sha256"]
        with self.assertRaises(KeyError):
            score(self.run_data)


if __name__ == "__main__":
    unittest.main()
