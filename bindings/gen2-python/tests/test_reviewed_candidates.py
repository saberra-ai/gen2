import copy
import json
import unittest
from pathlib import Path

from gen2.qualification import reviewed_candidates
from test_qualification import CASES, TASK, report


def trial(name, window, case, passed=True):
    trace = report()
    plan = trace["attempts"][0]["explanation"]
    candidate = plan["candidates"][0]
    candidate.update(id=name, verified_sha256=name * 64, quality=92 if name == "a" else 86)
    plan["selected"] = name
    plan["requirements"]["context"] = window
    for item in (candidate, trace["commits"][0]):
        item["admission"]["snapshot"]["memory"]["context_tokens"] = window
    return case, trace, passed


def batch():
    return [trial(name, size, case) for name in "ab" for size in [2048, 8192] for case in CASES]


class ReviewCandidates(unittest.TestCase):
    def review(self, *rounds):
        return reviewed_candidates(TASK, {"a": Path("a.gguf"), "b": "b.gguf"},
                                   cases=CASES, rounds=rounds)

    def test_a_single_bad_round_disqualifies_just_that_window(self):
        first, second = batch(), batch()
        for index in [0, 1, 5]:
            second[index] = (*second[index][:2], False)
        saved = copy.deepcopy(first)
        catalog, failures = self.review(first, reversed(second))
        self.assertEqual(first, saved)
        self.assertEqual(failures, [dict(model="a", context=2048, round=2, correct=3, total=5)])
        self.assertEqual(catalog["min_quality"], 80)
        self.assertEqual(catalog["gpu_layers"], 0)
        self.assertNotIn("fallback", catalog)
        a, b = catalog["models"]
        self.assertEqual(a, dict(id="a", path="a.gguf", sha256="a" * 64, workloads=[
            dict(workload_id=TASK, quality_by_context=[dict(context=8192, score=92)])]))
        self.assertEqual(b["workloads"][0]["quality_by_context"],
                         [dict(context=n, score=86) for n in [2048, 8192]])

    def test_no_eligible_window_yields_no_catalog(self):
        catalog, failures = self.review([(k, trace, False) for k, trace, _ in batch()])
        self.assertIsNone(catalog)
        self.assertEqual(len(failures), 4)

    def test_bad_evidence_cannot_turn_into_an_ordinary_exclusion(self):
        rows = batch()
        for rounds in [(), ([],), (rows[:10],), (rows[:-1],), (rows + rows[:1],),
                       (rows, rows[5:]), (rows[5:], rows), (rows, []),
                       ([trial("a", 2048, "wrong")] + rows[1:],),
                       ([trial("a", 2048, CASES[0], 0)] + rows[1:],),
                       ([trial("c", 2048, CASES[0])] + rows[1:],)]:
            with self.assertRaises(ValueError):
                self.review(*rounds)

    def test_conflicting_identity_policy_and_costs_abort_the_review(self):
        for key, value in [("verified_sha256", "c" * 64), ("verified_sha256", "b" * 64),
                           ("min_quality", 81), ("quality", 93), ("expected_output_tokens", 2),
                           ("gpu_layers", 1), ("commits", [])]:
            second = batch()
            _, trace, _ = second[5]
            plan = trace["attempts"][0]["explanation"]
            model = plan["candidates"][0]
            for obj in [trace, plan["requirements"], model]:
                if key in obj or key == "expected_output_tokens" and obj is plan["requirements"]:
                    obj[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.review(batch(), second)

    def test_cannot_enter_a_failed_window_under_an_alias(self):
        rows = batch()
        for _, trace, _ in rows:
            trace["attempts"][0]["explanation"]["candidates"][0]["verified_sha256"] = "a" * 64
        with self.assertRaises(ValueError):
            self.review(rows)


class ArchivedExtraction(unittest.TestCase):
    def setUp(self):
        folder = Path(__file__).resolve().parents[3] / "benches/results/embedded/hosts/windows/startup"
        self.rows = [json.loads(line) for line in (folder / "review/review.jsonl").read_text().splitlines()]
        self.workload = self.rows[0]["trace"]["attempts"][0]["explanation"]["requirements"]["task"]["Workload"]
        self.paths = {r["model"]: r["model"] for r in self.rows}

    def review(self, rows):
        cases = {r["code"] for r in self.rows}
        rounds = [[(r["code"], r["trace"], r["outcome"] == "Stop" and r["reply"].strip() == r["code"])
                   for r in rows if r["condition"] == condition] for condition in range(2)]
        return reviewed_candidates(self.workload, self.paths, cases=cases, rounds=rounds)

    def test_disqualifies_both_fast_windows_and_keeps_both_alternative_costs(self):
        catalog, failures = self.review(self.rows)
        self.assertEqual(len(failures), 3)
        self.assertEqual(catalog["completion_target_ms"], 1500)
        self.assertEqual(catalog["expected_output_tokens"], 4)
        survivor, = catalog["models"]
        self.assertEqual(survivor["id"], "llama-3.2-3b-instruct")
        windows = survivor["workloads"][0]["quality_by_context"]
        self.assertEqual([r["context"] for r in windows], [2048, 8192])
        self.assertEqual([r["score"] for r in windows], [100, 100])
        self.assertNotEqual(windows[0]["cold_costs"], windows[1]["cold_costs"])

    def test_dropping_an_incorrect_reply_aborts_review(self):
        with self.assertRaises(ValueError):
            self.review([r for r in self.rows if r["reply"] != "LAX"])
