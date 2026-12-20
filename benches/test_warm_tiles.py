import json
import unittest
from copy import deepcopy

from warm_tiles import MODELS, RESULTS, replay, report, summary

SAVED = RESULTS / "tiles"


class WarmTiles(unittest.TestCase):
    def test_three_launches_per_model(self):
        for model in MODELS:
            result = report(SAVED, model)
            self.assertEqual(result["combined"]["pairs"], 102)
            self.assertEqual([r["decision"] for r in result["runs"][1:]], ["InsufficientEvidence"] * 2)

    def test_rejects_changed_evidence_or_decisions(self):
        records = [json.loads(s) for s in (SAVED / "qwen1.jsonl").read_text().splitlines()]
        for row, path, value in [
            (0, "control.correct", False),
            (1, "split.retained", 2048),
            (1, "control.request", 8),
            (2, "split.stats.batch_tokens", [15, 32]),
            (15, "control.reading.energy_nj", 0),
            (20, "split.stats.measured_tokens", 46),
            (30, "review.recommendation", "Candidate"),
            (45, "split.elapsed_us", 0),
            (60, "review.max_step_us", 0),
            (-1, "evidence.maximum_regression_percent", 6),
            (-1, "planned.declined", None),
            (-1, "ordinary.trial", True),
        ]:
            with self.subTest(row=row, path=path), self.assertRaises(ValueError):
                rows = deepcopy(records)
                target = rows[row]
                *keys, field = path.split(".")
                for key in keys:
                    target = target[key]
                target[field] = value
                replay(rows, MODELS["qwen"], 60)

    def test_uses_caller_times_for_summary_and_report_times_for_planning(self):
        rows = [json.loads(s) for s in (SAVED / "qwen1.jsonl").read_text().splitlines()]
        before = replay(rows, MODELS["qwen"], 60)
        turns = rows[1:-1]
        median = summary(turns)["median_delta_us"]
        for row in turns:
            row["split"]["first_us"] += 1
        self.assertEqual(summary(turns)["median_delta_us"], median + 1)
        self.assertEqual(replay(rows, MODELS["qwen"], 60), before)
