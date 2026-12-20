import json
import unittest

from retained_forecast import SAVED, TRAIN, replay, verify


class RetainedForecast(unittest.TestCase):
    def test_replay(self):
        for result in replay(SAVED).values():
            self.assertEqual(result["all"]["count"], 60)
            self.assertEqual(result["withdrawn"]["count"], 10)
            self.assertEqual(result["ordinary"]["count"], 20)
            self.assertEqual(len(result["withdrawal_replay"]), 2)

    def test_reject_false_forecasts(self):
        lines = (SAVED / "qwen-1.jsonl").read_text().splitlines()
        for issue in ("key", "role", "setup", "withdrawal", "reply", "early", "submitted", "missing"):
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                rows = list(map(json.loads, lines))
                prepared, withdrawn = rows[2 * TRAIN:2 * TRAIN + 2]
                if issue == "key":
                    withdrawn["workload"] = prepared["workload"]
                elif issue == "role":
                    rows[2 * (TRAIN + 3)]["role"] = withdrawn["role"]
                elif issue == "setup":
                    prepared["prediction"]["selected"][0] += prepared["cost"]["setup_us"]
                elif issue == "withdrawal":
                    withdrawn["prediction"]["selected"] = rows[2 * TRAIN + 2]["prediction"]["selected"]
                elif issue == "reply":
                    prepared["digest"] = "0" * 64
                elif issue == "early":
                    rows[0]["prediction"] = prepared["prediction"]
                elif issue == "submitted":
                    prepared["submitted"] += 1
                else:
                    rows.pop()
                verify(rows, "qwen")
