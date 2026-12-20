import json
import unittest

from live_forecast import LIVE, checked, replay, summary
from retained_forecast import TRAIN, times


class LiveForecast(unittest.TestCase):
    def setUp(self):
        self.rows = list(map(json.loads, (LIVE / "qwen-1.jsonl").read_text().splitlines()))
        self.prepared, self.withdrawn = self.rows[2 * TRAIN:2 * TRAIN + 2]

    def test_replay(self):
        for result in replay(LIVE).values():
            self.assertEqual(result["all"]["count"], 60)
            self.assertEqual(result["withdrawn"]["count"], 10)
            self.assertEqual(result["unprepared"]["count"], result["prepared"]["count"])
            for arm in ("ordinary", "prepared"):
                self.assertEqual(result[arm]["preview"], result[arm]["live"])

    def test_late_read_stays_in_scores(self):
        before = summary(checked(self.rows, "qwen"))
        self.withdrawn["live"]["read_us"] = times(self.withdrawn)[1] + 1
        after = summary(checked(self.rows, "qwen"))
        self.assertEqual(before["early"] - 1, after["early"])
        self.assertEqual(before["live"], after["live"])
        self.assertEqual(before["within_100_ms"], after["within_100_ms"])

    def test_stale_preview(self):
        self.withdrawn["live"]["prediction"] = self.withdrawn["prediction"]["selected"]
        with self.assertRaisesRegex(ValueError, "wrong live forecast"):
            checked(self.rows, "qwen")

    def test_unqualified(self):
        self.rows[0]["live"]["prediction"] = self.prepared["live"]["prediction"]
        with self.assertRaisesRegex(ValueError, "wrong live forecast"):
            checked(self.rows, "qwen")

    def test_stale_boundary(self):
        self.withdrawn["live"]["boundary"]["input"] = self.prepared["input"]
        with self.assertRaisesRegex(ValueError, "native work"):
            checked(self.rows, "qwen")

    def test_impossible_read(self):
        self.withdrawn["live"]["read_us"] = self.withdrawn["live"]["boundary"]["observed_us"] - 1
        with self.assertRaisesRegex(ValueError, "invalid observation"):
            checked(self.rows, "qwen")
