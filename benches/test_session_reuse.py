import unittest
from pathlib import Path

from hosts.session_reuse import read, summarize


class SessionReuse(unittest.TestCase):
    def setUp(self):
        self.records = read(Path(__file__).parent / "results/embedded/hosts/sessions/runs.jsonl")

    def test_include_shared_load_once_per_group(self):
        summaries = summarize(self.records)
        self.assertEqual([r["correct"] for r in summaries], [12] * 4)
        self.assertEqual([r["first_under_100ms"] for r in summaries], [0, 8, 0, 0])
        self.assertAlmostEqual(summaries[1]["mean_including_setup_us"], 265455.25)

    def test_wrong_answers_still_count_toward_latency(self):
        self.records[1]["rows"][0]["reply"] = "expired"
        group = summarize(self.records)[1]
        self.assertEqual((group["correct"], group["count"]), (11, 12))

    def test_reject_changed_load_or_history(self):
        for key, value in (("shared", False), ("setup_us", 0), ("binary", "0" * 64)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize([self.records[0], dict(self.records[1], **{key: value}), *self.records[2:]])
        rows = self.records[1]["rows"]
        original = rows[1]
        for key, value in (("request", 1), ("reuse", "WarmAppend"), ("prompt", 100), ("first_us", 1)):
            rows[1] = dict(original, **{key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize(self.records)
