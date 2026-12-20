import json
import unittest

from writing_forecast import SAVED, check, replay


class WritingForecast(unittest.TestCase):
    def setUp(self):
        self.profile, *self.rows = map(json.loads, (SAVED / "qwen-ko.jsonl").read_text().splitlines())

    def test_replay(self):
        results = list(replay(SAVED))
        self.assertEqual(len(results), 8)
        for row in results:
            self.assertEqual(row["forecast_count"], 0 if row["tag"] == "qwen-en" else 30)
            if row["tag"] == "qwen-ko":
                self.assertLess(row["one_event_per_token"], 30)
                self.assertGreaterEqual(row["accepted"], 30)

    def test_unqualified_prediction(self):
        self.rows[0]["forecast"] = self.rows[-1]["forecast"]
        with self.assertRaisesRegex(ValueError, "past evidence"):
            check(self.profile, self.rows, "qwen", True)

    def test_held_out_turn_cannot_update_the_profile(self):
        self.rows[-1]["forecast"]["successes"] += 1
        with self.assertRaisesRegex(ValueError, "past evidence"):
            check(self.profile, self.rows, "qwen", True)

    def test_merged_events_do_not_establish_a_token_rate(self):
        merged = next(r for r in self.rows if r["accepted"] and r["events"] < r["tokens"])
        merged["measurement"]["Success"]["decode_intervals"] = merged["events"] - 1
        with self.assertRaisesRegex(ValueError, "whole reply"):
            check(self.profile, self.rows, "qwen", True)

    def test_total_includes_preparation(self):
        row = self.rows[0]
        row["all_us"] = row["wall_us"]
        with self.assertRaisesRegex(ValueError, "delivery clocks"):
            check(self.profile, self.rows, "qwen", True)
