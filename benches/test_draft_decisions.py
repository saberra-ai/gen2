import tempfile
import unittest
from pathlib import Path

from draft_decisions import RESULTS, read, replay, summarize


class DraftDecisionTests(unittest.TestCase):
    def test_all_launches_have_three_complete_methods(self):
        for mode in replay(RESULTS).values():
            self.assertEqual(len(mode["launches"]), 3)
            for profile in mode["pooled"].values():
                self.assertEqual(profile["samples"], 900)
                self.assertGreaterEqual(profile["p95_ns"], profile["median_ns"])

    def test_paired_change_is_computed_before_pooling(self):
        values = summarize([(10, 20, 30), (20, 400, 50), (300, 310, 400)])
        self.assertEqual(values["fixed"]["median_added_ns"], 10)
        self.assertEqual(values["fixed"]["p95_ns"], 400)
        self.assertEqual(values["replies"]["median_added_ns"], 30)

    def test_partial_groups_or_bad_clocks_are_not_timings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.csv"
            for bad in ("", "1,2\n", "1,0,1\n", "1,-2,1\n", "1,2,3,4\n"):
                path.write_text("1,2,3\n" * 299 + bad)
                with self.assertRaises(ValueError):
                    read(path)
