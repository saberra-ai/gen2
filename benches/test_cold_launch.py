import unittest
from pathlib import Path

from hosts.cold_launch import TARGETS, schedule, summarize
from hosts.window_costs import read


class ColdLaunch(unittest.TestCase):
    def test_fixed_winners_from_the_release_launches(self):
        root = Path(__file__).parent / "results/embedded/hosts/windows/launch"
        for archive, winner, counts in [
            ("qwen35", "qwen3.5-0.8b", [(2, 2), (2, 1)]),
            ("llama", "llama-3.2-3b-instruct", [(10, 0), (10, 0)]),
        ]:
            names = [winner, "granite-4.0-350m-instruct", "minicpm5-1b", "qwen3-0.6b"]
            rows = read(root / (archive + ".jsonl"))
            groups = summarize(rows, names, 10)
            self.assertEqual([(g["correct"], g["correct_in_budget"]) for g in groups], counts)
            self.assertEqual([r["reply"] for r in rows[::2]], [r["reply"] for r in rows[1::2]])

    def setUp(self):
        self.names = list(TARGETS)[:4]
        self.records = [
            dict(pid=i + 1, binary="a" * 64, catalog=self.names[:size], code=code,
                 model=self.names[0], sha256=TARGETS[self.names[0]]["sha256"],
                 outcome="Stop", reply=code, window=2048, budget=8192,
                 before_open_us=10, open_us=20, plan_us=30, load_us=40,
                 first_us=50, finish_us=100, checked_us=180)
            for i, (size, code) in enumerate(schedule(4, 2))
        ]

    def test_launch_delay_counts_once_and_does_not_change_decode(self):
        for row in self.records:
            if len(row["catalog"]) == 4:
                row["before_open_us"] += 1_500_000
                row["checked_us"] += 1_500_000
        small, large = summarize(self.records, self.names, 2)
        self.assertEqual([small["correct_in_budget"], large["correct_in_budget"]], [2, 0])
        self.assertEqual([g["first_us"]["median"] for g in (small, large)], [110, 1500110])
        self.assertEqual([g["decode_us"]["median"] for g in (small, large)], [50, 50])

    def test_failures_and_wrong_answers_count(self):
        self.records[0] = dict(error="timeout", catalog=self.names[:1], code=self.records[0]["code"])
        self.records[-1]["reply"] = "wrong"
        small, large = summarize(self.records, self.names, 2)
        self.assertEqual((small["attempts"], small["errors"], small["correct_in_budget"]), (2, 1, 0))
        self.assertEqual(large["correct_in_budget"], 2)

    def test_reject_mixed_builds_winners_incomplete_or_overlapping_times(self):
        for change in (dict(binary="b" * 64), dict(model="other"), dict(checked_us=159),
                       dict(pid=2), dict(first_us=39), dict(catalog=self.names)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize([dict(self.records[0], **change), *self.records[1:]], self.names, 2)
        with self.assertRaises(ValueError):
            summarize(self.records[:-1], self.names, 2)
