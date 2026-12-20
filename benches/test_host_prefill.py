import unittest
from pathlib import Path

from hosts.prefill import read, summarize

ROOT = Path(__file__).parent / "results/embedded/hosts/prefill"


class HostPrefill(unittest.TestCase):
    def setUp(self):
        self.forward = read(ROOT / "forward.jsonl")
        self.reverse = read(ROOT / "reverse.jsonl")

    def test_paired_replay_separates_startup_and_counts_cancellation_to_release(self):
        groups = summarize(self.forward, self.reverse)
        self.assertEqual(len(groups), 6)
        self.assertTrue(all(g["correct"] == g["cancels"] == 36 for g in groups))
        self.assertEqual(groups[0]["initial_context_us"][0], 10_233_920)
        self.assertEqual(groups[1]["correct_under_100ms"], 36)
        self.assertEqual(groups[4]["under_20ms"], 13)

    def test_a_wrong_answer_stays_in_its_group(self):
        self.forward[0]["rows"][1]["reply"] = "expired"
        group = summarize(self.forward, self.reverse)[0]
        self.assertEqual((group["correct"], group["replies"]), (35, 36))

    def test_incomplete_and_reordered_pairs_fail(self):
        for reverse in (self.reverse[:-1], self.forward):
            with self.assertRaises(ValueError):
                summarize(self.forward, reverse)

    def test_wrong_policy_prompt_or_missing_release_fails(self):
        rows = self.forward[0]["rows"]
        for target, key, value in (
            (rows[1], "policy", "FirstText"), (rows[1], "reuse", {"WarmAppend": 80}),
            (rows[1], "submitted", 79), (rows[2], "outcome", "Length"),
            (rows[2]["controller"], "cancel_to_release_us", None),
            (self.forward[2]["rows"][1]["stats"], "max_adaptive_tokens", 8),
        ):
            with self.subTest(key=key):
                original = target[key]
                target[key] = value
                with self.assertRaises(ValueError):
                    summarize(self.forward, self.reverse)
                target[key] = original
