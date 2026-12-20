import json
import unittest

from turn_lookup import MODELS, RESULTS, TRIALS, compare, groups, replay


def load(launch=1):
    return list(map(json.loads, (RESULTS / str(launch) / "qwen.jsonl").read_text().splitlines()))


class ConversationLookupTests(unittest.TestCase):
    def test_copy_parity_and_direction_accuracy_are_separate(self):
        for name in MODELS:
            for arm in replay(RESULTS, name).values():
                self.assertEqual(arm["samples"], 3 * TRIALS)
                self.assertEqual(arm["correct_direction"], 3 * TRIALS if name == "llama" else 0)

    def test_warmups_are_checked_but_excluded_and_pairs_cannot_repeat(self):
        data = load()
        for entry in data[1:5]:
            entry["result"]["complete_us"] = entry["result"]["released_us"] = 99_000_000
        self.assertEqual(list(groups(data, "qwen")), list(groups(load(), "qwen")))
        data.pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            list(groups(data, "qwen"))
        launch = list(groups(load(), "qwen"))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            compare([launch] * 3)

    def test_reject_bad_prefix_proposals_clocks_and_follow_up(self):
        for field, value in [("lookup", False), ("text", "wrong"), ("reused", 0), ("calls", 22),
                             ("worker_us", 0), ("first_us", 0), ("released_us", 1)]:
            with self.subTest(field=field):
                data = load()
                data[3]["result"][field] = value
                with self.assertRaises(ValueError):
                    list(groups(data, "qwen"))
        data = load()
        data[3]["result"]["draft"]["verified"] = 0
        with self.assertRaisesRegex(ValueError, "verification work"):
            list(groups(data, "qwen"))
        for field, value in [("text", "north"), ("reuse", {"WarmAppend": 57})]:
            data = load()
            data[3]["result"]["next"][field] = value
            with self.assertRaises(ValueError):
                list(groups(data, "qwen"))
