import json
import unittest

from resident_deadline import replay_deadlines
from resident_prefix import MODELS, RESULTS


def capture(name="qwen"):
    path = RESULTS / "deadline" / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


class DeadlineTests(unittest.TestCase):
    def test_replay_both_models(self):
        for name, model in MODELS.items():
            result = replay_deadlines(capture(name), model)
            self.assertEqual(result["samples"], 30)
            self.assertEqual(len(result["veto_us"]), 2)

    def test_only_earlier_matching_observations_count(self):
        for index, key, value in [(1, "observations", 1), (2, "observations", 1),
                                  (3, "rewind_tokens", 0), (61, "median_us", 100),
                                  (62, "p95_us", [1, 2]), (-2, "incomplete", 1)]:
            with self.subTest(index=index, key=key):
                records = capture()
                records[index]["plan"][key] = value
                with self.assertRaisesRegex(ValueError, "inconsistent forecast"):
                    replay_deadlines(records, MODELS["qwen"])

    def test_veto_must_leave_the_next_turn_intact(self):
        for index, field, key, value in [(-3, "timing", "cooperative_steps", 1),
                                         (-2, "report", "tokens", 1),
                                         (-1, "after", "answer", "orange")]:
            with self.subTest(index=index, field=field):
                records = capture()
                records[index][field][key] = value
                with self.assertRaisesRegex(ValueError, "work after veto|changed answer"):
                    replay_deadlines(records, MODELS["qwen"])
