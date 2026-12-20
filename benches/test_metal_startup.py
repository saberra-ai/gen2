import unittest
from pathlib import Path

from hosts.metal_startup import read, summarize


ROOT = Path(__file__).parent / "results/embedded/hosts/metal"


class MetalStartup(unittest.TestCase):
    def setUp(self):
        self.rows = read(ROOT / "pairs.jsonl")

    def test_separate_first_context_from_time_to_text(self):
        groups = list(summarize(self.rows))
        self.assertEqual([group["correct"] for group in groups], [12] * 4)
        self.assertEqual(groups[1]["context_us"], 25023.5)
        self.assertEqual(groups[1]["worst_us"], 364103)
        self.assertEqual(groups[1]["repeat_us"], 50523)

    def test_keep_a_wrong_reply_in_the_timings(self):
        self.rows[0]["rows"][1]["reply"] = "wrong"
        source = next(summarize(self.rows))
        self.assertEqual(source["correct"], 11)
        self.assertEqual(source["launches"], 6)

    def test_reject_a_missing_or_relabelled_launch(self):
        with self.assertRaises(ValueError):
            list(summarize(self.rows[:-1]))
        for field, value in (("mode", "compiled"), ("binary", self.rows[1]["binary"]), ("size", 1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                list(summarize([dict(self.rows[0], **{field: value}), *self.rows[1:]]))

    def test_second_session_must_process_the_prompt_again(self):
        self.rows[1]["rows"][1]["submitted"] = 0
        with self.assertRaises(ValueError):
            list(summarize(self.rows))
