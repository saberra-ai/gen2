from contextlib import redirect_stdout
from io import StringIO
import json
import unittest

import prepare_inference as bench


CAPTURES = bench.ROOT / "results/embedded/generation/warm"


class FirstInference(unittest.TestCase):
    def test_replay_both_series(self):
        for filename in ("runs.json", "repeat.json"):
            output = StringIO()
            with self.subTest(filename), redirect_stdout(output):
                bench.summarize(json.loads((CAPTURES / filename).read_text()))
                self.assertEqual(output.getvalue().count("6 requests"), 6)

    def test_reject_incomparable_or_incomplete_launches(self):
        for field, value in (("output_sha256", "wrong"), ("prompt_tokens", 1),
                             ("prepare_us", None), ("reuse_us", None), ("first_us", 0)):
            rows = json.loads((CAPTURES / "runs.json").read_text())
            rows[2]["initial"][field] = value
            with self.subTest(field), self.assertRaises(ValueError):
                bench.summarize(rows)
        with self.assertRaises(ValueError):
            bench.summarize([])
