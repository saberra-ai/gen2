import json
import unittest
from copy import deepcopy
from pathlib import Path

from short_prefill import MODELS, compare

RESULTS = Path(__file__).parent / "results/embedded/latency/short"


def load(name):
    return [json.loads(line) for line in (RESULTS / f"story-{name}.jsonl").read_text().splitlines()]


class ShortPrefill(unittest.TestCase):
    def test_writing(self):
        for name in MODELS:
            result = compare(load(name), name)
            self.assertEqual(result["complete_us"]["pairs"], 36)
            self.assertEqual(result["first_us"]["pairs"], 36)

    def test_invalid_measurements(self):
        rows = load("qwen")
        for index, key, value in [
            (0, "short_prefill", True),
            (1, "topic", "rain"),
            (7, "pair", 1),
            (8, "sha256", "0" * 64),
            (9, "added", 49),
            (10, "retained", 10),
            (11, "tokens", 15),
            (12, "complete_us", 1),
            (13, "release_us", 1),
            (14, "prefill", {"batch_tokens": [32, 7], "steps": 2}),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                changed = deepcopy(rows)
                changed[index][key] = value
                compare(changed, "qwen")
