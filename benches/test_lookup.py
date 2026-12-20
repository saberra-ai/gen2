import json
from pathlib import Path
import unittest

import lookup


ROOT = Path(__file__).parent / "results/embedded/lookup/matrix"


def read(name):
    return [json.loads(row) for row in (ROOT / name).read_text().splitlines()]


class TestLookup(unittest.TestCase):
    def test_recorded_reviews_match_both_windows(self):
        for label, model in (("qwen", "qwen3-0.6b"), ("llama", "llama-3.2-3b-instruct")):
            choices = set()
            for series, offset in (("capture", 0), ("repeat", 3)):
                with self.subTest(model=model, series=series):
                    rows = read(f"{label}-{series}.jsonl")
                    self.assertEqual((rows[0]["model"], rows[0]["offset"]), (model, offset))
                    result = lookup.replay(rows)
                    self.assertEqual(result["blue"]["frozen"], result["apple"]["preferred"])
                    choices.add(result["apple"]["preferred"])
            for series, offset in (("transfer", 1), ("confirm", 4)):
                with self.subTest(model=model, series=series):
                    rows = read(f"{label}-{series}.jsonl")
                    self.assertEqual((rows[0]["model"], rows[0]["offset"]), (model, offset))
                    result = lookup.replay(rows)
                    for case in ("copy", "edit"):
                        self.assertEqual({result[case]["frozen"]}, choices)

    def test_transfer_does_not_refit_the_prior_choice_on_the_copy(self):
        lines = read("llama-transfer.jsonl")
        lines[122]["frozen"] = "Two"
        with self.assertRaisesRegex(ValueError, "freeze"):
            lookup.replay(lines)

    def test_invalid_trials_do_not_replay(self):
        lines = read("qwen-capture.jsonl")
        with self.assertRaisesRegex(ValueError, "complete series"):
            lookup.replay(lines[:-1])
        row = lines[1]["rows"][0]
        for obj, key, value, reason in [
            (lines[0], "sha256", "0" * 64, "model"),
            (row, "id", 6, "request order"),
            (row, "arm", 2, "arm order"),
            (row, "managed_mb", 4097, "managed budget"),
            (row["reading"], "energy_nj", 0, "energy"),
            (row["draft"], "accepted", 1, "lookup work"),
            (lines[17]["rows"][1], "batches", [1], "prefill shape"),
            (lines[62]["rows"][2], "completion_us", 0, "completion clock"),
            (lines[61]["review"]["comparisons"][0], "longest_block_us", 0, "review"),
            (lines[122], "frozen", "invalid", "freeze"),
        ]:
            with self.subTest(reason=reason):
                original = obj[key]
                obj[key] = value
                with self.assertRaisesRegex(ValueError, reason):
                    lookup.replay(lines)
                obj[key] = original
