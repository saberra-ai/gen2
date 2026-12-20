import json
from pathlib import Path
import unittest

from reply_selection import check


ROOT = Path(__file__).parent / "results/embedded/energy/replies"


def read(first):
    return [json.loads(line) for line in (ROOT / f"{first}-first.jsonl").read_text().splitlines()]


class ReplySelection(unittest.TestCase):
    def test_training_and_frozen_comparison_in_both_orders(self):
        for first in ("llama", "qwen"):
            rows = read(first)
            self.assertEqual(rows[-1]["first"], first)
            check(rows)

    def test_reject_a_changed_decision_or_trial(self):
        for row, field, value, error in (
            (12, "tokens", 32, "clipped"),
            (124, "correct", False, "wrong"),
            (126, "model", "llama", "selection"),
            (156, "color", "blue", "input"),
        ):
            rows = read("llama")
            rows[row][field] = value
            with self.assertRaisesRegex(ValueError, error):
                check(rows)
        rows = read("llama")
        rows[-1]["decision"]["calibration"]["recommendation"]["RankByReply"]["max_tokens"] = 31
        with self.assertRaisesRegex(ValueError, "pooled costs"):
            check(rows)
        rows = read("llama")
        rows[3]["reading"]["energy_nj"] += 10_000
        with self.assertRaisesRegex(ValueError, "energy"):
            check(rows)

    def test_reject_misbound_profiles_and_memory_overruns(self):
        rows = read("llama")
        decision = rows[-1]["decision"]
        decision["calibration"].update(control_id="qwen", challenger_id="llama")
        with self.assertRaisesRegex(ValueError, "profiles"):
            check(rows)
        rows = read("llama")
        rows[-1]["decision"]["requirements"]["context"] = 4096
        with self.assertRaisesRegex(ValueError, "context"):
            check(rows)
        for field in ("managed_bytes", "process_bytes"):
            rows = read("llama")
            rows[3]["peaks"][field] = 2**64 - 1
            with self.assertRaisesRegex(ValueError, "memory"):
                check(rows)
