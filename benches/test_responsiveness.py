import json
from pathlib import Path
import unittest

import responsiveness


def records(name):
    path = Path(__file__).parent / "results" / "embedded" / "latency" / name
    return [json.loads(line) for line in path.read_text().splitlines()]


class ResponsivenessTests(unittest.TestCase):
    def test_warmup_does_not_hide_or_inflate_native_waits(self):
        rows = records("qwen-cancel-2.jsonl")
        rows[0]["peak_us"]["prefill_wait"] = 100_000
        rows[0]["release_us"] = 100_000
        prefill = responsiveness.cancellation(rows, 30)["prefill"]
        self.assertEqual(prefill["release_p95_us"], 17717)
        self.assertEqual(prefill["native_peaks_us"]["prefill_wait"], 17422)

    def test_missing_or_reordered_cancellations(self):
        rows = records("llama-cancel-1.jsonl")
        for bad in [rows[:-1], rows[::-1]]:
            with self.assertRaises(ValueError):
                responsiveness.cancellation(bad, 30)
        rows[-1]["release_us"] = 0
        with self.assertRaisesRegex(ValueError, "clock"):
            responsiveness.cancellation(rows, 30)

    def test_require_two_explicit_matches(self):
        rows = records("qwen-history.jsonl")
        for matches in ([False, True], [True], [1, 1], None):
            rows[-1]["matches"] = matches
            with self.assertRaisesRegex(ValueError, "cold reference"):
                responsiveness.history(rows, 20)

    def test_same_text_is_insufficient_with_different_prompt_lengths(self):
        rows = records("qwen-history.jsonl")
        rows[0]["report"]["prompt_tokens"] += 2
        with self.assertRaisesRegex(ValueError, "different rendered"):
            responsiveness.history(rows, 20)

    def test_delivered_text_reuses_history(self):
        rows = records("qwen-history.jsonl")
        metrics = responsiveness.history(rows, 20)
        self.assertEqual(metrics["contended"]["p95_us"], 31383)
        rows[-2]["report"]["kv_reuse"] = "Cold"
        with self.assertRaisesRegex(ValueError, "missing retained"):
            responsiveness.history(rows, 20)
