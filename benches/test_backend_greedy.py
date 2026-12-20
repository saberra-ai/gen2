import json
from pathlib import Path
import unittest

from backend_greedy import summarize


def archive(model):
    path = Path(__file__).parent / f"results/embedded/decode/{model}-backend.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


class BackendGreedyTests(unittest.TestCase):
    def test_replay_and_warmup_exclusion(self):
        for model in ("qwen", "llama"):
            data = archive(model)
            result = summarize(data)
            for launch in data:
                for warmup in launch["pairs"][:2]:
                    warmup["trial_us"] = [1, 2, 3]
            self.assertEqual(result, summarize(data))
            for clock in ("control_us", "trial_us"):
                elapsed = [pair[clock][2] - pair[clock][0]
                           for launch in data for pair in launch["pairs"][2:]]
                self.assertEqual(result["after_first"][clock]["p95"], sorted(elapsed)[28])

    def test_reject_mixed_runs_and_bad_clocks(self):
        data = archive("qwen")
        row = data[1]["pairs"][3]
        for key, bad in (("reply_sha256", "0" * 64), ("prompt_sha256", "0" * 64),
                         ("first", "control"), ("optimized", False), ("warmup", True),
                         ("control_us", [1, 3, 2]), ("trial_us", [True, 2, 3])):
            with self.subTest(key=key):
                original, row[key] = row[key], bad
                with self.assertRaises(ValueError):
                    summarize(data)
                row[key] = original
        data[1]["pairs"].pop()
        with self.assertRaises(ValueError):
            summarize(data)
