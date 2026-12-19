import json
from pathlib import Path
import unittest

import one_shot


class OneShotTests(unittest.TestCase):
    def test_caps_and_retained_conversation_on_both_models(self):
        folder = Path(__file__).parent / "results/embedded/decode"
        for name in ("qwen-one-shot", "qwen-one-shot-repeat", "llama-one-shot"):
            path = folder / f"{name}.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            summary = one_shot.summarize(rows)
            self.assertEqual(tuple(summary), (1, 4, 16))
            if name == "qwen-one-shot-repeat":
                self.assertEqual(summary[16]["released_us"]["paired_change_by_first_arm"],
                                 {"control": 2343, "candidate": -2129})
            pair = rows[2]
            candidate = pair["candidate"]
            first = candidate[7]
            self.assertEqual(first["cap"], 1)
            for obj, key, value, reason in (
                (pair, "order", ["candidate", "control"], "order"),
                (candidate[0], "baseline", True, "mixed"),
                (candidate[1], "batch", [8, 30], "workload"),
                (first, "advances", 1, "pass count"),
                (first["first"], "advance_us", 1, "first advance"),
                (first, "samples", True, "pass count"),
                (first, "output_sha256", candidate[9]["output_sha256"], "output"),
                (first, "barrier_us", 0, "clocks"),
                (first, "sessions", 2, "lifetime"),
                (candidate[-1]["resumed"], "reuse", "Cold", "retained prefix"),
                (pair["control"][7], "advances", 0, "pass count"),
                (pair["control"][-1]["resumed"], "reuse", {"WarmAppend": 1}, "eviction"),
            ):
                with self.subTest(name=name, key=key):
                    old = obj[key]
                    obj[key] = value
                    try:
                        with self.assertRaisesRegex(ValueError, reason):
                            one_shot.summarize(rows)
                    finally:
                        obj[key] = old
