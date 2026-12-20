import unittest

from warm_cache import FORMATS, MODELS, SAVED, held_out, read, replay, summarize, verify


class CacheTests(unittest.TestCase):
    def test_pairs_and_held_out_trials(self):
        for name in MODELS:
            runs = replay(SAVED, name)
            times = summarize(runs)["caller_visible_us"]
            for fmt in FORMATS:
                self.assertEqual(times[fmt]["n"], 102)
                self.assertEqual(held_out(runs)[f"{fmt}_first_visible_us"]["prediction"],
                                 held_out([runs[0], runs[1], runs[0]])[f"{fmt}_first_visible_us"]["prediction"])

    def test_rejects_mislabelled_or_unmatched_requests(self):
        for field, value in (("case", "f16"), ("correct", False), ("caller_visible_us", 0)):
            rows = read(SAVED / "qwen1.jsonl")
            rows[2][field] = value
            with self.assertRaises(ValueError):
                verify(rows, "qwen")

    def test_checks_both_native_allocation_and_reservation(self):
        for path in ("native", "plan"):
            rows = read(SAVED / "llama1.jsonl")
            for row in rows:
                if row["case"] == "q8_0":
                    if path == "native":
                        profile = row["profile"]
                        profile["allocation"] = profile["allocation"].replace("V (q8_0)", "V (f16)")
                    else:
                        row["report"]["plan"]["load"]["snapshot"]["memory"]["context_mb"] = 448
            with self.assertRaisesRegex(ValueError, "allocation"):
                verify(rows, "llama")

    def test_warmup_must_retain_the_same_history(self):
        rows = read(SAVED / "qwen1.jsonl")
        rows[0]["report"]["kv_reuse"] = {"WarmAppend": 2048}
        with self.assertRaisesRegex(ValueError, "prefix"):
            verify(rows, "qwen")
