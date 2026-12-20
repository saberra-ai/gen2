from pathlib import Path
import unittest

from independent_replies import check, read, replay

ROOT = Path(__file__).parent / "results/embedded/energy/replies/independent"


class IndependentReplies(unittest.TestCase):
    def test_four_paired_launches(self):
        result = replay(ROOT)
        self.assertEqual(set(result), {"llama", "qwen", "metal-llama", "metal-qwen"})
        for model in result.values():
            for context in ("Created", "Reused"):
                self.assertEqual(model[context]["turns"], 30)

    def test_reject_pooled_or_retrained_profile(self):
        rows = read(ROOT / "metal-qwen.jsonl")
        rows[62]["forecast"]["outcome"] = rows[63]["forecast"]["outcome"]
        with self.assertRaisesRegex(ValueError, "frozen allocation"):
            check(rows, "qwen", True)
        rows = read(ROOT / "qwen.jsonl")
        rows[99]["forecast"]["outcome"]["Ok"]["successes"] += 1
        with self.assertRaisesRegex(ValueError, "frozen allocation"):
            check(rows, "qwen", False)

    def test_reject_changes_to_evidence_or_identity(self):
        for index, keys, value, message in [
            (-1, ("file",), "other", "identity"),
            (-1, ("cap",), 31, "limits"),
            (-1, ("offload", "layers"), 0, "placement"),
            (0, ("kv",), "Warm", "cached"),
            (1, ("prefill", "submitted_tokens"), 0, "prompt work"),
            (30, ("measurement", "Success", "decode_intervals"), 4, "token rate"),
            (50, ("measurement", "Success", "energy_microjoules"), 1, "energy"),
            (62, ("forecast", "max_tokens"), 31, "frozen allocation"),
            (68, ("correct",), False, "incorrect"),
            (100, ("context",), "unknown", "order"),
            (101, ("tokens",), 10, "length"),
        ]:
            with self.subTest(index=index, keys=keys):
                rows = read(ROOT / "metal-llama.jsonl")
                item = rows[index]
                for key in keys[:-1]:
                    item = item[key]
                item[keys[-1]] = value
                with self.assertRaisesRegex(ValueError, message):
                    check(rows, "llama", True)

    def test_reject_missing_work_or_ambiguous_native_operation(self):
        rows = read(ROOT / "qwen.jsonl")
        rows[1]["create"] = rows[0]["create"]
        with self.assertRaisesRegex(ValueError, "allocation evidence"):
            check(rows, "qwen", False)
        with self.assertRaisesRegex(ValueError, "60 pairs"):
            check(rows[1:], "qwen", False)
