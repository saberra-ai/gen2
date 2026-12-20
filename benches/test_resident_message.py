import unittest

from resident_message import MODELS, ROOT, read, replay, stops, writing


class PreparedMessages(unittest.TestCase):
    def test_both_pins_and_launches(self):
        for name in MODELS:
            result = replay(ROOT, name)
            for launch in result["writing"]:
                self.assertTrue(launch["material"])

    def test_mismatched_text_or_work_is_rejected_even_in_warmup(self):
        for field, value in (("text", "other reply"), ("reuse", {"WarmAppend": 190})):
            rows = read(ROOT / "qwen-one.jsonl")
            rows[2][field] = value
            with self.assertRaises(ValueError):
                writing(rows, "qwen")
        for phase in ("logits_check", "prefill"):
            rows = read(ROOT / "llama-two.jsonl")
            native = rows[2]["native"]
            if phase == "logits_check":
                del native[phase]
            else:
                native[phase] = {"calls": 1, "submitted_tokens": 1}
            with self.assertRaisesRegex(ValueError, "native match"):
                writing(rows, "llama")

    def test_stop_needs_release_and_recovery(self):
        rows = read(ROOT / "qwen-stop.jsonl")
        rows[10]["recovery"]["after"]["text"] = "edited"
        with self.assertRaisesRegex(ValueError, "recovery"):
            stops(rows, rows[0]["profile"])
        rows = read(ROOT / "llama-stop.jsonl")
        rows[-1]["controller"]["cancel_to_release_us"] = None
        with self.assertRaisesRegex(ValueError, "invalid stop"):
            stops(rows, rows[0]["profile"])
