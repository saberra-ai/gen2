import json
import unittest

from resident_growing import RESULTS, replay, verify


class GrowingInput(unittest.TestCase):
    def test_saved_pairs(self):
        self.assertEqual(set(replay(RESULTS / "growing")), {"qwen", "llama"})

    def test_reject_invalid_samples(self):
        lines = (RESULTS / "growing/qwen-1.jsonl").read_text().splitlines()
        for key in ("answer", "rewind", "size", "reuse", "clock", "missing"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                rows = list(map(json.loads, lines))
                update = rows[2]
                if key == "answer":
                    update["matches_ordinary"] = False
                elif key == "rewind":
                    update["preparation"]["plan"]["rewind_tokens"] = 1
                elif key == "size":
                    update["preparation"]["stats"]["batch_tokens"][-1] -= 1
                elif key == "reuse":
                    update["report"]["kv_reuse"]["WarmAppend"] -= 1
                elif key == "clock":
                    update["caller_visible_us"] = update["caller_complete_us"] + 1
                else:
                    rows.pop()
                verify(rows, "qwen")
