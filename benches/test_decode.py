import json
from pathlib import Path
import unittest

import decode


class DecodeTests(unittest.TestCase):
    def test_archives_match_the_pinned_models(self):
        here = Path(__file__).parent
        pins = json.loads((here / "fixtures/embedded/models.json").read_text())
        for file, model in (("llama", "llama-3.2-3b-instruct"), ("qwen", "qwen3-0.6b")):
            source = here / f"results/embedded/decode/{file}-history.jsonl"
            rows = [json.loads(line) for line in source.read_text().splitlines()]
            self.assertEqual(rows[0]["target"], pins[model]["sha256"])
            self.assertIn('backend: Some("MTL")', rows[0]["control"]["offload"])
            for arms in decode.summarize(rows).values():
                self.assertEqual(arms["candidate"]["turns_with_waits"], 0)

    def test_history_requires_equivalent_real_work(self):
        source = Path(__file__).parent / "results/embedded/decode/qwen-history.jsonl"
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        metrics = decode.summarize(rows)
        self.assertEqual(metrics[64]["candidate"]["trials"], 18)
        self.assertNotIn("pulls", metrics[64]["control"])
        self.assertEqual(metrics[64]["candidate"]["pulls"]["median"], 65)
        arm = rows[1]["candidate"]
        sample = arm["trials"][-1]
        for obj, key, value, message in (
            (rows[0], "order", ["candidate", "control"], "launch order"),
            (rows[1], "target", "0" * 64, "weights"),
            (arm, "revision", "stale", "incompatible launch"),
            (arm, "observed", False, "incompatible launch"),
            (sample, "sha256", "0" * 64, "different greedy"),
            (sample, "events", 2, "invalid clock"),
            (sample, "decode_tps", 1, "throughput"),
            (sample, "kv_reuse", "Warm", "unexpected completion"),
            (sample["decode"], "total_us", 0, "pull clock"),
            (sample["timings"], "draft_n", 8, "unexpected speculation"),
        ):
            with self.subTest(key=key):
                old = obj[key]
                obj[key] = value
                try:
                    with self.assertRaisesRegex(ValueError, message):
                        decode.summarize(rows)
                finally:
                    obj[key] = old

    def test_draft_checks_capped_work_and_nested_time(self):
        source = Path(__file__).parent / "results/embedded/decode/qwen-history.jsonl"
        step = json.loads(source.read_text().splitlines()[0])["candidate"]["trials"][2]
        step["timings"] = dict(draft_n=15, draft_n_accepted=9)
        draft = dict(blocks=3, proposed=15, verified=12, accepted=9,
                     proposal_us=400, verification_us=600, max_block_us=450)
        step["decode"]["draft"] = draft
        decode.check_step(step, 16, True, True)
        draft["verified"] = 8
        with self.assertRaisesRegex(ValueError, "draft activity"):
            decode.check_step(step, 16, True, True)
        draft["verified"] = 12
        draft["verification_us"] = step["decode"]["total_us"]
        with self.assertRaisesRegex(ValueError, "block clock"):
            decode.check_step(step, 16, True, True)
