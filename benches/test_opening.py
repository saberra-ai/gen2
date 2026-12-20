import unittest

from opening import LAUNCHES, MODELS, ROOT, read, replay


class Opening(unittest.TestCase):
    def test_paired_times_exclude_warmup(self):
        for launch, trials in LAUNCHES.items():
            for tag, model in MODELS.items():
                rows = read(ROOT / f"{launch}-{tag}.jsonl")
                result = replay(rows, model, trials)
                self.assertGreater(result["caller_visible_us"]["serial"]["p95"],
                                   result["caller_visible_us"]["opening"]["p95"])
                self.assertEqual(replay(rows[:4], model, 1)["caller_visible_us"]["serial"]["median"],
                                 rows[2]["worker"]["elapsed_us"] + rows[2]["caller_visible_us"])

    def test_missing_pair_and_corrupt_warmup(self):
        rows = read(ROOT / "first-llama.jsonl")
        with self.assertRaisesRegex(ValueError, "incomplete pairs"):
            replay(rows[:-1], MODELS["llama"], 5)
        for field, value in (("case", "ordinary"), ("worker", None), ("correct", False),
                             ("report.kv_reuse", {"PreparedMessage": 2053}),
                             ("worker.report.status", "Revoked"), ("worker.report.tokens", 2048),
                             ("worker.prefill.batch_tokens", [6]), ("controller.cancel_to_release_us", 3)):
            with self.subTest(field=field):
                rows = read(ROOT / "first-llama.jsonl")
                obj = rows[1]
                *keys, key = field.split(".")
                for part in keys:
                    obj = obj[part]
                obj[key] = value
                with self.assertRaises(ValueError):
                    replay(rows, MODELS["llama"], 5)
