import unittest

from variant_forecast import SAVED, read, verify


class VariantForecast(unittest.TestCase):
    def test_both_captures(self):
        for path in (SAVED / "1.jsonl", SAVED / "2.jsonl"):
            self.assertEqual(verify(read(path)), dict(samples=270, matches=9, rejected=18))

    def test_a_duplicate_request_cannot_qualify_the_profile(self):
        rows = read(SAVED / "1.jsonl")
        samples = rows[0]["samples"]
        samples[1]["request"] = samples[0]["request"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            verify(rows)

    def test_mixing_precisions_fails_even_with_the_same_weights(self):
        rows = read(SAVED / "1.jsonl")
        rows[1]["model"]["kv"] = "F16"
        with self.assertRaisesRegex(ValueError, "model configuration"):
            verify(rows)

    def test_prefill_cannot_count_as_prepared(self):
        rows = read(SAVED / "1.jsonl")
        rows[6]["samples"][0]["native"]["prefill"] = {"calls": 1}
        with self.assertRaisesRegex(ValueError, "prepared message"):
            verify(rows)

    def test_each_api_must_reject_mismatches(self):
        for field in ("returned", "watch", "retained", "observed"):
            rows = read(SAVED / "1.jsonl")
            rows[-2][field] = True
            with self.assertRaisesRegex(ValueError, "wrong forecast decision"):
                verify(rows)

    def test_every_pair_is_required(self):
        with self.assertRaisesRegex(ValueError, "incomplete matrix"):
            verify(read(SAVED / "1.jsonl")[:-1])
