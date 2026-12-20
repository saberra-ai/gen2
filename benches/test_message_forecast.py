import unittest

from message_forecast import MODELS, SAVED, diagnostic, read, replay, verify_message


class MessageForecast(unittest.TestCase):
    def setUp(self):
        self.rows = read(SAVED / "qwen-1.jsonl")

    def test_all_held_out_pairs_and_withdrawals_are_scored(self):
        for name in MODELS:
            result = replay(SAVED, name)
            self.assertEqual(result["all"]["count"], 60)
            self.assertEqual(result["ordinary"]["count"], 20)
            self.assertEqual(result["prepared"]["count"], 30)
            self.assertEqual(result["withdrawn"]["count"], 10)
            budget = result["prepared"]["deadlines"]
            self.assertEqual(budget["first_under_100_ms"], 30)
            self.assertEqual(budget["complete_under_100_ms"], 30 if name == "qwen" else 0)
            self.assertEqual(budget["after_first_at_least_100_ms"], 0 if name == "qwen" else 30)
            self.assertEqual(result["prepared"]["serial_under_100_ms"], 0)

    def test_live_prediction_must_follow_the_actual_boundary(self):
        row = next(r for r in self.rows if r["revoked"])
        row["live"]["prediction"] = row["prediction"]["selected"]
        with self.assertRaisesRegex(ValueError, "wrong live forecast"):
            verify_message(self.rows, "qwen")

    def test_preparation_and_prompt_evidence_are_distinct(self):
        self.rows[0]["checks"] = 0
        with self.assertRaisesRegex(ValueError, "unverified full match"):
            verify_message(self.rows, "qwen")
        self.rows[0]["checks"] = 1
        self.rows[0]["submitted"] = 1
        with self.assertRaisesRegex(ValueError, "wrong native boundary"):
            verify_message(self.rows, "qwen")

    def test_background_limit_matters_even_when_the_hint_is_withdrawn(self):
        row = next(r for r in self.rows if r["revoked"])
        row["worker"]["batch_tokens"][1] = 8
        with self.assertRaisesRegex(ValueError, "interruptible batches"):
            verify_message(self.rows, "qwen")

    def test_changes_to_seed_or_reply_are_rejected(self):
        self.rows[0]["seed"]["batches"] = [32, 62]
        with self.assertRaisesRegex(ValueError, "different seed batches"):
            verify_message(self.rows, "qwen")
        self.rows[0]["seed"]["batches"] = [64, 30]
        self.rows[-1]["digest"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "reply changed"):
            verify_message(self.rows, "qwen")

    def test_native_count_is_checked_beyond_the_first_eight_sizes(self):
        rows = read(SAVED / "llama-batch.jsonl")
        row = next(r for r in rows if r["seed"].get("steps", 0) > 8)
        row["seed"]["submitted"] -= 1
        with self.assertRaisesRegex(ValueError, "native seed count"):
            diagnostic(rows, "llama")

    def test_diagnostic_replays_text_and_native_counts(self):
        rows = read(SAVED / "qwen-batch.jsonl")
        rows[0]["text"] = "different reply"
        with self.assertRaisesRegex(ValueError, "wrong batch trial"):
            diagnostic(rows, "qwen")

    def test_exploratory_mismatch_is_preserved(self):
        prepared, warm = read(SAVED / "qwen-divergence.jsonl")
        for key in ("profile", "role", "color", "seed", "pair"):
            self.assertEqual(prepared[key], warm[key])
        self.assertEqual(prepared["reused"], {"PreparedMessage": 190})
        self.assertEqual(warm["reused"], {"WarmAppend": 90})
        self.assertNotEqual(prepared["digest"], warm["digest"])
