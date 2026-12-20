import json
from pathlib import Path
import unittest

from reply_selection import check, check_catalog


ROOT = Path(__file__).parent / "results/embedded/energy/replies"


def read(first):
    return [json.loads(line) for line in (ROOT / f"{first}-first.jsonl").read_text().splitlines()]


class ReplySelection(unittest.TestCase):
    def test_training_and_frozen_comparison_in_both_orders(self):
        for first in ("llama", "qwen"):
            rows = read(first)
            self.assertEqual(rows[-1]["first"], first)
            check(rows)

    def test_reject_a_changed_decision_or_trial(self):
        for row, field, value, error in (
            (12, "tokens", 32, "clipped"),
            (124, "correct", False, "wrong"),
            (126, "model", "llama", "selection"),
            (156, "color", "blue", "input"),
        ):
            rows = read("llama")
            rows[row][field] = value
            with self.assertRaisesRegex(ValueError, error):
                check(rows)
        rows = read("llama")
        rows[-1]["decision"]["calibration"]["recommendation"]["RankByReply"]["max_tokens"] = 31
        with self.assertRaisesRegex(ValueError, "pooled costs"):
            check(rows)
        rows = read("llama")
        rows[3]["reading"]["energy_nj"] += 10_000
        with self.assertRaisesRegex(ValueError, "energy"):
            check(rows)

    def test_reject_misbound_profiles_and_memory_overruns(self):
        rows = read("llama")
        decision = rows[-1]["decision"]
        decision["calibration"].update(control_id="qwen", challenger_id="llama")
        with self.assertRaisesRegex(ValueError, "profiles"):
            check(rows)
        rows = read("llama")
        rows[-1]["decision"]["requirements"]["context"] = 4096
        with self.assertRaisesRegex(ValueError, "context"):
            check(rows)
        for field in ("managed_bytes", "process_bytes"):
            rows = read("llama")
            rows[3]["peaks"][field] = 2**64 - 1
            with self.assertRaisesRegex(ValueError, "memory"):
                check(rows)

def catalog(order):
    path = ROOT / "catalog" / f"{order}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


class ReplyCatalog(unittest.TestCase):
    def test_replay_each_configuration_against_the_static_winner(self):
        for order in ("forward", "reverse"):
            rows = catalog(order)
            self.assertEqual(rows[-1]["reverse"], order == "reverse")
            check_catalog(rows)

    def test_reject_changes_to_costs_and_selection(self):
        for path, value, message in [
            (("baseline", "host", "power_saving"), True, "host state"),
            (("baseline", "completion", "estimates"), {}, "static estimates"),
            (("baseline", "candidates", 2, "kv_type"), "F16", "cache precision"),
            (("comparisons", 0, "evidence", "windows", 0, "latency"), "WithinLimit", "windows"),
            (("comparisons", 1, "review", "challenger_id"), "qwen", "verdict"),
            (("comparisons", 0, "selected"), "llama", "pair ranking"),
            (("suggested_challenger",), "llama", "catalog ranking"),
        ]:
            with self.subTest(path=path):
                rows = catalog("forward")
                item = rows[-1]["decision"]
                for key in path[:-1]:
                    item = item[key]
                item[path[-1]] = value
                with self.assertRaisesRegex(ValueError, message):
                    check_catalog(rows)

    def test_reject_invalid_rounds(self):
        rows = catalog("reverse")
        rows[185]["measurement"]["Success"]["validation_us"] = -100
        with self.assertRaisesRegex(ValueError, "time components"):
            check_catalog(rows)
        rows = catalog("forward")
        rows[2], rows[1] = rows[1], rows[2]
        with self.assertRaisesRegex(ValueError, "trial order"):
            check_catalog(rows)


class QualifiedReplies(unittest.TestCase):
    def setUp(self):
        import reply_qualification
        self.data = reply_qualification.load(ROOT / "qualification")
        self.check = reply_qualification.check

    def test_measured_veto_and_promotion(self):
        result = self.check(*self.data)
        for task, winner in (("extraction", "llama"), ("copy", "qwen")):
            self.assertEqual(result[task]["winner"], winner)
            self.assertEqual(result[task]["dispatch"]["qualified"]["correct"], 18)

    def test_repeated_dispatch(self):
        from reply_qualification import load
        root = ROOT / "qualification"
        result = self.check(*load(root, root / "repeat"))
        for task, winner in (("extraction", "llama"), ("copy", "qwen")):
            self.assertEqual(result[task]["winner"], winner)
            self.assertEqual(result[task]["dispatch"]["qualified"]["correct"], 18)

    def test_reject_removed_failure(self):
        row = next(r for r in self.data[0][0] if not r["correct"])
        row["correct"] = True
        with self.assertRaisesRegex(ValueError, "missing success"):
            self.check(*self.data)

    def test_reject_missing_holdout(self):
        self.data[2][1].pop()
        with self.assertRaisesRegex(ValueError, "library round"):
            self.check(*self.data)

    def test_reject_substituted_comparison(self):
        self.data[1][0]["decision"]["reply_qualification"]["holdout"]["review"]["challenger_id"] = "qwen-q8"
        with self.assertRaisesRegex(ValueError, "holdout comparison"):
            self.check(*self.data)

    def test_reject_changed_promotion(self):
        self.data[3][0]["decision"]["calibration_evidence"]["windows"][0]["energy"] = "WithinLimit"
        with self.assertRaisesRegex(ValueError, "promoted evidence"):
            self.check(*self.data)

    def test_reject_wrong_model_loaded(self):
        row = next(r for r in self.data[3][1:] if r["arm"] == "qualified")
        row["model"] = "llama"
        with self.assertRaisesRegex(ValueError, "wrong dispatch"):
            self.check(*self.data)
