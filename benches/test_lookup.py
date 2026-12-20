from copy import deepcopy
import json
from pathlib import Path
import unittest

import lookup


ROOT = Path(__file__).parent / "results/embedded/lookup/matrix"


def read(name, root=ROOT):
    return [json.loads(row) for row in (root / name).read_text().splitlines()]


class TestLookup(unittest.TestCase):
    def test_recorded_reviews_match_both_windows(self):
        for label, model in (("qwen", "qwen3-0.6b"), ("llama", "llama-3.2-3b-instruct")):
            choices = set()
            for series, offset in (("capture", 0), ("repeat", 3)):
                with self.subTest(model=model, series=series):
                    rows = read(f"{label}-{series}.jsonl")
                    self.assertEqual((rows[0]["model"], rows[0]["offset"]), (model, offset))
                    result = lookup.replay(rows)
                    self.assertEqual(result["blue"]["frozen"], result["apple"]["preferred"])
                    choices.add(result["apple"]["preferred"])
            for series, offset in (("transfer", 1), ("confirm", 4)):
                with self.subTest(model=model, series=series):
                    rows = read(f"{label}-{series}.jsonl")
                    self.assertEqual((rows[0]["model"], rows[0]["offset"]), (model, offset))
                    result = lookup.replay(rows)
                    for case in ("copy", "edit"):
                        self.assertEqual({result[case]["frozen"]}, choices)

    def test_transfer_does_not_refit_the_prior_choice_on_the_copy(self):
        lines = read("llama-transfer.jsonl")
        lines[122]["frozen"] = "Two"
        with self.assertRaisesRegex(ValueError, "freeze"):
            lookup.replay(lines)

    def test_invalid_trials_do_not_replay(self):
        lines = read("qwen-capture.jsonl")
        with self.assertRaisesRegex(ValueError, "complete series"):
            lookup.replay(lines[:-1])
        row = lines[1]["rows"][0]
        for obj, key, value, reason in [
            (lines[0], "sha256", "0" * 64, "model"),
            (row, "id", 6, "request order"),
            (row, "arm", 2, "arm order"),
            (row, "managed_mb", 4097, "managed budget"),
            (row["reading"], "energy_nj", 0, "energy"),
            (row["draft"], "accepted", 1, "lookup work"),
            (lines[17]["rows"][1], "batches", [1], "prefill shape"),
            (lines[62]["rows"][2], "completion_us", 0, "completion clock"),
            (lines[61]["review"]["comparisons"][0], "longest_block_us", 0, "review"),
            (lines[122], "frozen", "invalid", "freeze"),
        ]:
            with self.subTest(reason=reason):
                original = obj[key]
                obj[key] = value
                with self.assertRaisesRegex(ValueError, reason):
                    lookup.replay(lines)
                obj[key] = original


DELIVERY = ROOT.parent / "delivery"


def delivery(name):
    return read(name, DELIVERY)


class TestDelivery(unittest.TestCase):
    def test_interrupted_decode_can_lose_terminal_usage_but_keeps_visible_events(self):
        lines = delivery("qwen-initial.jsonl")
        row = lines[2]["rows"][0]
        row["tokens"] = None
        lookup.replay(lines)
        row["tokens"] = row["text_events"] + 1
        with self.assertRaisesRegex(ValueError, "cancelled lookup work"):
            lookup.replay(lines)
        row["tokens"] = row["text_events"] = None
        with self.assertRaisesRegex(ValueError, "cancelled lookup work"):
            lookup.replay(lines)

    def test_seeded_delivery_reviews_on_both_pins(self):
        for series, offset, seed in (("initial", 0, 9801), ("repeat", 3, 9802)):
            triggers = []
            for label, model in (("qwen", "qwen3-0.6b"), ("llama", "llama-3.2-3b-instruct")):
                with self.subTest(model=model, series=series):
                    rows = delivery(f"{label}-{series}.jsonl")
                    meta = rows[0]
                    self.assertEqual((meta["model"], meta["offset"], meta["seed"]),
                                     (model, offset, seed))
                    lookup.replay(rows)
                    triggers.append([(g["after"], g["offset_us"]) for g in rows if g.get("matched")])
            self.assertEqual(triggers[0], triggers[1])

    def test_cancel_with_verified_tokens_awaiting_delivery(self):
        lines = delivery("qwen-initial.jsonl")
        group = lines[2]
        group["after"] = 4
        stop = group["rows"][0]
        stop.update(decodes=2, tokens=4, text_events=4)
        lookup.replay(lines)
        stop["decodes"] = 3
        with self.assertRaisesRegex(ValueError, "cancelled lookup work"):
            lookup.replay(lines)

    def test_invalid_delivery(self):
        lines = delivery("qwen-initial.jsonl")
        group = lines[2]
        stop = group["rows"][0]
        for obj, key, value, reason in [
            (group, "attempt", 2, "attempt"),
            (group, "after", 3, "attempt"),
            (group, "matched", False, "match"),
            (stop, "arm", 0, "arm order"),
            (stop, "pause_us", group["offset_us"] - 1, "clock"),
            (stop, "cancel_us", stop["terminal_us"] + 1, "clock"),
            (stop, "release_us", None, "clock"),
            (stop, "release_us", stop["reading"]["elapsed_us"], "clock"),
            (stop, "release_us", 1.5, "clock"),
            (stop, "accepted", 0, "counters"),
            (lines[-1]["review"], "preferred", "Four", "review"),
            (lines[-2]["review"]["delivery"], "release_p95_us", [], "review"),
        ]:
            with self.subTest(key=key, value=value):
                original = obj[key]
                obj[key] = value
                with self.assertRaisesRegex(ValueError, reason):
                    lookup.replay(lines)
                obj[key] = original

    def test_retry_keeps_trigger_and_excludes_race(self):
        lines = delivery("qwen-initial.jsonl")
        race = deepcopy(lines[2])
        race["matched"] = False
        full = lines[1]["rows"][2]
        race["rows"][0].update(full, id=7, cancelled=False, release_us=None,
                               accepted=full["draft"]["accepted"],
                               max_block_us=full["draft"]["max_block_us"])
        for group in lines[2:-2]:
            if "attempt" in group:
                group["attempt"] += 1
            for row in group["rows"]:
                row["id"] += 3
        lines.insert(2, race)
        self.assertEqual(lookup.replay(lines)["attempts"], 61)
        race["offset_us"] -= 1
        with self.assertRaisesRegex(ValueError, "attempt"):
            lookup.replay(lines)

    def test_gap_inclusive_release_strict_in_either_window(self):
        lines = delivery("qwen-initial.jsonl")
        arms = [[row for group in lines if "group" in group and "attempt" not in group
                 for row in group["rows"] if row["arm"] == arm] for arm in range(3)]
        for i in range(2):
            gaps = [[10_000] * 3 for _ in range(2)]
            releases = [[19_999] * 3 for _ in range(2)]
            releases[i][2] += 1
            review = lookup.delivery_review(arms, gaps, releases, 10_000)
            self.assertEqual(review["preferred"], "Two")
            self.assertEqual(review["comparisons"][1]["decision"], "CancellationLimit")
            gaps[i][1] += 1
            self.assertIsNone(lookup.delivery_review(arms, gaps, releases, 10_000)["preferred"])


class TestRetainedLookup(unittest.TestCase):
    def test_cold_start_cannot_substitute_for_a_prepared_prefix(self):
        rows = read("llama.jsonl", ROOT.parent / "retained")
        _, prepared, cold, _ = rows[-1]["checks"]
        prepared["reuse"], cold["reuse"] = cold["reuse"], prepared["reuse"]
        with self.assertRaisesRegex(ValueError, "held-out prefill"):
            lookup.replay(rows)

    def test_same_interruption_schedule_and_both_profiles(self):
        triggers = []
        for name in ("qwen", "llama", "llama-repeat", "qwen-repeat"):
            rows = read(f"{name}.jsonl", ROOT.parent / "retained")
            result = lookup.replay(rows)
            self.assertEqual(set(result["reviews"]), {20, 100})
            triggers.append([g["stop"] for g in rows[1:-2] if g["stop"] and g["attempt"] == 0])
        for schedule in triggers[1:]:
            self.assertEqual(triggers[0], schedule)

    def test_qualified_width_requires_reuse_and_correct_output(self):
        rows = read("qwen.jsonl", ROOT.parent / "retained")
        complete = rows[1]["rows"][0]
        partial = rows[2]["rows"][0]
        decision = rows[-2]
        for obj, key, replacement, message in [
            (complete, "reuse", "Cold", "retained prefix"),
            (partial, "batches", [41], "prefill shape"),
            (partial, "text", "wrong", "partial copy"),
            (partial, "release_us", None, "release clock"),
            (complete, "text", "wrong", "complete copy"),
            (decision["review"], "preferred", None, "review"),
            (decision["checks"][1], "accepted", 4, "held-out lookup work"),
            (decision["checks"][2], "fallback", None, "held-out lookup work"),
            (decision["checks"][3], "batches", [42], "held-out prefill"),
        ]:
            with self.subTest(message=message):
                old = obj[key]
                obj[key] = replacement
                with self.assertRaisesRegex(ValueError, message):
                    lookup.replay(rows)
                obj[key] = old
