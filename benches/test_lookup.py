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


class TestLookupReplies(unittest.TestCase):
    def test_held_replies_use_the_twenty_ms_review(self):
        for name, width, fallback, wins, under, p95 in [
            ("qwen", "Four", None, 24, [23, 24], [81276, 41627]),
            ("qwen-repeat", "Four", None, 24, [16, 24], [144312, 59608]),
            ("llama", None, "NoQualifiedWidth", 11, [0, 0], [390311, 342599]),
        ]:
            with self.subTest(name=name):
                result = lookup.replay(read(f"{name}.jsonl", ROOT.parent / "replies"))
                held = result["held"]
                self.assertEqual(result["reviews"][20_000]["preferred"], width)
                self.assertIsNone(result["reviews"][10_000]["preferred"])
                self.assertEqual((held["width"], held["fallback"]), (width, fallback))
                self.assertEqual((held["pairs"], held["planned_faster"]), (24, wins))
                self.assertEqual(held["under_100"], under)
                self.assertEqual([held[k]["completion_p95_us"] for k in ("control", "challenger")], p95)

    def test_reject_mismatched_replies_or_frozen_selection(self):
        lines = read("qwen.jsonl", ROOT.parent / "replies")
        complete, stop = lines[1]["rows"][0], lines[2]["rows"][0]
        group = next(g for g in lines if g.get("group") == 1)
        short = next(row for row in group["rows"] if row["arm"] == 2)
        ordinary, planned = lines[-24]["rows"]
        for obj, key, value in [
            (lines[0], "cap", 16),
            (complete, "outcome", "Length"),
            (complete, "text", short["text"]),
            (short, "tokens", 16),
            (short["draft"], "accepted", 12),
            (short["draft"], "proposed", 9),
            (stop, "text", stop["text"] + " the"),
            (stop, "outcome", "Stop"),
            (lines[-26]["review"], "reply_cap", 16),
            (lines[-24], "held", 1),
            (lines[-23], "rows", lines[-23]["rows"][::-1]),
            (ordinary, "selection", planned["selection"]),
            (planned, "arm", (planned["arm"] + 1) % 3),
            (planned, "text", complete["text"]),
            (planned["selection"], "reply_cap", 16),
            (planned["selection"], "two_proposals", None),
        ]:
            with self.subTest(key=key, value=value):
                original = obj[key]
                obj[key] = value
                with self.assertRaises(ValueError):
                    lookup.replay(lines)
                obj[key] = original


class TestLookupPrefixes(unittest.TestCase):
    def test_frozen_profiles_follow_actual_reuse(self):
        for name in ("qwen", "llama", "qwen-repeat"):
            records = read(name + ".jsonl", ROOT.parent / "prefixes")
            result = lookup.replay(records)
            for policy in (20, 100):
                self.assertEqual(set(result[policy]["cases"]), {"ordinary", "prepared", "withdrawn"})
            if name == "qwen":
                self.assertEqual(result[100]["widths"], ["Four", "Two"])
                for case in result[20]["cases"].values():
                    self.assertTrue(case["meets_cost_goal"])
                    self.assertTrue(case["within_delivery_limits"])
            if name == "qwen-repeat":
                self.assertEqual(result[20]["widths"], [None, "Four"])
                withdrawn = records[-2]["pairs"][2][0]
                self.assertEqual(withdrawn["fallback"], "NoQualifiedWidth")
                self.assertEqual(withdrawn["draft"]["verified"], 0)
                self.assertEqual(len(result[20]["preview_p95_ns"]), 2)
                del records[-1]["pairs"][0][0]["preview_ns"]
                with self.assertRaisesRegex(ValueError, "preview duration"):
                    lookup.replay(records)

    def test_withdrawal_must_use_the_shorter_profile(self):
        records = read("qwen.jsonl", ROOT.parent / "prefixes")
        withdrawn = records[-1]["pairs"][2][0]
        self.assertEqual(withdrawn["width"], "Four")
        withdrawn["width"] = "Two"
        withdrawn["arm"] = 1
        with self.assertRaisesRegex(ValueError, "matched width"):
            lookup.replay(records)

    def test_reject_mismatched_evidence_or_output(self):
        records = read("qwen.jsonl", ROOT.parent / "prefixes")
        result = records[-2]
        prepared, control = result["pairs"][1]
        partial, cold, edited = result["probes"]
        training = records[records.index({"prepared": True}) + 1]["rows"][0]
        for obj, key, value, reason in [
            (training, "reuse", {"WarmAppend": 13}, "retained prefix"),
            (result["reviews"][1], "preferred", "Four", "prefix reviews"),
            (prepared["selection"][1], "groups", 59, "prefix selection"),
            (partial, "reuse", prepared["reuse"], "partial prefix"),
            (cold, "fallback", None, "matched width"),
            (edited, "fallback", "Context", "matched width"),
            (prepared, "batches", [42], "prefill shape"),
            (control, "text", "different answer", "held-out copy"),
            (control, "measured", True, "submission order"),
            (prepared, "decodes", 16, "lookup work"),
        ]:
            with self.subTest(key=key):
                old, obj[key] = obj[key], value
                with self.assertRaisesRegex(ValueError, reason):
                    lookup.replay(records)
                obj[key] = old


class TestPreparedLookup(unittest.TestCase):
    captures = ROOT.parent / "message"

    def test_both_profiles_are_reviewed_independently(self):
        for model in ("qwen", "llama"):
            rows = read(model + ".jsonl", self.captures)
            self.assertIs(rows[0]["complete_message"], True)
            result = lookup.replay(rows)
            for ms in (20, 100):
                cases = result[ms]["cases"]
                for case in ("prepared", "withdrawn"):
                    costs = cases[case]["completion"]
                    for i, arm in enumerate(("control", "challenger")):
                        self.assertGreater(costs["combined_p95_us"][i], costs[arm]["completion_p95_us"])
                        self.assertGreater(costs["preparation_p95_us"][i], 0)
                self.assertNotIn("preparation_p95_us", cases["ordinary"]["completion"])

    def test_full_match_needs_the_original_native_evidence(self):
        rows = read("qwen.jsonl", self.captures)
        first = rows[rows.index({"prepared": True}) + 1]["rows"][0]
        prepared = next(r for pair in rows[-2]["completions"] for r in pair
                        if r["case"] == "prepared" and r["measured"])
        stopped = next(r for pair in rows[-2]["pairs"] for r in pair
                       if r["case"] == "prepared" and r["measured"])
        for obj, key, value, reason in [
            (first["native"]["logits_check"], "calls", 2, "live prepared scores"),
            (first, "batches", [1], "prefill shape"),
            (first["native"]["decode"], "calls", 0, "native verification work"),
            (prepared, "reuse", {"WarmAppend": 55}, "actual input"),
            (prepared, "preparation_us", 0, "preparation time"),
            (prepared["native"]["decode"], "submitted_tokens", 20, "native verification work"),
            (stopped["native"]["decode"], "submitted_tokens", 99, "native verification work"),
            (stopped["stop"], "decode_max_us", 0, "stop evidence"),
        ]:
            with self.subTest(field=key):
                old, obj[key] = obj[key], value
                with self.assertRaisesRegex(ValueError, reason):
                    lookup.replay(rows)
                obj[key] = old
        prepared["native"]["prefill"] = {"calls": 1}
        with self.assertRaisesRegex(ValueError, "live prepared scores"):
            lookup.replay(rows)


class TestLookupCancellation(unittest.TestCase):
    captures = ROOT.parent / "cancellation"

    def test_replay_both_launches(self):
        for model, pin in (("qwen", "qwen3-0.6b"), ("llama", "llama-3.2-3b-instruct")):
            for suffix in ("", "-repeat"):
                rows = read(model + suffix + ".jsonl", self.captures)
                self.assertEqual(rows[0]["model"], pin)
                self.assertIs(rows[0]["interrupt"], True)
                self.assertEqual(rows[0].get("paired_completion", False), bool(suffix))
                result = lookup.replay(rows)
                for ms in (20, 100):
                    for case, summary in result[ms]["cases"].items():
                        self.assertEqual("completion" in summary, bool(suffix))
                        for key in ("control", "challenger"):
                            arm = summary[key]
                            self.assertEqual(arm["meets_limit"], arm["release_p95_us"] < ms * 1000)
                        if suffix and result[ms]["widths"][int(case == "prepared")] is None:
                            self.assertFalse(summary["met_all_limits"])

    def test_reject_false_release_and_corrupt_rebuild(self):
        records = read("qwen.jsonl", self.captures)
        measured, control = records[-2]["pairs"][0]
        signal = measured["stop"]
        for obj, key, value, reason in [
            (measured["selection"][0], "two_proposals", "BlockLimit", "prefix selection"),
            (measured["selection"][1], "four_proposals", "NoAcceptance", "prefix selection"),
            (signal, "release_us", None, "held-out release"),
            (signal, "release_us", measured["reading"]["elapsed_us"], "held-out release"),
            (signal, "call_us", signal["terminal_us"] + 1, "stop clock"),
            (signal, "seen", "The", "interrupted text"),
            (signal, "decode_max_us", signal["native_max_us"] + 1, "native clocks"),
            (control["stop"], "delay_us", 0, "unmatched stop"),
            (measured["recovery"]["after"], "reuse", "WarmAppend", "history rebuild"),
            (control["recovery"]["control"], "text", "wrong", "history rebuild"),
        ]:
            with self.subTest(field=key):
                old, obj[key] = obj[key], value
                with self.assertRaisesRegex(ValueError, reason):
                    lookup.replay(records)
                obj[key] = old

    def test_committed_history_and_completion_belong_to_same_profile(self):
        records = read("qwen-repeat.jsonl", self.captures)
        measured = records[-2]["pairs"][0][0]
        original = measured["stop"]["committed"]
        measured["stop"]["committed"] = original + " extra"
        with self.assertRaisesRegex(ValueError, "committed partial reply"):
            lookup.replay(records)
        measured["stop"]["committed"] = original
        records[-2]["completions"][0][1]["selection"][0]["groups"] = 0
        with self.assertRaisesRegex(ValueError, "prefix selection"):
            lookup.replay(records)

    def test_completed_race_never_counts_as_cancellation(self):
        records = read("qwen.jsonl", self.captures)
        baseline = lookup.replay(records)[100]
        pairs = records[-1]["pairs"]
        race = deepcopy(pairs[4])
        control = next(r for r in race if not r["measured"])
        control.update(tokens=16, events=16, decodes=16,
                       text="The old bridge crosses the river north of the castle. At noon we left.")
        control["stop"]["cancelled"] = False
        for pair in pairs[4:]:
            for row in pair:
                row["id"] += 4
        pairs.insert(4, race)
        for release in (None, 1):
            control["stop"]["release_us"] = release
            result = lookup.replay(records)[100]
            self.assertEqual(result["completion_races"], 1)
            self.assertEqual(result["cases"], baseline["cases"])

    def test_fast_completion_cannot_override_the_held_out_release_limit(self):
        records = read("qwen-repeat.jsonl", self.captures)
        for pair in records[-2]["pairs"][1::3][:2]:
            row = next(r for r in pair if r["measured"])
            row["reading"]["elapsed_us"] += 20_000
            row["stop"]["release_us"] = 20_000
        prepared = lookup.replay(records)[20]["cases"]["prepared"]
        self.assertTrue(prepared["completion"]["meets_cost_goal"])
        self.assertTrue(prepared["completion"]["within_delivery_limits"])
        self.assertEqual(prepared["challenger"]["release_p95_us"], 20_000)
        self.assertFalse(prepared["met_all_limits"])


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


class TestLiveBlockBudget(unittest.TestCase):
    def capture(self, family):
        lines = read("qwen.jsonl", ROOT.parent / family)
        lines[0]["live_block_budget"] = True

        def guard(row, limit, width):
            row["lookup_block_budget_us"] = limit
            if width:
                row["draft"]["lookup"] = dict(overruns=0, proposal_limit=width)

        if family == "replies":
            for pair in lines[-24:]:
                for row in pair["rows"]:
                    guard(row, 20_000 if row["selection"] else None, row["arm"] * 2)
        elif family == "retained":
            for record in lines[-2:]:
                for row in record["checks"]:
                    source = lines[1]["rows"][2 if row["case"] == "matched" else 0]
                    row.update(draft=deepcopy(source["draft"]), decodes=source["decodes"],
                               completion_us=source["completion_us"])
                    guard(row, record["ms"] * 1000, source["arm"] * 2)
        else:
            for record in lines[-2:]:
                for group in [record["probes"], *record["pairs"], *record.get("completions", [])]:
                    for row in group:
                        guard(row, record["ms"] * 1000 if row["measured"] else None, row["arm"] * 2)
        return lines

    def test_only_executed_calibrated_blocks_have_feedback(self):
        lines = self.capture("replies")
        control, planned = lines[-24]["rows"]
        work = planned["draft"]
        work.update(max_block_us=20_000, verification_us=26_000)
        lookup.replay(lines)
        for obj, key, value in [
            (lines[0], "live_block_budget", False),
            (control, "lookup_block_budget_us", 20_000),
            (planned, "lookup_block_budget_us", None),
            (planned, "lookup_block_budget_us", 10_000),
            (work["lookup"], "proposal_limit", 2),
            (work["lookup"], "overruns", False),
            (work, "max_block_us", 20_001),
            (work, "lookup", dict(overruns=1, proposal_limit=0)),
        ]:
            with self.subTest(key=key):
                old, obj[key] = obj[key], value
                with self.assertRaises(ValueError):
                    lookup.replay(lines)
                obj[key] = old
        lines[1]["rows"][2]["draft"]["lookup"] = work.pop("lookup")
        with self.assertRaisesRegex(ValueError, "unexpected lookup feedback"):
            lookup.replay(lines)
        del lines[1]["rows"][2]["draft"]["lookup"]
        with self.assertRaisesRegex(ValueError, "lookup feedback"):
            lookup.replay(lines)

    def test_short_reply_finishes_with_ordinary_decodes_after_overrun(self):
        lines = self.capture("replies")
        short = lines[-23]["rows"][0]
        short["decodes"] = 5
        work = short["draft"]
        work.update(blocks=2, proposed=8, verified=8, accepted=8, verification_us=26_000,
                    max_block_us=20_001, lookup=dict(overruns=1, proposal_limit=0))
        self.assertFalse(lookup.replay(lines)["held"]["within_delivery_limits"])
        for obj, key, value in [
            (short, "decodes", 4), (work, "blocks", 3), (work, "accepted", 7),
            (work["lookup"], "proposal_limit", 2), (work["lookup"], "overruns", 2),
            (work, "max_block_us", 20_000),
        ]:
            with self.subTest(key=key):
                old, obj[key] = obj[key], value
                with self.assertRaises(ValueError):
                    lookup.replay(lines)
                obj[key] = old
        work["lookup"] = dict(overruns=0, proposal_limit=4)
        work["max_block_us"] = 19_999
        with self.assertRaisesRegex(ValueError, "lookup work"):
            lookup.replay(lines)

    def test_retained_fallback_has_a_budget_but_no_block(self):
        lines = self.capture("retained")
        matched, prepared = lines[-2]["checks"][:2]
        matched.update(decodes=12, accepted=4)
        matched["draft"].update(blocks=1, proposed=4, verified=4, accepted=4, proposal_us=0,
                                verification_us=20_001, max_block_us=20_001,
                                lookup=dict(overruns=1, proposal_limit=0))
        lookup.replay(lines)
        matched["accepted"] = 12
        with self.assertRaisesRegex(ValueError, "held-out lookup work"):
            lookup.replay(lines)
        matched["accepted"] = 4
        prepared["draft"]["verification_us"] = 1
        with self.assertRaisesRegex(ValueError, "block timing"):
            lookup.replay(lines)
        prepared["draft"]["verification_us"] = 0
        prepared["draft"]["lookup"] = dict(overruns=0, proposal_limit=4)
        with self.assertRaisesRegex(ValueError, "unexpected lookup feedback"):
            lookup.replay(lines)

    def test_prepared_width_and_budget_follow_the_review(self):
        lines = self.capture("prefixes")
        prepared = lines[-2]["pairs"][1][0]
        prepared["decodes"] = 14
        prepared["draft"].update(blocks=1, proposed=2, verified=2, accepted=2, proposal_us=0,
                                 verification_us=20_001, max_block_us=20_001,
                                 lookup=dict(overruns=1, proposal_limit=0))
        self.assertFalse(lookup.replay(lines)[20]["cases"]["prepared"]["within_delivery_limits"])
        lines[-1]["pairs"][2][0]["lookup_block_budget_us"] = 20_000
        with self.assertRaisesRegex(ValueError, "lookup block budget"):
            lookup.replay(lines)

    def test_interrupted_message_cannot_start_another_block_after_overrun(self):
        lines = self.capture("message")
        stopped = lines[-2]["pairs"][1][0]
        stopped["draft"].update(proposal_us=0, verification_us=20_001, max_block_us=20_001,
                                lookup=dict(overruns=1, proposal_limit=0))
        with self.assertRaisesRegex(ValueError, "verification after overrun"):
            lookup.replay(lines)
        stopped.update(decodes=5, events=8, tokens=8, text="The old bridge crosses the river north of")
        stopped["stop"]["committed"] = stopped["text"]
        stopped["native"]["draft"]["calls"] = 1
        stopped["native"]["decode"].update(calls=5, submitted_tokens=9)
        self.assertFalse(lookup.replay(lines)[20]["cases"]["prepared"]["met_all_limits"])
