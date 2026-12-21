import json
from pathlib import Path
import unittest

from reply_qualification import check as qualify, load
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
        self.data = load(ROOT / "qualification")
        self.check = qualify

    def test_measured_veto_and_promotion(self):
        result = self.check(*self.data)
        for task, winner in (("extraction", "llama"), ("copy", "qwen")):
            self.assertEqual(result[task]["winner"], winner)
            self.assertEqual(result[task]["dispatch"]["qualified"]["correct"], 18)

    def test_repeated_dispatch(self):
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


class JointDeadlines(unittest.TestCase):
    def setUp(self):
        root = ROOT / "qualification"
        self.data = load(root, root / "deadlines")
        self.extraction = self.data[1][0]["decision"]
        self.copy = self.data[3][0]["decision"]

    def test_joint_policy_is_explicit_and_exact(self):
        result = qualify(*self.data, joint=True)
        for task, winner in (("extraction", "llama"), ("copy", "qwen")):
            self.assertEqual(result[task]["winner"], winner)
            self.assertEqual(result[task]["dispatch"]["qualified"]["correct"], 18)
        with self.assertRaisesRegex(ValueError, "ranking policy"):
            qualify(*self.data)
        self.extraction["requirements"]["first_visible_target"]["nanos"] += 1
        with self.assertRaisesRegex(ValueError, "ranking policy"):
            qualify(*self.data, joint=True)

    def test_repeat_preserves_both_routing_decisions(self):
        root = ROOT / "qualification"
        repeated = qualify(*load(root, root / "deadlines/repeat"), joint=True)
        original = qualify(*self.data, joint=True)
        for task in ("copy", "extraction"):
            self.assertEqual(repeated[task]["winner"], original[task]["winner"])
            for run in (original, repeated):
                arms = run[task]["dispatch"]
                self.assertEqual(arms["qualified"]["correct"], 18)
                self.assertEqual(arms["suggested"]["correct"], 18 if task == "copy" else 0)
                self.assertEqual(sum(r["both"] for r in arms.values()), 0)

    def test_new_collection_keeps_its_own_holdout(self):
        root = ROOT / "qualification"
        directory = root / "deadlines/refresh"
        result = qualify(*load(directory, training=root), joint=True)
        self.assertEqual(result["suggestion"], "qwen")
        self.assertEqual(result["extraction"]["winner"], "llama")
        self.assertEqual(result["copy"]["winner"], "qwen")
        for window in result["copy"]["deadline_windows"]:
            self.assertEqual(window["challenger"], dict(first_visible=30, completion=0, both=0))
        arm = result["copy"]["dispatch"]["qualified"]
        self.assertEqual((arm["correct"], arm["first_visible"], arm["both"]), (18, 16, 0))
        with self.assertRaisesRegex(ValueError, "holdout comparison"):
            qualify(*load(root, directory), joint=True)

    def test_reject_changed_training_and_holdout_counts(self):
        gate = self.extraction["reply_qualification"]
        training = gate["comparisons"][1]["deadline_windows"]
        holdout = self.copy["reply_qualification"]["holdout"]["deadline_windows"]
        for counts, field, error in (
            (training[1]["challenger"], "both", "training deadline"),
            (training[0]["control"], "completion", "training deadline"),
            (holdout[1]["challenger"], "first_visible", "holdout comparison"),
        ):
            counts[field] += 1
            with self.assertRaisesRegex(ValueError, error):
                qualify(*self.data, joint=True)
            counts[field] -= 1
        gate["holdout"]["deadline_windows"] = holdout
        with self.assertRaisesRegex(ValueError, "holdout comparison"):
            qualify(*self.data, joint=True)

    def test_one_control_hit_vetoes_the_projected_winner(self):
        # Move a non-tail turn to both exact limits, preserving all p95s.
        training = self.extraction["reply_qualification"]["comparisons"]
        holdout = self.copy["reply_qualification"]["holdout"]
        for window, pairs, error in ((self.data[2][0], [holdout], "outcome"),
                                     (self.data[0][0], training, "catalog ranking")):
            row = next(r for r in window if r["round"] == 1
                       and r["model"] == "llama" and not r.get("holdout"))
            row["measurement"]["Success"].update(setup_us=500, queue_us=500, first_visible_us=79_000,
                                                  remaining_decode_us=19_999, validation_us=1)
            for pair in pairs:
                pair["deadline_windows"][0]["control"] = dict(first_visible=1, completion=1, both=1)
            with self.assertRaisesRegex(ValueError, error):
                qualify(*self.data, joint=True)

    def test_separate_hits_do_not_count_as_both(self):
        rows = [r["measurement"]["Success"] for r in self.data[2][0]
                if r["model"] == "llama" and r["round"] in (1, 2)]
        for i, sample in enumerate(rows):
            sample.update(setup_us=500, queue_us=500, first_visible_us=79_000+i,
                          remaining_decode_us=20_000-i, validation_us=1-i)
        holdout = self.copy["reply_qualification"]["holdout"]
        holdout["deadline_windows"][0]["control"] = dict(first_visible=1, completion=1, both=0)
        qualify(*self.data, joint=True)

    def test_dispatch_counts_correct_replies_with_setup(self):
        rows = [r for r in self.data[1][1:] if r["arm"] == "static"]
        for row in rows:
            row.update(setup_us=1, first_us=79_999, completion_us=99_999)
        rows[1]["first_us"] += 1
        rows[2]["completion_us"] += 1
        rows[3]["correct"] = False
        result = qualify(*self.data, joint=True)
        self.assertEqual(result["extraction"]["dispatch"]["static"]["both"], 15)
        rows[4]["first_us"] = 0
        with self.assertRaisesRegex(ValueError, "dispatch timing"):
            qualify(*self.data, joint=True)


class MetalJointDeadlines(unittest.TestCase):
    root = ROOT / "qualification/deadlines/metal"

    def test_each_policy_and_dispatch_launch(self):
        for policy in ("Responsive", "FirstText"):
            directory = self.root / policy.lower()
            for launch in (directory, directory / "repeat"):
                with self.subTest(launch=launch):
                    data = load(directory, launch)
                    result = qualify(*data, joint=True, metal=policy)
                    self.assertEqual(result["policy"], policy)
                    self.assertEqual(result["offload"]["device"], "Apple M4 Pro")
                    self.assertIn(result["suggestion"], ("qwen", "qwen-q8"))
                    self.assertEqual(result["extraction"]["winner"], "llama")
                    self.assertEqual(result["copy"]["winner"], result["suggestion"])
                    for task, rows in (("extraction", data[1]), ("copy", data[3])):
                        for arm, summary in result[task]["dispatch"].items():
                            turns = [r for r in rows[1:] if r["round"] and r["arm"] == arm]
                            self.assertEqual(sum(summary["prefill_calls"].values()), 18)
                            self.assertEqual(summary["first_p95_us"],
                                             max(r["setup_us"] + r["first_us"] for r in turns))
                            self.assertEqual(summary["completion_p95_us"],
                                             max(r["setup_us"] + r["completion_us"] for r in turns))
                            self.assertEqual(summary["both"], sum(
                                r["correct"] and r["setup_us"] + r["first_us"] <= 80_000
                                and r["setup_us"] + r["completion_us"] <= 100_000 for r in turns))

    def test_cpu_and_metal_cannot_be_interchanged(self):
        root = ROOT / "qualification"
        cpu = load(root, root / "deadlines")
        metal = load(self.root / "responsive")
        for data, options in (
            (cpu, dict(joint=True, metal="Responsive")),
            (metal, dict(joint=True)),
            (metal, dict(metal="Responsive")),
            (metal, dict(joint=True, metal="FirstText")),
            (metal, dict(joint=True, metal="Other")),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                qualify(*data, **options)
        cpu[0][0][0] = metal[0][0][0]
        with self.assertRaisesRegex(ValueError, "CPU capture"):
            qualify(*cpu, joint=True)

    def test_reject_mixed_placement_policy_and_invalid_counters(self):
        data = load(self.root / "firsttext")
        windows, extraction, library, copies = data
        failure = next(r for r in windows[1] if r["round"] and not r["correct"])
        review = extraction[0]["decision"]["reply_qualification"]
        copy = copies[0]["decision"]["reply_qualification"]
        for obj, field, value, error in (
            (extraction[0]["decision"]["requirements"], "gpu_layers", 0, "GPU layers"),
            (extraction[0]["decision"]["candidates"][2], "gpu_layers", 28, "GPU layers"),
            (copies[0]["decision"]["candidates"][1], "gpu_layers", 0, "GPU layers"),
            (windows[0][0]["offload"], "backend", "CPU", "placement"),
            (failure["offload"], "layers", 28, "placement"),
            (library[0][-1]["offload"], "total", 30, "placement"),
            (extraction[1]["offload"], "device", "Other", "placement"),
            (copies[-1], "policy", "Responsive", "prefill policy"),
            (failure, "prompt_tokens", 0, "prefill counters"),
            (library[1][0], "prefill_calls", True, "prefill counters"),
            (copies[1], "prefill_calls", copies[1]["prompt_tokens"] + 1, "prefill counters"),
            (failure, "correct", True, "missing success"),
            (review, "suggested_challenger", "llama", "catalog ranking"),
            (review["comparisons"][0], "deadline_windows", [], "training deadline"),
            (copy["holdout"], "deadline_windows", [], "holdout comparison"),
            (copy, "outcome", "HoldoutRejected", "outcome"),
            (extraction[-1], "first_us", 0, "dispatch timing"),
            (copies[-1], "completion_us", 0, "dispatch timing"),
        ):
            with self.subTest(field=field, value=value):
                original = obj[field]
                obj[field] = value
                try:
                    with self.assertRaisesRegex(ValueError, error):
                        qualify(*data, joint=True, metal="FirstText")
                finally:
                    obj[field] = original
        del windows[1][-1]["prefill_calls"]
        with self.assertRaisesRegex(ValueError, "prefill counters"):
            qualify(*data, joint=True, metal="FirstText")
