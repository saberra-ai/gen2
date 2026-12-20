import copy
import unittest

from gen2.qualification import reviewed_catalog


TASK = "87bf35dc-3988-44d6-ae90-e6bf4668fe4c"
CASES = ("login", "refund", "parcel", "payment", "tracking")
PASSED = dict.fromkeys(CASES, True)


def report():
    admission = {"decision": "Eligible", "snapshot": {"memory": {"context_tokens": 2048}}}
    candidate = dict(id="local", verified_sha256="a" * 64, quality=91, gpu_layers=0,
                     reasons=[], speculation="Off", kv_type=None, admission=admission)
    plan = dict(version=1, selected="local", candidates=[candidate],
                requirements=dict(task={"Workload": TASK}, context=2048, min_quality=80, gpu_layers=0))
    return dict(id=1, attempts=[dict(attempt=1, status="Loaded", explanation=plan)],
                commits=[dict(attempt=1, admission=copy.deepcopy(admission))])


class Qualification(unittest.TestCase):
    def export(self, *checks):
        return reviewed_catalog(TASK, "installed.gguf", cases=CASES, checks=checks)

    def test_preserves_ranking_score_at_the_exact_floor(self):
        original = report()
        result = self.export((original, dict(PASSED, tracking=False)), (report(), PASSED))
        expected = dict(workload_id=TASK, quality_by_context=[dict(context=2048, score=91)])
        self.assertEqual(result, dict(workload_id=TASK, min_quality=80, gpu_layers=0, models=[
            dict(id="local", path="installed.gguf", sha256="a" * 64, workloads=[expected])]))
        self.assertEqual(original, report())

    def test_every_arm_needs_all_held_out_cases_and_must_pass(self):
        with self.assertRaises(ValueError):
            self.export()
        for bad in ({}, dict(PASSED, extra=True), dict(PASSED, login=1),
                    dict(PASSED, login=False, refund=False)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.export((report(), PASSED), (report(), bad))
        with self.assertRaises(ValueError):
            reviewed_catalog(TASK, "x", cases=CASES + ("login",), checks=[(report(), PASSED)])

    def test_mismatched_or_unsupported_load_cannot_export(self):
        for change in (dict(quality=100), dict(quality=70), dict(quality=True),
                       dict(id="other"), dict(verified_sha256="b" * 64),
                       dict(verified_sha256=None), dict(gpu_layers=4),
                       dict(speculation="DFlash2"), dict(kv_type="Q8"), dict(reasons=["MemoryLimit"])):
            other = report()
            other["attempts"][0]["explanation"]["candidates"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.export((report(), PASSED), (other, PASSED))

    def test_incomplete_or_conflicting_execution_evidence(self):
        for change in (dict(task="Assistant"), dict(task={"Workload": "wrong"}),
                       dict(min_quality=None), dict(context=4096), dict(backend="llama"),
                       dict(first_visible_target={"secs": 1}), dict(power="LowPower")):
            run = report()
            run["attempts"][0]["explanation"]["requirements"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.export((run, PASSED))
        for field, value in (("commits", []), ("attempts", []), ("failure_code", "resource_limit")):
            with self.assertRaises(ValueError):
                self.export((dict(report(), **{field: value}), PASSED))
        changed = report()
        changed["commits"][0]["admission"]["snapshot"]["memory"]["context_tokens"] = 1024
        with self.assertRaises(ValueError):
            self.export((changed, PASSED))
        for key in ("attempts", "commits"):
            changed = report()
            changed[key] *= 2
            with self.assertRaises(ValueError):
                self.export((changed, PASSED))
        changed = report()
        changed["commits"][0]["attempt"] = 2
        with self.assertRaises(ValueError):
            self.export((changed, PASSED))

    def timed(self):
        run = report()
        plan = run["attempts"][0]["explanation"]
        commit = run["commits"][0]
        model = plan["candidates"][0]
        model["resident"] = False
        for item in (model, commit):
            item["admission"]["snapshot"]["already_resident"] = False
        model["costs"] = dict(first_visible=dict(secs=1, nanos=123_000),
                              per_token=dict(secs=0, nanos=4_000_000), energy_microjoules=7)
        plan["requirements"].update(expected_output_tokens=10,
                                    first_visible_target=dict(secs=1, nanos=70_000_000))
        commit["completion"] = dict(target=dict(secs=1, nanos=150_000_000), estimates={})
        return run

    def test_only_selected_window_retains_cold_costs(self):
        run = self.timed()
        plan = run["attempts"][0]["explanation"]
        plan["candidates"].insert(0, dict(id="other", costs=None))
        result = self.export((run, PASSED), (self.timed(), PASSED))
        costs = dict(first_visible_us=1_000_123, per_token_us=4000, energy_microjoules=7)
        row = dict(context=2048, score=91, cold_costs=costs)
        approval = dict(workload_id=TASK, quality_by_context=[row])
        self.assertEqual(result, dict(workload_id=TASK, min_quality=80, gpu_layers=0,
                                      expected_output_tokens=10, first_visible_target_ms=1070,
                                      completion_target_ms=1150, models=[
            dict(id="local", path="installed.gguf", sha256="a" * 64, workloads=[approval])]))
        plan["candidates"][1]["costs"]["energy_microjoules"] = None
        costs.pop("energy_microjoules")
        self.assertEqual(self.export((run, PASSED))["models"][0]["workloads"], [approval])

    def test_checks_must_agree_on_each_timing_input(self):
        for field in ("first_visible", "per_token", "energy_microjoules",
                      "expected_output_tokens", "first_visible_target", "target"):
            run = self.timed()
            plan = run["attempts"][0]["explanation"]
            for source in (plan["requirements"], plan["candidates"][0]["costs"],
                           run["commits"][0]["completion"]):
                if field in source:
                    if isinstance(source[field], dict):
                        source[field]["secs"] += 1
                    else:
                        source[field] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.export((self.timed(), PASSED), (run, PASSED))

    def test_rejects_warm_or_calibrated_costs(self):
        for field in ("resident", "preview", "commit", "calibration"):
            run = self.timed()
            plan = run["attempts"][0]["explanation"]
            model = plan["candidates"][0]
            if field == "resident":
                model["resident"] = True
            elif field == "calibration":
                plan["calibration"] = {}
            else:
                item = model if field == "preview" else run["commits"][0]
                item["admission"]["snapshot"]["already_resident"] = True
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.export((run, PASSED))

    def test_timing_inputs_must_be_exact_and_in_range(self):
        for field, value in (("expected_output_tokens", 2**32), ("expected_output_tokens", True),
                             ("energy_microjoules", -1), ("energy_microjoules", 2**64),
                             ("first_visible", dict(secs=0, nanos=1001)),
                             ("first_visible", dict(secs=2**64, nanos=0)),
                             ("per_token", dict(secs=0, nanos=10**9)),
                             ("per_token", dict(secs=False, nanos=0)),
                             ("first_visible_target", dict(secs=0, nanos=1000)),
                             ("target", dict(secs=0, nanos=-1)), ("target", None)):
            run = self.timed()
            plan = run["attempts"][0]["explanation"]
            for source in (plan["requirements"], plan["candidates"][0]["costs"],
                           run["commits"][0]["completion"]):
                if field in source:
                    source[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.export((run, PASSED))
