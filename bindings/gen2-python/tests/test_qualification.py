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
