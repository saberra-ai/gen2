import unittest
from check import Audit


class Qualification(unittest.TestCase):
    def fixture(self, duration=2):
        audit = Audit()
        for index in range(1, duration + 1):
            audit.accept(dict(cycle=index, elapsed_ms=index * 1000, cancelled=index,
                              recovered=index, refused=index, reloaded=index,
                              rss_kib=500, peak_rss_kib=600, descriptors=5, threads=4,
                              idle_mb=0, active_sessions=0, resident_models=0,
                              working_mb=0, peak_charge_mb=100, budget_mb=120))
        return audit

    def test_short_and_interrupted_runs_do_not_qualify(self):
        audit = self.fixture()
        with self.assertRaises(ValueError):
            audit.finish(True, True)
        with self.assertRaises(ValueError):
            audit.finish(False, False)
        self.assertEqual(audit.finish(True, False)["status"], "smoke")

    def test_missing_cycles_or_bad_counters_stop_the_run(self):
        for key, bad in (("cycle", 4), ("cancelled", 1), ("idle_mb", 1),
                         ("peak_charge_mb", 121), ("elapsed_ms", 400000),
                         ("working_mb", 1), ("active_sessions", 1)):
            audit = self.fixture()
            row = dict(audit.last, cycle=3, elapsed_ms=3000, cancelled=3, recovered=3,
                       refused=3, reloaded=3)
            row[key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.accept(row)

    def test_no_records(self):
        with self.assertRaises(ValueError):
            Audit().finish(True, False)

    def test_duration_boundary_and_idle_growth(self):
        for growing in (False, True):
            audit = Audit()
            row = self.fixture().last
            for index in range(1, 865):
                audit.accept(dict(row, cycle=index, cancelled=index, recovered=index,
                                  refused=index, reloaded=index, elapsed_ms=index * 300_000,
                                  descriptors=5 + (index // 12 if growing else 0)))
            if growing:
                with self.assertRaises(ValueError):
                    audit.finish(True, True)
            else:
                self.assertEqual(audit.finish(True, True)["status"], "72h_observed")

    def test_concatenation_cannot_extend_a_run(self):
        import json
        from check import check
        end = dict(self.fixture().last, teardown=True)
        with self.assertRaisesRegex(ValueError, "after teardown"):
            check([json.dumps(end), json.dumps(end)], False)
