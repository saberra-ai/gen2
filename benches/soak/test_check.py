import json
import unittest
from check import check, PERSISTENT, TRANSIENT, RELEASE_MS, MAX_GAP_MS


def checkpoint(i, *, final=False, audited=True):
    row = dict(rss_kib=500, peak_rss_kib=600, descriptors=5, threads=4)
    if i == 0:
        row.update(baseline=True)
    elif final:
        row.update(teardown=True)
    else:
        row.update(cycle=i, elapsed_ms=i * MAX_GAP_MS, cancelled=i, recovered=i,
                   refused=i, reloaded=i, idle_mb=0, active_sessions=0,
                   resident_models=0, working_mb=0, peak_charge_mb=100, budget_mb=120)
    if audited:
        counts = {key: dict(created=1 if i == 0 else 2, released=1 + int(final)) for key in PERSISTENT}
        counts.update({key: dict(created=i + 1, released=i + 1) for key in TRANSIENT})
        row.update(run_id="abc", owners=counts, kv_bytes=0)
    return row


def run(rows, release=False):
    return check(map(json.dumps, rows), release)


class Qualification(unittest.TestCase):
    def fixture(self, audited=True):
        rows = [checkpoint(1, audited=audited), checkpoint(2, audited=audited),
                checkpoint(2, audited=audited, final=True)]
        return [checkpoint(0)] + rows if audited else rows

    def test_analysis_checks_cannot_stop_or_switch_mid_run(self):
        rows = self.fixture()
        rows[1]["analyzed"] = 3
        rows[2]["analyzed"] = 6
        self.assertEqual(run(rows)["analyzed"], 6)
        for bad in (False, 0, 3, 5, 6.0, None):
            rows[2]["analyzed"] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run(rows)
        del rows[2]["analyzed"]
        with self.assertRaises(ValueError):
            run(rows)
        del rows[1]["analyzed"]
        self.assertEqual(run(rows)["analyzed"], 0)
        rows[2]["analyzed"] = 6
        with self.assertRaises(ValueError):
            run(rows)

    def test_pressure_cycles_require_trim_and_next_readmission(self):
        rows = self.fixture()
        rows[1].update(pressure_trims=1, cache_resumes=0, kv_before_trim=4096)
        rows[2].update(pressure_trims=2, cache_resumes=1, kv_before_trim=8192)
        self.assertEqual(run(rows)["pressure_trims"], 2)
        self.assertEqual(run(rows)["cache_resumes"], 1)
        for key, value in (("pressure_trims", 1), ("pressure_trims", 2.0),
                           ("kv_before_trim", 0), ("kv_before_trim", True), ("kv_before_trim", 129 << 20),
                           ("cache_resumes", 0), ("cache_resumes", True), ("cache_resumes", 2)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                run([*rows[:2], dict(rows[2], **{key: value}), rows[3]])
        for field in ("pressure_trims", "cache_resumes", "kv_before_trim", "kv_bytes"):
            first = rows[1].copy()
            del first[field]
            with self.subTest(missing=field), self.assertRaises(ValueError):
                run([rows[0], first, *rows[2:]])
        old = self.fixture()
        self.assertEqual(run(old)["cache_resumes"], 0)
        with self.assertRaises(ValueError):
            run([*old[:2], *rows[2:]])
        with self.assertRaises(ValueError):
            run([*rows[:2], *old[2:]])

    def test_short_and_interrupted_runs_do_not_qualify(self):
        for audited in (False, True):
            rows = self.fixture(audited)
            with self.assertRaises(ValueError):
                run(rows, True)
            with self.assertRaises(ValueError):
                run(rows[:-1])
            self.assertEqual(run(rows)["status"], "smoke")
            self.assertIs(run(rows)["owners_checked"], audited)

    def test_rss_summary_distinguishes_idle_samples_and_teardown(self):
        rows = self.fixture()
        rows[0].update(rss_kib=550, peak_rss_kib=900)
        rows[1]["rss_kib"] = 510
        rows[2]["rss_kib"] = 505
        result = run(rows)
        self.assertEqual(result["idle_min_rss_kib"], 505)
        self.assertEqual(result["idle_max_rss_kib"], 510)
        self.assertEqual(result["teardown_rss_delta_kib"], -50)
        self.assertEqual(result["peak_rss_kib"], 900)
        rows[-1].update(rss_kib=600, peak_rss_kib=950)
        self.assertEqual(run(rows)["peak_rss_kib"], 950)
        self.assertEqual(run(rows)["teardown_rss_delta_kib"], 50)
        self.assertIsNone(run(self.fixture(False))["teardown_rss_delta_kib"])

    def test_missing_cycles_or_bad_counters_stop_the_run(self):
        for key, bad in (("cycle", 4), ("cancelled", 1), ("idle_mb", 1),
                         ("peak_charge_mb", 121), ("elapsed_ms", 600001),
                         ("working_mb", 1), ("active_sessions", 1),
                         ("kv_bytes", 1), ("kv_bytes", False), ("kv_bytes", None)):
            rows = self.fixture()
            rows[2][key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError):
                run(rows)

    def test_incomplete_or_spliced_ownership_records(self):
        for index in range(4):
            for key, bad in (("run_id", "xyz"), ("owners", {}), ("owners", None)):
                rows = self.fixture()
                rows[index][key] = bad
                with self.subTest(index=index, key=key), self.assertRaises(ValueError):
                    run(rows)

    def test_leaks_resets_unobserved_activity_and_new_owners_during_drop(self):
        for index, kind, created, released in (
                (0, "streams", 0, 0), (0, "reservations", True, True),
                (0, "llama_sessions", -1, -1), (1, "llama_models", 1, 1),
                (1, "llama_contexts", 2, 1), (1, "controllers", 3, 2),
                (1, "llama_pullers", 2, 3), (2, "runtimes", 1, 0),
                (2, "streams", 4, 4), (2, "model_handles", 3, 3)):
            rows = self.fixture()
            rows[index + 1]["owners"][kind] = dict(created=created, released=released)
            with self.subTest(index=index, kind=kind), self.assertRaises(ValueError):
                run(rows)

    def test_warmed_baseline_is_required_and_bounds_teardown(self):
        rows = self.fixture()
        for bad in [rows[1:], [rows[0]] + rows, rows[:2] + [rows[0]] + rows[2:]]:
            with self.assertRaisesRegex(ValueError, "baseline"):
                run(bad)
        for key in ("threads", "descriptors"):
            rows = self.fixture()
            rows[-1][key] += 1
            with self.assertRaisesRegex(ValueError, "above warmed baseline"):
                run(rows)

    def test_no_records(self):
        with self.assertRaises(ValueError):
            run([])

    def test_duration_boundary_and_idle_growth(self):
        cycles = RELEASE_MS // MAX_GAP_MS
        rows = [checkpoint(i) for i in range(cycles + 1)]
        rows.append(checkpoint(cycles, final=True))
        self.assertEqual(run(rows, True)["status"], "72h_observed")
        for row in rows[1:-1]:
            row["descriptors"] += row["cycle"] // 12
        with self.assertRaisesRegex(ValueError, "increasing"):
            run(rows, True)

    def test_slow_descriptor_leak_cannot_qualify(self):
        cycles = RELEASE_MS // MAX_GAP_MS
        rows = [checkpoint(i) for i in range(cycles + 1)]
        rows.append(checkpoint(cycles, final=True))
        for row in rows[1:]:
            row["descriptors"] += row.get("cycle", cycles) * MAX_GAP_MS // 7_200_000
        with self.assertRaisesRegex(ValueError, "above warmed baseline"):
            run(rows, True)

    def test_duration_alone_cannot_qualify(self):
        cycles = RELEASE_MS // MAX_GAP_MS
        rows = [checkpoint(i, audited=False) for i in range(1, cycles + 1)]
        rows.append(checkpoint(cycles, final=True, audited=False))
        with self.assertRaisesRegex(ValueError, "resource-audit"):
            run(rows, True)

    def test_concatenation_cannot_extend_a_run(self):
        with self.assertRaisesRegex(ValueError, "after teardown"):
            run(self.fixture() * 2)

    def test_pilot_needs_audited_continuous_day_and_cannot_pass_release(self):
        cycles = 24 * 3_600_000 // MAX_GAP_MS
        rows = [checkpoint(i) for i in range(cycles + 1)]
        rows.append(checkpoint(cycles, final=True))

        def pilot(records):
            return check(map(json.dumps, records), False, require_24h=True)

        self.assertEqual(pilot(rows)["status"], "24h_observed")
        self.assertEqual(run(rows)["status"], "smoke")
        with self.assertRaisesRegex(ValueError, "72 hours"):
            run(rows, True)
        rows[-2]["elapsed_ms"] -= 1
        with self.assertRaisesRegex(ValueError, "24 hours"):
            pilot(rows)
        with self.assertRaisesRegex(ValueError, "resource-audit"):
            pilot(self.fixture(False))
        with self.assertRaises(ValueError):
            check(map(json.dumps, rows), True, require_24h=True)
