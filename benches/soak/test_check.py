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


def run(rows, release=False, **options):
    return check(map(json.dumps, rows), release, **options)


class Qualification(unittest.TestCase):
    def fixture(self, audited=True):
        rows = [checkpoint(1, audited=audited), checkpoint(2, audited=audited),
                checkpoint(2, audited=audited, final=True)]
        return [checkpoint(0)] + rows if audited else rows

    def test_offload_is_reported_and_must_match_across_reloads(self):
        self.assertNotIn("offload", run(self.fixture()))
        cpu = dict(layers=0, total=29, backend=None, device=None)
        gpu = dict(layers=17, total=29, backend="MTL", device="Apple M4 Pro")
        for placement in (cpu, gpu, None):
            rows = self.fixture()
            rows[1]["offload"] = rows[2]["offload"] = placement
            self.assertEqual(run(rows)["offload"], placement)
            rows[2]["offload"] = gpu if placement != gpu else cpu
            with self.assertRaisesRegex(ValueError, "offload changed"):
                run(rows)
        for bad in (dict(cpu, layers=True), dict(gpu, layers=30), dict(gpu, backend=None),
                    dict(cpu, device="GPU"), dict(gpu, device=1), {}):
            rows = self.fixture()
            rows[1]["offload"] = rows[2]["offload"] = bad
            with self.assertRaisesRegex(ValueError, "offload"):
                run(rows)

    def test_require_gpu_layers_including_cpu(self):
        for count in (0, 17):
            rows = self.fixture()
            placement = dict(layers=count, total=29, backend="MTL" if count else None, device=None)
            rows[1]["offload"] = rows[2]["offload"] = placement
            self.assertEqual(run(rows, require_gpu_layers=count)["offload"], placement)
            with self.assertRaisesRegex(ValueError, "GPU layers"):
                run(rows, require_gpu_layers=count + 1)
            del rows[2]["offload"]
            with self.assertRaisesRegex(ValueError, "offload changed"):
                run(rows, require_gpu_layers=count)
        rows = self.fixture()
        for value in (0, False, -1, 1.5):
            with self.assertRaisesRegex(ValueError, "GPU layers"):
                run(rows, require_gpu_layers=value)
        rows[1]["offload"] = rows[2]["offload"] = None
        with self.assertRaisesRegex(ValueError, "GPU layers"):
            run(rows, require_gpu_layers=0)

    def heap_fixture(self):
        rows = self.fixture()
        for row, used, blocks in zip(rows, (100, 300, 200, 400), (8, 9, 10, 6)):
            row["heap"] = dict(blocks_in_use=blocks, bytes_in_use=used, bytes_allocated=400)
        return rows

    def test_heap_summary_uses_idle_cycles_and_signed_boundary_changes(self):
        rows = self.heap_fixture()
        result = run(rows, require_heap=True)
        self.assertEqual(run(rows), result)
        self.assertEqual(result["idle_min_heap_bytes_in_use"], 200)
        self.assertEqual(result["idle_max_heap_bytes_in_use"], 300)
        self.assertEqual(result["teardown_heap_bytes_in_use_delta"], 300)
        self.assertEqual(result["teardown_heap_blocks_in_use_delta"], -2)
        self.assertEqual(result["teardown_rss_delta_kib"], 0)
        self.assertNotIn("idle_min_heap_bytes_in_use", run(self.fixture()))

    def test_heap_must_be_complete_when_present_or_required(self):
        with self.assertRaisesRegex(ValueError, "heap"):
            run(self.fixture(), require_heap=True)
        for i in range(4):
            rows = self.heap_fixture()
            del rows[i]["heap"]
            with self.assertRaisesRegex(ValueError, "heap"):
                run(rows)
        rows = self.fixture(audited=False)
        for row in rows:
            row["heap"] = self.heap_fixture()[0]["heap"]
        with self.assertRaisesRegex(ValueError, "heap baseline"):
            run(rows)

    def test_invalid_heap_samples(self):
        sample = self.heap_fixture()[0]["heap"]
        for bad in (None, {}, dict(sample, extra=1), dict(sample, bytes_in_use=True),
                    dict(sample, bytes_allocated=99), dict(sample, blocks_in_use=101),
                    dict(sample, blocks_in_use=0), dict(sample, bytes_allocated=400.0)):
            rows = self.heap_fixture()
            rows[-1]["heap"] = bad
            with self.assertRaisesRegex(ValueError, "heap"):
                run(rows)

    def region_fixture(self):
        rows = self.fixture()
        for index in (0, 1, 3):
            rows[index]["empty_regions"] = dict(page_bytes=16384, large_pages=10 - index, small_pages=3)
        return rows

    def test_empty_regions_are_separate_from_rss(self):
        rows = self.region_fixture()
        result = run(rows, require_regions=True)
        self.assertEqual(result["region_samples"], 3)
        self.assertEqual(result["empty_region_delta_kib"], -48)
        self.assertEqual(result["teardown_rss_delta_kib"], run(rows)["teardown_rss_delta_kib"])

    def test_region_sample_must_be_consistent(self):
        for index in (0, 1, 3):
            rows = self.region_fixture()
            del rows[index]["empty_regions"]
            with self.assertRaisesRegex(ValueError, "region sample"):
                run(rows, require_regions=True)
        rows = self.region_fixture()
        rows[2]["empty_regions"] = rows[1]["empty_regions"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            run(rows, require_regions=True)
        for key, value in (("large_pages", -1), ("small_pages", True), ("page_bytes", 4096)):
            rows = self.region_fixture()
            rows[-1]["empty_regions"][key] = value
            with self.assertRaisesRegex(ValueError, "region"):
                run(rows, require_regions=True)

    def test_region_sample_required_at_next_quarter_hour(self):
        base, first, second, end = self.region_fixture()
        rows = [base, first, second, checkpoint(3), checkpoint(4), checkpoint(4, final=True)]
        rows[-1]["empty_regions"] = end["empty_regions"]
        for i in range(1, 5):
            rows[i]["elapsed_ms"] = i * 225_000
        with self.assertRaisesRegex(ValueError, "region sample"):
            run(rows, require_regions=True)
        rows[4]["empty_regions"] = first["empty_regions"]
        self.assertEqual(run(rows, require_regions=True)["region_samples"], 4)

    def one_shot_fixture(self, reuse=False):
        rows = self.fixture()
        for i in (1, 2):
            row = rows[i]
            evidence = row["one_shot"] = dict(reused_tokens=48 // i)
            stages = ["before", "capped", "cancelled", "dropped"]
            if reuse:
                stages.insert(2, "repeated")
            for j, stage in enumerate(stages):
                snapshot = {name: row["owners"][name].copy() for name in PERSISTENT}
                for name in TRANSIENT:
                    streaming = name in {"streams", "llama_pullers"}
                    shared = name in {"llama_models", "reservations"}
                    created = rows[i - 1]["owners"][name]["created"] + 1 + int(streaming)
                    if reuse and name == "llama_contexts":
                        created += (0, 1, 1, 1, 2)[j]
                        snapshot[name] = dict(created=created, released=created - (1, 2, 2, 1, 1)[j])
                        continue
                    if not shared:
                        created += j
                    snapshot[name] = dict(created=created, released=created - int(not streaming))
                evidence[stage] = snapshot
            for name in TRANSIENT:
                total = snapshot[name]["created"] + (2 if name in {"streams", "llama_pullers"} else 1)
                row["owners"][name] = dict(created=total, released=total)
        rows[-1]["owners"].update({name: rows[2]["owners"][name].copy() for name in TRANSIENT})
        return rows

    def test_context_reuse_summary_and_requirement(self):
        rows = self.one_shot_fixture(reuse=True)
        result = run(rows, require_context_reuse=True)
        self.assertEqual(run(rows, require_one_shot=True), result)
        self.assertEqual(result["one_shot_checks"], 8)
        self.assertEqual(result["context_reuse_checks"], 2)
        self.assertEqual(result["min_reused_tokens"], 24)
        for rows in (self.fixture(), self.one_shot_fixture()):
            self.assertEqual(run(rows)["context_reuse_checks"], 0)
            with self.assertRaisesRegex(ValueError, "required context reuse"):
                run(rows, require_context_reuse=True)

    def test_context_reuse_mode_cannot_change(self):
        for reuse in (True, False):
            rows = self.one_shot_fixture(reuse)
            rows[2:] = self.one_shot_fixture(not reuse)[2:]
            with self.assertRaisesRegex(ValueError, "context reuse mode changed"):
                run(rows)

    def test_context_reuse_requires_distinct_complete_repeat(self):
        for value in (None, {}, self.one_shot_fixture(True)[1]["one_shot"]["capped"]):
            rows = self.one_shot_fixture(True)
            rows[1]["one_shot"]["repeated"] = value
            with self.assertRaises(ValueError):
                run(rows)

    def test_context_reuse_exact_lifetime(self):
        for stage in ("capped", "repeated", "cancelled", "dropped"):
            for created, released in ((0, 1), (0, -1), (1, 1), (-1, -1)):
                rows = self.one_shot_fixture(True)
                counts = rows[1]["one_shot"][stage]["llama_contexts"]
                counts["created"] += created
                counts["released"] += released
                with self.subTest(stage=stage, counts=counts), self.assertRaisesRegex(ValueError, "llama_contexts"):
                    run(rows)

    def test_one_shot_summary_and_optional_mode(self):
        result = run(self.one_shot_fixture(), require_one_shot=True)
        self.assertEqual(result["one_shot_checks"], 6)
        self.assertEqual(result["min_reused_tokens"], 24)
        for audited in (True, False):
            rows = self.fixture(audited)
            rows[-2]["one_shot"] = None
            self.assertEqual(run(rows)["one_shot_checks"], 0)
            self.assertIsNone(run(rows)["min_reused_tokens"])
            with self.assertRaisesRegex(ValueError, "required one-shot"):
                run(rows, require_one_shot=True)
        rows = self.fixture(False)
        rows[0]["one_shot"] = self.one_shot_fixture()[1]["one_shot"]
        with self.assertRaisesRegex(ValueError, "resource-audit"):
            run(rows)

    def test_one_shot_missing_spliced_and_malformed(self):
        for index in (1, 2):
            for value in (None, False, [], {}, self.one_shot_fixture()[3 - index]["one_shot"]):
                rows = self.one_shot_fixture()
                rows[index]["one_shot"] = value
                with self.subTest(index=index, kind=type(value)), self.assertRaises(ValueError):
                    run(rows)
        for field, value in (("extra", 1), ("before", {}), ("capped", None),
                             ("cancelled", []), ("dropped", False),
                             *(("reused_tokens", n) for n in (True, 1.0, 0, -1, None))):
            rows = self.one_shot_fixture()
            rows[1]["one_shot"][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                run(rows)

    def test_one_shot_live_counts_and_exact_deltas(self):
        for stage in ("before", "capped", "cancelled", "dropped"):
            for name in PERSISTENT | TRANSIENT:
                for mutation in ("leak", "extra", "missing", "boolean"):
                    rows = self.one_shot_fixture()
                    snapshot = rows[1]["one_shot"][stage]
                    counts = snapshot[name]
                    if mutation == "missing":
                        del snapshot[name]
                    elif mutation == "boolean":
                        counts["released"] = True
                    else:
                        counts["created"] += 1
                        if mutation == "extra":
                            counts["released"] += 1
                    with self.subTest(stage=stage, name=name, mutation=mutation), self.assertRaises(ValueError):
                        run(rows)

    def test_one_shot_requires_activity_on_both_sides(self):
        for name in TRANSIENT:
            for boundary in ("before", "after"):
                rows = self.one_shot_fixture()
                evidence = rows[1]["one_shot"]
                remaining = int(name in {"streams", "llama_pullers"})
                if boundary == "before":
                    total = evidence["before"][name]["created"] - remaining
                    rows[0]["owners"][name] = dict(created=total, released=total)
                else:
                    total = evidence["dropped"][name]["created"] + remaining
                    rows[1]["owners"][name] = dict(created=total, released=total)
                with self.subTest(name=name, boundary=boundary), self.assertRaises(ValueError):
                    run(rows)

    def test_release_can_require_pressure_and_analysis_independently(self):
        cycles = RELEASE_MS // MAX_GAP_MS
        rows = [checkpoint(i) for i in range(cycles + 1)]
        rows.append(checkpoint(cycles, final=True))
        for pressure, analysis in ((False, False), (True, False), (False, True), (True, True)):
            with self.subTest(pressure=pressure, analysis=analysis):
                for row in rows[1:-1]:
                    cycle = row["cycle"]
                    row.update(pressure_trims=cycle if pressure else 0,
                               cache_resumes=cycle - 1 if pressure else 0,
                               kv_before_trim=4096 if pressure else 0,
                               analyzed=3 * cycle if analysis else 0)
                result = run(rows, True, require_pressure=pressure, require_analysis=analysis)
                self.assertEqual(result["status"], "72h_observed")
                if not (pressure and analysis):
                    with self.assertRaises(ValueError):
                        run(rows, True, require_pressure=True, require_analysis=True)

    def test_required_counters_cannot_be_absent(self):
        for option in ("require_pressure", "require_analysis"):
            with self.subTest(option=option), self.assertRaises(ValueError):
                run(self.fixture(), **{option: True})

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

    def test_growth_identifies_first_window_even_after_recovery(self):
        rows = [checkpoint(i) for i in range(85)]
        rows.append(checkpoint(84, final=True))
        for row in rows[1:-1]:
            hour = row["elapsed_ms"] // 3_600_000
            row["rss_kib"] = (500, 410, 420, 430, 440, 450, 400, 400)[hour]
            row["threads"] += min(hour, 3)
        with self.assertRaises(ValueError) as error:
            run(rows)
        self.assertIn("rss_kib hours 1-4 [410, 420, 430, 440]", str(error.exception))
        self.assertIn("threads hours 0-3 [4, 5, 6, 7]", str(error.exception))
        self.assertNotIn("descriptors", str(error.exception))

    def test_rising_live_allocations_fail_even_with_flat_rss(self):
        rows = [checkpoint(i) for i in range(61)]
        rows.append(checkpoint(60, final=True))
        for row in rows:
            cycle = row.get("cycle", 0)
            row["heap"] = dict(blocks_in_use=1000 + 7 * cycle,
                               bytes_in_use=32000 + 112 * cycle, bytes_allocated=65536)
        with self.assertRaisesRegex(ValueError, "heap_blocks_in_use hours 0-3") as error:
            run(rows, require_heap=True)
        self.assertIn("heap_bytes_in_use hours 0-3", str(error.exception))
        self.assertNotIn("rss_kib", str(error.exception))
        for row in rows:
            row["heap"]["blocks_in_use"] = 1000
            row["heap"]["bytes_in_use"] = 32000
            row["heap"]["bytes_allocated"] += 4096 * row.get("cycle", 0)
        self.assertEqual(run(rows, require_heap=True)["status"], "smoke")

    def test_fixed_per_cycle_leak_caught_before_hourly_windows(self):
        rows = [checkpoint(i) for i in range(9)] + [checkpoint(8, final=True)]
        for row in rows:
            cycle = row.get("cycle", 0)
            n = cycle if cycle <= 6 else 0
            row["heap"] = dict(blocks_in_use=1000 + 7 * n,
                               bytes_in_use=32000 + 112 * n, bytes_allocated=65536)
        with self.assertRaisesRegex(ValueError, "cycles 1-6: .*7 blocks and .*112 bytes"):
            run(rows, require_heap=True)
        # A transient staircase with a plateau is not fixed-rate growth.
        rows[4]["heap"] = rows[3]["heap"].copy()
        self.assertEqual(run(rows, require_heap=True)["status"], "smoke")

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
