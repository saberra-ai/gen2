import gzip
import json
from pathlib import Path
import unittest

from check import Audit, check, read_checkpoints


HEAP = Path(__file__).resolve().parents[1] / "results/embedded/soak/heap"


class HeapEvidence(unittest.TestCase):
    def test_full_day_fails_even_when_shutdown_rss_is_below_baseline(self):
        with gzip.open(HEAP / "f879cec0-failed.jsonl.gz", "rt") as stream:
            audit, end, *_ = read_checkpoints(
                stream, require_one_shot=True, require_context_reuse=True,
                require_pressure=True, require_analysis=True,
            )
        self.assertGreaterEqual(audit.last["elapsed_ms"], 86_400_000)
        self.assertEqual(audit.last["cycle"], 13239)
        self.assertEqual(audit.last["analyzed"], 3 * audit.last["cycle"])
        self.assertEqual(audit.last["pressure_trims"], audit.last["cycle"])
        self.assertEqual(audit.last["cache_resumes"], audit.last["cycle"] - 1)
        self.assertEqual(audit.growth, {"rss_kib": (1, (164176, 191456, 194272, 196144))})
        self.assertEqual(end["rss_kib"] - audit.baseline["rss_kib"], -16768)
        with self.assertRaisesRegex(ValueError, "increasing hourly idle minima.*rss_kib hours 1-4"):
            audit.finish(end, 24)

    def test_first_growth_warning_before_teardown(self):
        with gzip.open(HEAP / "9b1dba66-prefix.jsonl.gz", "rt") as stream:
            with self.assertRaisesRegex(ValueError, "incomplete run"):
                check(stream, False, require_regions=True, require_context_reuse=True)

            stream.seek(0)
            baseline = json.loads(next(stream))
            audit = Audit()
            audit.last.update(owners=baseline["owners"], run_id=baseline["run_id"])
            samples = []
            for row in map(json.loads, stream):
                self.assertFalse(audit.growth)
                audit.accept(row)
                if row["cycle"] >= 409 and "empty_regions" in row:
                    samples.append(row)
        self.assertEqual(audit.last["cycle"], 2191)
        self.assertEqual(audit.growth, {"rss_kib": (0, (174800, 198624, 198640, 199696))})
        self.assertEqual(len(samples), 14)
        first, last = samples[0], samples[-1]
        self.assertEqual(last["rss_kib"] - first["rss_kib"], 6432)
        self.assertEqual({r["empty_regions"]["large_pages"] for r in samples}, {1198})
        self.assertEqual(last["empty_regions"]["small_pages"] - first["empty_regions"]["small_pages"], 401)
        self.assertEqual(last["empty_regions"]["page_bytes"], 16384)

    def test_cpu_pilot_flags_rss_even_with_stable_live_heap(self):
        with gzip.open(HEAP / "f69e562c-prefix.jsonl.gz", "rt") as stream:
            audit, end, regions, low, high = read_checkpoints(
                stream, require_one_shot=True, require_context_reuse=True,
                require_pressure=True, require_analysis=True, require_gpu_layers=0,
                require_regions=True, require_heap=True,
            )
        self.assertEqual(audit.last["cycle"], 1844)
        self.assertEqual(audit.growth, {"rss_kib": (0, (161552, 178160, 181888, 184128))})
        self.assertEqual((low, high), (34330672, 34333456))
        self.assertEqual((regions.count, regions.last - regions.first), (18, 28256))
        self.assertEqual(audit.last["rss_kib"] - audit.baseline["rss_kib"], 32576)
        with self.assertRaisesRegex(ValueError, "incomplete run"):
            audit.finish(end, 72)

    def test_old_token_leak_is_visible_with_flat_rss(self):
        runs = json.loads((HEAP / "cooldown.json").read_text())
        self.assertEqual(set(runs), {"f879cec0", "16dd3e75", "9b1dba66"})
        for revision, rows in runs.items():
            self.assertEqual(len(rows), 6)
            for prev, cur in zip(rows, rows[1:]):
                self.assertEqual(cur["cycle"], prev["cycle"] + 1)
                if revision == "f879cec0":
                    self.assertEqual(cur["idle_kib"], prev["idle_kib"])
                    self.assertEqual(cur["blocks_16"] - prev["blocks_16"], 7)
                    self.assertEqual(cur["size"] - prev["size"], 112)
                else:
                    self.assertEqual(cur["blocks"], prev["blocks"])

    def test_growth_between_cooldown_windows(self):
        earlier = json.loads((HEAP / "cooldown.json").read_text())
        later = json.loads((HEAP / "cooldown-later.json").read_text())
        self.assertEqual(later.keys(), earlier.keys())
        for revision, expected in (
            ("f879cec0", (1153, -9744, 8082, 140240, 8073)),
            ("16dd3e75", (1153, 64, 15, 12192, 2)),
            ("9b1dba66", (1150, 64, 18, 91760, 1)),
        ):
            rows = later[revision]
            self.assertEqual([r["cycle"] for r in rows], list(range(rows[0]["cycle"], rows[0]["cycle"] + 6)))
            start, end = earlier[revision][-1], rows[-1]
            keys = ("cycle", "idle_kib", "blocks", "size", "blocks_16")
            self.assertEqual(tuple(end[k] - start[k] for k in keys), expected)

    def test_explicit_placement_and_heap_after_pressure(self):
        for name, layers, rss_kib, live_bytes in (
            ("cpu", 0, 19280, 10176),
            ("metal", 29, 23584, 5824),
        ):
            with self.subTest(name=name):
                lines = (HEAP / f"{name}.jsonl").read_text().splitlines()
                report = check(lines, False, require_context_reuse=True, require_heap=True,
                               require_regions=True, require_gpu_layers=layers)
                self.assertEqual(report["status"], "smoke")
                self.assertEqual(report["teardown_rss_delta_kib"], rss_kib)
                self.assertEqual(report["teardown_heap_bytes_in_use_delta"], live_bytes)
                self.assertEqual(report["pressure_trims"], report["cycles"])
                self.assertEqual(report["analyzed"], 3 * report["cycles"])
                self.assertGreaterEqual(report["elapsed_ms"], 120000)
                for hours in (24, 72):
                    with self.assertRaisesRegex(ValueError, f"less than {hours} hours"):
                        check(lines, hours == 72, require_24h=hours == 24)
