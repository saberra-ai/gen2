import json
from pathlib import Path
import unittest

from check import check


CAPTURE = Path(__file__).resolve().parents[1] / "results/embedded/soak/capture"


class ArchivedCapture(unittest.TestCase):
    def setUp(self):
        self.run_ids = set()

    def replay(self, name, regions=False):
        lines = (CAPTURE / f"{name}.jsonl").read_text().splitlines()
        report = check(lines, False, require_context_reuse=True, require_regions=regions)
        self.assertEqual(report["status"], "smoke")
        self.assertTrue(report["owners_checked"])
        for key, expected in dict(cycles=2, analyzed=6, pressure_trims=2, cache_resumes=1,
                                  one_shot_checks=8, context_reuse_checks=2,
                                  min_reused_tokens=73, peak_charge_mb=1461).items():
            self.assertEqual(report[key], expected, (name, key))
        rows = list(map(json.loads, lines))
        run_id = rows[0]["run_id"]
        self.assertNotIn(run_id, self.run_ids)
        self.run_ids.add(run_id)
        for row in rows[1:-1]:
            self.assertGreater(row["kv_before_trim"], 0)
            self.assertEqual(row["kv_bytes"], 0)
        return report

    def test_saved_pairs_match_the_reported_idle_reductions(self):
        for pair, reduction in enumerate([45392, 49392, 50128], 1):
            before = self.replay(f"ordinary-{pair}")
            after = self.replay(f"direct-{pair}")
            self.assertEqual(before["idle_max_rss_kib"] - after["idle_max_rss_kib"], reduction)

    def test_diagnostic_has_three_samples_and_cannot_qualify(self):
        report = self.replay("regions", regions=True)
        self.assertNotIn("offload", report)
        self.assertEqual(report["region_samples"], 3)
        self.assertEqual(report["empty_region_delta_kib"], 4368)
        self.assertEqual(report["teardown_rss_delta_kib"], 4496)
        lines = (CAPTURE / "regions.jsonl").read_text().splitlines()
        for hours in [24, 72]:
            with self.assertRaisesRegex(ValueError, f"less than {hours} hours"):
                check(lines, hours == 72, require_24h=hours == 24,
                      require_regions=True, require_context_reuse=True)

    def test_followup_identifies_the_loaded_device(self):
        report = self.replay("placement", regions=True)
        self.assertEqual(report["offload"], dict(layers=29, total=29,
                                                 backend="MTL", device="Apple M4 Pro"))
