import json
import tempfile
import unittest
from pathlib import Path

from grammar_decode import ROOT
from grammar_forecast import replay

TRACES = ROOT / "results/embedded/grammar/terminal/lookahead/forecast"


class GrammarForecast(unittest.TestCase):
    def test_replay_frozen_forecasts(self):
        errors = {
            "before": [(3.317, 53.859), (15.261, 83.599)],
            "busy": [(20.245, 24.830), (20.316, 24.525)],
            "after": [(5.804, 12.039), (24.006, 19.889)],
        }
        for version, scores in errors.items():
            pair = replay(TRACES / f"{version}-default.jsonl", TRACES / f"{version}-lookahead.jsonl")
            for decoder, expected in zip(("default", "lookahead"), scores):
                stats = pair[decoder]
                self.assertEqual(stats["checks"], 30)
                self.assertEqual((stats["error_pct"], stats["other_build_error_pct"]), expected)

    def test_wait_before_first_text_counts_against_completion(self):
        stats = replay(TRACES / "after-default.jsonl", TRACES / "after-lookahead.jsonl")["lookahead"]
        self.assertEqual(stats["first_us"], 94956.5)
        self.assertEqual(stats["remaining_us"], 9066.5)
        self.assertEqual(stats["under_100_ms"], 11)

    def test_reject_tampered_forecasts_and_checks(self):
        ordinary = TRACES / "before-default.jsonl"
        trace = (TRACES / "before-lookahead.jsonl").read_text().splitlines()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "preview.jsonl"
            for i, field, value in [(0, "native", "changed"), (35, "forecast_us", 1),
                                    (36, "id", "blue-2026-0051-22"), (65, "advances", 15)]:
                lines = trace.copy()
                lines[i] = json.dumps({**json.loads(lines[i]), field: value})
                path.write_text("\n".join(lines))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    replay(ordinary, path)
