from pathlib import Path
import tempfile
import unittest

from repack import compare, replies


ROOT = Path(__file__).parents[1] / "results/embedded/soak/reloads/repack"


class RestoreTrials(unittest.TestCase):
    def test_managed_restore_improved_in_both_launch_orders(self):
        result = compare(ROOT)
        for model in ("qwen", "llama"):
            before = result[f"{model}-earlier"]
            after = result[f"{model}-candidate"]
            for original, optimized in zip(before["reload_us"], after["reload_us"], strict=True):
                self.assertLess(optimized, original)

    def test_preload_and_end_to_end_tails_have_different_outcomes(self):
        result = compare(ROOT)
        for model in ("qwen", "llama"):
            before = result[f"{model}-earlier"]
            after = result[f"{model}-candidate"]
            self.assertLess(after["p95_preload_us"], before["p95_preload_us"])
            self.assertLess(after["total_us"][-1], before["total_us"][-1])
            self.assertGreater(after["p95_total_us"], before["p95_total_us"])
        self.assertEqual(result["llama-candidate"]["p95_total_us"], 5430077)

    def test_rejects_truncation_reordering_and_inconsistent_times(self):
        lines = (ROOT / "replies/qwen-earlier-1.csv").read_text().splitlines()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sample.csv"
            changed = lines[-1].split(",")
            changed[3] = changed[2]
            for bad in (lines[:-1], lines[:-1] + [lines[1]], lines[:-1] + [",".join(changed)]):
                path.write_text("\n".join(bad))
                with self.assertRaises(ValueError):
                    replies(path, 79)
