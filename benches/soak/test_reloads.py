import json
from pathlib import Path
import unittest

from check import check
from reloads import replay


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/embedded/soak/reloads"
PINS = json.loads((ROOT / "fixtures/embedded/models.json").read_text())


def data(mode):
    return list(map(json.loads, (RUNS / f"qwen-1-{mode}.jsonl").read_text().splitlines()))


class ReloadEvidence(unittest.TestCase):
    def test_reload_arms_on_both_pins(self):
        ids = set()
        for name, model, size, vocab in (
            ("qwen", "qwen3-0.6b", 396705472, 151936),
            ("llama", "llama-3.2-3b-instruct", 2019377600, 128256),
        ):
            for run in (1, 2):
                for mode in ("inspect", "vocab", "native", "managed"):
                    path = RUNS / f"{name}-{run}-{mode}.jsonl"
                    with self.subTest(path=path.name):
                        lines = path.read_text().splitlines()
                        rows = list(map(json.loads, lines))
                        result = replay(rows)
                        self.assertEqual(result["mode"], mode)
                        self.assertEqual(result["cycles"], 8)
                        self.assertEqual(result["native"], "8642541b255bfb5dc39cd351a178be09013a55d6")
                        self.assertEqual(result["model_sha256"], PINS[model]["sha256"])
                        self.assertEqual(rows[0]["model_bytes"], size)
                        if mode in ("vocab", "native"):
                            self.assertEqual(rows[1]["operation"]["n_vocab"], vocab)
                        if mode == "inspect":
                            expected = [0] * 10
                        elif name == "qwen":
                            expected = [0, 15440] + [19008] * 8
                        else:
                            expected = [12592] + [22176] * 9
                        regions = [r["empty_regions"] for r in rows[1:]]
                        self.assertEqual([r["large_pages"] * r["page_bytes"] // 1024
                                          for r in regions], expected)
                        ids.add(rows[0]["run_id"])
                        with self.assertRaises(ValueError):
                            check(lines, True)
        self.assertEqual(len(ids), 16)

    def test_signed_changes_from_first_unload(self):
        report = replay(data("vocab"))
        self.assertEqual(report["last"], dict(rss_kib=20688, large_empty_kib=19008,
                                              small_empty_kib=1248, bytes_in_use=-161728,
                                              blocks_in_use=-70))
        self.assertEqual(report["teardown"]["rss_kib"], 20704)
        self.assertEqual(report["median_operation_us"], 69230)

    def test_dropped_reordered_and_incomplete_records(self):
        rows = data("managed")
        for invalid in (rows[:-1], rows[1:], rows + rows[-1:], rows[:3] + rows[4:],
                        rows[:1] + rows[1:4][::-1] + rows[4:]):
            with self.assertRaises(ValueError):
                replay(invalid)

    def test_reject_unproven_measurements(self):
        for mode, path, value in (
            ("native", (0, "debug"), True),
            ("native", (1, "operation", "vocab_only"), True),
            ("vocab", (2, "operation", "n_vocab"), 123),
            ("vocab", (3, "operation", "gpu_layers"), 1),
            ("inspect", (2, "operation", "resident_mb"), 1),
            ("managed", (1, "operation", "idle_mb"), 1),
            ("managed", (1, "owners", "llama_models", "released"), True),
            ("managed", (2, "cycle"), True),
            ("native", (3, "operation", "gpu_layers"), False),
            ("inspect", (2, "operation"), {"idle_mb": 0}),
            ("managed", (1, "operation", "offload", "layers"), 29),
            ("managed", (2, "owners", "llama_models", "released"), 1),
            ("managed", (-1, "owners", "runtimes", "released"), 0),
            ("managed", (2, "empty_regions", "page_bytes"), 4096),
            ("managed", (-1, "heap", "bytes_in_use"), 1),
            ("managed", (-1, "run_id"), "other"),
        ):
            with self.subTest(mode=mode, path=path):
                rows = data(mode)
                obj = rows
                for key in path[:-1]:
                    obj = obj[key]
                obj[path[-1]] = value
                with self.assertRaises(ValueError):
                    replay(rows)
