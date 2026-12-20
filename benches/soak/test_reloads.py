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
    def test_mapped_vocabulary_releases_large_tables_on_both_models(self):
        self.check_vocabulary("mapped")

    def test_mapped_indexes_reduce_idle_rss_and_empty_small_pages(self):
        self.check_vocabulary("indexes")

    def test_index_changes_isolated_to_vocabulary_loading(self):
        self.check_vocabulary("indexes/vocab", mode="vocab")

    def check_vocabulary(self, directory, mode="managed"):
        ids = set()
        for name, model in (("qwen", "qwen3-0.6b"), ("llama", "llama-3.2-3b-instruct")):
            final_rss = {"earlier": [], "candidate": []}
            small_kib = {"earlier": [], "candidate": []}
            for arm in final_rss:
                for run in (1, 2):
                    path = RUNS / directory / f"{name}-{arm}-{run}.jsonl"
                    with self.subTest(path=path):
                        rows = list(map(json.loads, path.read_text().splitlines()))
                        ids.add(rows[0]["run_id"])
                        report = replay(rows)
                        self.assertEqual(report["mode"], mode)
                        self.assertEqual(report["cycles"], 8)
                        self.assertEqual(report["model_sha256"], PINS[model]["sha256"])
                        self.assertEqual(report["native"], "8642541b255bfb5dc39cd351a178be09013a55d6")
                        if mode == "vocab":
                            self.assertEqual(rows[1]["operation"]["n_vocab"],
                                             151936 if name == "qwen" else 128256)
                        if directory != "mapped":
                            pages = rows[-2]["empty_regions"]
                            small_kib[arm].append(pages["small_pages"] * pages["page_bytes"] // 1024)
                        elif arm == "earlier":
                            self.assertGreater(report["last"]["large_empty_kib"], 0)
                        else:
                            pages = {r["empty_regions"]["large_pages"] for r in rows[1:]}
                            self.assertEqual(len(pages), 1)
                        final_rss[arm].append(rows[-2]["rss_kib"])
            if directory != "mapped":
                self.assertLess(max(small_kib["candidate"]), min(small_kib["earlier"]))
            self.assertLess(max(final_rss["candidate"]), min(final_rss["earlier"]))
        self.assertEqual(len(ids), 8)

    def test_mapped_vocabulary_smoke_cannot_qualify_the_release(self):
        self.check_smoke("mapped/mixed.jsonl")

    def test_index_pressure_smoke_cannot_qualify_the_release(self):
        earlier = self.check_smoke("indexes/baseline.jsonl")
        candidate = self.check_smoke("indexes/mixed.jsonl")
        self.assertLess(candidate["idle_max_rss_kib"], earlier["idle_min_rss_kib"])

    def check_smoke(self, path):
        lines = (RUNS / path).read_text().splitlines()
        report = check(lines, False, require_context_reuse=True, require_heap=True,
                       require_regions=True, require_gpu_layers=0, require_analysis=True,
                       require_pressure=True)
        self.assertEqual(report["status"], "smoke")
        self.assertGreaterEqual(report["elapsed_ms"], 90000)
        self.assertEqual(report["pressure_trims"], report["cycles"])
        self.assertEqual(report["analyzed"], 3 * report["cycles"])
        for hours in (24, 72):
            with self.assertRaisesRegex(ValueError, f"less than {hours} hours"):
                check(lines, hours == 72, require_24h=hours == 24)
        return report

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
