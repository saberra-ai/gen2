import json
import shutil
import tempfile
import unittest
from pathlib import Path

import grammar_decode as bench


ARCHIVE = bench.ROOT / "results/embedded/grammar"
REVISION = "8642541b255bfb5dc39cd351a178be09013a55d6"


class GrammarDecodeTests(unittest.TestCase):
    def test_paired_caller_measurements_and_native_controls(self):
        result = bench.replay(ARCHIVE)
        self.assertEqual(result["native"], REVISION)
        self.assertEqual(result["device"], "Apple M4 Pro")
        self.assertEqual(result["builds"], dict(
            dense="b5b41946eb0fb9ca3ca40be41eb65ea49537a16ddcc1ac60960997065a5ed084",
            sparse="c4acb378fc6ef9cbc3e96f86a7cd455dc1fba618f3a66a31f00c33e70f56b8e6"))
        for model, vocab in (("qwen", 151936), ("llama", 128256)):
            for workload in ("id", "label"):
                self.assertEqual(result[f"{model}_{workload}"]["pairs"], 102)
            probe = json.loads((ARCHIVE / f"{model}-probe.json").read_text())
            self.assertTrue(probe["optimized"])
            self.assertEqual(probe["native"], REVISION)
            self.assertEqual((probe["vocab"], probe["compact"], probe["calls"]), (vocab, 12, 32))
            self.assertEqual(len(probe["pairs"]), 30)
            for i, pair in enumerate(probe["pairs"]):
                self.assertEqual(pair["compact_first"], bool(i % 2))
                self.assertGreater(min(pair["dense_ns"], pair["sparse_ns"]), 0)

    def test_guarded_release_repeats_the_original_comparison(self):
        original = bench.replay(ARCHIVE)
        result = bench.replay(ARCHIVE / "guarded")
        self.assertEqual(result["native"], REVISION)
        self.assertEqual(result["device"], "Apple M4 Pro")
        self.assertEqual(result["builds"]["dense"], original["builds"]["dense"])
        self.assertEqual(result["builds"]["sparse"],
                         "0825bc71ce4a362211e0871558b6f2b0e71d57064adfad87e743b23dba20e034")
        for workload in ("qwen_id", "llama_id", "qwen_label", "llama_label"):
            self.assertEqual(result[workload]["pairs"], 102)

    def test_replay_checks_raw_bytes_even_if_json_and_verdict_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "trial"
            shutil.copytree(ARCHIVE, folder)
            index = folder / "launches.jsonl"
            launches = [json.loads(row) for row in index.read_text().splitlines()]
            trace = folder / launches[1]["file"]
            original = trace.read_text().splitlines()
            for key, value, error in [
                ("answer", '"blue-2026-0051-22" ', "output bytes"),
                ("answer", '"red-2026-0077-31"', "incorrect answer"),
                ("stop", "Length", "unfinished"),
                ("tokens", 1, "token counts"),
                ("first_us", 0, "clocks"),
            ]:
                with self.subTest(key=key, value=value):
                    rows = original.copy()
                    trial = json.loads(rows[3])
                    trial[key] = value
                    rows[3] = json.dumps(trial)
                    trace.write_text("\n".join(rows) + "\n")
                    with self.assertRaisesRegex(ValueError, "digest"):
                        bench.replay(folder)
                    launches[1]["sha256"] = bench.digest(trace)
                    index.write_text("".join(json.dumps(r) + "\n" for r in launches))
                    with self.assertRaisesRegex(ValueError, error):
                        bench.replay(folder)
