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

    def test_terminal_skips_one_advance_and_sample_on_every_answer(self):
        builds = {
            "initial": "a45e08c9540e98edd51ce420df345bf729fa12472ffa8ba084ca9a0bf2cb0333",
            "final": "0de023147a29ddbc1b0c62b23c7102818dad40dc6762a4603dd8a025015d1889",
        }
        for folder, terminal in builds.items():
            result = bench.replay(ARCHIVE / "terminal" / folder, bench.END)
            self.assertEqual(result["native"], REVISION)
            self.assertEqual(result["device"], "Apple M4 Pro")
            self.assertEqual(result["builds"], dict(
                control="2ee7424c3249a2f9bf001d8bf6706916253aa2ff7c4aa151f860224284668d67",
                terminal=terminal))
            for workload in ("qwen_id", "llama_id", "qwen_label", "llama_label"):
                self.assertEqual(result[workload]["pairs"], 102)

    def test_reverse_qwen_reuses_the_final_executables_in_opposite_order(self):
        folder = ARCHIVE / "terminal"
        final = bench.replay(folder / "final", bench.END)
        reverse = bench.replay(folder / "reverse", bench.END, reverse_qwen=True)
        for key in ("native", "device", "builds"):
            self.assertEqual(reverse[key], final[key])
        for key in ("qwen_label", "qwen_id"):
            self.assertEqual(reverse[key]["pairs"], 102)
        for arm in bench.END:
            samples = []
            for series in ("final", "reverse"):
                for path in (folder / series).glob(f"qwen-{arm}-*.jsonl"):
                    rows = [json.loads(line) for line in path.read_text().splitlines()[1:]]
                    samples.extend(r["elapsed_us"] for r in rows if r["trial"] and r["long"])
            self.assertEqual(len(samples), 204)
            self.assertEqual(sorted(samples)[193], {"control": 127263, "terminal": 149256}[arm])

    def test_replay_rejects_miscounted_native_work_in_either_arm(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "trial"
            shutil.copytree(ARCHIVE / "terminal" / "initial", folder)
            index = folder / "launches.jsonl"
            launches = [json.loads(row) for row in index.read_text().splitlines()]
            for launch in launches[:2]:
                trace = folder / launch["file"]
                original = trace.read_text().splitlines()
                for key in ("samples", "advances", "submitted"):
                    with self.subTest(trace=trace.name, key=key):
                        rows = original.copy()
                        trial = json.loads(rows[3])
                        trial[key] += 1 if "terminal" in trace.name else -1
                        rows[3] = json.dumps(trial)
                        trace.write_text("\n".join(rows) + "\n")
                        launch["sha256"] = bench.digest(trace)
                        index.write_text("".join(json.dumps(r) + "\n" for r in launches))
                        with self.assertRaisesRegex(ValueError, "native decode counts"):
                            bench.replay(folder, bench.END)
                trace.write_text("\n".join(original) + "\n")
                launch["sha256"] = bench.digest(trace)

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
