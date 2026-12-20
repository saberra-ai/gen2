import json
import tempfile
import unittest
from pathlib import Path

import grammar_pairs
from grammar_decode import ROOT

TRACE = ROOT / "results/embedded/grammar/terminal/interleaved-qwen.jsonl"


class GrammarPairs(unittest.TestCase):
    def test_same_model_and_binary_with_exact_native_work(self):
        result = grammar_pairs.replay(TRACE)
        self.assertEqual(result["model"], "qwen")
        self.assertEqual(result["device"], "Apple M4 Pro")
        self.assertEqual(result["native"], "8642541b255bfb5dc39cd351a178be09013a55d6")
        self.assertEqual(result["binary"],
                         "5cf45af8fba5040744a994925b6238e6f2e88def9ae13dc3197fcd1824d558a6")
        self.assertEqual(result["sha256"],
                         "1e00c0b6bc4f3d82019174958572649aaf76a340b8b169780812bdb39c47fb40")
        for workload in ("label", "id"):
            self.assertEqual(result[workload]["pairs"], 204)
        self.assertEqual(result["id"]["task"]["terminal"]["p95_us"], 123459)
        self.assertEqual(result["id"]["by_first"]["control"]["terminal"]["p95_us"], 135288)
        self.assertEqual(result["id"]["by_first"]["terminal"]["terminal"]["p95_us"], 120532)

    def test_replay_enforces_matching_work_and_pair_order(self):
        original = TRACE.read_text().splitlines()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace"
            for key, value, reason in [
                ("arm", "control", "arm order"),
                ("trial", 1, "trial order"),
                ("answer", '"green" ', "output bytes"),
                ("submitted", 3, "native decode counts"),
                ("validated", "Skipped", "unfinished output"),
            ]:
                with self.subTest(key=key):
                    rows = original.copy()
                    row = json.loads(rows[2])
                    row[key] = value
                    rows[2] = json.dumps(row)
                    path.write_text("\n".join(rows))
                    with self.assertRaisesRegex(ValueError, reason):
                        grammar_pairs.replay(path)
            path.write_text("\n".join(original[:-1]))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                grammar_pairs.replay(path)
