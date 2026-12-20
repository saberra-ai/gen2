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

    def test_lookahead_work_on_both_models(self):
        digests = {
            "qwen": "720d7fe563955db7a9865f455f84928d68baa2a03792eae10eb23e610d9e6b24",
            "llama": "85deda72593aa490a98d3a04de247b961ce9703187d6d701fb442906fc92d78c",
        }
        for model, expected in digests.items():
            trace = TRACE.parent / "lookahead" / f"{model}.jsonl"
            result = grammar_pairs.replay(trace, grammar_pairs.LOOKAHEAD)
            self.assertEqual(result["model"], model)
            self.assertEqual(result["sha256"], expected)
            self.assertEqual(result["device"], "Apple M4 Pro")
            self.assertEqual(result["native"], "8642541b255bfb5dc39cd351a178be09013a55d6")
            self.assertEqual(result["binary"],
                             "901f5cf5e8e5e28c837edb08fc1694d7b2ba86872e0a4409dd0490ba289f40b8")
            for workload in ("label", "id"):
                self.assertEqual(result[workload]["pairs"], 204)

    def test_preview_rejects_missing_work_or_work_in_the_control(self):
        original = (TRACE.parent / "lookahead/qwen.jsonl").read_text().splitlines()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace"
            for i, key, value, reason in [
                (1, "grammar_preview", 1, "preview in control"),
                (2, "forced_token", 0, "forced token accounting"),
                (3, "grammar_preview", 1, "forced token accounting"),
                (3, "samples", 3, "lookahead model calls"),
                (3, "advances", 15, "lookahead model calls"),
                (3, "submitted", 15, "lookahead model calls"),
            ]:
                with self.subTest(key=key):
                    rows = original.copy()
                    row = json.loads(rows[i])
                    row[key] = value
                    rows[i] = json.dumps(row)
                    path.write_text("\n".join(rows))
                    with self.assertRaisesRegex(ValueError, reason):
                        grammar_pairs.replay(path, grammar_pairs.LOOKAHEAD)

    def test_branch_comparison_rejects_a_different_valid_digit(self):
        from grammar_branch import compare

        def line(digit):
            return "branch output " + "1-" * 12 + digit + "-2" * 6 + "\n"

        self.assertEqual(compare(line("1"), line("1")), "1")
        with self.assertRaisesRegex(ValueError, "model choice changed"):
            compare(line("1"), line("7"))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            compare(line("1") * 2, line("1"))
