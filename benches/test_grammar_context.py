import gzip
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from grammar_context import read_rows, replay
from grammar_decode import ROOT

TRACES = ROOT / "results/embedded/grammar/context/traces"


class CheckedContext(unittest.TestCase):
    def test_every_pair_checks_the_answer_and_the_native_work(self):
        result = replay(TRACES)
        for key in ("qwen_label", "qwen_id", "llama_label", "llama_id"):
            self.assertEqual(result[key]["pairs"], 102)
        self.assertEqual(result["qwen_label"]["answer"]["cleared"]["p95_us"], 26831)
        self.assertEqual(result["llama_id"]["released"]["cleared"]["p95_us"], 292560)

        last = result["llama_id"]["by_run"][-1]
        self.assertEqual(last["paired_saving_us"], 4145)
        self.assertGreater(last["cleared"]["p50_us"], last["fresh"]["p50_us"])

    def test_a_digest_alone_cannot_hide_a_skipped_prompt_or_dirty_context(self):
        entries = (TRACES / "launches.jsonl").read_text().splitlines()
        entry = json.loads(entries[1])
        name = entry["file"] + ".gz"
        rows = gzip.decompress((TRACES / name).read_bytes()).splitlines()
        with TemporaryDirectory() as tmp:
            for phase in ("context_reuse", "context_reset", "grammar_setup", "prefill"):
                with self.subTest(phase=phase):
                    modified = rows.copy()
                    row = json.loads(modified[-1])
                    if phase == "prefill":
                        row["native"][phase]["submitted_tokens"] -= 1
                    else:
                        del row["native"][phase]
                    modified[-1] = json.dumps(row).encode()
                    data = b"\n".join(modified)
                    (Path(tmp) / name).write_bytes(gzip.compress(data))
                    entry["sha256"] = hashlib.sha256(data).hexdigest()
                    with self.assertRaises(ValueError):
                        read_rows(Path(tmp), entry, "qwen", "cleared", 1, {})
