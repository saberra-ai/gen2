import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import context_reuse as bench
from one_shot import PINS


def launch(pair, reuse):
    model = "qwen3-0.6b"
    head = dict(model=model, sha256=PINS[model]["sha256"], native=bench.NATIVE, debug=False,
                offload='GpuOffload { layers: 29, total: 29, backend: Some("MTL") }',
                reuse=reuse, initial=dict(reuse="Cold", sessions=1))
    rows = [head]
    for trial in range(7):
        for index in ([0, 1, 2] if trial % 2 == 0 else [2, 1, 0]):
            cap = (1, 4, 16)[index]
            case = (trial + index) % 3
            text = " ".join([("apple", "blue", "green")[case]] * cap)
            hit = reuse and len(rows) > 1
            first = 500 if trial < 2 else 100_000 - (pair + 1 if reuse else 0)
            rows.append(dict(trial=trial, cap=cap, case=case, prompt=38, batch=[38], tokens=cap,
                             output_sha256=hashlib.sha256(text.encode()).hexdigest(),
                             samples=cap, advances=cap-1, sessions=1, kv_reuse="Cold",
                             first_us=first, caller_us=first+cap, released_us=first+2,
                             barrier_us=first+cap+3, create_us=None if hit else 100,
                             reset_us=1 if reuse else None, reuse_us=0 if hit else None))
    return [*rows, dict(resumed=dict(reuse=dict(WarmAppend=39), sessions=1))]


class ContextReuseTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(binary="a"*64, pair=i, control=launch(i, False), reuse=launch(i, True),
                          order=["reuse", "control"] if i % 2 else ["control", "reuse"])
                     for i in range(6)]

    def test_archived_results(self):
        root = Path(__file__).parent / "results/embedded/decode"
        for model, first, caller, barrier in (
            ("qwen", 17929, 72881, 75386),
            ("llama", 74262, 241780, 243861),
        ):
            summary = bench.replay(root / f"{model}-reuse.jsonl")
            self.assertEqual(summary[1]["first_us"]["p95"][1], first)
            self.assertEqual(summary[16]["caller_us"]["p95"][1], caller)
            self.assertEqual(summary[16]["barrier_us"]["p95"][1], barrier)
            for cap in (1, 4):
                for clock in ("caller_us", "barrier_us"):
                    metric = summary[cap][clock]
                    self.assertEqual(metric["faster_launches"], 6)
                    control, reused = metric["p95"]
                    self.assertLessEqual(reused, 0.90 * control)

    def test_record_and_replay(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "pairs.jsonl"
            launches = [row[arm] for row in self.rows for arm in row["order"]]
            with patch.object(bench, "launch", side_effect=launches) as capture:
                bench.run(path, Path(__file__))
                self.assertEqual([call.args[1] for call in capture.call_args_list],
                                 [False, True, True, False] * 3)
            summary = bench.replay(path)
        self.assertEqual(tuple(summary), (1, 4, 16))
        for cap, metrics in summary.items():
            self.assertEqual(metrics["first_us"]["under_100_ms"], [0, 30])
            self.assertEqual(metrics["caller_us"]["median"], [100_000+cap, 99_996.5+cap])
            self.assertEqual(metrics["released_us"]["p95"], [100_002, 100_001])
            self.assertEqual(metrics["barrier_us"]["paired_change"], -3.5)
            self.assertEqual(metrics["first_us"]["launch_median_range"], [-6, -1])

    def test_missing_launch_or_call(self):
        for rows in (self.rows[:-1], self.rows[::-1], self.rows * 2):
            with self.assertRaises(ValueError):
                bench.summarize(rows)
        for i in (0, 1, 8, 22):
            rows = self.rows[2]["reuse"].copy()
            rows.pop(i)
            with patch.dict(self.rows[2], reuse=rows), self.assertRaises(ValueError):
                bench.summarize(self.rows)

    def test_invalid_evidence_including_warmups(self):
        pair = self.rows[1]
        reuse = pair["reuse"]
        for obj, key, value in (
            (pair, "binary", "b"*64), (pair, "order", ["control", "reuse"]),
            (reuse[0], "native", "1"*40), (reuse[0], "sha256", "2"*64),
            (reuse[0], "reuse", False), (reuse[0], "debug", True),
            (reuse[1], "create_us", 0), (reuse[1], "create_us", 501),
            (reuse[2], "reuse_us", 501), (reuse[2], "reset_us", 503),
            (reuse[1], "create_us", None), (reuse[1], "reuse_us", 1),
            (reuse[2], "reset_us", None), (reuse[3], "reuse_us", -1),
            (reuse[4], "create_us", 10), (pair["control"][1], "reset_us", 1),
            (reuse[5], "output_sha256", "0"*64), (reuse[6], "case", 2),
            (reuse[7], "samples", True), (reuse[8], "advances", 4),
            (reuse[9], "batch", [37]), (reuse[10], "kv_reuse", "Warm"),
            (reuse[11], "first_us", False), (reuse[12], "released_us", 0),
            (reuse[13], "caller_us", 1), (reuse[14], "barrier_us", 1.5),
            (reuse[-1]["resumed"], "reuse", "Cold"),
        ):
            with self.subTest(key=key), patch.dict(obj, {key: value}), self.assertRaises(ValueError):
                bench.summarize(self.rows)
        del reuse[7]["reset_us"]
        with self.assertRaises(ValueError):
            bench.summarize(self.rows)
