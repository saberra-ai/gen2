import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

import one_shot


class OneShotTests(unittest.TestCase):
    def test_under_100_ms_excludes_warmups_and_exact_deadline(self):
        path = Path(__file__).parent / "results/embedded/decode/qwen-one-shot.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for pair in rows:
            for arm in one_shot.ARMS:
                for sample in pair[arm][1:-1]:
                    if sample["cap"] != 1:
                        continue
                    trial = sample["trial"] - int(arm == "candidate")
                    sample.update(first_us=99_999 if trial < 6 else 100_000,
                                  elapsed_us=99_999 if trial < 5 else 100_000,
                                  caller_us=99_999 if trial < 5 else 100_000,
                                  released_us=99_999 if trial < 4 else 100_000,
                                  barrier_us=99_999 if trial < 3 else 100_000)

        metrics = one_shot.summarize(rows)[1]
        self.assertEqual(metrics["first_us"]["under_100_ms"], [24, 30])
        self.assertEqual(metrics["caller_us"]["under_100_ms"], [18, 24])
        self.assertEqual(metrics["released_us"]["under_100_ms"], [12, 18])
        self.assertEqual(metrics["barrier_us"]["under_100_ms"], [6, 12])

    def test_caps_and_retained_conversation_on_both_models(self):
        folder = Path(__file__).parent / "results/embedded/decode"
        for name in ("qwen-one-shot", "qwen-one-shot-repeat", "llama-one-shot"):
            path = folder / f"{name}.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            summary = one_shot.summarize(rows)
            self.assertEqual(tuple(summary), (1, 4, 16))
            if name == "qwen-one-shot-repeat":
                self.assertEqual(summary[16]["released_us"]["paired_change_by_first_arm"],
                                 {"control": 2343, "candidate": -2129})
            pair = rows[2]
            candidate = pair["candidate"]
            first = candidate[7]
            self.assertEqual(first["cap"], 1)
            for obj, key, value, reason in (
                (pair, "order", ["candidate", "control"], "order"),
                (candidate[0], "baseline", True, "mixed"),
                (candidate[1], "batch", [8, 30], "workload"),
                (first, "advances", 1, "pass count"),
                (first["first"], "advance_us", 1, "first advance"),
                (first, "samples", True, "pass count"),
                (first, "output_sha256", candidate[9]["output_sha256"], "output"),
                (first, "barrier_us", 0, "clocks"),
                (first, "sessions", 2, "lifetime"),
                (candidate[-1]["resumed"], "reuse", "Cold", "retained prefix"),
                (pair["control"][7], "advances", 0, "pass count"),
                (pair["control"][-1]["resumed"], "reuse", {"WarmAppend": 1}, "eviction"),
            ):
                with self.subTest(name=name, key=key):
                    old = obj[key]
                    obj[key] = value
                    try:
                        with self.assertRaisesRegex(ValueError, reason):
                            one_shot.summarize(rows)
                    finally:
                        obj[key] = old


class ContextTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).parent / "results/embedded/decode/qwen-one-shot.jsonl"
        self.rows = []
        for index, line in enumerate(path.read_text().splitlines()):
            pair = json.loads(line)
            candidate = pair["candidate"]
            candidate[0]["initial"]["context_us"] = 1
            candidate[-1]["resumed"]["context_us"] = None
            for sample in candidate[1:-1]:
                scale = (index + 1) * sample["cap"]
                trial = sample["trial"]
                first = (1, 1, 10, 20, 30, 40, 50)[trial] * scale
                context = (1, 1, 8, 2, 6, 12, 20)[trial] * scale
                sample.update(context_us=context, first_us=first, elapsed_us=first,
                              caller_us=first + 1, released_us=first, barrier_us=first + 2)
            self.rows.append(dict(binary=pair["binaries"]["candidate"], launch=index,
                                  candidate=candidate))

    def test_record_six_candidate_launches(self):
        binary = Path("candidate")
        launches = [row["candidate"] for row in self.rows]
        with TemporaryDirectory() as folder, patch.object(one_shot, "digest", return_value=self.rows[0]["binary"]), \
                patch.object(one_shot, "launch", side_effect=launches) as launch:
            path = Path(folder) / "contexts.jsonl"
            one_shot.run_contexts(path, binary)
            self.assertEqual(launch.call_args_list, [call(binary, False)] * 6)
            self.assertEqual([json.loads(line) for line in path.read_text().splitlines()], self.rows)

    def test_scored_calls_and_launch_medians(self):
        summary = one_shot.summarize_contexts(self.rows)
        self.assertEqual(tuple(summary), (1, 4, 16))
        for cap, metrics in summary.items():
            self.assertEqual(metrics["context_fraction"],
                             dict(median=0.3, min_launch_median=0.3, max_launch_median=0.3))
            self.assertEqual(metrics["first_us"]["min_launch_median"], 30 * cap)
            self.assertEqual(metrics["caller_us"]["max_launch_median"], 180 * cap + 1)
            self.assertEqual(metrics["context_us"]["max_launch_median"], 48 * cap)
            self.assertEqual(metrics["first_us"]["median"], 85 * cap)

    def test_invalid_launches(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1], self.rows[::-1],
                     [dict(row, binary="bad") for row in self.rows]):
            with self.assertRaises(ValueError):
                one_shot.summarize_contexts(rows)
        row = self.rows[0]
        for change in (dict(binary="0" * 64), dict(launch=False), dict(candidate=[]),
                       dict(candidate=row["candidate"][:-1])):
            with self.assertRaises(ValueError):
                one_shot.summarize_contexts([dict(row, **change), *self.rows[1:]])

    def test_invalid_context_timings(self):
        candidate = self.rows[2]["candidate"]
        for obj in (candidate[0]["initial"], candidate[1], candidate[7], candidate[-1]["resumed"]):
            old = obj.pop("context_us")
            with self.assertRaisesRegex(ValueError, "context timing"):
                one_shot.summarize_contexts(self.rows)
            for value in (True, 0, -1, 1.5, 10**12, None if old is not None else 1):
                obj["context_us"] = value
                with self.assertRaisesRegex(ValueError, "context timing"):
                    one_shot.summarize_contexts(self.rows)
            obj["context_us"] = old
