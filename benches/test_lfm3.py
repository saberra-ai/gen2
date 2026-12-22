import unittest
from pathlib import Path

from hosts.lfm3 import WORK, paired_schedule, replay
from hosts.window_costs import read


class Lfm3Runtime(unittest.TestCase):
    def setUp(self):
        self.rows = read(Path(__file__).parent / "results/embedded/hosts/lfm3/native.jsonl")

    def test_fresh_processes_and_decode(self):
        result = replay(self.rows, 5)
        self.assertEqual(set(result), set(WORK))
        for task, series in result.items():
            self.assertEqual((series["launches"], series["errors"]), (5, 0))
            if task in ("text", "cpu"):
                self.assertEqual(series["capped_streams"], 5)
                self.assertGreater(series["cancel_us"]["minimum"], 0)

    def test_trace_counts_the_shared_load_once_and_keeps_unobserved_phases_absent(self):
        def timing(us):
            return dict(calls=1, total_us=us, max_us=us)

        rows = self.rows[:len(WORK)]
        for row in rows:
            row.update(runtime_ready_us=1, load_commits=[
                dict(attempt=1, elapsed_us=20, native=dict(backend_init=timing(4),
                                                          weight_load=timing(15),
                                                          model_load=timing(14)))])
            cold, warm = row["turns"]
            cold["trace"] = dict(elapsed_us=25, native=dict(context_create=timing(20)))
            warm["trace"] = dict(elapsed_us=15, native=dict(context_reuse=timing(0)))

        summary = replay(rows, 1)["text"]
        self.assertEqual(summary["cold_finish_us"]["median"], rows[0]["turns"][0]["finish_us"])
        native = summary["native_us"]
        self.assertEqual(native["load"]["backend_init"]["observed"], 1)
        self.assertEqual(native["load"]["weight_load"]["median"], 15)
        self.assertEqual(native["load"]["model_load"]["median"], 14)
        self.assertEqual(native["cold"]["context_create"]["median"], 20)
        self.assertNotIn("context_create", native["warm"])
        self.assertEqual(native["warm"]["context_reuse"]["median"], 0)

        rows[0]["runtime_ready_us"] = rows[0]["load_us"]
        with self.assertRaises(ValueError):
            replay(rows, 1)
        rows[0]["runtime_ready_us"] = 1
        del rows[0]["turns"][1]["trace"]
        with self.assertRaises(ValueError):
            replay(rows, 1)

    def test_dependency_comparison(self):
        from hosts.lfm3_catalog import replay as replay_pairs
        root = Path(__file__).parent / "results/embedded/hosts/lfm3/v1.2.0"
        before, after, standalone = [
            read(root / (name + ".jsonl")) for name in ("before", "after", "standalone")
        ]
        self.assertNotEqual(before[0]["binary"], after[0]["binary"])
        self.assertEqual(after[0]["binary"], standalone[0]["binary"])
        control, final = read(root / "control.jsonl"), read(root / "final.jsonl")
        self.assertEqual(control[0]["binary"], before[0]["binary"])
        self.assertNotEqual(control[0]["binary"], final[0]["binary"])
        for rows in (before, after, standalone, control, final):
            summary = replay(rows, 5)
            self.assertTrue(all(r["errors"] == 0 for r in summary.values()))
            for task in ("text", "cpu"):
                self.assertEqual(summary[task]["capped_streams"], 5)
        for name in ("before", "after", "final"):
            replay_pairs(read(root / (name + "-catalog.jsonl")))
        streams = [iter(before), iter(after)]
        order = []
        for index, i, task in paired_schedule(5):
            row = next(streams[index])
            self.assertEqual((i, task), (row["round"], row["task"]))
            order.append(row["pid"])
        # These archived PIDs increased throughout the paired run.
        self.assertEqual(order, sorted(set(order)))

    def test_missing_first_output_and_corrupt_records(self):
        for change in [dict(model="other"), dict(pid=self.rows[1]["pid"]),
                       dict(binary="other"), dict(load_us=10**10)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                replay([dict(self.rows[0], **change), *self.rows[1:]], 5)
        with self.assertRaises(ValueError):
            replay(self.rows[:-1], 5)
        self.rows[0]["turns"][1]["text_bytes"] = 0
        with self.assertRaises(ValueError):
            replay(self.rows, 5)

    def test_failed_process_remains_in_count(self):
        self.rows[0]["error"] = "missing output"
        result = replay(self.rows, 5)["text"]
        self.assertEqual((result["launches"], result["errors"], result["capped_streams"]), (5, 1, 4))

    def test_catalog_compares_adjacent_pairs(self):
        from hosts.lfm3_catalog import replay as replay_pairs
        rows = read(Path(__file__).parent / "results/embedded/hosts/lfm3/paired.jsonl")
        summary = replay_pairs(rows)
        self.assertEqual(summary["paired_difference"]["first_us"]["median"], 1379951)
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaises(ValueError):
            replay_pairs(rows)
