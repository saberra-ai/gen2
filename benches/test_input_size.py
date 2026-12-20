from pathlib import Path
import unittest

from input_size import check, forward_error, nearest, predict, prompt, read, replay

ROOT = Path(__file__).parent / "results/embedded/energy/replies/independent/size"


class InputSize(unittest.TestCase):
    def test_two_launches_per_configuration(self):
        self.assertEqual(len({prompt(i) for i in range(1, 91)}), 90)
        for directory, guarded in ((ROOT / "initial", False), (ROOT, True)):
            result = replay(directory, guarded)
            self.assertEqual(len(result), 4)
            for contexts in result.values():
                for v in contexts.values():
                    self.assertEqual(v["coverage"], 30)
                    if guarded:
                        self.assertEqual(v["forecast_error"], v["guarded_replay_error"])

    def test_slowdown_in_initial_cpu_run(self):
        rows = read(ROOT / "initial/qwen.jsonl")
        for v in check(rows, "qwen", False, False).values():
            self.assertGreater(v["forward_error_bps"], 1500)
            self.assertGreater(v["forecast_error"], v["baseline_error"])
            self.assertEqual(v["guarded_replay_error"], v["baseline_error"])

    def test_validation_does_not_cross_the_window_boundary(self):
        def rows(small, large):
            return [dict(input_bucket=k, completion_us=t)
                    for k, t in [(1, small), (3, large)] for _ in range(15)]
        first, last = rows(100, 200), rows(100, 400)
        self.assertEqual(nearest(first, 2), (100, 30))
        self.assertIsNone(nearest(first, 5))
        self.assertEqual(forward_error(first, last), 2500)
        advice, selected = predict(first + last, 3, True)
        self.assertFalse(advice["applied"])
        self.assertEqual(selected, 100)
        self.assertEqual(advice["local_error_bps"], [0, 0])
        for small, expected in [(85, False), (86, True)]:
            history = rows(small, 2*small) + rows(100, 200)
            estimate, _ = predict(history, 3, True)
            self.assertEqual(estimate["applied"], expected)
        last[1]["input_bucket"] = 6
        self.assertIsNone(forward_error(first, last))

    def test_modified_measurements_and_forecasts_are_rejected(self):
        for i, path, new in (
            (3, ["input_bucket"], 11),
            (34, ["correct"], False),
            (42, ["tokens"], 10),
            (63, ["prediction"], None),
            (102, ["measurement", "Success", "decode_intervals"], 17),
            (121, ["forecast", "size_estimate"], {}),
            (144, ["forecast", "size_estimate", "forward_error_bps"], 123456),
            (175, ["forecast", "size_estimate", "applied"], None),
            (176, ["forecast", "size_estimate", "samples"], 1),
            (180, ["forecast_ns"], 0),
        ):
            with self.subTest(i=i, path=path):
                rows = read(ROOT / "metal-qwen.jsonl")
                target = rows[i]
                for field in path[:-1]:
                    target = target[field]
                target[path[-1]] = new
                with self.assertRaises(ValueError):
                    check(rows, "qwen", True, guarded=True)
