"""Replay the archived timer and native readiness comparisons."""
import json
from pathlib import Path
from statistics import median
import unittest


SAVED = Path(__file__).parent / "results/embedded/hosts/wait"
LAUNCHES = {"timer": ("timer", 30), "wait": ("wait", 30), "repeat": ("timer", 40)}


def read(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        if "prepare_us" in row:
            row["including_preparation"] = row["first_us"] + row["prepare_us"]
        row["first_gap"] = row["first_us"] - row["runtime_first_us"]
        row["finish_gap"] = row["finish_us"] - row["runtime_us"]
    return rows


def summarize(rows, field):
    values = sorted(row[field] for row in rows)
    return median(values), values[(95 * len(values) - 1) // 100]


class HostWait(unittest.TestCase):
    def test_archived_delivery(self):
        self.check_launches(SAVED)

    def test_archived_prepared_delivery(self):
        self.check_launches(SAVED / "prepared")

    def check_launches(self, directory):
        for model in ("qwen", "llama"):
            for name, (first, pairs) in LAUNCHES.items():
                with self.subTest(model=model, launch=name):
                    rows = read(directory / f"{model}-{name}.jsonl")
                    second = "wait" if first == "timer" else "timer"
                    expected = [(i, arm) for i in range(pairs) for arm in
                                ((first, second) if i % 2 == 0 else (second, first))]
                    self.assertEqual([(r["pair"], r["arm"]) for r in rows], expected)
                    for r in rows:
                        self.assertEqual(r["events"], 10)
                        if directory == SAVED:
                            self.assertEqual(r["reuse"], "Cold")
                        else:
                            tokens = 94 if model == "qwen" else 107
                            self.assertEqual(r["reuse"], {"PreparedMessage": tokens})
                            self.assertGreater(r["prepare_us"], 0)
                        self.assertGreaterEqual(r["polls"], r["events"] + 1)
                        self.assertTrue(0 < r["runtime_first_us"] <= r["runtime_us"] <= r["finish_us"])
                        self.assertTrue(0 <= r["first_gap"] and r["first_us"] <= r["finish_us"])

    def test_nearest_rank_and_paired_savings(self):
        timer = [{"t": n} for n in range(1, 101)]
        wait = [{"t": 50}] * 100
        self.assertEqual(summarize(timer, "t"), (50.5, 95))
        self.assertEqual(savings(timer, wait, "t"), 0.5)


def savings(timer, wait, field):
    return median(a[field] - b[field] for a, b in zip(timer, wait, strict=True))


def show(directory):
    for model in ("qwen", "llama"):
        for order in (["timer"], ["wait"], ["repeat"], list(LAUNCHES)):
            rows = [r for name in order for r in read(directory / f"{model}-{name}.jsonl")]
            print(directory.name, model, order)
            fields = ["first_gap", "finish_gap", "polls", "first_us", "finish_us"]
            if directory != SAVED:
                fields.extend(["prepare_us", "including_preparation"])
            for field in fields:
                timer, wait = ([r for r in rows if r["arm"] == arm] for arm in ("timer", "wait"))
                delta = savings(timer, wait, field)
                print(field, summarize(timer, field), summarize(wait, field), delta)


if __name__ == "__main__":
    show(SAVED)
    show(SAVED / "prepared")
