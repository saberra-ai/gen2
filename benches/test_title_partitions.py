from pathlib import Path
import unittest

from title_partitions import check_public, native, replay
from titles import read

ROOT = Path(__file__).parent / "results/embedded/energy/replies/independent/titles/partitions"
TREASURES = '"Treasures of the Quiet Cove"'
SHORES = '"Shores of Silence: The Pirate\'s Secret"'


class TitlePartitions(unittest.TestCase):
    def test_public_titles_and_timings(self):
        summary = replay(ROOT)
        # Responsive counts by final size (1, 2, 3, 8, 9), Created then Reused.
        expected = [
            ((3, 1, 8, 16, 2), (2, 2, 4, 19, 3)),
            ((5, 1, 9, 14, 1), (4, 2, 7, 16, 1)),
            ((8, 2, 8, 11, 1), (5, 4, 11, 9, 1)),
            ((0, 2, 28, 0, 0), (0, 1, 29, 0, 0)),
            ((0, 1, 29, 0, 0), (0, 0, 30, 0, 0)),
        ]
        for launch, counts in enumerate(expected, 1):
            arms = {(r["policy"], r["context"]): r["titles_by_last_batch"]
                    for r in summary["public"][f"public-{launch}"]}
            for context, totals in zip(("Created", "Reused"), counts):
                self.assertEqual(arms["FirstText", context], {59: {TREASURES: 30}})
                self.assertEqual(arms["Responsive", context], {
                    size: {SHORES if size <= 2 else TREASURES: n}
                    for size, n in zip((1, 2, 3, 8, 9), totals) if n
                })
        self.assertEqual([r["first_under_100"] for r in summary["pooled"]], [0, 0, 82, 147])
        self.assertEqual([r["completion_under_100"] for r in summary["pooled"]], [0] * 4)
        self.assertEqual(summary["pooled"][3]["hypothetical_under_100"],
                         {"zero_to_first": 68, "half_after_first": 0, "both": 149})
        clocks = ("first", "after_first", "completion")
        self.assertEqual({
            (r["policy"], r["context"]): tuple(r[f"{c}_{stat}_us"] for c in clocks for stat in ("median", "p95"))
            for r in summary["pooled"]
        }, {
            ("Responsive", "Created"): (167293, 221903, 104710, 157860, 280157.5, 377191),
            ("Responsive", "Reused"): (143604, 205232, 103865, 144185, 252892, 353186),
            ("FirstText", "Created"): (97375, 127634, 102453, 153464, 203206, 289194),
            ("FirstText", "Reused"): (75779, 95034, 101730, 141900, 177816, 231642),
        })

    def test_native_second_token(self):
        result = replay(ROOT)["native"]
        self.assertEqual(result["distinct_hashes_by_step"], [4, 4, 4])
        margins = {1: -0.0021514892578125, 2: -0.002460479736328125,
                   3: 0.0014133453369140625, 27: 0.0033397674560546875}
        hashes = {}
        self.assertEqual(len(result["partitions"]), 10)
        for row in result["partitions"]:
            last = row["batches"][-1]
            group = 27 if last >= 27 else min(last, 3)
            self.assertEqual(row["tre_minus_sh"], margins[group])
            self.assertEqual(row["step_two_winner"], "Sh" if last <= 2 else "Tre")
            self.assertEqual(row["prefixes"], {'"Shores' if last <= 2 else '"Treasures': 36})
            digest = row["step_two_sha256"]
            self.assertEqual(hashes.setdefault(group, digest), digest)
        self.assertEqual(len(set(hashes.values())), 4)

    def test_reject_corrupt_public_capture(self):
        for index, path, value in (
            (0, "file", "other"), (0, "native", "other"), (0, "offload.layers", 28),
            (4, "group", 0), (4, "policy", "FirstText"), (1, "context", "Created"),
            (0, "prompt", "other"), (0, "kv", "Warm"), (0, "create.calls", 0),
            (1, "reuse", None), (0, "outcome", "Length"), (0, "tokens", 33),
            (0, "batches", [8] * 7), (0, "batches", [9, 8, 8, 9, 8, 9, 8]),
            (2, "batches", [8, 51]), (0, "prefill.calls", 1), (0, "prefill.submitted_tokens", 58),
            (0, "first_us", 1), (0, "completion_us", 1),
        ):
            with self.subTest(path=path, value=value):
                rows = read(ROOT / "public-1.jsonl")
                target = rows[index]
                *keys, field = path.split(".")
                for key in keys:
                    target = target[key]
                target[field] = value
                with self.assertRaises(ValueError):
                    check_public(rows)
        rows = read(ROOT / "public-1.jsonl")
        rows[0]["text"] = '"A different title"'
        check_public(rows)
        with self.assertRaises(ValueError):
            check_public(rows[:-1])

    def test_reject_corrupt_native_capture(self):
        for path, value in (
            ("native_revision", "other"), ("batches", [59]), ("prompt_ids.10", 1),
            ("steps.1.step", 0), ("steps.1.top.0.logit", float("inf")),
            ("steps.1.top.1.logit", float("nan")), ("steps.1.top.0.logit", 14),
            ("steps.1.top.0.logit", 16), ("steps.1.top.1.id", 66875),
            ("steps.1.top.0.piece", "Other"), ("steps.1.token_id", 2059),
            ("steps.0.sha256", "bad"), ("steps.2.sha256", "0" * 64),
            ("token_ids.1", 2059), ("text", "other"),
        ):
            with self.subTest(path=path, value=value):
                rows = read(ROOT / "native-1.jsonl")
                target = rows[0]
                *keys, field = [int(k) if k.isdigit() else k for k in path.split(".")]
                for key in keys:
                    target = target[key]
                target[field] = value
                with self.assertRaises(ValueError):
                    native([rows])


if __name__ == "__main__":
    unittest.main()
