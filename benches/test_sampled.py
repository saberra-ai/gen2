import unittest
from sampled_run import summarize


class Sampled(unittest.TestCase):
    def series(self):
        return [[dict(version=1, pair=i, native_first=i % 2 == 0, prompt_tokens=37,
                      decode_intervals=127, native_us=10000, embedded_us=10200,
                      offload={"layers": 29}, native_revision="a" * 40, optimized=True)
                 for i in range(1, 35)] for _ in range(3)]

    def test_matched_medians(self):
        result = summarize(self.series(), "a" * 40)
        self.assertAlmostEqual(result["overhead_percent"], 100 * (1 - 10000 / 10200))
        self.assertTrue(result["within_target"])
        self.assertFalse(summarize(self.series()[:1], "a" * 40)["within_target"])

    def test_incompatible_pairs_are_rejected(self):
        for field, value in [("prompt_tokens", 39), ("native_us", 0), ("native_first", True),
                             ("native_revision", None), ("offload", {}), ("optimized", False)]:
            rows = self.series()
            rows[-1][0][field] = value
            with self.assertRaises(ValueError):
                summarize(rows, "a" * 40)
