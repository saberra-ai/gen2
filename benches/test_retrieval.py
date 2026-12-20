import json
import unittest
from copy import deepcopy

from retrieval import SAMPLES, validate


class RetrievalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [json.loads(line) for line in SAMPLES.read_text().splitlines()]

    def test_recorded_run(self):
        validate(self.rows)

    def test_paired_launches(self):
        for rows in (self.rows[:-1], self.rows[::-1], self.rows[:2] * 10):
            with self.assertRaises(ValueError):
                validate(rows)

    def test_invalid_sample(self):
        for path, value in [
            (("sha256", "binary"), "0" * 64),
            (("scope",), "Generation"),
            (("after", "waiters"), 1),
            (("after", "contended_grants"), 0),
            (("after", "retrieval_grants"), 241),
            (("busy", 0, "retrieval_grants"), 243),
            (("busy", 1, "both_running"), 1),
            (("idle", 0, "queue_us"), -1),
            (("idle", 0, "finished_us"), 1),
            (("busy", 2, "output"), 3),
        ]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                rows = deepcopy(self.rows)
                target = rows[1]
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                validate(rows)
