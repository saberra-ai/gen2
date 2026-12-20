import json
from pathlib import Path
import unittest

from hosts.replay import summarize


SAVED = Path(__file__).parent / "results/embedded/hosts"


def read(name):
    with (SAVED / f"{name}.jsonl").open() as log:
        return summarize(log)


class HostMessage(unittest.TestCase):
    def test_installed_clients_reuse_the_reported_token_count(self):
        for model in ("llama", "qwen"):
            for host in ("python", "node", "handed", "final-node"):
                report = read(f"{host}-{model}")
                self.assertLess(report["prepared"]["first_us"], report["ordinary"]["first_us"])

    def test_archived_early_checks_improve_both_delivery_metrics(self):
        for model in ("llama", "qwen"):
            for run in (1, 2):
                initial = read(f"base-{run}-{model}")["prepared"]
                early = read(f"early-{run}-{model}")["prepared"]
                for metric in ("first_us", "median_gap_us"):
                    self.assertLess(early[metric], initial[metric])

    def test_reject_unmatched_or_incomplete_results(self):
        lines = (SAVED / "handed-qwen.jsonl").read_text().splitlines()
        with self.assertRaises(ValueError):
            summarize(lines[1:])
        for index, field, value in ((0, "reuse", {"PreparedMessage": 1}),
                                    (1, "reuse", {"PreparedMessage": 1}),
                                    (0, "receipt", None), (0, "index", 4),
                                    (1, "outcome", "Cancelled"), (1, "first_us", -1)):
            changed = lines.copy()
            changed[index] = json.dumps({**json.loads(changed[index]), field: value})
            with self.assertRaises(ValueError):
                summarize(changed)
