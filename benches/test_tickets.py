import json
from pathlib import Path
import unittest

from hosts.ticket_results import replay, score


SAVED = Path(__file__).parent / "results/embedded/hosts/classify"


class Tickets(unittest.TestCase):
    def test_latency_and_correctness_of_every_pair(self):
        for name, ordinary in (("initial", 27), ("repeat", 20)):
            with (SAVED / f"{name}.jsonl").open() as stream:
                results = replay(stream)
            llama = results["llama-3.2-3b-instruct letters"]
            self.assertEqual(llama["ordinary"]["correct_under_100ms"], ordinary)
            self.assertEqual(llama["prepared"]["correct_under_100ms"], 33)
            self.assertEqual(llama["prepared"]["serial_correct_under_100ms"], 0)
            self.assertEqual(results["qwen3-0.6b letters"]["prepared"]["correct"], 12)
            self.assertEqual(results["qwen3-0.6b words"]["prepared"]["correct"], 13)

    def test_deadline_includes_stop_and_uses_each_turn(self):
        row = dict(reply="A", index=0, outcome="Stop", first_us=1, finish_us=99_999, prepare_us=1)
        report = score([row, dict(row, outcome="Length"), dict(row, reply="B")], False)
        self.assertEqual(report["correct_under_100ms"], 1)
        self.assertEqual(report["serial_correct_under_100ms"], 0)

    def test_missing_pairs_changed_answers_and_missing_receipts(self):
        lines = (SAVED / "initial.jsonl").read_text().splitlines()
        with self.assertRaisesRegex(ValueError, "missing pairs"):
            replay(lines[:-1])
        for update, reason in ((dict(reply="B"), "diverged"), (dict(receipt=None), "prepared"),
                               (dict(index=5), "ticket"), (dict(first_us=0), "delivery")):
            run = json.loads(lines[1])
            run["rows"][0].update(update)
            with self.assertRaisesRegex(ValueError, reason):
                replay([lines[0], json.dumps(run)] + lines[2:])
