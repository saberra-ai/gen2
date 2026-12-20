import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from hosts.deployed_tickets import replay as replay_consumer
from hosts.route_tickets import approvals, results


SAVED = Path(__file__).parent / "results/embedded/hosts/classify/routing"


class TicketRouting(unittest.TestCase):
    def test_qualification_does_not_guarantee_held_out_quality(self):
        report = results(SAVED)
        for mode in ("ordinary", "prepared"):
            letters = report[f"letters {mode}"]
            words = report[f"words {mode}"]
            self.assertEqual(letters["correct"], 4)
            self.assertFalse(letters["meets_floor"])
            self.assertEqual(words["correct"], 6)
            self.assertTrue(words["meets_floor"])
        self.assertEqual(report["words prepared"]["correct_under_100ms"], 6)
        self.assertEqual(report["words prepared"]["serial_correct_under_100ms"], 0)

    def test_reviewed_catalog_preserves_decisions_but_misses_the_consumer_floor(self):
        for archive in ("repeat", "optimized"):
            with self.subTest(archive=archive):
                self.check_consumer(SAVED / archive)

    def check_consumer(self, directory):
        lines = (directory / "consumer.jsonl").read_text().splitlines()
        runs = replay_consumer(directory, lines)
        self.assertEqual([r["correct"] for r in runs], [2, 2, 2, 2])
        with self.assertRaisesRegex(ValueError, "missed the quality floor"):
            replay_consumer(directory, lines, require_floor=True)
        for key, value in (("quality", 85), ("verified_sha256", "0" * 64), ("gpu_layers", 1)):
            other = json.loads(lines[1])
            other["plan"]["candidates"][0][key] = value
            other["trace"]["attempts"][0]["explanation"] = other["plan"]
            with self.assertRaisesRegex(ValueError, "changed score, file or configuration"):
                replay_consumer(directory, [lines[0], json.dumps(other)] + lines[2:])
        other = json.loads(lines[1])
        other["rows"][0]["reply"] = "billing"
        with self.assertRaisesRegex(ValueError, "changed answer"):
            replay_consumer(directory, [lines[0], json.dumps(other)] + lines[2:])
        with self.assertRaisesRegex(ValueError, "expected two pairs"):
            replay_consumer(directory, lines[:-1])

    def test_new_selection_requires_every_measured_digest(self):
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            approvals(SAVED, require_digests=True)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            shutil.copy(SAVED / "models.json", path)
            repeat = SAVED / "repeat"
            self.assertEqual(approvals(repeat, require_digests=True), approvals(SAVED))
            self.assertEqual(results(repeat)["words prepared"]["correct"], 6)
            self.assertFalse(results(repeat)["letters prepared"]["meets_floor"])
            runs = list(map(json.loads, (repeat / "qualification.jsonl").read_text().splitlines()))
            log = path / "qualification.jsonl"
            runs[-1]["model_sha256"] = "0" * 64
            log.write_text("\n".join(map(json.dumps, runs)))
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                approvals(path, require_digests=True)

    def test_verifier_rejects_changed_artifacts_scores_or_attempts(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            shutil.copy(SAVED / "qualification.jsonl", path)
            shutil.copy(SAVED / "models.json", path)
            lines = (SAVED / "held.jsonl").read_text().splitlines()
            for key, value in (("verified_sha256", "0" * 64), ("quality", 100), ("reasons", ["Context"])):
                row = json.loads(lines[0])
                row["plan"]["candidates"][0][key] = value
                row["trace"]["attempts"][0]["explanation"] = row["plan"]
                (path / "held.jsonl").write_text("\n".join([json.dumps(row)] + lines[1:]))
                with self.assertRaisesRegex(ValueError, "score or artifact"):
                    results(path)
            row = json.loads(lines[0])
            row["trace"]["commits"][0]["attempt"] = 2
            (path / "held.jsonl").write_text("\n".join([json.dumps(row)] + lines[1:]))
            with self.assertRaisesRegex(ValueError, "committed load"):
                results(path)
