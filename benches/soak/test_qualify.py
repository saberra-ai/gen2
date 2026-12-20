import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from qualify import digest, profile, progress, run, verify, write


SMOKE = Path(__file__).resolve().parents[1] / "results/embedded/soak/heap/first-event.jsonl"


class ProcessEvidence(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        write(self.root / "process.json", dict(pid=15, started_utc=100.0))
        self.log = self.root / "run.jsonl"
        self.log.write_bytes(SMOKE.read_bytes())
        self.profile = dict(system="Darwin", machine="arm64", seconds=0, gpu_layers=0,
                            model="qwen3-0.6b", binary_sha256="a" * 64, model_sha256="b" * 64)
        self.exit = dict(code=0, elapsed_ms=30000, log_sha256=digest(self.log),
                         binary_sha256="a" * 64, model_sha256="b" * 64)

    def evidence(self):
        write(self.root / "profile.json", self.profile)
        write(self.root / "exit.json", self.exit)

    def test_incomplete_prefix_can_never_produce_a_qualified_summary(self):
        rows = self.log.read_bytes().splitlines(keepends=True)
        self.log.write_bytes(b"".join(rows[:3]) + rows[3][:100])
        write(self.root / "profile.json", self.profile)
        result = progress(self.root, self.profile)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["cycles"], 2)
        self.assertEqual(result["growth"], {})
        self.assertEqual(result["pressure_trims"], 2)
        self.assertEqual(result["analyzed"], 6)
        self.assertIn("heap", result)
        self.assertTrue(result["partial_line"])
        with self.assertRaisesRegex(ValueError, "no process exit"):
            verify(self.root, self.profile)
        self.log.write_bytes(b"".join(rows[:3]) + b"bad row\n")
        with self.assertRaises(ValueError):
            progress(self.root, self.profile)

    def test_progress_checks_the_profile_and_each_checkpoint(self):
        rows = self.log.read_bytes().splitlines(keepends=True)
        write(self.root / "profile.json", self.profile)
        with self.assertRaisesRegex(ValueError, "teardown"):
            progress(self.root, self.profile)
        with self.assertRaisesRegex(ValueError, "profile"):
            progress(self.root, dict(self.profile, seconds=86400))
        self.log.write_bytes(rows[0])
        with self.assertRaisesRegex(ValueError, "timed"):
            progress(self.root, self.profile)
        changed = json.loads(rows[1])
        changed["idle_mb"] = 1
        self.log.write_bytes(rows[0] + json.dumps(changed).encode() + b"\n")
        with self.assertRaisesRegex(ValueError, "unreleased"):
            progress(self.root, self.profile)
        write(self.root / "exit.json", dict(code=101))
        with self.assertRaisesRegex(ValueError, "exit"):
            progress(self.root, self.profile)

    def test_replay_requires_successful_process_and_matching_request(self):
        write(self.root / "profile.json", self.profile)
        with self.assertRaisesRegex(ValueError, "no process exit"):
            verify(self.root, self.profile)
        write(self.root / "exit.json", self.exit)
        self.assertEqual(verify(self.root, self.profile)["cycles"], 2)
        for update in (dict(seconds=259200), dict(gpu_layers=29), dict(model_sha256="c" * 64)):
            with self.assertRaisesRegex(ValueError, "profile"):
                verify(self.root, dict(self.profile, **update))

    def test_missing_or_invalid_process_record_is_incomplete(self):
        self.evidence()
        process = self.root / "process.json"
        process.unlink()
        with self.assertRaises(FileNotFoundError):
            verify(self.root, self.profile)
        for pid, started in [(0, 100), (True, 100), (1, None), (1, -1), (1, float("inf"))]:
            process.write_text(json.dumps(dict(pid=pid, started_utc=started)))
            with self.assertRaisesRegex(ValueError, "process record"):
                verify(self.root, self.profile)

    def test_invalid_record_types(self):
        self.evidence()
        for name in ("exit", "process"):
            (self.root / f"{name}.json").write_text("null")
            with self.assertRaisesRegex(ValueError, f"invalid {name} record"):
                verify(self.root, self.profile)

    def test_rejects_failed_or_changed_evidence(self):
        write(self.root / "profile.json", self.profile)
        for update in (dict(code=101), dict(code=False), dict(binary_sha256="f" * 64),
                       dict(model_sha256="e" * 64), dict(elapsed_ms=100)):
            with self.subTest(update=update), self.assertRaises(ValueError):
                (self.root / "exit.json").write_text(json.dumps(dict(self.exit, **update)))
                verify(self.root, self.profile)
        (self.root / "exit.json").write_text(json.dumps(self.exit))
        self.log.write_bytes(self.log.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "log changed"):
            verify(self.root, self.profile)

    def test_real_duration_and_recorded_time_must_both_qualify(self):
        self.profile["seconds"] = 259200
        self.evidence()
        with self.assertRaisesRegex(ValueError, "before the requested duration"):
            verify(self.root, self.profile)
        self.exit.update(elapsed_ms=259200000)
        (self.root / "exit.json").write_text(json.dumps(self.exit))
        with self.assertRaisesRegex(ValueError, "less than 72 hours"):
            verify(self.root, self.profile)

    def test_rejects_an_unpinned_model_before_launch(self):
        with self.assertRaisesRegex(ValueError, "wrong model"):
            profile(self.log, self.log, "qwen3-0.6b", "smoke", 0)

    def test_archived_smoke_replays_exactly(self):
        directory = SMOKE.parent / "qualified-smoke"
        expected = json.loads((directory / "profile.json").read_text())
        result = verify(directory, expected)
        self.assertEqual(result, json.loads((directory / "summary.json").read_text()))
        self.assertEqual(result["status"], "smoke")
        self.assertEqual(result["cycles"], 2)
        self.assertEqual(result["analyzed"], 6)
        self.assertEqual(result["pressure_trims"], 2)

    def test_existing_directory_is_untouched(self):
        before = self.log.read_bytes()
        with self.assertRaises(FileExistsError):
            run(self.root, self.log, self.log, self.profile)
        self.assertEqual(self.log.read_bytes(), before)
