import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import matrix
import models


class Install(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name)
        env = patch.dict(os.environ, GEN2_HOME=directory.name)
        env.start()
        self.addCleanup(env.stop)
        self.file = self.home / "model.gguf"
        self.manifest = self.home / "approval.json"

    def approve(self, data):
        self.file.write_bytes(data)
        entry = dict(id="base", license="test only", version=1, bytes=len(data),
                     sha256=hashlib.sha256(data).hexdigest())
        self.manifest.write_text(json.dumps(entry))
        return entry

    def install(self):
        return models.change(SimpleNamespace(action="install", manifest=self.manifest, source=str(self.file)))

    def test_update_rollback_and_repair(self):
        one = self.approve(b"GGUF-one")
        self.install()
        two = self.approve(b"GGUF-two")
        self.install()
        self.install()
        self.assertEqual(models.catalog()["models"][0]["sha256"], two["sha256"])
        models.change(SimpleNamespace(action="rollback", id="base"))
        self.assertEqual(models.catalog()["models"][0]["sha256"], one["sha256"])
        models.local(two).write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            models.change(SimpleNamespace(action="rollback", id="base"))
        self.assertEqual(models.catalog()["models"][0]["sha256"], one["sha256"])
        self.install()
        self.assertEqual(models.local(two).read_bytes(), b"GGUF-two")

    def test_wrong_size_for_active_digest_preserves_published_object(self):
        active = self.approve(b"GGUF-old")
        self.install()
        self.manifest.write_text(json.dumps(dict(active, bytes=7)))
        with self.assertRaises(ValueError):
            self.install()
        models.verify(models.local(active), active)
        self.assertEqual(models.catalog()["models"][0]["sha256"], active["sha256"])

    def test_failed_download_cannot_activate(self):
        old = self.approve(b"GGUF-old")
        self.install()
        self.approve(b"GGUF-new")
        self.file.write_bytes(b"GGUF-bad")
        with self.assertRaises(ValueError):
            self.install()
        self.assertEqual(models.catalog()["models"][0]["sha256"], old["sha256"])

    def test_interrupted_range_resumes_at_verified_offset(self):
        dest = self.home / "object.part"
        dest.write_bytes(b"GGUF")
        reply = io.BytesIO(b"1234")
        reply.status = 206
        reply.url = "https://example.org/model"
        reply.headers = {"Content-Range": "bytes 4-7/8"}
        with patch("urllib.request.urlopen", return_value=reply) as send:
            models.fetch(reply.url, dest, 8)
            self.assertEqual(send.call_args.args[0].headers["Range"], "bytes=4-")
        self.assertEqual(dest.read_bytes(), b"GGUF1234")

    def test_invalid_id_and_length(self):
        valid = self.approve(b"GGUF")
        for fields in (dict(id="../x"), dict(bytes=True), dict(sha256="abc"), dict(license=None)):
            with self.assertRaises(ValueError):
                models.approved({**valid, **fields})

    def test_doctor_reports_unavailable_library_to_automation(self):
        cli = Path(__file__).resolve().parents[2] / "gen2"
        env = dict(os.environ, GEN2_LIBRARY=str(self.home / "absent"))
        result = subprocess.run([cli, "doctor"], env=env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("recovery", json.loads(result.stdout))

    def test_replay_with_budget_and_context(self):
        plan = self.home / "saved.json"
        plan.write_text(json.dumps(dict(
            version=1, plan=dict(selected=None, candidates=[]),
            alternative_input=dict(budget_mb=2048, context=1024),
            alternative=dict(selected="small", candidates=[]))))
        cli = Path(__file__).resolve().parents[2] / "gen2"
        result = subprocess.check_output([cli, "replay", plan], text=True)
        self.assertIn("2048 MiB and 1024 context tokens", result)
        self.assertIn("changed from none to small", result)

    def test_replay_without_library_or_weights(self):
        plan = self.home / "plan.json"
        plan.write_text(json.dumps(dict(version=1, plan=dict(selected=None, candidates=[]))))
        cli = Path(__file__).resolve().parents[2] / "gen2"
        out = subprocess.check_output([cli, "replay", plan], text=True, cwd=self.home)
        self.assertIn("Selected  none", out)


def report(duration=200):
    row = dict.fromkeys(matrix.METRICS, duration)
    row.update(cold_tokens=8, warm_tokens=8)
    return dict(version=1, complete=True, rounds=5, samples={"one": [row]*5},
                hardware={"device": "a"}, config={"tokens": 8})


class Compare(unittest.TestCase):
    def test_threshold_and_regression(self):
        self.assertFalse(matrix.compare(report(), report(220), 10)["regressions"])
        self.assertEqual(len(matrix.compare(report(), report(221), 10)["regressions"]), 4)

    def test_mismatch_and_missing_samples(self):
        for change in (dict(complete=False), dict(rounds=6), dict(hardware={}),
                       dict(samples={}), dict(version=2), dict(config={"tokens": 7})):
            with self.assertRaises(ValueError):
                matrix.compare(report(), {**report(), **change}, 10)


if __name__ == "__main__":
    unittest.main()
