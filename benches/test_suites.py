"""Exercise the repo CLI without a toolchain or installed weights."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

CLI = Path(__file__).resolve().parents[1] / "gen2"


class Suites(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.output = self.root / "run"
        self.env = dict(os.environ, PATH=f"{self.root}{os.pathsep}{os.environ['PATH']}")
        self.env.pop("PIO_TEST_MODEL", None)
        self.model = self.root / "local text.gguf"

    def bench(self, suite, *flags):
        return subprocess.run([CLI, "bench", "--suite", suite, "--output", self.output, *flags],
                              cwd=self.root, env=self.env, capture_output=True, text=True)

    def test_dry_run_needs_no_model_and_writes_nothing(self):
        for suite, target in (("cold", "embedded_runtime"), ("parity", "backend_parity"),
                              ("contention", "fairness"), ("memory", "embedded_soak"),
                              ("cancellation", "responsiveness"), ("soak", "embedded_soak")):
            with self.subTest(suite=suite):
                run = self.bench(suite, "--dry-run")
                self.assertEqual(run.returncode, 0, run.stderr)
                plan = json.loads(run.stdout)
                self.assertIn("--offline", plan["build"])
                self.assertIn("--locked", plan["build"])
                self.assertEqual(plan["probe"][0], target)
                if suite == "memory":
                    self.assertEqual(plan["env"]["GEN2_SOAK_PRESSURE"], "1")
                self.assertFalse(self.output.exists())

    def test_soak_duration(self):
        for value, seconds in (("smoke", "0"), ("15", "15"), ("30s", "30"), ("2m", "120"), ("72h", "259200")):
            run = self.bench("soak", "--duration", value, "--dry-run")
            self.assertEqual(json.loads(run.stdout)["probe"], ["embedded_soak", seconds])
        self.assertEqual(self.bench("soak", "--duration", "-1", "--dry-run").returncode, 2)
        self.assertEqual(self.bench("cold", "--duration", "1m", "--dry-run").returncode, 2)

    def test_preflight_errors_create_no_evidence(self):
        self.assertNotEqual(self.bench("cold").returncode, 0)
        self.model.touch()
        self.env.update(PIO_TEST_MODEL=str(self.model), GEN2_LLAMA_BENCH=str(self.root / "missing"))
        self.assertIn("pinned", self.bench("contention").stderr)
        self.assertIn("build-llama-bench.sh", self.bench("parity").stderr)
        self.assertFalse(self.output.exists())

    def install_probe(self, name, script):
        self.model.touch()
        self.env["PIO_TEST_MODEL"] = str(self.model)
        probe = self.root / name
        probe.write_text("#!/bin/sh\n" + script)
        probe.chmod(0o755)
        cargo = self.root / "cargo"
        artifact = json.dumps(dict(executable=str(probe), target=dict(name=name)))
        cargo.write_text(f"#!/bin/sh\necho '{artifact}'\n")
        cargo.chmod(0o755)
        return probe

    def test_cold_clocks_and_new_output_only(self):
        self.install_probe("embedded_runtime", """echo response
echo '{"outcome":"Length","first_visible_us":71,"backend_first_token_us":23,"elapsed_us":100}' >&2
""")
        run = self.bench("cold")
        self.assertEqual(run.returncode, 0, run.stderr)
        summary = json.loads((self.output / "summary.json").read_text())
        self.assertEqual(json.loads(run.stdout), summary)
        self.assertEqual(summary["metrics"]["turn_first_visible_us"], 71)
        self.assertEqual(summary["metrics"]["backend_first_token_us"], 23)
        self.assertGreater(summary["metrics"]["launch_to_first_text_us"], 0)
        self.assertNotEqual(self.bench("cold").returncode, 0)
        self.assertEqual((self.output / "reply.txt").read_text(), "response\n")

    def test_successful_exit_without_comparison_is_a_failure(self):
        probe = self.install_probe("backend_parity", "echo 'no reference, so no ratio and no result file.'")
        self.env["GEN2_LLAMA_BENCH"] = str(probe)
        self.assertNotEqual(self.bench("parity").returncode, 0)
        self.assertIn("no reference", (self.output / "probe.log").read_text())
        self.assertFalse((self.output / "summary.json").exists())

    def test_parity_requires_valid_measurement(self):
        probe = self.install_probe("backend_parity", """echo "tg128: gen2 is 91.2% of llama-bench   pp512: 85.1%"
echo "warning: concurrent load present"
""")
        self.env["GEN2_LLAMA_BENCH"] = str(probe)
        run = self.bench("parity")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout)["metrics"], {"tg128_percent": 91.2, "pp512_percent": 85.1})
        self.assertEqual(json.loads(run.stdout)["warnings"], ["concurrent load present"])
        self.output = self.root / "invalid"
        with probe.open("a") as out:
            print("echo 'INVALID: throttled'", file=out)
        self.assertNotEqual(self.bench("parity").returncode, 0)
        self.assertFalse((self.output / "summary.json").exists())

    def test_probe_error_preserves_diagnostics(self):
        self.install_probe("embedded_soak", "echo 'load failed' >&2\nexit 1")
        run = self.bench("soak")
        self.assertNotEqual(run.returncode, 0)
        self.assertIn(str(self.output / "probe.log"), run.stderr)
        self.assertIn("load failed", (self.output / "probe.log").read_text())
        self.assertFalse((self.output / "summary.json").exists())
