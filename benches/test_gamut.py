"""Offline checks for public GGUF pins. A pin does not qualify a model for a task."""

import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "benches/fixtures/embedded"
GAMUT = json.loads((FIXTURES / "gamut.json").read_text())
DFLASH = "underdog-saluki-27b-dflash2"


class Gamut(unittest.TestCase):
    def test_approved_configurations(self):
        self.assertEqual(GAMUT["schema_version"], 1)
        self.assertEqual(set(GAMUT["primary"]), {
            "granite-4.0-350m-instruct", "qwen3.5-0.8b", "minicpm5-1b", "lfm3-1.7b",
            "qwen3.5-2b", "granite-4.2-3b", "qwen3.5-4b", "gemma-4-e2b-it",
        })
        self.assertEqual(set(GAMUT["extended"]), {
            "bonsai-8b", "phi-4-mini-instruct", "minicpm5-2b", "ministral-3-3b-instruct",
            "qwen3.5-9b", "gemma-4-e4b-it", "gemma-4-26b-a4b-it", DFLASH,
        })
        controls = GAMUT["historical_controls"]
        self.assertEqual(controls["file"], "models.json")
        self.assertCountEqual(controls["ids"], ["qwen3-0.6b", "llama-3.2-3b-instruct"])
        historical = json.loads((FIXTURES / controls["file"]).read_text())
        for name in controls["ids"]:
            self.assertEqual(historical[name]["quantization"], "Q4_K_M")

    def test_distinct_pinned_artifacts(self):
        digests = set()
        special = {
            "bonsai-8b": "Q1_0",
            "gemma-4-26b-a4b-it": "UD-Q4_K_M",
            DFLASH: "IQ2-mix-MTP",
        }
        for tier in ("primary", "extended"):
            for name, config in GAMUT[tier].items():
                with self.subTest(name=name):
                    roles = {"target": special.get(name, "Q4_K_M")}
                    if name == DFLASH:
                        roles["draft"] = "Q8_0"
                    else:
                        model = name.removesuffix("-instruct")
                        self.assertIn(model, config["target"]["file"].lower())
                        self.assertIn(model, config["target"]["source"].lower())
                    self.assertEqual(config.keys(), roles.keys())
                    for role, quant in roles.items():
                        pin = config[role]
                        self.assertEqual(pin["quantization"], quant)
                        self.assertTrue(pin["file"].endswith(f"-{quant}.gguf"))
                        self.assertRegex(pin["source"], r"^[\w.-]+/[\w.-]+$")
                        self.assertRegex(pin["revision"], r"^[0-9a-f]{40}$")
                        self.assertRegex(pin["sha256"], r"^[0-9a-f]{64}$")
                        self.assertIs(type(pin["bytes"]), int)
                        self.assertGreater(pin["bytes"], 0)
                        self.assertNotIn(pin["sha256"], digests)
                        digests.add(pin["sha256"])

    def test_catalog_sources(self):
        zoo = json.loads((ROOT / "resources/models/zoo.json").read_text())
        catalog = {
            (entry["source"], entry["file"])
            for model in zoo["models"].values()
            for entry in model["platforms"].values()
            if entry["backend"] == "llamacpp"
        }
        for tier in ("primary", "extended"):
            for name, config in GAMUT[tier].items():
                if name.startswith(("qwen3.5-", "gemma-4-")):
                    target = config["target"]
                    self.assertIn((target["source"], target["file"]), catalog)

    def test_dflash_pair_matches_benchmark(self):
        pair = GAMUT["extended"][DFLASH]
        for role, filename, size in (
            ("target", "Underdog-Saluki-27B-1.0-IQ2-mix-MTP.gguf", 8_349_689_920),
            ("draft", "Qwen3.8-27B-DFlash2-Q8_0.gguf", 2_056_414_816),
        ):
            self.assertEqual(pair[role]["file"], filename)
            self.assertEqual(pair[role]["bytes"], size)
