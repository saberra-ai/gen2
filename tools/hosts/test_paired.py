import json
import tempfile
import unittest
import wave
from pathlib import Path

import paired


class PairedAudio(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.wav = Path(work.name) / "input.wav"
        self.pcm = Path(work.name) / "speech.pcm"

    def fixture(self, frames, channels=1, rate=16000, width=2):
        data = bytes(range(8)) * (frames * channels * width // 8)
        with wave.open(str(self.wav), "wb") as stream:
            stream.setparams((channels, width, rate, frames, "NONE", "NONE"))
            stream.writeframes(data)
        return data

    def test_extract_pcm_once_without_the_wave_header(self):
        data = self.fixture(320)
        paired.prepare_audio(self.wav, self.pcm)
        self.assertEqual(self.pcm.read_bytes(), data)
        with self.assertRaises(FileExistsError):
            paired.prepare_audio(self.wav, self.pcm)

    def test_invalid_format_or_duration_does_not_publish_pcm(self):
        for args in [(316,), (960004,), (320, 2), (320, 1, 8000), (320, 1, 16000, 1)]:
            self.fixture(*args)
            with self.subTest(args=args), self.assertRaises(ValueError):
                paired.prepare_audio(self.wav, self.pcm)
            self.assertFalse(self.pcm.exists())

    def test_truncated_frame_is_rejected(self):
        self.fixture(640)
        self.wav.write_bytes(self.wav.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "truncated"):
            paired.prepare_audio(self.wav, self.pcm)
        self.assertFalse(self.pcm.exists())


class PairedEvidence(unittest.TestCase):
    def test_require_every_stage_and_correct_source_identity(self):
        record = json.loads((Path(__file__).parent / "paired-record.json").read_text())
        log = "\n".join(record["receipts"])
        engine, flock = record["gen2_inventory"], record["flock"]
        events = paired.check_receipts(log, engine, flock)
        for i, step in enumerate(events):
            with self.subTest(step=step), self.assertRaises(RuntimeError):
                paired.check_receipts("\n".join(events[:i] + events[i + 1:]), engine, flock)
        for invalid in (log + "\n" + log, "\n".join(reversed(events)),
                        log.replace(engine, "other"), log.replace(flock, "other")):
            with self.assertRaises(RuntimeError):
                paired.check_receipts(invalid, engine, flock)

    def test_archive_and_host_receipts_for_execution_analysis(self):
        here = Path(__file__).parent
        host = json.loads((here / "paired-c2b69e4b.json").read_text())
        archive = json.loads((here.parent / "package" / "archive-smoke-c2b69e4b.json").read_text())
        self.assertFalse(host["gen2_dirty"])
        self.assertEqual(host["gen2_head"], archive["release"]["head"])
        self.assertEqual(host["native"], archive["release"]["native"])
        self.assertGreaterEqual(host["identical_runs"], 2)
        paired.check_receipts("\n".join(host["receipts"]), host["gen2_inventory"], host["flock"])
        transcript = dict(field.split("=") for field in host["conversation_receipt"].split())
        self.assertEqual(transcript["matched_rebuilt"], "20")
        self.assertGreater(int(transcript["retained"]), 0)
        self.assertEqual(transcript["revision_gap"], "reconstructed")
        self.assertEqual(transcript["profile_mismatch"], "denied")
        consumers = archive["consumers"]
        self.assertEqual({c["profile"] for c in consumers}, {"local", "default"})
        self.assertEqual(len({c["reply"] for c in consumers}), 1)
        for consumer in consumers:
            self.assertEqual(consumer["runtime_outcomes"], ["Stop", "Cancelled"])
            self.assertTrue(consumer["cold"])

    def test_paired_host_and_standalone_consumers_share_the_native_build(self):
        here = Path(__file__).parent
        host = json.loads((here / "paired-record.json").read_text())
        package = json.loads((here.parent / "package" / "local-smoke.json").read_text())
        replay = package["replay"]
        self.assertFalse(host["gen2_dirty"])
        self.assertEqual(host["gen2_head"], replay["release"]["head"])
        self.assertEqual(host["native"], replay["release"]["native"])
        self.assertEqual(host["native"], package["release"]["native"])
        for field in ("wrapper_sha256", "native_manifest_sha256"):
            self.assertRegex(host[field], r"^[a-f0-9]{64}$")
            self.assertEqual(host[field], package[field])
        self.assertGreaterEqual(host["identical_runs"], 2)
        self.assertTrue(replay["replies_matched"])
        consumers = package["consumers"]
        self.assertEqual(set(replay["verified_with_existing_consumer_locks"]),
                         {"prebuilt", "unseeded"})
        self.assertTrue(consumers["prebuilt"]["lock_seeded"])
        self.assertFalse(consumers["unseeded"]["lock_seeded"])
        for name in ("prebuilt", "unseeded"):
            self.assertEqual(consumers[name]["reply"], consumers["source"]["reply"])
            self.assertRegex(consumers[name]["lock_sha256"], r"^[a-f0-9]{64}$")
