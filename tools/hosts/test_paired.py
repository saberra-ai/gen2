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
