"""Opt in with a local LFM3 Omni fixture directory. No network requests."""
from array import array
import math
import os
from pathlib import Path
import sys
import time
import unittest

from gen2 import Gen2, Gen2Error


@unittest.skipUnless(os.getenv("GEN2_LFM3_FIXTURES"), "needs local LFM3 Omni fixtures")
class MediaTurns(unittest.TestCase):
    def collect(self, session, **inputs):
        session.start_media(**inputs)
        events = []
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            chunk = session.poll()
            if chunk is None:
                time.sleep(.001)
            elif "finish" in chunk:
                self.assertIn(chunk["finish"], ("length", "stop"))
                return events
            else:
                events.append(chunk)
        session.cancel()
        self.fail("timeout waiting for media events")

    def test_projected_turns_share_weights_and_reject_invalid_input(self):
        root = Path(os.environ["GEN2_LFM3_FIXTURES"])
        samples = array("f", (root / "pineapple.f32le").read_bytes())
        if sys.byteorder != "little":
            samples.byteswap()
        weights = "LFM3-Omni-2B-Q4_K_M.gguf"
        with Gen2().open_projector(root / weights, root / ("mmproj-" + weights),
                                  budget_mb=6144) as model:
            model.load()
            self.assertTrue(model.prepare_speech())
            self.assertIsNone(model.report())
            with model.new_session() as child:
                with self.assertRaises(ValueError):
                    child.start_media(pcm=[0.] * 319, mode="transcribe")
                with self.assertRaises(Gen2Error):
                    child.start_media(pcm=[float("nan")] * 320, mode="transcribe")
                # Admit both streams before consuming either. Native execution
                # may interleave, serialize, or run concurrently on this device.
                with model.new_session() as writer:
                    writer.start_media("List the numbers one through fifty.", tokens=64)
                    child.start_media(pcm=samples, mode="transcribe", tokens=32)
                    active = {child, writer}
                    received = set()
                    end = time.monotonic() + 180
                    while active and time.monotonic() < end:
                        for session in list(active):
                            event = session.poll()
                            if event and "finish" in event:
                                self.assertIn(event["finish"], ("stop", "length"))
                                active.remove(session)
                            elif event and event.get("text"):
                                received.add(session)
                        time.sleep(.001)
                    self.assertFalse(active, "concurrent turn timed out")
                    self.assertEqual(received, {writer, child})
            with model.new_session() as child:
                image = self.collect(child, prompt="Name this color.", image=root / "red.png",
                                     tokens=32)
                self.assertTrue(any(e.get("text") for e in image))
            with model.new_session() as child:
                events = self.collect(child, prompt="Good morning.", mode="speak", tokens=128)
                speech = [e for e in events if e.get("speech")]
                self.assertTrue(speech)
                for e in speech:
                    self.assertEqual(e["sample_rate"], 24000)
                    self.assertTrue(all(map(math.isfinite, e["speech"])))
