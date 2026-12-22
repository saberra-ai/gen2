"""Answer a recorded question offline using one local LFM3 Omni model."""
import argparse
from array import array
import math
from pathlib import Path
import sys
import time
import wave

from gen2 import Gen2


def events(chat, **request):
    chat.start_media(**request)
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        part = chat.poll()
        if part is None:
            time.sleep(0.001)
        elif "finish" in part:
            if part["finish"] not in ("length", "stop"):
                raise RuntimeError(part["finish"])
            return
        else:
            yield part
    chat.cancel()
    raise TimeoutError("Media turn timed out")


def answer(model, pcm, output):
    with model.new_session() as asr:
        heard = "".join(p["text"] for p in events(asr, pcm=pcm, mode="transcribe", tokens=64))
    if not heard.strip():
        raise ValueError("No transcript received")
    print("Heard", heard, flush=True)
    with model.new_session() as chat:
        reply = "".join(p["text"] for p in events(
            chat, prompt=f"Answer in one short English sentence. {heard}", tokens=48))
    if not reply.strip():
        raise ValueError("No text reply received")
    print("Answer", reply, flush=True)
    with model.new_session() as tts, wave.open(str(output), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        start = time.monotonic()
        total = 0
        for part in events(tts, prompt=reply.strip(), mode="speak", tokens=192):
            if "speech" not in part:
                continue
            if part["sample_rate"] != 24000 or not all(map(math.isfinite, part["speech"])):
                raise ValueError("Expected finite 24 kHz speech samples")
            if not total:
                print("First speech chunk (ms)", round(1000 * (time.monotonic()-start)))
            samples = array("h", (round(max(-1., min(x, 1.))*32767) for x in part["speech"]))
            if sys.byteorder != "little":
                samples.byteswap()
            wav.writeframesraw(samples.tobytes())
            total += len(samples)
        if not total:
            raise ValueError("No speech received")
        print("Speech samples", total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("pcm", type=Path, help="mono 16 kHz f32le")
    parser.add_argument("output", type=Path, help="new 24 kHz WAV")
    args = parser.parse_args()
    if args.output.exists() or not 1280 <= args.pcm.stat().st_size <= 192*16000*4:
        parser.error("Provide a new output file and 20 ms to 192 s of recorded audio")
    data = array("f", args.pcm.read_bytes())
    if sys.byteorder != "little":
        data.byteswap()
    with Gen2().open_projector(args.directory / "LFM3-Omni-2B-Q4_K_M.gguf",
                               args.directory / "mmproj-LFM3-Omni-2B-Q4_K_M.gguf",
                               budget_mb=6144) as model:
        model.load()
        answer(model, data, args.output)
