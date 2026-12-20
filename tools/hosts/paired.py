"""Run the disposable two-profile compute fixture on macOS."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import wave

HERE = Path(__file__).resolve().parent
PATCH = HERE / "paired.patch"
SANDBOX = HERE / "loopback.sb"


def prepare_audio(source, destination):
    with wave.open(str(source), "rb") as audio:
        if (audio.getnchannels(), audio.getframerate(), audio.getsampwidth(),
                audio.getcomptype()) != (1, 16000, 2, "NONE"):
            raise ValueError("paired test requires mono 16 kHz signed PCM16 WAV")
        frames = audio.getnframes()
        if not 320 <= frames <= 960000:
            raise ValueError("paired test accepts 20 ms to 60 seconds of audio")
        pcm = audio.readframes(frames)
        if len(pcm) != 2 * frames:
            raise ValueError("truncated paired fixture")
    with destination.open("xb") as output:
        output.write(pcm)


def check_receipts(log, engine, flock):
    expected = [
        f"paired=true flock={flock}",
        "before_grant=denied",
        "grants=chat_and_dictation",
        f"engine=local.{engine} model=approved",
        "chat=bound nonce=matched",
        "overflow=context_limit",
        "competing_chat=busy",
        "foreground=ok dictation=ok peer=pending",
        "cancel=native_cancelled_after_partial",
        "receiver_drop=native_cancelled_after_partial",
        "revoke=native_cancelled_after_partial",
        "after_revoke=denied",
        "origin_stop=native_cancelled_after_partial",
        "paired_shutdown=ok",
    ]
    lines = log.splitlines()
    if lines != expected:
        raise RuntimeError("paired test receipts are incomplete, repeated or out of order")
    return expected


def build(native):
    build = ["cargo", "build", "--locked", "--offline", "-p", "pio-flock",
             "--features", "dictation", "--example", "paired_compute"]
    subprocess.run(build, cwd=native, check=True)
    return Path(os.environ["CARGO_TARGET_DIR"]) / "debug/examples/paired_compute"


def replay(native, engine, flock):
    pcm = native.parent.parent / "fixture.pcm"
    prepare_audio(os.environ["PIO_WAV"], pcm)
    binary = build(native)
    command = ["/usr/bin/sandbox-exec", "-f", SANDBOX, binary, os.environ["PIO_MODEL"],
               os.environ["PIO_BARK"], os.environ["PIO_ORT"], pcm]
    result = subprocess.run(command, cwd=native, timeout=420, text=True,
                            stdout=subprocess.PIPE, check=True)
    for line in check_receipts(result.stdout, engine, flock):
        print(line)


def require_platform():
    if sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").is_file():
        raise ValueError("paired fixture requires macOS sandbox-exec")
    if not Path(os.environ["CARGO_TARGET_DIR"]).is_absolute():
        raise ValueError("paired fixture requires an absolute CARGO_TARGET_DIR")


def identity():
    return {file.name: hashlib.sha256(file.read_bytes()).hexdigest()
            for file in (PATCH, SANDBOX, Path(__file__))}
