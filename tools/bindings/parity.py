"""Build the selected v1 bindings and compare text, image or audio turns on local GGUFs."""
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2] / "bindings"
LIB = Path(os.environ.get("GEN2_FFI_LIB_DIR", ROOT / "gen2-ffi/target/release")).resolve()
LIBNAME = "libgen2_ffi.dylib" if sys.platform == "darwin" else "libgen2_ffi.so"
LANGUAGES = ("cpp", "swift", "go", "dotnet", "kotlin", "dart")


def run(lang, tmp, model):
    cwd = ROOT / f"gen2-{lang}"
    env = os.environ.copy()
    env.update(DYLD_LIBRARY_PATH=str(LIB), LD_LIBRARY_PATH=str(LIB),
               DOTNET_NOLOGO="1", DOTNET_CLI_TELEMETRY_OPTOUT="1")

    def build(*args):
        subprocess.run(args, cwd=cwd, env=env, check=True, timeout=240)

    if lang == "cpp":
        build(os.getenv("CXX", "c++"), "-std=c++17", "-Wall", "-Wextra", "-Werror",
              "-Iinclude", "-I../gen2-ffi/include", "parity.cpp", f"-L{LIB}", "-lgen2_ffi",
              f"-Wl,-rpath,{LIB}", "-o", tmp / "cpp")
        command = [tmp / "cpp"]
    elif lang == "swift":
        build("swift", "build", "--scratch-path", tmp / "swift", "-Xlinker", f"-L{LIB}",
              "-Xlinker", "-rpath", "-Xlinker", LIB)
        command = [tmp / "swift/debug/Parity"]
    elif lang == "go":
        env["CGO_LDFLAGS"] = f"-L{LIB}"
        build("go", "build", "-o", tmp / "go", "./cmd/parity")
        command = [tmp / "go"]
    elif lang == "dotnet":
        build("dotnet", "build", "Parity~")
        command = ["dotnet", "Parity~/bin/Debug/net8.0/Parity.dll"]
    elif lang == "kotlin":
        jna = Path(os.environ["JNA_JAR"]).resolve()
        jar = tmp / "parity.jar"
        build("kotlinc", "-cp", jna, "src/main/kotlin", "Parity.kt", "-include-runtime", "-d", jar)
        command = ["java", f"-Djna.library.path={LIB}", "-cp", f"{jna}{os.pathsep}{jar}", "ParityKt"]
    elif lang == "dart":
        build("dart", "pub", "get")
        build("dart", "analyze")
        command = ["dart", "run", "bin/parity.dart", LIB / LIBNAME]
    args = [model, "Say hi 🌍"]
    if "GEN2_TEST_PCM" in env:
        pcm = Path(env["GEN2_TEST_PCM"]).resolve(strict=True)
        size = pcm.stat().st_size
        if size % 4 or not 320 <= size // 4 <= 3072000:
            raise ValueError("Expected 20 ms to 192 s of mono 16 kHz float32 PCM")
        args = [model, "--audio", Path(env["GEN2_TEST_PROJECTOR"]).resolve(strict=True), pcm]
    elif "GEN2_TEST_PROJECTOR" in env:
        args = [model, "Name the color.", Path(env["GEN2_TEST_PROJECTOR"]).resolve(strict=True),
                Path(env["GEN2_TEST_IMAGE"]).resolve(strict=True)]
    return subprocess.check_output([*command, *args], cwd=cwd, env=env, timeout=180)


def read_turn(records, load, limit):
    events = []
    for event in records:
        if "finish" in event:
            break
        events.append(event)
    else:
        raise ValueError("Missing finish event")
    report, analysis = next(records), next(records)
    assert report["version"] == analysis["version"] == 1
    assert analysis["load"]["id"] == load["id"] and report == analysis["report"]
    assert report["text_events"] == sum("text" in item for item in events)
    assert events and event["finish"] and report["completion_tokens"] <= limit
    return events, event["finish"], report["outcome"]


def validate(output, audio=False):
    records = map(json.loads, output.splitlines())
    plan, load = next(records), next(records)
    assert plan["selected"] is not None and load["failure_code"] is None
    assert plan["version"] == load["version"] == 1
    events, finish, outcome = read_turn(records, load, 32 if audio else 8)
    text = "".join(event["text"] for event in events)
    assert text
    result = (text, finish, outcome)
    if audio:
        events, finish, outcome = read_turn(records, load, 128)
        assert len(events) > 1
        samples = bytearray()
        for event in events:
            chunk = event["speech"]
            assert event["sample_rate"] == 24000 and chunk
            assert all(math.isfinite(sample) for sample in chunk)
            samples.extend(struct.pack(f"<{len(chunk)}f", *chunk))
        assert any(any(event["speech"]) for event in events)
        result += (len(samples) // 4, hashlib.sha256(samples).hexdigest(), finish, outcome)
    assert not list(records), "Unexpected output after analysis"
    return result


def main():
    subprocess.run([sys.executable, Path(__file__).with_name("generate.py"), "--check"], check=True)
    model = Path(os.environ["PIO_TEST_MODEL"]).resolve(strict=True)
    audio = "GEN2_TEST_PCM" in os.environ
    if audio and sys.byteorder != "little":
        raise SystemExit("The audio fixtures require a little-endian host")
    if audio and "GEN2_TEST_IMAGE" in os.environ:
        raise SystemExit("Choose either GEN2_TEST_PCM or GEN2_TEST_IMAGE")
    baseline = None
    with TemporaryDirectory() as temp:
        for language in sys.argv[1:] or LANGUAGES:
            if language not in LANGUAGES:
                raise SystemExit(f"Unknown binding {language}")
            actual = validate(run(language, Path(temp), model), audio)
            if baseline is None:
                baseline = actual
            if baseline != actual:
                raise SystemExit(f"{language} differs: {actual!r} vs {baseline!r}")
            print(f"{language} passed: {actual!r}", flush=True)


if __name__ == "__main__":
    main()
