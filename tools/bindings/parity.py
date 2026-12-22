"""Build the requested v1 bindings and compare one greedy turn on a local GGUF."""
import json
import os
from pathlib import Path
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
    return subprocess.check_output([*command, model, "Say hi 🌍"], cwd=cwd, env=env, timeout=180)


def validate(output):
    plan, load, *events, done, report, analysis = map(json.loads, output.splitlines())
    assert plan["selected"] is not None
    assert load["failure_code"] is None and analysis["load"]["id"] == load["id"]
    assert all(item["version"] == 1 for item in (plan, load, report, analysis))
    assert report == analysis["report"] and report["text_events"] == len(events)
    assert done["finish"] and report["completion_tokens"] <= 8
    return "".join(event["text"] for event in events), done["finish"], report["outcome"]


def main():
    subprocess.run([sys.executable, Path(__file__).with_name("generate.py"), "--check"], check=True)
    model = Path(os.environ["PIO_TEST_MODEL"]).resolve(strict=True)
    baseline = None
    with TemporaryDirectory() as temp:
        for language in sys.argv[1:] or LANGUAGES:
            if language not in LANGUAGES:
                raise SystemExit(f"Unknown binding {language}")
            actual = validate(run(language, Path(temp), model))
            if baseline is None:
                baseline = actual
            if baseline != actual:
                raise SystemExit(f"{language} differs: {actual!r} vs {baseline!r}")
            print(f"{language} passed: {actual!r}", flush=True)


if __name__ == "__main__":
    main()
