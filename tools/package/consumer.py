"""Build a standalone Rust consumer, record the resolved wrappers and run a reply."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from time import monotonic

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROFILES = {
    "default": None,
    "local": ["backend-llamacpp"],
    "hub": ["backend-llamacpp", "hf"],
    "agent": ["backend-llamacpp", "agent"],
    "both": ["backend-llamacpp", "backend-external-api"],
    "remote": ["backend-external-api"],
    "ios": ["ios"],
    "android": ["android"],
}
TARGETS = {"ios": "aarch64-apple-ios", "android": "aarch64-linux-android"}


class Provider(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"data":[]}')

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(b'data: {"choices":[{"index":0,"delta":{"content":"hello"}}]}\n\n'
                         b'data: [DONE]\n\n')


def run(*args):
    return subprocess.check_output(args, text=True).strip()


def media_bytes(path):
    # Attribute live symbols to the image crate and mtmd translation units.
    # This excludes codecs and code monomorphized in downstream crates.
    objects = set()
    size = 0
    with path.open(errors="replace") as stream:
        for line in stream:
            if line.startswith("# Dead Stripped Symbols"):
                break
            obj = re.match(r"\[ *(\d+)\] (.*)", line)
            if obj and re.search(r"/libimage-|\(mtmd[^)]*\.o\)", obj[2]):
                objects.add(obj[1])
            symbol = re.match(r"0x[0-9a-f]+\s+(0x[0-9a-f]+)\s+\[ *(\d+)\]", line, re.I)
            if symbol and symbol[2] in objects:
                size += int(symbol[1], 16)
    return size


def exercise_runtime(package, reference, mode):
    example = Path("examples/embedded_runtime.rs")
    example.parent.mkdir(exist_ok=True)
    shutil.copyfile(package / example, example)
    command = ["cargo", "build", "--offline", "--locked", "--example", example.stem]
    if mode == "release":
        command.append("--release")
    subprocess.run(command, check=True)
    binary = Path("target") / mode / "examples" / example.stem
    outcomes = []
    for cancel in (False, True):
        env = os.environ.copy()
        env["GEN2_EXPLAIN_ANALYZE"] = "json"
        env.pop("GEN2_CANCEL_AFTER_TEXT", None)
        if cancel:
            env["GEN2_CANCEL_AFTER_TEXT"] = "1"
        prompt = "Count from 1 to 100." if cancel else "Say hello."
        reply = subprocess.run([binary, reference, "state", prompt], env=env,
                               check=True, text=True, capture_output=True, timeout=120)
        records = [json.loads(line) for line in reply.stderr.splitlines()
                   if line.startswith('{"version":') and '"outcome":' in line]
        expected = {"Cancelled"} if cancel else {"Stop", "Length"}
        if len(records) != 2 or not reply.stdout.strip():
            raise RuntimeError("expected a reply, execution report and analysis")
        report, analysis = records
        if (report["outcome"] not in expected or analysis["version"] != 1
                or analysis["report"] != report or analysis["failure_code"] is not None):
            raise RuntimeError("execution analysis disagrees with the terminal report")
        attempt, = analysis["load"]["attempts"]
        commit, = analysis["load"]["commits"]
        if (attempt["status"] != "Loaded" or attempt["attempt"] != commit["attempt"]
                or commit["admission"]["decision"] != "Eligible"
                or any(value in json.dumps(analysis) for value in (prompt, str(reference)))):
            raise RuntimeError("invalid or sensitive execution analysis")
        outcomes.append(report["outcome"])
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--release", action="store_true")
    build = parser.add_mutually_exclusive_group()
    build.add_argument("--reuse", action="store_true", help="allow a warm target")
    build.add_argument("--fresh-lock", action="store_true",
                       help="resolve from the offline cache without copying Gen2's lockfile")
    parser.add_argument("--archives", action="store_true", help="consume the three verified .crate archives")
    args = parser.parse_args()
    profile = args.profile
    work = args.directory.resolve()
    work.mkdir(parents=True, exist_ok=args.reuse)
    os.chdir(work)
    os.environ["CARGO_TARGET_DIR"] = str(work / "target")
    cold = not Path("target").exists()
    Path("src").mkdir(exist_ok=True)
    shutil.copyfile(HERE / ("remote.rs" if profile == "remote" else "main.rs"), "src/main.rs")
    features = PROFILES[profile]
    options = "" if features is None else f", default-features = false, features = {json.dumps(features)}"
    dependency = f"path = {json.dumps(str(ROOT))}"
    patches = ""
    packages = {}
    runtime_example = args.archives and profile in ("local", "default")
    if args.archives:
        if args.reuse:
            parser.error("--archives needs a fresh directory")
        from registry import verify, verify_host
        directory = ROOT / "target/package"
        release = verify(ROOT, directory)
        for name, info in release["archives"].items():
            version = info["version"]
            ident = f"{name}-{version}"
            archive = directory / f"{ident}.crate"
            destination = work / "packages" / info["sha256"]
            destination.mkdir(parents=True)
            with tarfile.open(archive) as package:
                package.extractall(destination, filter="data")
            path = destination / ident
            packages[name] = path
            if name == "gen2":
                dependency = f'version = "={version}"'
            patches += f"{name} = {{ path = {json.dumps(str(path))} }}\n"
        patches = "[patch.crates-io]\n" + patches
        if runtime_example:
            patches += '\n[dev-dependencies]\nserde_json = "1"\n'
    Path("Cargo.toml").write_text(f"""[workspace]
[package]
name = "host"
version = "0.1.0"
edition = "2024"
[dependencies]
gen2 = {{ {dependency}{options} }}
{patches}
[profile.dev]
debug = 0
strip = true
[profile.release]
strip = true
""")
    if not args.fresh_lock:
        shutil.copyfile(ROOT / "Cargo.lock", "Cargo.lock")
    target = TARGETS.get(profile)
    if profile == "ios":
        sdk = run("xcrun", "--sdk", "iphoneos", "--show-sdk-path")
        os.environ.setdefault("BINDGEN_EXTRA_CLANG_ARGS_aarch64_apple_ios", f'-isysroot "{sdk}"')
    flags = ["--target", target] if target else []
    mode = "release" if args.release else "debug"
    command = ["cargo", "rustc", "--offline", *flags]
    if args.release:
        command.append("--release")
    if profile != "android":
        command.extend(["--", "-C", f"link-arg=-Wl,-map,{profile}.map"])
    if profile == "ios" and "IPHONEOS_DEPLOYMENT_TARGET" not in os.environ:
        # CMake uses the SDK version when no deployment target is configured.
        version = run("xcrun", "--sdk", "iphoneos", "--show-sdk-version")
        command.extend(["-C", "link-arg=-target", "-C", f"link-arg=arm64-apple-ios{version}"])
    start = monotonic()
    subprocess.run(command, check=True)
    elapsed = monotonic() - start
    binary = work / "target" / (target or "") / mode / "host"
    tree = run("cargo", "tree", "--offline", *flags, "-e", "features")
    (work / f"{profile}.tree").write_text(tree)
    for name in ["llama-cpp-2", "llama-cpp-sys-2"]:
        if profile == "remote":
            if name in tree:
                raise RuntimeError(f"unexpected {name}")
        elif str(packages.get("gen2-" + name, ROOT / "vendor" / name)) not in tree:
            raise RuntimeError(f"missing expected {name}")
    deps = (run("llvm-readelf", "-d", binary) if profile == "android"
            else run("otool", "-L", binary))
    result = dict(profile=profile, target=target or run("rustc", "-vV").split("host: ")[1].split()[0],
                  mode=mode, cold=cold, build_s=elapsed, stripped_bytes=binary.stat().st_size,
                  lock_seeded=not args.fresh_lock,
                  lock_sha256=hashlib.sha256(Path("Cargo.lock").read_bytes()).hexdigest(),
                  dynamic=deps.splitlines()[1:], prebuilt="GEN2_LLAMA_PREBUILT" in os.environ)
    if args.archives:
        result["release"] = release
    if profile != "android":
        result["image_mtmd_live_bytes"] = media_bytes(Path(f"{profile}.map"))
    if not target:
        if profile == "remote":
            server = HTTPServer(("127.0.0.1", 0), Provider)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            reference = f"http://127.0.0.1:{server.server_port}/v1"
        else:
            reference = os.environ["PIO_TEST_MODEL"]
        start = monotonic()
        result["reply"] = run(binary, reference)
        result["reply_s"] = monotonic() - start
    if runtime_example:
        result["linked_symbols"] = verify_host(work, profile, mode, release["native"])
        result["runtime_outcomes"] = exercise_runtime(packages["gen2"], reference, mode)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
