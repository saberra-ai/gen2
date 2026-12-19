"""Launch an instrumented release bench in a fresh process with sanitized provenance."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import subprocess
import time

ROOT = Path("benches/fixtures/embedded")
NATIVE = "vendor/llama-cpp-sys-2/llama.cpp"


def command(*args):
    return subprocess.check_output(args).decode().strip()


def fingerprint():
    paths = ["Cargo.toml", "Cargo.lock", "build.rs", "src", "benches/embedded.rs",
             "benches/embedded_run.py", "benches/embedded_check.py", "benches/sampled_run.py", str(ROOT),
             "vendor/llama-cpp-2", "vendor/llama-cpp-sys-2"]
    patch = hashlib.sha256(subprocess.check_output(["git", "diff", "--binary", "HEAD", "--", *paths]))
    for path in sorted(command("git", "ls-files", "--others", "--exclude-standard", "--", *paths).splitlines()):
        patch.update(path.encode() + b"\0" + hashlib.sha256(Path(path).read_bytes()).digest())
    if command("git", "-C", NATIVE, "status", "--porcelain"):
        raise ValueError("dirty llama.cpp source")
    return dict(base=command("git", "rev-parse", "HEAD"), patch=patch.hexdigest(),
                native=command("git", "-C", NATIVE, "rev-parse", "HEAD"))


def build():
    args = ["cargo", "bench", "--locked", "--bench", "embedded", "--no-run",
            "--message-format=json-render-diagnostics"]
    output = command(*args)
    return next(item["executable"] for item in map(json.loads, output.splitlines())
                if item.get("executable") and item["target"]["name"] == "embedded")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--launches", type=int, default=1, help="fresh processes with alternating order")
    args = parser.parse_args()
    if args.launches < 1:
        parser.error("launches must be positive")
    digest = hashlib.sha256()
    with args.model.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    models = json.loads((ROOT / "models.json").read_text())
    key = next((key for key, spec in models.items() if spec["sha256"] == digest.hexdigest()), None)
    if key is None:
        parser.error("unknown GGUF digest")
    source = fingerprint()
    binary = build()
    if source != fingerprint():
        raise ValueError("source changed during build")
    device = command("sysctl", "-n", "machdep.cpu.brand_string") if platform.system() == "Darwin" else platform.machine()
    header = dict(**source, version=1, kind="launch", model=key, artifact=digest.hexdigest(),
                  quantization=models[key]["quantization"], repeat=models[key]["repeat"],
                  backend="llama.cpp", features=["backend-llamacpp", "agent", "hf"],
                  cache_state="artifact read for digest before series",
                  os=platform.platform(), device=device, cpu_count=os.cpu_count(),
                  sampling="greedy", seed=7, thinking="off", max_active_sessions=3,
                  rustc=command("rustc", "--version"))
    paths = []
    for index in range(args.launches):
        path = args.output
        if args.launches > 1:
            path = path.with_name(f"{path.stem}-{index:03d}.jsonl")
        header.update(reverse=args.reverse ^ bool(index % 2), load_average=os.getloadavg(),
                      utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        env = dict(os.environ, GEN2_EMBEDDED_MODEL=str(args.model), GEN2_EMBEDDED_OUTPUT=str(path),
                   GEN2_EMBEDDED_HEADER=json.dumps(header))
        env.pop("GEN2_REPLAY", None)
        env["GEN2_LAUNCH_US"] = str(time.clock_gettime_ns(time.CLOCK_MONOTONIC) // 1000)
        subprocess.run([binary], env=env, check=True)
        subprocess.run([binary], env=dict(os.environ, GEN2_REPLAY=str(path)), check=True)
        paths.append(str(path))
    subprocess.run(["python3", "benches/embedded_check.py", *paths], check=True)


if __name__ == "__main__":
    main()
