"""Verify both offline packages. Set PIO_TEST_MODEL to Qwen3 0.6B Q4_K_M for inference."""

import argparse
import filecmp
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def verify(app, library, out=None):
    builder = [sys.executable, ROOT / "tools/package/bindings.py", "--out"]
    bad = subprocess.run([*builder, app, "--library", __file__], capture_output=True)
    if bad.returncode != 2 or b"Gen2 ABI v1" not in bad.stderr or list(app.iterdir()):
        raise RuntimeError("Expected the builder to reject an invalid library before packaging")

    builder = [*builder[:-1], "--target", "all", "--out"]
    dist = app / "dist"
    for build_dir in (dist, app / "repeat"):
        subprocess.run([*builder, build_dir, "--library", library], check=True)
    wheel, = dist.glob("*.whl")
    package, = dist.glob("*.tgz")
    sdk, = dist.glob("gen2-ffi-*.tar.gz")
    sums = dist / "SHA256SUMS"
    expected = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
                       for p in (wheel, package, sdk))
    if sums.read_text() != expected:
        raise RuntimeError("Incorrect package checksums")
    for artifact in (wheel, package, sdk, sums):
        if not filecmp.cmp(artifact, app / "repeat" / artifact.name, shallow=False):
            raise RuntimeError(f"Builds differ: {artifact.name}")

    name = "libgen2_ffi.dylib" if sys.platform == "darwin" else "libgen2_ffi.so"
    with zipfile.ZipFile(wheel) as archive:
        if wheel.name.endswith("-any.whl") or archive.read("gen2/" + name) != library.read_bytes():
            raise RuntimeError("Expected a platform wheel containing the supplied library")
    with tarfile.open(package) as archive:
        manifest = json.load(archive.extractfile("package/package.json"))
        if manifest.get("scripts") or manifest["os"] != [sys.platform] or len(manifest["cpu"]) != 1:
            raise RuntimeError("Expected a platform npm package without install scripts")
        if archive.extractfile("package/" + name).read() != library.read_bytes():
            raise RuntimeError("Expected the supplied library in the npm package")

    with tarfile.open(sdk) as archive:
        archive.extractall(app, filter="data")
    root = app / sdk.name.removesuffix(".tar.gz")
    ffi = ROOT / "bindings/gen2-ffi"
    for compiler, std, lang in (("cc", "c11", "c"), ("c++", "c++17", "c++")):
        client = app / f"consumer-{lang}"
        rpath = "@executable_path" if sys.platform == "darwin" else "$ORIGIN"
        subprocess.run([compiler, "-x", lang, "-std=" + std, "-pthread", "-I", root / "include",
                        ffi / "tests/consumer.c", "-L", root / "lib", "-lgen2_ffi",
                        f"-Wl,-rpath,{rpath}/sdk/lib", "-o", client], check=True)
    root.rename(app / "sdk")
    for lang in ("c", "c++"):
        subprocess.run([app / f"consumer-{lang}"], cwd=app, check=True, timeout=60)

    env = dict(os.environ, CC=str(app / "absent-compiler"), npm_config_cache=str(app / "cache"))
    for key in ("GEN2_LIBRARY", "PYTHONPATH", "NODE_PATH", "DYLD_LIBRARY_PATH", "LD_LIBRARY_PATH"):
        env.pop(key, None)
    if env.get("PIO_TEST_MODEL"):
        env["PIO_TEST_MODEL"] = str(Path(env["PIO_TEST_MODEL"]).resolve(strict=True))

    def run(*command):
        subprocess.run(command, env=env, cwd=app, check=True, timeout=180)

    python = app / "venv/bin/python"
    run(sys.executable, "-I", "-m", "venv", "venv")
    run(python, "-I", "-m", "pip", "install", "--no-index", "--no-deps", wheel)
    (app / "package.json").write_text('{"private":true}\n')
    shutil.copyfile(ROOT / "bindings/gen2-node/tests/bundled.mjs", app / "bundled.mjs")
    run("npm", "install", "--offline", "--ignore-scripts", "--no-audit", "--no-fund",
        "--no-update-notifier", package)
    for attempt in range(2 if env.get("PIO_TEST_MODEL") else 1):
        if attempt:
            print("Checking answers again after process restart", flush=True)
        run(python, "-I", ROOT / "bindings/gen2-python/tests/bundled.py", library)
        run("node", "bundled.mjs", library)
    if out:
        shutil.copytree(dist, out)
    print("Passed reproducible builds, offline installs, native loading and overrides")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="Copy verified artifacts to a new directory")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        verify(Path(temp), args.library.resolve(strict=True), args.out)
