"""Build offline Gen2 packages for the host from one trusted ABI v1 library."""

import argparse
import base64
import gzip
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / "bindings/gen2-python"
NODE = ROOT / "bindings/gen2-node"
FFI = ROOT / "bindings/gen2-ffi"
SYS = ROOT / "vendor/llama-cpp-sys-2"


def archive(stage, stem, files):
    artifact = stage / f"{stem}.tar.gz"
    with artifact.open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as bundle:
            for name, source in sorted(files.items()):
                entry = tarfile.TarInfo(f"{stem}/{name}")
                entry.size = source.stat().st_size
                entry.mode = 0o644
                with source.open("rb") as data:
                    bundle.addfile(entry, data)
    return artifact


def sdk(stage, library, notices):
    package = tomllib.loads((FFI / "Cargo.toml").read_text())["package"]
    stem = f"{package['name']}-{package['version']}-{sys.platform}-{platform.machine()}"
    files = {name: ROOT / name for name in [*notices, "LICENSE"]}
    files.update({"include/gen2.h": FFI / "include/gen2.h", "README.md": FFI / "README.md",
                  f"lib/{library.name}": library})
    return archive(stage, stem, files)


def native_archive(stage, directory, native):
    manifest = json.loads((directory / "manifest.json").read_text())
    checksums = native.checksums(directory)
    if (manifest.get("schema") != 1 or manifest.get("native") != native.COMMIT
            or manifest.get("target") != "aarch64-apple-darwin" or manifest.get("sha256") != checksums):
        raise ValueError("Unexpected native revision, target or checksum")
    stem = f"gen2-llama-{native.COMMIT[:12]}-aarch64-apple-darwin"
    return archive(stage, stem, {name: directory / name for name in [*checksums, "manifest.json"]})



def wheel(out, library, notices):
    project = tomllib.loads((PYTHON / "pyproject.toml").read_text())["project"]
    dist = project["name"].replace("-", "_") + "-" + project["version"]
    machine = platform.machine()
    if sys.platform == "darwin":
        commands = subprocess.check_output(["otool", "-l", library], text=True)
        minimum, = [line.split()[1] for line in commands.splitlines() if line.strip().startswith("minos ")]
        major, minor, *_ = minimum.split(".")
        if int(major) < 11 or int(minor):
            raise ValueError("Build the release library with a major macOS target such as 14.0")
        target = f"macosx_{major}_0_{machine}"
    else:
        target = f"linux_{machine}"
    tag = f"py3-none-{target}"
    info = dist + ".dist-info"
    files = {
        f"gen2/{name}": (PYTHON / "src/gen2" / name).read_bytes()
        for name in ("__init__.py", "qualification.py")
    }
    files["gen2/" + library.name] = library.read_bytes()
    files[f"{info}/WHEEL"] = (
        f"Wheel-Version: 1.0\nGenerator: gen2\nRoot-Is-Purelib: false\nTag: {tag}\n"
    ).encode()
    files[f"{info}/METADATA"] = (
        f"Metadata-Version: 2.4\nName: {project['name']}\nVersion: {project['version']}\n"
        f"Summary: {project['description']}\nRequires-Python: {project['requires-python']}\n"
        f"License-Expression: {project['license']}\nLicense-File: LICENSE\n"
        "Description-Content-Type: text/markdown\n\n"
    ).encode() + (PYTHON / "README.md").read_bytes()
    files[f"{info}/licenses/LICENSE"] = (PYTHON / "LICENSE").read_bytes()
    for path in notices:
        files[f"{info}/licenses/{path}"] = (ROOT / path).read_bytes()

    artifact = out / f"{dist}-{tag}.whl"
    with zipfile.ZipFile(artifact, "w") as archive:
        record = []
        for path, data in files.items():
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
            record.append(f"{path},sha256={digest.decode()},{len(data)}\n")
            archive.writestr(zipfile.ZipInfo(path), data, zipfile.ZIP_DEFLATED)
        record.append(f"{info}/RECORD,,\n")
        archive.writestr(zipfile.ZipInfo(f"{info}/RECORD"), "".join(record))
    return artifact


def npm_package(stage, library, notices):
    machine = platform.machine()
    cpu = {"x86_64": "x64", "aarch64": "arm64"}.get(machine, machine)
    if subprocess.check_output(["node", "-p", "process.arch"], text=True).strip() != cpu:
        raise ValueError("Use Node and Python for the same architecture")
    package = json.loads((NODE / "package.json").read_text())
    del package["scripts"]
    package["os"] = [sys.platform]
    package["cpu"] = [cpu]
    sources = ["index.cjs", "worker.cjs", "index.d.cts", "README.md", "LICENSE"]
    package["files"] = [*sources, "gen2.node", library.name, *notices]
    for name in [*sources, "bridge.c", "build.cjs"]:
        shutil.copyfile(NODE / name, stage / name)
    shutil.copyfile(ROOT / "bindings/gen2-ffi/include/gen2.h", stage / "gen2.h")
    subprocess.run(["node", "build.cjs"], cwd=stage, check=True)
    for path in notices:
        (stage / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, stage / path)
    (stage / "package.json").write_text(json.dumps(package, indent=2) + "\n")
    subprocess.run(["npm", "pack", "--offline", "--ignore-scripts", "--silent", "--no-update-notifier"],
                   cwd=stage, check=True, stdout=subprocess.DEVNULL)
    stem = f"{package['name']}-{package['version']}"
    return (stage / f"{stem}.tgz").rename(stage / f"{stem}-{sys.platform}-{cpu}.tgz")


def distribution_notices(native_package):
    notices = ["THIRD_PARTY_NOTICES", "licenses/laya-Apache-2.0.txt", "assets/bark/LICENSE",
               "assets/bark/NUMPY-LICENSE", "vendor/LICENSE-MIT.llama-cpp-rs"]
    notices.extend(str((SYS / "llama.cpp" / name).relative_to(ROOT)) for name in native_package.NOTICES)
    return notices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True, help="Trusted gen2-ffi shared library")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target", choices=("python", "node", "both", "all"), default="both")
    parser.add_argument("--native", type=Path, help="Trusted GEN2_LLAMA_EXPORT directory for --target all")
    args = parser.parse_args()
    if sys.platform not in ("darwin", "linux"):
        parser.error("Build on macOS or Linux")
    if not args.library.is_file():
        parser.error(f"Missing library: {args.library}")
    if args.native and args.target != "all":
        parser.error("--native requires --target all")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(SYS))
    import native_package

    notices = distribution_notices(native_package)

    # Check exactly the bytes we bundle with the same ABI negotiation used at runtime.
    sys.path.insert(0, str(PYTHON / "src"))
    from gen2 import Gen2

    name = "libgen2_ffi.dylib" if sys.platform == "darwin" else "libgen2_ffi.so"
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as work:
        stage = Path(work)
        library = stage / name
        shutil.copyfile(args.library, library)
        try:
            Gen2(library)
        except (AttributeError, OSError, RuntimeError) as error:
            parser.error(f"Expected a loadable Gen2 ABI v1 library: {error}")
        artifacts = []
        if args.target != "node":
            artifacts.append(wheel(stage, library, notices))
        if args.target != "python":
            artifacts.append(npm_package(stage, library, notices))
        if args.target == "all":
            artifacts.append(sdk(stage, library, notices))
            if args.native:
                artifacts.append(native_archive(stage, args.native, native_package))
            sums = stage / "SHA256SUMS"
            sums.write_text("".join(f"{native_package.digest(p)}  {p.name}\n" for p in artifacts))
            artifacts.append(sums)
        for artifact in artifacts:
            print(artifact.replace(args.out / artifact.name))


if __name__ == "__main__":
    main()
