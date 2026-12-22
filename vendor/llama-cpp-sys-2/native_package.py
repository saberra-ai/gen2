"""Cargo build helper for trusted local Apple silicon packages."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

SYS = Path(__file__).resolve().parent
NATIVE = SYS / "llama.cpp"
COMMIT = (SYS / "native-revision").read_text().strip()
LIBRARIES = (
    "llama_cpp_sys_2_common_wrapper", "mtmd", "vendor-hash", "vendor-wuffs", "llama-common",
    "llama-common-base", "llama", "ggml", "ggml-base",
    "ggml-cpu", "ggml-metal",
)
NOTICES = (
    "LICENSE", "licenses/LICENSE-jsonhpp", "vendor/hash/rotate-bits/LICENSE.md",
    "vendor/hash/sha256/LICENSE", "vendor/hash/xxhash/LICENSE", "vendor/cpp-httplib/LICENSE",
    "vendor/miniaudio/miniaudio.h", "vendor/wuffs/LICENSE", "vendor/sheredom/subprocess.h",
)


def check(condition, message):
    if not condition:
        raise SystemExit(message)


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity():
    check((SYS.parent / "llama-cpp-2/Cargo.toml").is_file(),
          "native import and export require a Gen2 source checkout")
    target = os.environ["TARGET"]
    deployment = os.getenv("MACOSX_DEPLOYMENT_TARGET")
    check(target == os.environ["HOST"] == "aarch64-apple-darwin", f"unsupported target {target}")
    check(deployment, "set MACOSX_DEPLOYMENT_TARGET explicitly")
    check(os.getenv("LLAMA_BUILD_SHARED_LIBS", "0") != "1", "requires static libraries")
    check(os.getenv("LLAMA_LIB_PROFILE", "Release") == "Release", "requires Release libraries")
    if (NATIVE / ".git").exists():
        check(command("git", "-C", NATIVE, "rev-parse", "HEAD") == COMMIT,
              "wrong native commit")
    features = sorted(k[14:] for k in os.environ if k.startswith("CARGO_FEATURE_"))
    check(features == ["COMMON", "DEFAULT", "METAL", "MTMD", "OPENMP", "SHARED_STDCXX"],
          f"unsupported native features {features}")
    wrappers = {}
    for crate in (SYS, SYS.parent / "llama-cpp-2"):
        paths = [crate / "Cargo.toml", *crate.glob("wrapper*"), *crate.glob("build.rs"),
                 *crate.glob("src/**/*.rs"), *crate.glob("native_package.py"),
                 *crate.glob("apple.cmake"), *crate.glob("macos-vocab.h"),
                 *crate.glob("metal-archive.h"), *crate.glob("short-prefill.metal")]
        for path in sorted(paths):
            print(f"cargo:rerun-if-changed={path}")
            wrappers[str(path.relative_to(SYS.parent))] = digest(path)
    return dict(schema=1, target=target, deployment=deployment, native=COMMIT,
                wrapper_sha256=hashlib.sha256(json.dumps(wrappers).encode()).hexdigest(),
                compiler=command("xcrun", "clang++", "--version").splitlines()[0],
                abi="libc++", features=features, metal="embedded",
                short_prefill=os.getenv("GEN2_METAL_SHORT_PREFILL") == "1",
                precompiled_metal=os.getenv("GEN2_PRECOMPILE_METAL") == "1")


def export(out, dest, metadata):
    check((NATIVE / ".git").exists(), "initialize the llama.cpp submodule")
    check(not command("git", "-C", NATIVE, "status", "--porcelain"), "dirty native checkout")
    info = (out / "build/common/build-info.cpp").read_text()
    revision = re.search(r'LLAMA_COMMIT = "([a-f0-9]{7,40})"', info)
    check(revision and COMMIT.startswith(revision[1]), "stale CMake output")
    lines = (out / "build/CMakeCache.txt").read_text().splitlines()
    cache = {re.sub(r"^([A-Z0-9_]+):[A-Z]+=", r"\1=", line) for line in lines}
    if "GEN2_PRECOMPILE_METAL" not in os.environ:
        metadata["precompiled_metal"] = "GEN2_PRECOMPILE_METAL=ON" in cache
    precompile = "ON" if metadata["precompiled_metal"] else "OFF"
    short_prefill = "ON" if metadata["short_prefill"] else "OFF"
    for flag in [f"GEN2_PRECOMPILE_METAL={precompile}", f"GEN2_METAL_SHORT_PREFILL={short_prefill}",
                 "GEN2_MAPPED_VOCAB=ON", "GEN2_LAZY_METAL=ON", "GEN2_FIXED_REPACK=ON",
                 "GEN2_ARM_BATCH_PARITY=ON",
                 "GEN2_METAL_CHECKPOINTS=ON", "GGML_METAL_EMBED_LIBRARY=ON", "GGML_METAL=ON",
                 "GGML_NATIVE=OFF", "GGML_OPENMP_ENABLED=OFF",
                 "CMAKE_OSX_DEPLOYMENT_TARGET=" + metadata["deployment"],
                 "CMAKE_CXX_COMPILER=/usr/bin/c++", "CMAKE_BUILD_TYPE=Release"]:
        check(flag in cache, f"expected {flag}")
    dest.mkdir(parents=True)
    for lib in LIBRARIES:
        name = f"lib{lib}.a"
        paths = list(out.rglob(name))
        check(paths, f"missing {name}")
        shutil.copyfile(paths[0], dest / name)
    shutil.copyfile(out / "bindings.rs", dest / "bindings.rs")
    shutil.copyfile(SYS.parent / "LICENSE-MIT.llama-cpp-rs", dest / "LICENSE-MIT.llama-cpp-rs")
    for name in NOTICES:
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(NATIVE / name, dest / name)
    metadata["sha256"] = checksums(dest)
    (dest / "manifest.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def checksums(root):
    files = ["bindings.rs", "LICENSE-MIT.llama-cpp-rs", *NOTICES,
             *(f"lib{lib}.a" for lib in LIBRARIES)]
    return {name: digest(root / name) for name in files}


def consume(out, root, expected):
    check(root.is_absolute(), "provide an absolute package path")
    print(f"cargo:rerun-if-changed={root}")
    actual = json.loads((root / "manifest.json").read_text())
    check(isinstance(actual, dict), "expected manifest object")
    # Consumers need no Metal compiler. Honor an explicit pin, otherwise
    # accept either build variant, with the same manifest and digest checks.
    check(type(actual.get("precompiled_metal")) is bool, "native package precompiled_metal mismatch")
    if "GEN2_PRECOMPILE_METAL" not in os.environ:
        expected["precompiled_metal"] = actual["precompiled_metal"]
    for key, value in expected.items():
        check(actual.get(key) == value, f"native package {key} mismatch, expected {value}")
    check(actual.get("sha256") == checksums(root), "native package checksum mismatch")
    shutil.copyfile(root / "bindings.rs", out / "bindings.rs")
    print(f"cargo:rustc-link-search=native={root}")
    for lib in LIBRARIES:
        print(f"cargo:rustc-link-lib=static={lib}")


if __name__ == "__main__":
    action, path = sys.argv[1:]
    operation = {"export": export, "consume": consume}[action]
    try:
        operation(Path(os.environ["OUT_DIR"]), Path(path), identity())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"native package {action} failed: {error}") from error
