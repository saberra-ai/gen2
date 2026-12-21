"""Check the release archives and the registry graph Cargo actually packaged."""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tomllib

ROOT = Path(__file__).resolve().parents[2]
SYS = "llama-cpp-sys-2"
APPLE = 'cfg(all(target_os = "macos", any(target_arch = "aarch64", target_arch = "arm64")))'

WRAPPER = "llama-cpp-2"
REGISTRY = "registry+https://github.com/rust-lang/crates.io-index"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_dependencies(manifest, expected):
    if manifest.get("package", {}).get("name") == "gen2-" + WRAPPER:
        edge = manifest.get("target", {}).get(APPLE, {}).get("dependencies", {}).get(SYS)
        require(isinstance(edge, dict) and "metal" in edge.get("features", []),
                "Apple silicon must enable Metal on the native fork")
    for alias, (package, version) in expected.items():
        require(alias in manifest["dependencies"], f"missing dependency {alias}")
        for section in [manifest, *manifest.get("target", {}).values()]:
            deps = section.get("dependencies", {})
            if alias in deps:
                edge = deps[alias]
                require(isinstance(edge, dict) and edge.get("package") == package
                        and edge.get("version") == "=" + version
                        and not edge.keys() & {"path", "git", "registry", "registry-index"},
                        f"incorrect registry dependency {alias}: {edge}")


def verify_lock(lock, expected, checksums):
    for alias, (package, version) in expected.items():
        matches = [p for p in lock["package"] if p["name"] in (alias, package)]
        require(len(matches) == 1 and matches[0]["name"] == package
                and matches[0]["version"] == version and matches[0].get("source") == REGISTRY
                and matches[0].get("checksum") == checksums[package],
                f"expected one registry package matching the archive for {package}")


def linked_symbols(link_map):
    return set(re.findall(r"^0x[0-9A-Fa-f]+\s+0x[0-9A-Fa-f]+\s+\[ *\d+\] _([a-z_]+)$",
                          link_map, re.MULTILINE))


def verify_revision(revision, common, output):
    require(revision.encode() in common, "native archive lacks the expected revision")
    require(f"cargo:rustc-env=GEN2_LLAMA_REVISION={revision}" in output.splitlines(),
            "Rust and native build revisions disagree")


def verify_host(directory, profile, mode, revision):
    tree = (directory / f"{profile}.tree").read_text()
    for package, feature in [(SYS, "metal"), (SYS, "mtmd"), (WRAPPER, "llguidance")]:
        require(f'gen2-{package} feature "{feature}"' in tree, f"missing {package}/{feature}")
    build = directory / "target" / mode / "build"
    native, = build.glob("gen2-llama-cpp-sys-2-*/out/build/common/libllama-common-base.a")
    output, = build.glob("gen2-[0-9a-f]*/output")
    verify_revision(revision, native.read_bytes(), output.read_text())
    linked = linked_symbols((directory / f"{profile}.map").read_text(errors="replace"))
    required = {"llama_decode", "llama_model_load_from_file", "mtmd_audio_stream_init"}
    require(required <= linked, f"missing linked native symbols: {sorted(required - linked)}")
    return sorted(required)


def git(path, *args):
    return subprocess.check_output(["git", "-C", path, *args], text=True).strip()


def verify(root, directory):
    head = git(root, "rev-parse", "HEAD")
    require(not git(root, "status", "--porcelain", "--untracked-files=no"),
            "release source must match HEAD")
    native = root / "vendor" / SYS / "llama.cpp"
    revision = (native.parent / "native-revision").read_text().strip()
    require(git(native, "rev-parse", "HEAD") == revision
            and git(root, "rev-parse", "HEAD:vendor/llama-cpp-sys-2/llama.cpp") == revision
            and not git(native, "status", "--porcelain"), "wrong or dirty native checkout")
    checksums, required, archives = {}, {}, {}
    for alias in [SYS, WRAPPER, "gen2"]:
        path = root if alias == "gen2" else root / "vendor" / alias
        package = "gen2" if alias == "gen2" else "gen2-" + alias
        version = tomllib.loads((path / "Cargo.toml").read_text())["package"]["version"]
        prefix = f"{package}-{version}"
        archive = directory / (prefix + ".crate")
        with tarfile.open(archive) as cargo:
            def read(name):
                return cargo.extractfile(f"{prefix}/{name}").read()

            manifest = tomllib.loads(read("Cargo.toml").decode())
            lock = tomllib.loads(read("Cargo.lock").decode())
            metadata = json.loads(read(".cargo_vcs_info.json"))
            require(metadata["git"]["sha1"] == head and not metadata["git"].get("dirty"),
                    f"{archive} must come from clean HEAD")
            require(manifest["package"]["name"] == package
                    and manifest["package"]["version"] == version, f"unexpected {archive}")
            verify_dependencies(manifest, required)
            verify_lock(lock, required, checksums)
            files = ["build.rs", "src/lib.rs", "LICENSE" if alias == "gen2" else "LICENSE-MIT"]
            if alias == SYS:
                files.extend(["native-revision", "native_package.py", "llama.cpp/LICENSE",
                              "llama.cpp/vendor/wuffs/LICENSE", "llama.cpp/vendor/wuffs/CMakeLists.txt",
                              "llama.cpp/vendor/wuffs/wuffs-image.c", "llama.cpp/vendor/wuffs/wuffs-image.h",
                              "llama.cpp/common/parsers/sources.cmake",
                              "llama.cpp/ggml/src/ggml-version.h.in",
                              "llama.cpp/src/llama-version.h.in"])
            members = {m.name.removeprefix(prefix + "/") for m in cargo if m.isfile()}
            require(set(files + ["Cargo.toml.orig"]) <= members, f"incomplete {package}")
            for member in cargo.getmembers():
                name = member.name.removeprefix(prefix + "/")
                if not member.isfile() or name in {"Cargo.lock", "Cargo.toml", ".cargo_vcs_info.json"}:
                    continue
                source = path / ("Cargo.toml" if name == "Cargo.toml.orig" else name)
                require(source.resolve().is_relative_to(path.resolve()), f"invalid {name}")
                require(read(name) == source.read_bytes(), f"changed {package}/{name}")
        checksums[package] = sha256(archive.read_bytes()).hexdigest()
        archives[package] = dict(version=version, sha256=checksums[package])
        required[alias] = (package, version)
    return dict(head=head, native=revision, archives=archives)


if __name__ == "__main__":
    print(json.dumps(verify(ROOT, ROOT / "target/package"), indent=2))
