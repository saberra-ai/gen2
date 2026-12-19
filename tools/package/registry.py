"""Check the release archives and the registry graph Cargo actually packaged."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tarfile
import tomllib

ROOT = Path(__file__).resolve().parents[2]
SYS = "llama-cpp-sys-2"
WRAPPER = "llama-cpp-2"
REGISTRY = "registry+https://github.com/rust-lang/crates.io-index"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_dependencies(manifest, expected):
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


def git(path, *args):
    return subprocess.check_output(["git", "-C", path, *args], text=True).strip()


def verify(root, directory):
    head = git(root, "rev-parse", "HEAD")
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
                              "llama.cpp/common/parsers/sources.cmake",
                              "llama.cpp/ggml/src/ggml-version.h.in",
                              "llama.cpp/src/llama-version.h.in"])
            for name in files:
                require(read(name) == (path / name).read_bytes(), f"changed {package}/{name}")
        checksums[package] = sha256(archive.read_bytes()).hexdigest()
        archives[package] = dict(version=version, sha256=checksums[package])
        required[alias] = (package, version)
    return dict(head=head, native=revision, archives=archives)


if __name__ == "__main__":
    print(json.dumps(verify(ROOT, ROOT / "target/package"), indent=2))
