"""Run against an isolated local consumer produced by consumer.py."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def reject(host, path, reason):
    result = subprocess.run(
        ["cargo", "build", "--offline"], cwd=host, text=True, capture_output=True,
        env=dict(os.environ, GEN2_LLAMA_PREBUILT=str(path)))
    if not result.returncode or reason not in result.stderr or "GEN2_LLAMA_PREBUILT" not in result.stderr:
        raise RuntimeError(result.stderr)
    print("rejected", reason)


if __name__ == "__main__":
    host, source = (Path(a).resolve() for a in sys.argv[1:])
    with tempfile.TemporaryDirectory() as temp:
        package = Path(temp) / "native"
        reject(host, package, "manifest.json")
        shutil.copytree(source, package)
        manifest = package / "manifest.json"
        original = json.loads(manifest.read_text())
        for key in ("target", "deployment", "native", "wrapper_sha256", "compiler", "abi", "features",
                    "metal", "precompiled_metal", "short_prefill"):
            manifest.write_text(json.dumps({**original, key: None}))
            reject(host, package, f"{key} mismatch")
        manifest.write_text(json.dumps(original))
        with (package / "bindings.rs").open("ab") as bindings:
            bindings.write(b" ")
        reject(host, package, "checksum mismatch")
