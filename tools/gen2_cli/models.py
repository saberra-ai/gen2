"""A host-controlled local GGUF store. Only explicit install may access a network."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urlparse
import urllib.request


def root():
    return Path(os.environ.get("GEN2_HOME", Path.home() / ".gen2")).expanduser().resolve()


def sha(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as f:
        tmp = Path(f.name)
        try:
            json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
        if os.name == "posix":
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        tmp.unlink(missing_ok=True)


def approved(entry):
    if (not isinstance(entry, dict)
            or not isinstance(entry.get("id"), str)
            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", entry["id"])
            or not isinstance(entry.get("sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", entry["sha256"])
            or type(entry.get("bytes")) is not int or not 0 < entry["bytes"] <= 2**63 - 1
            or not isinstance(entry.get("license"), str) or not entry["license"].strip()):
        raise ValueError("Expected an approved id, lowercase SHA-256, byte count and license")
    return {k: entry[k] for k in ("id", "sha256", "bytes", "license")}


def state():
    path = root() / "installed.json"
    data = json.loads(path.read_text()) if path.exists() else {"version": 1, "models": {}}
    if data.get("version") != 1 or not isinstance(data.get("models"), dict):
        raise ValueError("Unsupported installation manifest")
    for key, entries in data["models"].items():
        if not entries or any(approved(item)["id"] != key for item in entries):
            raise ValueError("Invalid installation history")
    return data


def local(entry):
    return root() / "objects" / (entry["sha256"] + ".gguf")


def verify(file, entry):
    if file.stat().st_size != entry["bytes"] or sha(file) != entry["sha256"]:
        raise ValueError("Model size or SHA-256 mismatch. The active version was preserved")
    with file.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("Expected GGUF file")


def fetch(source, dst, size):
    url = urlparse(source)
    if url.scheme and len(url.scheme) > 1 and url.scheme != "https":
        raise ValueError("Use a local file or an HTTPS model URL")
    offset = dst.stat().st_size if dst.exists() else 0
    if offset == size:
        return
    if offset > size:
        dst.unlink()
        offset = 0
    if url.scheme == "https":
        request = urllib.request.Request(source, headers={"Range": f"bytes={offset}-"} if offset else {})
        incoming = urllib.request.urlopen(request, timeout=60)
    else:
        incoming = Path(source).expanduser().open("rb")
    with incoming as data:
        if url.scheme != "https":
            data.seek(offset)
        elif urlparse(data.url).scheme != "https":
            raise ValueError("Refusing insecure redirect")
        elif data.status == 206:
            if data.headers.get("Content-Range") != f"bytes {offset}-{size-1}/{size}":
                raise ValueError("Unexpected download range")
        elif data.status == 200:
            offset = 0
        else:
            raise ValueError("Unexpected download response")
        with dst.open("ab" if offset else "wb") as out:
            remaining = size - offset
            while chunk := data.read(min(remaining + 1, 1024 * 1024)):
                if len(chunk) > remaining:
                    raise ValueError("Download exceeds approved length")
                out.write(chunk)
                remaining -= len(chunk)
            out.flush()
            os.fsync(out.fileno())
        if remaining:
            raise ValueError("Incomplete transfer. Repeat the install command to resume")


def change(args):
    import fcntl

    store = root() / "objects"
    store.mkdir(parents=True, exist_ok=True)
    with (store / "install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = state()
        if args.action == "rollback":
            revisions = data["models"].get(args.id, [])
            if len(revisions) < 2:
                raise ValueError("No previous version to restore")
            verify(local(revisions[1]), revisions[1])
            revisions[0], revisions[1] = revisions[1], revisions[0]
        else:
            manifest = json.loads(args.manifest.read_text())
            if manifest.get("version") != 1:
                raise ValueError("Expected version 1 approval")
            entry = approved(manifest)
            dest = local(entry)
            partial = dest.with_suffix(".part")
            # Even an inconsistent new approval can name the active digest.
            # Leave the published object in place until its replacement verifies.
            try:
                verify(dest, entry)
            except (FileNotFoundError, ValueError):
                fetch(args.source, partial, entry["bytes"])
                try:
                    verify(partial, entry)
                except ValueError:
                    partial.unlink(missing_ok=True)
                    raise
                os.replace(partial, dest)
                fd = os.open(store, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            revisions = data["models"].setdefault(entry["id"], [])
            revisions[:] = [entry] + [x for x in revisions if x["sha256"] != entry["sha256"]][:1]
        write(root() / "installed.json", data)
        return revisions[0]


def catalog():
    installed = [rows[0] for rows in state()["models"].values()]
    if not installed:
        raise ValueError("No installed files. Use gen2 models install or pass --model")
    return {"version": 1, "models": [
        dict(id=e["id"], path=str(local(e)), sha256=e["sha256"]) for e in installed]}


def command(args):
    if args.action in ("install", "rollback"):
        return change(args)
    if args.action == "discover":
        return [dict(path=str(f.resolve()), bytes=f.stat().st_size)
                for f in sorted(args.directory.rglob("*.gguf")) if f.is_file() and not f.is_symlink()]
    if args.action == "verify":
        for entries in state()["models"].values():
            verify(local(entries[0]), entries[0])
    return state()


def add(commands):
    p = commands.add_parser("models", help="Manage approved local weights")
    actions = p.add_subparsers(dest="action", required=True)
    actions.add_parser("list")
    actions.add_parser("verify")
    actions.add_parser("discover").add_argument("directory", type=Path)
    install = actions.add_parser("install")
    install.add_argument("manifest", type=Path)
    install.add_argument("source", help="local path or explicit HTTPS URL")
    actions.add_parser("rollback").add_argument("id")
    p.set_defaults(handler=command)
