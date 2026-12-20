"""Build a detached Pio consumer with its pinned Flock and a local Gen2 checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import paired
import process_loss

HERE = Path(__file__).resolve().parent
PIO = "adfabed13c6106df5240f2e90e729bac8c173308"
FLOCK = "4c086272fe40ff6de7afc34cbbe3c8ebbd1d4946"


def run(cwd, *args, capture=False):
    result = subprocess.run(args, cwd=cwd, text=True,
                            stdout=subprocess.PIPE if capture else None)
    if result.returncode and result.stdout:
        print(result.stdout, end="")
    result.check_returncode()
    return result.stdout


def inventory(root):
    hashes = {}
    for name in ("Cargo.toml", "Cargo.lock", "build.rs", "src",
                 "vendor/llama-cpp-2", "vendor/llama-cpp-sys-2"):
        path = root / name
        for file in path.rglob("*") if path.is_dir() else [path]:
            if file.is_symlink():
                raise ValueError(f"unbound symlink {file}")
            if file.is_file() and file.name != ".git":
                hashes[file.relative_to(root).as_posix()] = hashlib.sha256(file.read_bytes()).hexdigest()
    return json.dumps(hashes, sort_keys=True).encode()


def check_graph(graph, pio, engine):
    native = pio / "native"
    paths = {
        "pio-flock": native / "pio-flock",
        "pio-app-host": native / "pio-app-host",
        "flock": pio / "vendor/flock/source",
        "pio-gen2": native / "pio-gen2",
        "gen2": engine,
        "gen2-llama-cpp-2": engine / "vendor/llama-cpp-2",
        "gen2-llama-cpp-sys-2": engine / "vendor/llama-cpp-sys-2",
    }
    nodes = {node["id"]: node for node in graph["resolve"]["nodes"]}
    ids = {}
    for name, directory in paths.items():
        matches = [p for p in graph["packages"] if p["name"] == name]
        if len(matches) != 1 or Path(matches[0]["manifest_path"]).resolve() != directory / "Cargo.toml":
            raise ValueError(f"unexpected Cargo resolution for {name}")
        ids[name] = matches[0]["id"]
    native_links = [p["id"] for p in graph["packages"] if p.get("links") == "llama"]
    if native_links != [ids["gen2-llama-cpp-sys-2"]]:
        raise ValueError("expected a single Gen2 native provider")
    for parent, child in [
        ("pio-flock", "flock"), ("pio-flock", "pio-app-host"),
        ("pio-app-host", "pio-gen2"), ("pio-gen2", "gen2"),
        ("gen2", "gen2-llama-cpp-2"), ("gen2-llama-cpp-2", "gen2-llama-cpp-sys-2"),
    ]:
        if ids[child] not in nodes[ids[parent]]["dependencies"]:
            raise ValueError(f"missing edge {parent} -> {child}")
    features = nodes[ids["gen2"]]["features"]
    if not {"backend-llamacpp", "asr-dynamic"}.issubset(features):
        raise ValueError("missing local text or speech support")
    if {"backend-external-api", "hf"}.intersection(features):
        raise ValueError("unexpected network-capable Gen2 feature")
    return features


def prepare(work, source, engine):
    pio = work / "pio"
    run(work, "git", "clone", "--quiet", "--bare", "--shared", source, "origin.git")
    run(work, "git", "--git-dir=origin.git", "worktree", "add", "--quiet", "--detach", pio, PIO)
    (work / "pio-gen2").symlink_to(engine, target_is_directory=True)
    run(pio, "git", "apply", HERE / "pio.patch")
    shutil.copyfile(HERE / "candidate.rs", pio / "native/pio-flock/src/candidate.rs")
    return pio


def install_lease(pio, negotiated):
    run(pio, "git", "apply", HERE / "peer_lease.patch")
    dest = pio / "native/pio-flock/src/inference"
    dest.mkdir(exist_ok=True)
    shutil.copyfile(HERE / "peer_lease.rs", dest / "peer_lease.rs")
    if negotiated:
        run(pio, "git", "apply", HERE / "negotiate_lease.patch")


def verify(pio, engine, smoke, sockets=False, loss=False, lease=False, negotiated=False,
           *, mixed_loss=False, require_lease=False):
    native = pio / "native"
    target = next(line.split()[1] for line in run(native, "rustc", "-vV", capture=True).splitlines()
                  if line.startswith("host:"))
    metadata = run(native, "cargo", "metadata", "--offline", "--format-version", "1",
                   "--filter-platform", target, "--features", "pio-flock/dictation", capture=True)
    features = check_graph(json.loads(metadata), pio, engine)
    revision = json.loads((pio / "vendor/flock/upstream.json").read_text())["revision"]
    if revision != FLOCK or run(pio, "git", "rev-parse", "HEAD", capture=True).strip() != PIO:
        raise ValueError("unexpected host revision")
    pin = inventory(engine)
    manifest = native / "pio-gen2/candidate.json"
    if not manifest.exists() or manifest.read_bytes() != pin:
        manifest.write_bytes(pin)
    lease_inputs = ["peer_lease.patch", "peer_lease.rs"]
    if negotiated:
        lease_inputs.append("negotiate_lease.patch")
    print(json.dumps({
        "paired_fixture": paired.identity() if sockets or loss else None,
        "loss_fixture": process_loss.identity() if loss else None,
        "peer_lease": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                       for name in lease_inputs} if lease or negotiated else None,
        "pio": PIO, "flock": FLOCK, "gen2_path": str(engine),
        "gen2_head": run(engine, "git", "rev-parse", "HEAD", capture=True).strip(),
        "gen2_dirty": bool(run(engine, "git", "status", "--porcelain", capture=True)),
        "gen2_inventory": hashlib.sha256(pin).hexdigest(), "gen2_features": features,
        "host_lock": hashlib.sha256((native / "Cargo.lock").read_bytes()).hexdigest(),
        "target": target, "host_patch": hashlib.sha256((HERE / "pio.patch").read_bytes()).hexdigest(),
    }, indent=2), flush=True)
    legacy = None
    if negotiated and loss:
        legacy = pio.parent / "standard_compute"
        shutil.copy2(paired.build(native), legacy)
    if lease or negotiated:
        install_lease(pio, negotiated)
    if smoke:
        test = ["cargo", "test", "--offline", "--locked", "-p", "pio-flock",
                "--features", "dictation", "--lib"]
        run(native, *test, "inference::tests::")
        output = run(native, *test, "inference::candidate::candidate_host", "--", "--exact",
                     "--ignored", "--nocapture", capture=True)
        print(output, end="")
        if f"candidate=local.{hashlib.sha256(pin).hexdigest()} flock={FLOCK}" not in output:
            raise RuntimeError("smoke did not run with the pinned host and engine")
    if sockets:
        paired.replay(native, hashlib.sha256(pin).hexdigest(), FLOCK)
    try:
        if loss:
            process_loss.replay(native, hashlib.sha256(pin).hexdigest(), FLOCK, legacy,
                                mixed_loss=mixed_loss, require_lease=require_lease)
    finally:
        if (smoke or sockets or loss) and inventory(engine) != pin:
            raise RuntimeError("candidate changed during verification")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pio", type=Path)
    parser.add_argument("--engine", type=Path, default=HERE.parents[1])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--paired", action="store_true",
                        help="run two disposable macOS Pio profiles over local Flock sockets")
    parser.add_argument("--process-loss", action="store_true",
                        help="test abrupt origin and compute process loss on macOS loopback")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--peer-lease", action="store_true",
                      help="use a separate heartbeat service in the disposable paired hosts")
    mode.add_argument("--negotiate-lease", action="store_true",
                      help="opt in on v1 and check both mixed pairs with --process-loss")
    mode.add_argument("--mixed-loss", action="store_true",
                      help="test negotiated v1 and terminate each endpoint in both mixed pairs")
    mode.add_argument("--require-lease", action="store_true",
                      help="decline mixed generation and verify upgraded v1 loss handling")
    args = parser.parse_args()
    if (args.mixed_loss or args.require_lease) and not args.process_loss:
        parser.error("mixed-version checks require --process-loss")
    os.environ.pop("GEN2_REQUIRE_PEER_LEASE", None)
    if args.require_lease:
        os.environ["GEN2_REQUIRE_PEER_LEASE"] = "1"
    if (args.peer_lease or args.negotiate_lease) and not (args.process_loss or args.paired):
        parser.error("heartbeat modes require --process-loss or --paired")
    engine = args.engine.resolve(strict=True)
    os.environ.update(CARGO_NET_OFFLINE="true", CARGO_BUILD_JOBS="1", CMAKE_BUILD_PARALLEL_LEVEL="1",
                      CARGO_PROFILE_TEST_DEBUG="0")
    if args.smoke or args.paired or args.process_loss:
        inputs = ["PIO_MODEL"]
        if args.smoke or args.paired:
            inputs.extend(["PIO_BARK", "PIO_ORT", "PIO_WAV"])
        for name in inputs:
            os.environ[name] = str(Path(os.environ[name]).resolve(strict=True))
        if not os.environ.get("PIO_MODEL_SHA256"):
            parser.error("supply an independently approved PIO_MODEL_SHA256")
        os.environ.setdefault("CARGO_TARGET_DIR", str(engine / "target/hosts"))
    if args.paired or args.process_loss:
        paired.require_platform()
        os.environ["CARGO_PROFILE_DEV_DEBUG"] = "0"
    with tempfile.TemporaryDirectory(prefix="gen2-hosts-") as name:
        pio = prepare(Path(name).resolve(), args.pio.resolve(strict=True), engine)
        if args.paired or args.process_loss:
            run(pio, "git", "apply", paired.PATCH)
        if args.process_loss:
            run(pio, "git", "apply", process_loss.PATCH)
            dest = pio / "native/pio-flock/examples/paired_compute"
            dest.mkdir()
            shutil.copyfile(process_loss.FIXTURE, dest / "process_loss.rs")
        verify(pio, engine, args.smoke, args.paired, args.process_loss,
               args.peer_lease, args.negotiate_lease or args.mixed_loss or args.require_lease,
               mixed_loss=args.mixed_loss, require_lease=args.require_lease)


if __name__ == "__main__":
    main()
