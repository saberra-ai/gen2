import asyncio
import hashlib
import json
import os
from pathlib import Path
import signal
import tempfile
from time import monotonic_ns

import paired

HERE = Path(__file__).resolve().parent
PATCH = HERE / "process_loss.patch"
FIXTURE = HERE / "process_loss.rs"


def identity():
    return {file.name: hashlib.sha256(file.read_bytes()).hexdigest()
            for file in (PATCH, FIXTURE, Path(__file__))}


async def read(proc, event, expected=None):
    line = await proc.stdout.readline()
    try:
        msg = json.loads(line)
    except (ValueError, UnicodeDecodeError):
        raise RuntimeError(f"missing process receipt for {event}") from None
    if (not isinstance(msg, list) or len(msg) != 2 or msg[0] != event
            or not isinstance(msg[1], str) or not msg[1].strip()
            or (expected is not None and msg[1] != expected)):
        raise RuntimeError(f"invalid process receipt for {event}")
    return msg[1]


async def send(proc, event, value="ok"):
    proc.stdin.write((json.dumps([event, value]) + "\n").encode())
    await proc.stdin.drain()


async def shutdown(proc):
    await read(proc, "shutdown", "ok")
    if await proc.stdout.readline() or await proc.wait() != 0:
        raise RuntimeError("unexpected output or failure after shutdown")


class MissedCancellation(RuntimeError):
    def __init__(self, receipt):
        super().__init__(f"compute settled without native cancellation after {receipt['observation_us']} us")
        self.receipt = receipt


async def exchange(origin, compute, engine, flock, victim, *, expect_decline=False):
    ids = []
    for role, proc in (("origin", origin), ("compute", compute)):
        await read(proc, "role", role)
        await read(proc, "engine", f"local.{engine}")
        await read(proc, "flock", flock)
        ids.append(await read(proc, "node"))
    if ids[0] == ids[1]:
        raise RuntimeError("disposable identities collided")
    await send(origin, "invitation", await read(compute, "invitation"))
    if await read(origin, "words") != await read(compute, "words"):
        raise RuntimeError("bilateral comparison differs")
    await send(compute, "confirm", ids[0])
    await send(origin, "confirm", ids[1])
    await read(compute, "paired", "ok")
    await read(origin, "paired", "ok")
    await read(origin, "denied", "ok")
    await send(compute, "grant")
    await read(compute, "granted", "ok")
    if expect_decline:
        await send(origin, "lookup", "expect_decline")
        await read(origin, "declined", "ok")
        await send(compute, "arm", "expect_decline")
        await read(compute, "idle", "ok")
        await shutdown(origin)
        await shutdown(compute)
        return dict(lost="neither", before_grant="denied", control="model_verified",
                    outcome="lease_required", generations_started=0, shutdown="ok")
    await send(origin, "lookup")
    await read(origin, "bound", "ok")
    await send(compute, "arm")
    await read(compute, "armed", "ok")
    await send(origin, "generate")
    await read(compute, "partial", "ok")
    await send(origin, "pending")
    await read(origin, "pending", "ok")

    if victim == "neither":
        start = monotonic_ns()
        await send(origin, "observe", "finish")
        await read(origin, "delivered", "ok")
        elapsed_us = (monotonic_ns() - start) // 1000
        await send(compute, "observe")
        await read(compute, "terminal", "settled_without_cancellation")
        await shutdown(origin)
        await shutdown(compute)
        return dict(lost=victim, before_grant="denied", control="bound", partial=True,
                    pending=True, outcome="delivered", observation_us=elapsed_us, shutdown="ok")
    if victim == "compute":
        lost, survivor, outcome = compute, origin, "interrupted"
    elif victim == "origin":
        lost, survivor, outcome = origin, compute, "native_cancelled"
    else:
        raise ValueError("invalid termination target")
    start = monotonic_ns()
    lost.kill()
    if await lost.wait() != -signal.SIGKILL:
        raise RuntimeError("endpoint exited before forced termination")
    await send(survivor, "observe")
    if victim == "origin":
        outcome = await read(survivor, "terminal")
        if outcome not in ("native_cancelled", "settled_without_cancellation"):
            raise RuntimeError("invalid compute terminal")
    else:
        await read(survivor, outcome, "ok")
    elapsed_us = (monotonic_ns() - start) // 1000
    await shutdown(survivor)
    receipt = dict(lost=victim, before_grant="denied", control="bound", partial=True,
                   pending=True, outcome=outcome, observation_us=elapsed_us, shutdown="ok")
    if outcome == "settled_without_cancellation":
        raise MissedCancellation(receipt)
    return receipt


async def launch(binary, native, engine, flock, victim, *, compute_binary=None, require_lease=False):
    mixed = compute_binary is not None and compute_binary != binary
    if mixed and require_lease and victim != "neither":
        raise ValueError("a declined generation cannot exercise live peer loss")
    children = []
    with tempfile.TemporaryDirectory(prefix="gen2-pair-") as root:
        try:
            for role, executable in (("origin", binary), ("compute", compute_binary or binary)):
                directory = Path(root) / role
                directory.mkdir(mode=0o700)
                env = dict(os.environ, TMPDIR=str(directory))
                env.pop("GEN2_REQUIRE_PEER_LEASE", None)
                if require_lease:
                    env["GEN2_REQUIRE_PEER_LEASE"] = "1"
                proc = await asyncio.create_subprocess_exec(
                    "/usr/bin/sandbox-exec", "-f", paired.SANDBOX, executable, "--process-loss",
                    role, os.environ["PIO_MODEL"], cwd=native, env=env,
                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL)
                children.append(proc)
            run = exchange(*children, engine, flock, victim, expect_decline=mixed and require_lease)
            return await asyncio.wait_for(run, timeout=300)
        finally:
            for proc in children:
                if proc.returncode is None:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                await proc.wait()


def check_lease_timing(outcome):
    if outcome["lost"] == "neither":
        if outcome["observation_us"] <= 1_000_000:
            raise RuntimeError("healthy control must outlast one lease")
    elif outcome["observation_us"] > 2_000_000:
        raise RuntimeError("peer loss exceeded the two-second observation limit")


def replay(native, engine, flock, legacy=None, *, mixed_loss=False, require_lease=False):
    if mixed_loss and require_lease or (mixed_loss or require_lease) and legacy is None:
        raise ValueError("select one mixed-version policy with a standard executable")
    binary = paired.build(native)
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    print("process_fixture_sha256=" + digest, flush=True)
    if legacy is not None:
        standard = hashlib.sha256(legacy.read_bytes()).hexdigest()
        if standard == digest:
            raise RuntimeError("mixed pairs require two distinct binaries")
        print("standard_fixture_sha256=" + standard, flush=True)
    mixed = [("origin", legacy, binary), ("compute", binary, legacy)] if legacy else []
    cases = [(role, origin, compute, "neither") for role, origin, compute in mixed]
    cases.extend((None, binary, binary, victim) for victim in ("neither", "compute", "origin"))
    if mixed_loss:
        cases.extend((role, origin, compute, victim) for role, origin, compute in mixed
                     for victim in ("compute", "origin"))
    misses = []
    for role, origin, compute, victim in cases:
        try:
            outcome = asyncio.run(launch(origin, native, engine, flock, victim,
                                         compute_binary=compute, require_lease=require_lease))
        except MissedCancellation as error:
            if not mixed_loss or role is None:
                raise
            outcome = error.receipt
            misses.append(f"standard {role}, lost {victim}")
        if role is not None:
            outcome["standard_endpoint"] = role
        print(json.dumps(outcome, sort_keys=True), flush=True)
        if legacy is not None and (role is None or (victim == "neither" and not require_lease)):
            check_lease_timing(outcome)
    if misses:
        raise RuntimeError("missing native cancellation in " + " and ".join(misses))
