"""Measure the first usable LFM3 event and the complete turn in paired fresh processes."""
import argparse
from array import array
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


def pcm_cost(root, directory):
    """Measure Python-to-C conversion only, replacing the native function."""
    from types import SimpleNamespace
    sys.path.insert(0, str(root / "bindings/gen2-python/src"))
    from gen2 import Conversation
    pcm = array("f", (directory / "pineapple.f32le").read_bytes())
    if sys.byteorder != "little":
        pcm.byteswap()
    ok = SimpleNamespace(code=0, value=0)

    def receive(handle, prompt, image, buf, count, mode, tokens):
        nonlocal samples
        samples = buf
        return ok

    samples = None
    stub = SimpleNamespace(_handle=1, _native=SimpleNamespace(gen2_v1_start_media=receive))
    elapsed = []
    expected = pcm.tobytes()
    for trial in range(210):
        start = time.perf_counter_ns()
        Conversation.start_media(stub, pcm=pcm, mode="transcribe")
        duration = time.perf_counter_ns() - start
        if bytes(samples) != expected:
            raise ValueError("PCM snapshot changed")
        if trial >= 10:
            elapsed.append(duration)
    return dict(samples=len(pcm), median_ns=statistics.median(elapsed),
                p95_ns=sorted(elapsed)[189])


def concurrent(model, pcm):
    """Count visible deltas on either side of an ASR delta, without retaining text."""
    with model.new_session() as writer, model.new_session() as listener:
        writer.start_media("List the numbers one through one hundred.", tokens=128)
        events = []
        active = {"writer": writer}
        start = time.monotonic_ns()
        while active and time.monotonic_ns() - start < 180_000_000_000:
            for name, session in list(active.items()):
                event = session.poll()
                if not event:
                    continue
                if "finish" in event:
                    if event["finish"] not in ("stop", "length"):
                        raise RuntimeError("concurrent request failed")
                    del active[name]
                elif event.get("text"):
                    events.append((name, (time.monotonic_ns()-start)//1000))
                    if len(events) == 1:
                        listener.start_media(mode="transcribe", pcm=pcm, tokens=32)
                        active["asr"] = listener
            time.sleep(.0005)
        if active:
            for session in active.values():
                session.cancel()
            raise TimeoutError("simultaneous turns")
        stats = {}
        for name in ("writer", "asr"):
            times = [t for channel, t in events if channel == name]
            if not times:
                raise RuntimeError("missing text from " + name)
            stats[name] = dict(first=times[0], last=times[-1], count=len(times))
        stats["interleaved"] = stats["writer"]["last"] > stats["asr"]["first"]
        return stats


def run(root, directory, overlap=0, speech_only=False, prepare=False):
    sys.path.insert(0, str(root / "bindings/gen2-python/src"))
    from gen2 import Gen2
    weights = "LFM3-Omni-2B-Q4_K_M.gguf"
    jobs = [("speech", dict(mode="speak", prompt="Good morning.", tokens=128))]
    if not speech_only:
        pcm = array("f", (directory / "pineapple.f32le").read_bytes())
        if sys.byteorder != "little":
            pcm.byteswap()
        jobs.extend([
            ("asr", dict(mode="transcribe", pcm=pcm, tokens=32)),
            ("image", dict(image=directory / "red.png", prompt="Name this color.", tokens=16)),
        ])
    results = {}
    with Gen2().open_projector(directory / weights, directory / ("mmproj-" + weights),
                               budget_mb=6144) as model:
        loading_started = time.monotonic_ns()
        model.load()
        results["load_us"] = (time.monotonic_ns() - loading_started) // 1000
        if overlap:
            return [concurrent(model, pcm) for _ in range(overlap)]
        if prepare:
            started = time.monotonic_ns()
            if not model.prepare_speech():
                raise RuntimeError("no audio from speech preparation")
            results["prepare_us"] = (time.monotonic_ns() - started) // 1000
        for label, request in jobs:
            with model.new_session() as child:
                first, count = None, 0
                digest = sha256()
                start = time.monotonic_ns()
                child.start_media(**request)
                while time.monotonic_ns() - start < 180_000_000_000:
                    event = child.poll()
                    if event is None:
                        time.sleep(.0005)
                    elif "finish" in event:
                        if event["finish"] not in ("stop", "length") or not count:
                            raise RuntimeError(f"{label}: missing output or failed completion")
                        break
                    else:
                        if label == "speech":
                            samples = event["speech"]
                            if event["sample_rate"] != 24000 or not all(map(math.isfinite, samples)):
                                raise RuntimeError("invalid speech")
                            chunk = array("f", samples).tobytes()
                        else:
                            chunk = event["text"].encode()
                        if chunk and first is None:
                            first = time.monotonic_ns()
                        digest.update(chunk)
                        count += len(chunk)
                else:
                    child.cancel()
                    raise TimeoutError(label)
                if speech_only:
                    results["cold_first_us"] = (first - loading_started) // 1000
                results[label] = dict(first_us=(first-start)//1000,
                                      total_us=(time.monotonic_ns()-start)//1000,
                                      bytes=count, digest=digest.hexdigest())
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--python-root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--pcm-cost", action="store_true")
    p.add_argument("--overlap", type=int, default=0)
    p.add_argument("--compare-speech-preparation", action="store_true",
                   help="pair fresh launches with and without a disposable speech step")
    p.add_argument("--speech-probe", choices=["ordinary", "prepared"], help=argparse.SUPPRESS)
    p.add_argument("--base-root", type=Path)
    p.add_argument("--base-library", type=Path)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.speech_probe:
        print(json.dumps(run(args.python_root, args.directory, speech_only=True,
                             prepare=args.speech_probe == "prepared")))
        return
    if args.compare_speech_preparation:
        if (args.base_library or args.base_root or args.pcm_cost or args.overlap
                or args.rounds < 1 or not args.output):
            p.error("use --compare-speech-preparation with --rounds and --output only")
        args.base_library = Path(os.environ["GEN2_LIBRARY"])
        args.base_root = args.python_root
    if args.pcm_cost:
        print(json.dumps(pcm_cost(args.python_root, args.directory)))
        return
    if args.overlap < 0 or (args.overlap and args.base_library):
        p.error("use --overlap N separately")
    if args.base_library is None:
        print(json.dumps(run(args.python_root, args.directory, args.overlap)))
        return
    if not args.base_root or args.rounds < 1 or not args.output:
        p.error("paired mode requires --base-root, --output and at least one round")
    arms = {"base": (args.base_root, args.base_library),
            "candidate": (args.python_root, Path(os.environ["GEN2_LIBRARY"]))}
    report = {k: [] for k in arms}
    for i in range(args.rounds):
        for name in list(arms)[::(-1 if i%2 else 1)]:
            root, lib = arms[name]
            command = [sys.executable, "-B", __file__, args.directory, "--python-root", root]
            if args.compare_speech_preparation:
                command.extend(["--speech-probe", "ordinary" if name == "base" else "prepared"])
            result = subprocess.check_output(command,
                                             env=dict(os.environ, GEN2_LIBRARY=str(lib)), timeout=600)
            report[name].append(json.loads(result))
    args.output.write_text(json.dumps(report, indent=2))
    mismatched = []
    if args.compare_speech_preparation:
        print("prepare_us", statistics.median(r["prepare_us"] for r in report["candidate"]))
        print("cold_first_us", *(statistics.median(r["cold_first_us"] for r in arm)
                                 for arm in report.values()))
        print("prepared first audio wins", sum(b["speech"]["first_us"] < a["speech"]["first_us"]
                                              for a, b in zip(report["base"], report["candidate"])))
    for kind in (("speech",) if args.compare_speech_preparation else ("speech", "asr", "image")):
        equal = all(a[kind]["digest"] == b[kind]["digest"]
                    for a,b in zip(report["base"], report["candidate"]))
        if not equal:
            mismatched.append(kind)
        for field in ("first_us", "total_us"):
            values = [statistics.median(r[kind][field] for r in arm) for arm in report.values()]
            print(kind, field, *values, "exact output", equal)
    if mismatched:
        raise SystemExit(f"changed outputs: {mismatched}")


if __name__ == "__main__":
    main()
