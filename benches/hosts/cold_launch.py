"""Time a fresh process through a checked extraction with a fixed catalog winner."""
import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from statistics import median

from hosts.classify import MODELS, digest, now
from hosts.review_windows import NEW
from hosts.window_costs import passed, read, run

MATRIX = json.loads((Path(__file__).resolve().parents[1] / "fixtures/embedded/gamut.json").read_text())
TARGETS = {name: model["target"] for tier in ("primary", "extended")
           for name, model in MATRIX[tier].items() if "draft" not in model} | MODELS
DEADLINE_US = 1_500_000


def schedule(count, rounds):
    sizes = sorted({1, count, *(n for n in (4, 8, 16) if n <= count)})
    for index in range(rounds):
        for size in sizes[::1 if index % 2 == 0 else -1]:
            yield size, NEW[index % len(NEW)]


def catalog(names):
    directory = Path(os.environ["GEN2_MODEL_DIR"])
    controls = {"qwen3-0.6b": "PIO_TEST_MODEL", "llama-3.2-3b-instruct": "PIO_TEST_SECOND_MODEL"}
    entries = []
    for name in names:
        pin = TARGETS[name]
        path = os.environ[controls[name]] if name in controls else str(directory / pin["file"])
        # Synthetic scores fix the winner for this cost experiment only.
        entries.append(dict(id=name, path=path, sha256=pin["sha256"], quality=int(name == names[0])))
    return dict(models=entries, min_quality=1, gpu_layers=0)


async def measure(names, code, start):
    from gen2 import Gen2, Gen2Error

    library = os.environ["GEN2_LIBRARY"]
    try:
        row, trace = await run(Gen2(library), catalog(names), 2048, code, launch_us=start)
    except Gen2Error as exc:
        return dict(error=str(exc))
    candidates = trace["attempts"][0]["explanation"]["candidates"]
    if {a["id"]: a["verified_sha256"] for a in candidates} != {n: TARGETS[n]["sha256"] for n in names}:
        raise ValueError("unverified catalog")
    return dict(row, binary=digest(library), pid=os.getpid())


def collect(names, rounds):
    for model in catalog(names)["models"]:
        if not Path(model["path"]).is_file():
            raise FileNotFoundError(f"install {model['id']} before measuring a cold launch")
    for size, code in schedule(len(names), rounds):
        selected = names[:size]
        command = [sys.executable, "-B", "-m", "hosts.cold_launch", *selected, "--child", code]
        try:
            raw = subprocess.check_output([*command, str(now())], timeout=120)
            result = json.loads(raw)
        except subprocess.TimeoutExpired:
            result = dict(error="timeout")
        except subprocess.CalledProcessError as exc:
            result = dict(error=f"exit {exc.returncode}")
        print(json.dumps(dict(result, catalog=selected, code=code)), flush=True)


def stats(values):
    if not values:
        return None
    result = dict(median=median(values), minimum=min(values), maximum=max(values))
    if len(values) >= 100:
        result["p95"] = sorted(values)[(95 * len(values) - 1) // 100]
    return result


def summarize(records, names, rounds):
    groups = {}
    binary = None
    pids = set()
    for row, (size, code) in zip(records, schedule(len(names), rounds), strict=True):
        if row["catalog"] != names[:size] or row["code"] != code:
            raise ValueError("changed catalog or extraction case")
        group = groups.setdefault(size, [])
        if "error" in row:
            group.append(None)
            continue
        binary = binary or row["binary"]
        if (row["pid"] in pids or row["binary"] != binary or not re.fullmatch("[0-9a-f]{64}", binary)
                or row["model"] != names[0] or row["sha256"] != TARGETS[names[0]]["sha256"]
                or row["window"] != 2048 or row["budget"] != 8192):
            raise ValueError("changed binary, winner, settings or reused process")
        pids.add(row["pid"])
        times = [row[k] for k in ("before_open_us", "open_us", "plan_us", "load_us", "finish_us", "checked_us")]
        first = row["first_us"]
        if (any(type(t) is not int or t < 0 for t in times)
                or not row["load_us"] <= row["finish_us"] <= row["checked_us"] - sum(times[:3])
                or (first is not None and (type(first) is not int or not row["load_us"] <= first <= row["finish_us"]))
                or (first is None and row["reply"].strip())):
            raise ValueError("invalid phase timing")
        group.append(dict(row, first_us=None if first is None else sum(times[:3]) + first,
                          decode_us=None if first is None else row["finish_us"] - first))

    results = []
    for size, attempts in groups.items():
        completed = [r for r in attempts if r is not None]
        correct = [r for r in completed if passed(r)]
        timings = {key: stats([r[key] for r in completed if r[key] is not None])
                   for key in ("before_open_us", "open_us", "plan_us", "load_us", "first_us", "decode_us", "checked_us")}
        results.append(dict(entries=size, attempts=len(attempts), errors=len(attempts) - len(completed),
                            correct=len(correct), correct_in_budget=sum(r["checked_us"] <= DEADLINE_US for r in correct),
                            correct_completion_us=stats([r["checked_us"] for r in correct]), **timings))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=TARGETS, help="winner first, then unused candidates")
    parser.add_argument("--rounds", type=int, default=10)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--child", nargs=2, help=argparse.SUPPRESS)
    mode.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.rounds < 1 or len(args.names) != len(set(args.names)):
        parser.error("use distinct models and at least one round")
    if args.child:
        print(json.dumps(asyncio.run(measure(args.names, args.child[0], int(args.child[1])))))
    elif args.replay:
        results = summarize(read(args.replay), args.names, args.rounds)
        print(json.dumps(results, indent=2))
        if any(r["errors"] for r in results):
            raise SystemExit(1)
    else:
        collect(args.names, args.rounds)
