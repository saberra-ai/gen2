"""Run Gen2's LFM3 probes in fresh processes on macOS, or replay their records."""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from hosts.classify import digest
from hosts.cold_launch import stats
from hosts.window_costs import read

MODELS = {
    "text": "LFM3-1.7B-Q4_K_M",
    "cpu": "LFM3-1.7B-Q4_K_M",
    "vision": "LFM3-VL-2B-Q4_K_M",
    "audio": "LFM3-Audio-2B-Q4_K_M",
    "omni": "LFM3-Omni-2B-Q4_K_M",
    "speech": "LFM3-Omni-2B-Q4_K_M",
}
WORK = tuple(MODELS)


def schedule(rounds):
    for i in range(rounds):
        for task in WORK[::1 if i % 2 == 0 else -1]:
            yield i, task


def paired_schedule(rounds):
    for i, task in schedule(rounds):
        first = (i + WORK.index(task)) % 2
        for index in (first, 1 - first):
            yield index, i, task


def collect(runners, trials, *, trace=False):
    builds = [digest(binary) for binary, _ in runners]
    env = os.environ.copy()
    env.pop("PIO_DISABLE_META_PROMPT", None)
    env["GEN2_LFM3_TRACE"] = "1" if trace else "0"
    errors = 0
    for index, i, task in trials:
        binary, output = runners[index]
        command = ["/usr/bin/time", "-l", str(binary.resolve()), "--exact", "lfm3_" + task,
                   "--ignored", "--nocapture", "--test-threads=1"]
        row = dict(binary=builds[index], round=i, task=task)
        result = subprocess.run(command, capture_output=True, text=True, env=env)
        timing = re.search(r"LFM3_TIMING (.+)", result.stderr)
        rss = re.search(r"(\d+)\s+maximum resident set size", result.stderr)
        if timing:
            row.update(json.loads(timing[1]))
        if rss:
            row["peak_rss_bytes"] = int(rss[1])
        missing_trace = trace and "load_commits" not in row
        if result.returncode or not timing or not rss or missing_trace:
            errors += 1
            row["error"] = f"exit {result.returncode}, timing={bool(timing)}, rss={bool(rss)}"
            if missing_trace:
                row["error"] += ", missing startup trace"
            print(result.stdout, result.stderr, file=sys.stderr)
        print(json.dumps(row), file=output, flush=True)
    return errors


def trace_summary(trials):
    # One observation per launch and phase. Only the load can have retries.
    groups = {"load": {}, "cold": {}, "warm": {}}
    for row in trials:
        commits = row["load_commits"]
        cold, warm = row["turns"]
        if (not commits or not 0 <= row["runtime_ready_us"] <= row["load_us"]
                or sum(c["elapsed_us"] for c in commits) > row["load_us"] - row["runtime_ready_us"]):
            raise ValueError("missing load or invalid runtime clock")
        if (not 0 <= cold["trace"]["elapsed_us"] <= cold["finish_us"] - row["load_us"]
                or not 0 <= warm["trace"]["elapsed_us"] <= warm["finish_us"]):
            raise ValueError("invalid turn clock")

        for kind, records in (("load", commits), ("cold", [cold["trace"]]), ("warm", [warm["trace"]])):
            totals = {}
            for record in records:
                for phase, timing in record["native"].items():
                    us = timing["total_us"]
                    if not 0 <= timing["max_us"] <= us or timing["calls"] < 1:
                        raise ValueError("invalid native timing")
                    # A turn can include cleanup after delivery. A load is synchronous.
                    if kind == "load" and us > record["elapsed_us"]:
                        raise ValueError("native phase exceeds load commit")
                    totals[phase] = totals.get(phase, 0) + us
            for phase, us in totals.items():
                groups[kind].setdefault(phase, []).append(us)
    return {kind: {key: dict(observed=len(values), **stats(values))
                   for key, values in phases.items()} for kind, phases in groups.items()}


def replay(rows, rounds):
    if rounds < 1:
        raise ValueError("positive number of rounds required")
    pids, builds, traced = set(), set(), set()
    groups = {task: [] for task in WORK}
    for row, (i, task) in zip(rows, schedule(rounds), strict=True):
        builds.add(row["binary"])
        if len(builds) != 1 or (row["round"], row["task"]) != (i, task):
            raise ValueError("unexpected build or order")
        if "error" in row:
            continue
        cold, warm = row["turns"]
        traced.update(("runtime_ready_us" in row, "load_commits" in row, "trace" in cold, "trace" in warm))
        if len(traced) > 1:
            raise ValueError("mixed or incomplete startup tracing")
        text = task in ("cpu", "text")
        gpu = row["offload"]
        if (row["model"] != MODELS[task] or row["pid"] in pids or row["context"] != 4096 or row["meta"] != text
                or gpu["total"] != 25 or gpu["layers"] != (0 if task == "cpu" else 25)
                or (task != "cpu" and gpu["backend"] != "MTL")
                or row["peak_rss_bytes"] <= 0 or not 0 < row["load_us"] <= cold["first_us"]
                or text != (row["cancel_us"] is not None)):
            raise ValueError("unexpected runtime, placement or clock")
        pids.add(row["pid"])
        for turn in (cold, warm):
            if (not 0 < turn["first_us"] < turn["finish_us"]
                    or turn["finish"] not in ("stop", "length")
                    or turn["text_bytes"] != turn["final_text_bytes"]
                    or turn["speech_samples" if task == "speech" else "text_bytes"] <= 0):
                raise ValueError("invalid delivery")
        groups[task].append(row)

    result = {}
    for task, trials in groups.items():
        warm = [r["turns"][1] for r in trials]
        result[task] = dict(
            launches=rounds, errors=rounds-len(trials),
            load_us=stats([r["load_us"] for r in trials]),
            cold_first_us=stats([r["turns"][0]["first_us"] for r in trials]),
            cold_finish_us=stats([r["turns"][0]["finish_us"] for r in trials]),
            warm_first_us=stats([t["first_us"] for t in warm]),
            warm_finish_us=stats([t["finish_us"] for t in warm]),
            peak_rss_mib=stats([r["peak_rss_bytes"]/2**20 for r in trials]))
        if traced == {True}:
            result[task]["native_us"] = trace_summary(trials)
        if task in ("text", "cpu"):
            capped = [t for t in warm if t["output_tokens"] == 64 and t["finish"] == "length"
                      and not t["reasoning_bytes"]]
            result[task].update(
                cancel_us=stats([r["cancel_us"] for r in trials]),
                capped_streams=len(capped),
                warm_tokens_per_second=stats([63_000_000/(t["finish_us"]-t["first_us"]) for t in capped]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--binary", type=Path, help="release lfm3_variants test executable")
    mode.add_argument("--compare", nargs=3, type=Path, metavar=("BEFORE", "AFTER", "DIRECTORY"),
                      help="alternate two builds and save before.jsonl and after.jsonl")
    mode.add_argument("--replay", type=Path, help="archived JSONL")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--trace", action="store_true", help="retain startup and turn timings with --binary")
    args = parser.parse_args()
    if args.trace and not args.binary:
        parser.error("--trace requires --binary")
    if args.rounds < 1:
        parser.error("rounds must be positive")
    if args.binary:
        trials = ((0, i, task) for i, task in schedule(args.rounds))
        raise SystemExit(int(bool(collect([(args.binary, sys.stdout)], trials, trace=args.trace))))
    if args.compare:
        old, new, directory = args.compare
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "before.jsonl").open("x") as before, (directory / "after.jsonl").open("x") as after:
            errors = collect([(old, before), (new, after)], paired_schedule(args.rounds))
        raise SystemExit(int(bool(errors)))
    result = replay(read(args.replay), args.rounds)
    print(json.dumps(result, indent=2))
    raise SystemExit(int(any(r["errors"] for r in result.values())))
