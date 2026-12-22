"""Paired process launch and resident-model measurements."""
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import models

PROMPT = "In a few sentences, explain why the ocean appears blue."
METRICS = ("launch_first_us", "cold_total_us", "warm_first_us", "warm_total_us")


def worker(args, cli):
    start = args.started
    with cli.Gen2(cli.library()).open(args.model, context=args.context, budget_mb=args.budget) as chat:
        chat.load()
        before = time.monotonic_ns()
        cold = cli.turn(chat, PROMPT, args.tokens)
        with chat.new_session() as peer:
            warm = cli.turn(peer, PROMPT, args.tokens)
    offset = (before - start) // 1000
    return dict(launch_first_us=offset+cold["first_us"], cold_total_us=offset+cold["elapsed_us"],
                warm_first_us=warm["first_us"], warm_total_us=warm["elapsed_us"],
                cold_tokens=cold["tokens"], warm_tokens=warm["tokens"],
                cold_native_first_us=cold["native_first_us"], warm_native_first_us=warm["native_first_us"])


def run(args, cli):
    if args.output.exists():
        raise ValueError("Choose a new output path")
    if not 1 <= args.rounds <= 500 or min(args.budget, args.context, args.tokens) < 1:
        raise ValueError("Expected positive sizes and 1–500 rounds")
    files = {models.sha(path): path.resolve(strict=True) for path in args.model}
    if len(files) != len(args.model):
        raise ValueError("Duplicate weights in matrix")
    results = {digest: [] for digest in files}
    info = cli.doctor(args)
    if "error" in info:
        raise ValueError(info["error"])
    config = dict(tokens=args.tokens, context=args.context, budget_mb=args.budget,
                  prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest())
    report = dict(version=1, hardware=info["hardware"], library_sha256=info["library_sha256"],
                  config=config, rounds=args.rounds, samples=results, complete=False)
    for i in range(args.rounds):
        for digest in list(files)[::(-1 if i % 2 else 1)]:
            script = Path(sys.argv[0]).resolve()
            proc = [sys.executable, "-B", str(script), "_sample", str(files[digest]),
                    str(args.context), str(args.budget), str(args.tokens)]
            data = subprocess.check_output([*proc, str(time.monotonic_ns())], timeout=660)
            results[digest].append(json.loads(data))
            models.write(args.output, report)
    report["complete"] = True
    summary = summarize(report)
    models.write(args.output, report)
    return summary


def summarize(report):
    n = report["rounds"]
    if (report["version"] != 1 or report["complete"] is not True or not report["samples"]
            or type(n) is not int or not 1 <= n <= 500):
        raise ValueError("Expected complete matrix v1")
    result = {}
    for key, rows in report["samples"].items():
        if len(rows) != n or any(type(r[k]) is not int or r[k] <= 0
                                for r in rows for k in (*METRICS, "cold_tokens", "warm_tokens")):
            raise ValueError("Invalid or missing matrix sample")
        if any(r["cold_tokens"] != r["warm_tokens"] or r["cold_tokens"] > report["config"]["tokens"]
               or r["launch_first_us"] > r["cold_total_us"] or r["warm_first_us"] > r["warm_total_us"]
               for r in rows):
            raise ValueError("Mismatched workload or inverted timing")
        stats = {}
        for k in METRICS:
            values = sorted(r[k] for r in rows)
            stats[k] = dict(median=statistics.median(values), minimum=values[0], maximum=values[-1])
            if n >= 100:
                stats[k]["p95"] = values[math.ceil(.95*n)-1]
        result[key] = stats
    return result


def compare(before, after, limit):
    a, b = summarize(before), summarize(after)
    if not math.isfinite(limit) or not 0 <= limit <= 100:
        raise ValueError("Expected a regression limit between 0 and 100 percent")
    if min(before["rounds"], after["rounds"]) < 5:
        raise ValueError("Use at least five rounds per side to compare")
    if a.keys() != b.keys() or before["hardware"] != after["hardware"] or before["config"] != after["config"]:
        raise ValueError("Hardware, OS, model or workload changed. Establish a new baseline")
    changes, regressions = {}, []
    for digest in a:
        counts = {r["cold_tokens"] for report in (before, after) for r in report["samples"][digest]}
        if len(counts) != 1:
            raise ValueError("Different completion lengths")
        changes[digest] = {}
        for name in METRICS:
            change = 100 * (b[digest][name]["median"] - a[digest][name]["median"]) / a[digest][name]["median"]
            changes[digest][name] = round(change, 3)
            if change > limit:
                regressions.append([digest, name])
    return dict(version=1, percent_change=changes, regressions=regressions)


def check(args):
    result = compare(json.loads(args.baseline.read_text()), json.loads(args.current.read_text()), args.limit)
    if result["regressions"]:
        print(json.dumps(result, indent=2))
        raise SystemExit(1)
    return result


def add_matrix(commands, cli):
    sample = commands.add_parser("_sample", help="Measure one cold/resident pair for matrix")
    sample.add_argument("model")
    for name in ("context", "budget", "tokens", "started"):
        sample.add_argument(name, type=int)
    sample.set_defaults(handler=lambda a: worker(a, cli))
    matrix = commands.add_parser("matrix", help="Run a local GGUF cold and resident benchmark matrix")
    matrix.add_argument("--model", type=Path, action="append", required=True)
    matrix.add_argument("--rounds", type=int, default=5)
    matrix.add_argument("--budget", type=int, default=4096)
    matrix.add_argument("--context", type=int, default=2048)
    matrix.add_argument("--tokens", type=int, default=32)
    matrix.add_argument("--output", type=Path, required=True)
    matrix.set_defaults(handler=lambda a: run(a, cli))
    comp = commands.add_parser("compare", help="Fail on a median latency regression")
    comp.add_argument("baseline", type=Path)
    comp.add_argument("current", type=Path)
    comp.add_argument("--limit", type=float, default=10)
    comp.set_defaults(handler=check)
