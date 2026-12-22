"""Measure device-specific placement in fresh processes. Never alter app settings."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import time


def digest(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def catalog(model, layers):
    config = {"models": [{"id": "local", "path": str(model)}]}
    if layers is not None:
        config["gpu_layers"] = layers
    return config


def turn(model, tokens):
    start = time.monotonic_ns()
    with model.new_session() as session:
        session.start("List the numbers one through one hundred. /no_think", tokens, greedy=True)
        first = None
        while time.monotonic_ns() - start < 120_000_000_000:
            event = session.poll()
            if not event:
                time.sleep(.0005)
            elif "finish" in event:
                report = session.report()
                if event["finish"] != "length" or not first or report["completion_tokens"] != tokens:
                    raise RuntimeError("need a visible response and equal token counts")
                return {"first_us": (first - start) // 1000,
                        "elapsed_us": (time.monotonic_ns() - start) // 1000}
            elif event.get("text") and first is None:
                first = time.monotonic_ns()
        session.cancel()
        raise TimeoutError("turn")


def probe(args):
    start = time.monotonic_ns()
    from gen2 import Gen2
    api = Gen2()
    config = catalog(args.model, args.probe if args.probe >= 0 else None)
    with api.open(config, budget_mb=args.budget_mb) as model:
        model.load()
        load = (time.monotonic_ns() - start) // 1000
        cold = turn(model, args.tokens)
        warm = turn(model, args.tokens)
        return dict(load_us=load, cold_us=load + cold["first_us"],
                    reply_us=load + cold["elapsed_us"], warm_us=warm["first_us"],
                    warm_reply_us=warm["elapsed_us"])


def summary(samples):
    def percentile(column):
        return sorted(row[column] for row in samples)[math.ceil(.95 * len(samples)) - 1]
    return dict(max_cold_us=max(s["cold_us"] for s in samples),
                p95_cold_us=percentile("cold_us"), p95_warm_us=percentile("warm_us"),
                p95_reply_us=percentile("reply_us"),
                median_cold_us=statistics.median(s["cold_us"] for s in samples))


def tune(args):
    device = [platform.system(), platform.release(), platform.machine()]
    if sys.platform == "darwin":
        device.append(subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip())
    model_hash = digest(args.model)
    library = Path(os.environ["GEN2_LIBRARY"])
    binary_hash = digest(library)
    # A negative layer count is internal shorthand for the ordinary planner.
    options = [(n, 0, None) for n in dict.fromkeys([-1, 0] + args.layers)]
    if sys.platform == "darwin":
        options.append((max(args.layers), 2048, 2))
    records = []
    for layers, kib, prefetch in options:
        env = {}
        if kib:
            env = {"GEN2_HEADER_READAHEAD_KIB": str(kib), "GEN2_PREFETCH_LAYERS": str(prefetch)}
        records.append(dict(layers=layers, environment=env, samples=[]))
    if args.archive:
        records.append(dict(layers=max(args.layers), samples=[],
                            environment={"GEN2_METAL_CACHE_DIR": str(args.archive.resolve(strict=True))}))
    for index in range(args.rounds):
        for record in records[::(-1 if index % 2 else 1)]:
            if "failed" in record:
                continue
            env = dict(os.environ, GEN2_METAL_TRACE="1")
            for key in ("GEN2_HEADER_READAHEAD_KIB", "GEN2_PREFETCH_LAYERS",
                        "GEN2_METAL_CACHE_DIR", "GEN2_METAL_PREPARE"):
                env.pop(key, None)
            env.update(record["environment"])
            try:
                run = subprocess.run([sys.executable, "-B", __file__, args.model, "--probe",
                                      str(record["layers"]), "--tokens", str(args.tokens),
                                      "--budget-mb", str(args.budget_mb)], capture_output=True,
                                     text=True, check=True, timeout=300, env=env)
                sample = json.loads(run.stdout)
                sample["pipeline_hits"] = run.stderr.count("GEN2_METAL pipeline hit ")
                if "GEN2_METAL_CACHE_DIR" in record["environment"] and not sample["pipeline_hits"]:
                    record["failed"] = "no verified Metal archive hit"
                    continue
                for phase in ("library", "pipeline"):
                    sample[phase + "_us"] = sum(map(int, re.findall(
                        rf"GEN2_METAL {phase} .*? (\d+) us", run.stderr)))
                record["samples"].append(sample)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                record["failed"] = type(e).__name__
                print("excluded", record["layers"], str(e.stderr)[-300:], file=sys.stderr)
    if model_hash != digest(args.model) or binary_hash != digest(library):
        raise RuntimeError("input changed during trial")
    complete = [r for r in records if len(r["samples"]) == args.rounds]
    for row in complete:
        row.update(summary(row["samples"]))
        print(row["layers"], row["environment"], row["p95_cold_us"], row["p95_warm_us"],
              row["p95_reply_us"], flush=True)
    eligible = [r for r in complete if args.max_cold_ms is None or
                r["max_cold_us"] <= args.max_cold_ms * 1000]
    report = dict(version=1, device=device, library_sha256=binary_hash,
                  model_sha256=model_hash, tokens=args.tokens, budget_mb=args.budget_mb,
                  max_cold_ms=args.max_cold_ms, candidates=records)
    if eligible:
        winner = min(eligible, key=lambda r: (r["p95_cold_us"], r["p95_reply_us"], r["p95_warm_us"]))
        layers = winner["layers"]
        config = catalog(args.model, layers if layers >= 0 else None)
        config["models"][0]["sha256"] = model_hash
        report.update(catalog=config, environment=winner["environment"])
    with args.output.open("x") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    if not eligible:
        raise SystemExit("no eligible configuration, retained observations only")
    print("selected", layers, winner["environment"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--probe", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--layers", type=int, nargs="+", default=[14, 29])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--budget-mb", type=int, default=4096)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--archive", type=Path, help="test a prepared Metal archive on the largest layer count")
    parser.add_argument("--max-cold-ms", type=int, help="exclude a variant after any cold deadline miss")
    args = parser.parse_args()
    args.model = args.model.resolve(strict=True)
    if args.probe is not None:
        print(json.dumps(probe(args)))
    elif args.max_cold_ms is not None and args.max_cold_ms <= 0:
        parser.error("cold deadline must be positive")
    elif (args.rounds < 3 or not args.output or args.output.exists() or min(args.layers) < 1
          or args.tokens < 2 or args.budget_mb < 1):
        parser.error("use a new output path, positive settings, >=3 rounds and >=2 tokens")
    else:
        tune(args)
