"""Replay the paired cache precision experiment on unprepared, retained turns."""
import argparse
import json
from pathlib import Path
from statistics import median, median_low

from resident_prefix import MODELS, PREFIXES, RESULTS, check_append, check_metal
from responsiveness import p95, positive, require

SAVED = RESULTS / "cache"
FORMATS = ("f16", "q8_0")
TRIALS = 34


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify(rows, name):
    model = MODELS[name]
    kept = PREFIXES[model][0]
    profiles = {}
    times = {fmt: [] for fmt in FORMATS}
    last = 0
    require(len(rows) == 2 * (1 + TRIALS), "incomplete launch")
    for i, row in enumerate(rows):
        trial, position = divmod(i, 2)
        fmt = FORMATS[position ^ (trial % 2)]
        require(type(row["trial"]) is int and row["trial"] == trial and row["case"] == fmt,
                "wrong pair order")
        profile, report = row["profile"], row["report"]
        check_metal(profile, model)
        require(profile == profiles.setdefault(fmt, profile)
                and profile["history"] == 2048 and profile["addition"] == 32,
                "changed history or profile")
        memory = report["plan"]["load"]["snapshot"]["memory"]
        size = 448 if fmt == "f16" else 238
        native = " ".join(profile["allocation"].strip('"').split())
        require(profile["context_mb"] == memory["context_mb"] == size and native == (
            f"size = {size}.00 MiB ( 4096 cells, 28 layers, 1/1 seqs), "
            f"K ({fmt}): {size // 2}.00 MiB, V ({fmt}): {size // 2}.00 MiB"),
            "wrong cache allocation")
        require(positive(report["request_id"]) and report["request_id"] > last,
                "duplicate or reordered request")
        last = report["request_id"]
        require(report["kv_reuse"] == {"WarmAppend": kept}, "unexpected prefix")
        check_append(row, kept)
        if trial:
            times[fmt].append(row)
    return times


def summarize(runs):
    result = {}
    for clock in ("caller_visible_us", "caller_complete_us"):
        left, right = ([r[clock] for run in runs for r in run[fmt]] for fmt in FORMATS)
        changes = [b - a for a, b in zip(left, right)]
        result[clock] = {
            fmt: dict(n=len(t), median=median(t), p95=p95(t), under_100_ms=sum(x < 100_000 for x in t))
            for fmt, t in zip(FORMATS, [left, right])
        }
        result[clock]["q8_minus_f16"] = dict(median=median(changes), p95=p95(changes),
                                            faster=sum(x < 0 for x in changes))
    return result


def held_out(runs):
    require(len(runs) == 3, "expected three launches")
    scores = {}
    for fmt in FORMATS:
        train = (runs[0][fmt] + runs[1][fmt])[-60:]
        test = runs[2][fmt]
        for key, clock in (("first_visible_us", "caller_visible_us"), ("elapsed_us", "caller_complete_us")):
            observations = [row["report"][key] for row in train]
            prediction = median_low(observations)
            upper = p95(observations)
            actual = [row[clock] for row in test]
            scores[f"{fmt}_{key}"] = dict(
                prediction=prediction, p95=upper,
                median_error_pct=round(100 * median(abs(t - prediction) / t for t in actual), 2),
                within_p95=sum(t <= upper for t in actual),
            )
    return scores


def replay(root, name):
    runs = []
    for launch in range(1, 4):
        rows = verify(read(root / f"{name}{launch}.jsonl"), name)
        require(rows not in runs, "duplicated launch")
        runs.append(rows)
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=SAVED)
    root = parser.parse_args().directory
    for name in MODELS:
        runs = replay(root, name)
        for i, run in enumerate(runs, 1):
            print(name, i, json.dumps(summarize([run])))
        print(name, "pooled", json.dumps(summarize(runs)))
        print(name, "held-out", json.dumps(held_out(runs)))
