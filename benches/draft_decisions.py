"""Summarize the three methods timed by resident_decision_cost in nanoseconds."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from responsiveness import p95, require

RESULTS = Path(__file__).resolve().parent / "results/embedded/draft-decisions"
MODES = ("before", "retained", "updated")
METHODS = ("supplied", "fixed", "replies")


def read(path):
    with path.open() as f:
        rows = [tuple(map(int, row)) for row in csv.reader(f)]
    require(len(rows) == 300 and all(len(r) == 3 and min(r) > 0 for r in rows),
            f"expected 300 complete groups of three positive durations in {path}")
    return rows


def summarize(rows):
    return {
        name: dict(samples=len(rows), median_ns=median(column), p95_ns=p95(list(column)),
                   median_added_ns=median(x - r[0] for x, r in zip(column, rows)))
        for name, column in zip(METHODS, zip(*rows))
    }


def replay(root):
    result = {}
    for mode in MODES:
        runs = [read(root / mode / f"{i}.csv") for i in (1, 2, 3)]
        result[mode] = dict(pooled=summarize(sum(runs, [])), launches=list(map(summarize, runs)))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=RESULTS, type=Path)
    print(json.dumps(replay(parser.parse_args().root), indent=2))
