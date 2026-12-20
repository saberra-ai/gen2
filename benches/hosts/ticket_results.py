"""Replay the complete paired classification experiment, including incorrect replies."""
import argparse
import json
import re
from math import ceil
from pathlib import Path

from hosts.classify import BATCHES, CASES, LABELS, MODELS


def check_turn(row, index, prepared):
    if (row["index"] != index or not isinstance(row["reply"], str)
            or row["outcome"] not in ("Stop", "Length")
            or any(type(row[k]) is not int for k in ("first_us", "finish_us", "prepare_us", "output"))
            or not 0 < row["first_us"] <= row["finish_us"] or not 0 < row["output"] <= 8):
        raise ValueError("invalid ticket or delivery")
    receipt, reuse = row["receipt"], row["reuse"]
    if prepared:
        if (not receipt or receipt["status"] != "Prepared" or receipt["bytes"] != 0
                or type(receipt["tokens"]) is not int or receipt["tokens"] <= 0
                or reuse != {"PreparedMessage": receipt["tokens"]} or row["prepare_us"] <= 0):
            raise ValueError("missing prepared input")
    elif (receipt is not None or row["prepare_us"] or not isinstance(reuse, dict)
          or set(reuse) != {"WarmAppend"} or type(reuse["WarmAppend"]) is not int
          or reuse["WarmAppend"] <= 0):
        raise ValueError("missing warm input")


def correct(row, words, cases):
    letter = cases[row["index"]][1]
    expected = LABELS[letter] if words else letter
    return row["outcome"] == "Stop" and row["reply"].strip() == expected


def score(rows, words, cases=CASES):
    def p95(samples):
        return sorted(samples)[ceil(0.95 * len(rows)) - 1]

    passed = [correct(r, words, cases) for r in rows]
    totals = [r["finish_us"] + r["prepare_us"] for r in rows]
    return dict(turns=len(rows), correct=sum(passed),
                first_us=p95(r["first_us"] for r in rows),
                finish_us=p95(r["finish_us"] for r in rows), serial_us=p95(totals),
                correct_under_100ms=sum(ok and r["finish_us"] < 100_000 for ok, r in zip(passed, rows)),
                serial_correct_under_100ms=sum(ok and t < 100_000 for ok, t in zip(passed, totals)))


def replay(stream, *, models=MODELS, require_digests=False):
    groups = {(model, words): [] for model in models for words in (False, True)}
    binary = None
    for run in map(json.loads, stream):
        key = run["model"], run["words"]
        if key not in groups or type(run["words"]) is not bool:
            raise ValueError("unknown configuration")
        if require_digests or "model_sha256" in run:
            if run.get("model_sha256") != models[run["model"]]["sha256"]:
                raise ValueError("qualification model digest mismatch")
        if not binary:
            binary = run["binary"]
        if run["binary"] != binary or not re.fullmatch("[a-f0-9]{64}", binary):
            raise ValueError("inconsistent library")
        group = groups[key]
        batch, arm = divmod(len(group), 2)
        prepared = batch % 2 != arm
        if (run["batch"] != batch or run["prepared"] is not prepared
                or not run["seed"].strip() or len(run["rows"]) != len(CASES)):
            raise ValueError("incorrect schedule")
        for i, row in enumerate(run["rows"]):
            check_turn(row, (batch + i) % len(CASES), prepared)
        if arm:
            previous = group[-1]
            if previous["seed"] != run["seed"] or any(
                (a["reply"], a["output"], a["outcome"]) != (b["reply"], b["output"], b["outcome"])
                for a, b in zip(previous["rows"], run["rows"])
            ):
                raise ValueError("paired histories diverged")
        group.append(run)
    results = {}
    for (model, words), group in groups.items():
        if len(group) != 2 * BATCHES:
            raise ValueError("missing pairs")
        label = model + (" words" if words else " letters")
        results[label] = {
            name: score([r for b in group if b["prepared"] == prepared for r in b["rows"]], words)
            for name, prepared in (("ordinary", False), ("prepared", True))
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    for path in parser.parse_args().logs:
        with path.open() as stream:
            print(path.name, json.dumps(replay(stream), indent=2))
