"""Check prepared-message forecasts, late withdrawals and batch controls on Metal."""
import argparse
import hashlib
import json
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import median

from live_forecast import checked, summary
from resident_message import ROOT, SHAPES, read
from resident_prefix import MODELS, check_device
from responsiveness import p95, positive, reply_deadlines, require
from retained_forecast import TRAIN, times

SAVED = ROOT / "forecast"
COLORS = ("red", "green", "white")
CASES = ("warm", "message", "capped", "interruptible", "first")


def seed(row, name, policy):
    tokens = SHAPES[name][0] - 1
    batches = row["batches"]
    require(row["text"] == ("apple" if name == "qwen" else "Apple") and row["policy"] == policy
            and batches and all(map(positive, batches)), "different seed")
    if policy == "FirstText":
        require(batches == [64, tokens - 64], "different seed batches")
        return
    remaining_steps = row["steps"] - len(batches)
    require(row["submitted"] == tokens and min(row["steps"], 8) == len(batches)
            and max(batches) <= row["max_batch"]
            and remaining_steps <= tokens - sum(batches) <= remaining_steps * row["max_batch"],
            "inconsistent native seed count")


def short_steps(stats, count):
    require(stats["steps"] == stats["limited_steps"] == stats["adaptive_steps"] == count
            and stats["max_adaptive_tokens"] == stats["max_limited_tokens"] == 4
            and stats["batch_tokens"] == [4] * 8, "unexpected interruptible batches")


def verify_message(rows, name):
    held = checked(rows, name, complete=True)
    _, base, _, prompt = SHAPES[name]
    count = ceil((prompt - base) / 4)
    for row in rows:
        seed(row["seed"], name, "FirstText")
        pair = row["pair"]
        color = "blue" if pair < TRAIN else COLORS[(pair - TRAIN) // 5]
        require(row["color"] == color, "different writing prompt")
        if row["prepared"] or row["revoked"]:
            short_steps(row["worker"], count)
            require(positive(row["prepared_us"]) and type(row["preview_us"]) is int
                    and row["preview_us"] >= 0, "missing hint timing")
        else:
            require(row["worker"] is row["prepared_us"] is row["preview_us"] is None,
                    "unexpected worker")
        if row["prepared"]:
            require(row["checks"] == 1 and row["prefill_calls"] == 0 and row["foreground"] is None,
                    "unverified full match")
        else:
            require(row["checks"] == 0 and row["prefill_calls"] == count, "missing foreground work")
            short_steps(row["foreground"], count)
    return held


def diagnostic(rows, name):
    require(len(rows) == 30, "incomplete batch comparison")
    _, base, _, prompt = SHAPES[name]
    check_device(rows[0]["profile"], MODELS[name])
    groups = {}
    for i, row in enumerate(rows):
        group, arm = divmod(i, len(CASES))
        policy = "Responsive" if group < 3 else "FirstText"
        case = CASES[arm]
        seed(row["seed"], name, policy)
        require(row["case"] == case and row["trial"] == group % 3
                and row["profile"] == rows[0]["profile"] and row["input"] == prompt
                and row["output"] == row["native"]["decode"]["submitted_tokens"] == 16
                and row["hash"] == hashlib.sha256(row["text"].encode()).hexdigest(), "wrong batch trial")
        stats = row["prefill"]
        if case == "message":
            require(row["reuse"] == {"PreparedMessage": prompt} and "prefill" not in row["native"]
                    and row["native"]["logits_check"]["calls"] == 1, "unverified diagnostic match")
        else:
            require(row["reuse"] == {"WarmAppend": base}
                    and row["native"]["prefill"]["submitted_tokens"] == prompt - base,
                    "different warm prompt")
        if case in ("message", "capped"):
            require(stats["steps"] == ceil((prompt - base) / 8) and stats["max_adaptive_tokens"] == 8
                    and stats["batch_tokens"] == [8] * 8, "different eight-token control")
        if case == "interruptible":
            short_steps(stats, ceil((prompt - base) / 4))
        if case == "first":
            require(stats["batch_tokens"] == [64, prompt - base - 64], "different first text control")
        groups.setdefault(policy, {}).setdefault(case, Counter())[row["hash"][:12]] += 1
    return groups


def measure(rows):
    result = summary(rows)
    result["deadlines"] = reply_deadlines(map(times, rows))
    result["live_error_us"] = []
    for index in (0, 1):
        errors = [abs(r["live"]["prediction"][index] - times(r)[index]) for r in rows]
        result["live_error_us"].append(dict(median=median(errors), p95=p95(errors)))
    if rows[0]["worker"] is not None:
        result["serial_under_100_ms"] = sum(r["prepared_us"] + times(r)[1] < 100_000 for r in rows)
        for field in ("prepared_us", "preview_us"):
            values = [row[field] for row in rows]
            result[field] = dict(median=median(values), p95=p95(values))
    return result


def replay(root, name):
    launches = [read(root / f"{name}-{run}.jsonl") for run in (1, 2)]
    require(launches[0] != launches[1] and launches[0][0]["profile"] == launches[1][0]["profile"],
            "duplicate launch or mixed devices")
    runs = [verify_message(rows, name) for rows in launches]
    held = [row for run in runs for row in run]
    return dict(launches=list(map(summary, runs)), all=summary(held),
                prepared=measure([r for r in held if r["prepared"]]),
                ordinary=measure([r for r in held if not r["prepared"] and not r["revoked"]]),
                withdrawn=measure([r for r in held if r["revoked"]]),
                batches=diagnostic(read(root / f"{name}-batch.jsonl"), name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=SAVED)
    directory = parser.parse_args().directory
    print(json.dumps({name: replay(directory, name) for name in MODELS}, indent=2))
