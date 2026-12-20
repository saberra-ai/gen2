"""Rebuild natural one-shot reply forecasts from the recorded native allocations."""
import argparse
import json
from pathlib import Path
from statistics import median, median_low

from reply_selection import check_cost
from resident_prefix import MODELS, NATIVE, PINS
from responsiveness import p95, positive, reply_deadlines, reply_forecast, require

TRAIN = 30
CONTEXTS = ("Created", "Reused")


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def forecast(train):
    if len(train) < TRAIN:
        return {"Err": {"InsufficientEvidence": dict(successes=len(train), required=TRAIN)}}
    return {"Ok": reply_forecast([r["first_us"] for r in train], [r["completion_us"] for r in train],
                                 len(train), {"after_first_p50": True})}


def check_turn(row, index, context, name):
    tokens = 11 if index > TRAIN else (10 if index % 2 else 16)
    require(row["tokens"] == tokens, "unexpected length")
    check_native(row, index, context, name)


def check_native(row, index, context, name):
    require(row["model"] == name and row["round"] == index and row["context"] == context,
            "unexpected turn order")
    require(row["kv"] == "Cold" and row["correct"] is True, "cached or incorrect answer")
    expected = row["tokens"] + (20 if name == "qwen" else 43)
    prefill = row["prefill"]
    require(prefill["submitted_tokens"] == expected and positive(prefill["calls"])
            and 0 < prefill["max_us"] <= prefill["total_us"], "prompt work")
    action, other = ("create", "reuse") if context == "Created" else ("reuse", "create")
    timing = row[action]
    require(row[other] is None and timing is not None and timing["calls"] == 1
            and timing["total_us"] == timing["max_us"] >= 0, "allocation evidence")
    check_cost(row)
    require(prefill["total_us"] + timing["total_us"] <= row["first_us"], "overlapping native clocks")
    require(0 < row["peaks"]["managed_bytes"] <= 8192 * 2**20
            and positive(row["peaks"]["process_bytes"]), "memory sample")


def score(train, held):
    result = reply_deadlines([(r["first_us"], r["completion_us"]) for r in held])
    elapsed = [r["reading"]["elapsed_us"] for r in held]
    result.update(caller_median_us=median(elapsed), caller_p95_us=p95(elapsed),
                  caller_under_100=sum(t < 100_000 for t in elapsed),
                  allocation_median_us=median((r["create"] or r["reuse"])["total_us"] for r in held),
                  prefill_median_us=median(r["prefill"]["total_us"] for r in held),
                  after_first_median_us=median(r["completion_us"] - r["first_us"] for r in held),
                  mean_process_j=sum(r["reading"]["energy_nj"] for r in held) / len(held) / 1e9)
    for field in ("first_us", "completion_us"):
        estimate = median_low(r[field] for r in train)
        result[field] = dict(predicted=estimate, actual=median(r[field] for r in held),
                             median_absolute_percent_error=median(
                                 abs(r[field] - estimate) * 100 / r[field] for r in held))
    return result


def check(rows, name, metal):
    require(len(rows) == 123, "expected a warmup and 60 pairs plus metadata")
    meta = rows[-1]
    require(meta["native"] == NATIVE and meta["model"] == name
            and meta["file"] == PINS[MODELS[name]]["sha256"], "identity")
    require((meta["cap"], meta["expected"], meta["context_tokens"]) == (32, 12, 2048), "limits")
    if metal:
        gpu = meta.get("offload", {})
        require(gpu.get("backend") == "MTL" and gpu["layers"] == gpu["total"] == 29, "Metal placement")
    else:
        require("offload" not in meta, "CPU placement")
    train = {c: [] for c in CONTEXTS}
    held = {c: [] for c in CONTEXTS}
    for index in range(61):
        order = CONTEXTS if (index // 2 + (name == "qwen")) % 2 else CONTEXTS[::-1]
        for context, original in zip(order, rows[index*2:index*2+2]):
            row = original.copy()
            check_turn(row, index, context, name)
            expected = dict(version=1, verified_load=True, max_tokens=32, expected_context=context,
                            outcome=forecast(train[context]))
            require(row["forecast"] == expected, "forecast differs from frozen allocation profile")
            if index:
                target = train if index <= TRAIN else held
                target[context].append(row)
    return {c: score(train[c], held[c]) for c in CONTEXTS}


def replay(directory):
    return {prefix + name: check(read(directory / f"{prefix}{name}.jsonl"), name, bool(prefix))
            for prefix in ("", "metal-") for name in MODELS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(replay(parser.parse_args().directory), indent=2))
