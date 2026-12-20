"""Replay pre-dispatch title forecasts and score the 30 unseen prompts per context."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median, median_low

from independent_replies import CONTEXTS, TRAIN, forecast
from input_size import duration, predict
from reply_selection import check_cost
from resident_prefix import MODELS, NATIVE, PINS
from responsiveness import p95, positive, require


def prompt(i):
    if not i:
        return "Write a short title for a story about a lonely owl."
    j = (i - 1) // 2
    if i <= 60:
        adjective = "lost brave sleepy golden silent".split()[j % 5]
        noun = "fox sailor dragon clock garden robot".split()[j // 5]
    else:
        adjective = "shy clever tiny".split()[j % 3]
        noun = "whale baker bird pirate wizard".split()[(j - 30) // 3]
    suffix = "" if i % 2 else " The story takes place in a small town by the sea."
    return f"Write a short title for a story about a {adjective} {noun}.{suffix}"


def check_turn(row, i, context, name):
    require(row["model"] == name and row["round"] == i and row["context"] == context, "turn order")
    expected_prompt = prompt(i)
    require(row["prompt"] == expected_prompt and row["input_bucket"] == (len(expected_prompt.encode()) + 15) // 16,
            "prompt or size")
    require(isinstance(row["text"], str) and row["outcome"] in ("Stop", "Length"), "response")
    text = row["text"].strip()
    correct = row["outcome"] == "Stop" and bool(text) and "\r" not in text and "\n" not in text
    require(row["correct"] is correct, "title verdict")
    tokens = row["tokens"]
    require(type(tokens) is int and 0 <= tokens <= 32 and (tokens or not row["text"])
            and (row["outcome"] != "Length" or tokens == 32), "output length")
    check_cost(row)

    action, other = ("create", "reuse") if context == "Created" else ("reuse", "create")
    timing = row[action]
    require(row["kv"] == "Cold" and row[other] is None and timing is not None
            and timing["calls"] == 1 and timing["total_us"] == timing["max_us"] >= 0, "allocation")
    prefill = row["prefill"]
    # The chat template and short prompt take a fixed token count on each pin.
    expected = (24 if name == "qwen" else 47) + (12 if i and i % 2 == 0 else 0)
    require(prefill["submitted_tokens"] == expected and positive(prefill["calls"])
            and 0 < prefill["max_us"] <= prefill["total_us"] <= prefill["calls"] * prefill["max_us"],
            "prompt work")
    native_us = prefill["total_us"] + timing["total_us"]
    if correct:
        sample = row["measurement"]["Success"]
        require(sample["validation_us"] == 0 and native_us <= sample["first_visible_us"],
                "overlapping native clocks")
    runtime_us = row["completion_us"] if correct else native_us
    require(positive(row["forecast_ns"]) and
            row["forecast_ns"] // 1000 + runtime_us <= row["reading"]["elapsed_us"], "caller clock")
    require(0 < row["peaks"]["managed_bytes"] <= 8192 * 2**20
            and positive(row["peaks"]["process_bytes"]), "memory sample")


def check_forecast(row, train):
    successes = [r for r in train if r["correct"]]
    outcome = forecast(successes)
    report = dict(version=1, verified_load=True, expected_context=row["context"], max_tokens=32,
                  outcome=outcome)
    estimate = None
    if "Ok" in outcome:
        outcome["Ok"]["failures"] = len(train) - len(successes)
        if len(successes) == 2 * TRAIN:
            local, estimate = predict(successes, row["input_bucket"], guarded=True)
            if local is not None:
                report["size_estimate"] = local
        else:
            estimate = median_low(r["completion_us"] for r in successes)
    require(row["forecast"] == report, "forecast differs from frozen allocation profile")
    require(row["prediction"] == (duration(estimate) if estimate is not None else None), "prediction")
    row["estimate"] = estimate


def score(train, held):
    history = [r["completion_us"] for r in train if r["correct"]]
    typical = median_low(history) if history else None
    accepted = [r for r in held if r["correct"]]
    scored = [r for r in accepted if r["estimate"] is not None]
    elapsed = [r["reading"]["elapsed_us"] for r in held]
    sizes = [r["forecast"]["size_estimate"] for r in held if "size_estimate" in r["forecast"]]

    def error(estimate):
        if scored:
            return median(100 * abs(estimate(r) - r["completion_us"]) / r["completion_us"] for r in scored)

    return dict(training_failures=len(train) - len(history), held_failures=len(held) - len(accepted),
                coverage=sum(r["estimate"] is not None for r in held), scored=len(scored),
                size_estimates=len(sizes), applied=sum(s["applied"] for s in sizes),
                baseline_error=error(lambda r: typical), forecast_error=error(lambda r: r["estimate"]),
                first_p95_us=p95([r["first_us"] for r in accepted]) if accepted else None,
                caller_p95_us=p95(elapsed), caller_under_100=sum(t < 100_000 for t in elapsed),
                accepted_under_100=sum(r["reading"]["elapsed_us"] < 100_000 for r in accepted),
                distinct_titles=len({r["text"].strip() for r in accepted}),
                output_lengths=dict(sorted(Counter(r["tokens"] for r in held).items())))


def check(rows, name, metal):
    require(len(rows) == 183, "warmup, 90 pairs and metadata required")
    meta = rows[-1]
    require(meta["workload"] == "titles-v1" and meta["native"] == NATIVE and meta["model"] == name
            and meta["file"] == PINS[MODELS[name]]["sha256"], "identity")
    require((meta["cap"], meta["expected"], meta["context_tokens"]) == (32, 12, 2048), "limits")
    gpu = meta["offload"]
    require(gpu["total"] == 29 and (gpu["backend"], gpu["layers"]) ==
            (("MTL", 29) if metal else (None, 0)), "placement")
    train = {c: [] for c in CONTEXTS}
    held = {c: [] for c in CONTEXTS}
    for i in range(91):
        order = CONTEXTS if (i // 2 + (name == "qwen")) % 2 else CONTEXTS[::-1]
        for context, original in zip(order, rows[i*2:i*2+2]):
            row = original.copy()
            check_turn(row, i, context, name)
            check_forecast(row, train[context])
            if i:
                (train if i <= 60 else held)[context].append(row)
    return {c: score(train[c], held[c]) for c in CONTEXTS}


def read(path):
    # Raw responses can contain Unicode line separators inside a JSON string.
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def replay(directory):
    results = {}
    for prefix in ("", "metal-"):
        for name in MODELS:
            path = directory / f"{prefix}{name}.jsonl"
            if path.exists():
                results[path.stem] = check(read(path), name, bool(prefix))
    require(results, "no title captures found")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(replay(parser.parse_args().directory), indent=2))
