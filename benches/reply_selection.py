"""Replay the CPU reply matrix and check decisions against all recorded turns."""
import argparse
import json
from statistics import median
from pathlib import Path

from lookup import PINS, cost
from responsiveness import p95, positive, prefill_choice, prefill_evidence, require

MODELS = ["llama", "qwen"]
CATALOG = MODELS + ["qwen-q8"]
FIRST_US = 80_000
COMPLETION_US = 100_000


def replay(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return check_catalog(rows) if "comparisons" in rows[-1]["decision"] else check(rows)


def check_policy(info, plan, models, *, joint=False, gpu_layers=0):
    require(info["native"] == "8642541b255bfb5dc39cd351a178be09013a55d6", "native revision")
    require(info["files"] == [PINS[name]["sha256"] for name in ("llama-3.2-3b-instruct", "qwen3-0.6b")],
            "model pins")
    require(info["cap"] == 32, "wrong cap")
    require(plan["host"]["power_saving"] in (None, False) and not plan["host"]["paused"],
            "host state")
    require(plan["completion"]["target"] == {"secs": 0, "nanos": COMPLETION_US * 1000}, "target")
    require(plan["requirements"]["expected_output_tokens"] == 12, "expected length")
    requirements = plan["requirements"]
    require(requirements["min_quality"] == 90 and requirements["task"] == "Assistant", "quality floor")
    first = {"secs": 0, "nanos": FIRST_US * 1000} if joint else None
    require(requirements["power"] == "Balanced" and requirements["first_visible_target"] == first,
            "ranking policy")
    require(requirements["context"] == 2048 and requirements["gpu_layers"] == gpu_layers,
            "context or requested GPU layers")
    candidates = {c["id"]: c for c in plan["candidates"]}
    require(list(candidates) == models and len(plan["candidates"]) == len(models), "catalog")
    for i, name in enumerate(models):
        candidate = candidates[name]
        snapshot = candidate["admission"]["snapshot"]
        memory = snapshot["memory"]
        require(candidate["admission"]["decision"] == "Eligible" and candidate["speculation"] == "Off"
                and candidate["quantization"] == "Q4_K_M", "approved configuration")
        require(snapshot["already_resident"] and memory["context_tokens"] == requirements["context"]
                and memory["concurrent_sessions"] == 1, "resident context")
        require(candidate["verified_sha256"] == info["files"][min(i, 1)] and not candidate["reasons"]
                and candidate["quality"] == (100 if i == 0 else 90) and candidate["gpu_layers"] == gpu_layers
                and candidate["resident"] and candidate["costs"] is None, "eligible models or GPU layers")
    return candidates


def check_turn(row, candidate, i):
    colors = ["red", "blue", "green"] if i <= 60 else ["black", "white", "yellow"]
    require(row["color"] == colors[max(i-1, 0) % 3] and row["long"] == (i % 2 == 0),
            "unexpected input")
    require(row["correct"] is True and row["tokens"] == (16 if row["long"] else 10),
            "wrong or clipped reply")
    check_measurement(row, candidate)


def check_measurement(row, candidate):
    snapshot = candidate["admission"]["snapshot"]
    limits = row["peaks"]
    require(0 < limits["managed_bytes"] <= snapshot["quota_mb"] * 2**20
            and 0 < limits["process_bytes"] < snapshot["process_limit_mb"] * 2**20,
            "sampled memory")
    check_cost(row)


def check_cost(row):
    reading = row["reading"]
    require(positive(reading["energy_nj"]) and positive(reading["elapsed_us"]), "meter")
    if row["correct"] is False:
        require(row["measurement"] == "Failed", "unrecorded failure")
        return
    require(row["correct"] is True and isinstance(row["measurement"], dict)
            and "Success" in row["measurement"], "missing success")
    sample = row["measurement"]["Success"]
    require(sample["energy_microjoules"] == (reading["energy_nj"] + 500)//1000, "energy")
    require(sample["decode_intervals"] == 0, "unexpected token rate")
    intervals = ("setup_us", "queue_us", "first_visible_us", "remaining_decode_us", "validation_us")
    require(all(type(sample[k]) is int and sample[k] >= 0 for k in intervals), "time components")
    row["first_us"] = sum(sample[k] for k in ("setup_us", "queue_us", "first_visible_us"))
    row["completion_us"] = row["first_us"] + sample["remaining_decode_us"] + sample["validation_us"]
    require(0 < row["first_us"] < row["completion_us"] <= reading["elapsed_us"], "turn timing")


def check(rows):
    require(len(rows) == 191, "expected one warmup, 60 training and 34 held-out pairs plus the plan")
    rows, info = rows[:-1], rows[-1]
    plan = info["decision"]
    require(info["control"] == MODELS[0], "wrong control")
    candidates = check_policy(info, plan, MODELS)
    trials = []
    for i in range(95):
        pair = [r.copy() for r in rows[2*i:2*i+2]]
        start = (MODELS.index(info["first"]) + i//2) % 2
        require([r["arm"] for r in pair] == [start, 1-start], "pair order")
        for row in pair:
            arm = row["arm"]
            model = MODELS[arm] if i <= 60 or arm == 0 else plan["selected"]
            require(row["pair"] == i and row["model"] == model, "unexpected selection")
            check_turn(row, candidates[model], i)
        trials.append({r["arm"]: r for r in pair})

    train, holdout = trials[1:61], trials[61:]
    evidence = prefill_evidence(train, [0, 1], True)
    require(evidence == plan["calibration_evidence"], "window costs")
    require(prefill_choice(evidence, "latency") == "Candidate", "promotion failed")
    pooled = [cost([pair[arm] for pair in train]) for arm in range(2)]
    review = plan["calibration"]
    require([review["control_id"], review["challenger_id"]] == MODELS
            and review["control"] is None and review["challenger"] is None, "comparison profiles")
    require(review["applied"] and review["recommendation"] == {"RankByReply": {
        "max_tokens": 32, "samples_per_variant": 60, "control": pooled[0], "challenger": pooled[1]}},
        "pooled costs")
    late = [max(0, p["completion_p95_us"] - 100_000) for p in pooled]
    require(late[1] < late[0] and plan["selected"] == "qwen", "completion ranking")
    result = {}
    for arm, name in enumerate(MODELS):
        seconds, micros = divmod(pooled[arm]["completion_p95_us"], 1_000_000)
        estimate = {"MeasuredP95": {"secs": seconds, "nanos": micros * 1000}}
        require(plan["completion"]["estimates"][name] == estimate, "completion forecast")
        held = [pair[arm] for pair in holdout]
        wall = [r["reading"]["elapsed_us"] for r in held]
        result[name] = dict(training=pooled[arm], held_out=cost(held),
                            caller_p95_us=p95(wall), under_100ms=sum(v < 100_000 for v in wall))
    return result


def check_catalog(rows):
    require(len(rows) == 238, "expected 79 three-way rounds plus the review")
    info = rows[-1]
    decision = info["decision"]
    baseline = decision["baseline"]
    candidates = check_policy(info, baseline, CATALOG)
    require(baseline["selected"] == "llama" and baseline["calibration"] is None, "static winner")
    require(baseline["completion"]["estimates"] == dict.fromkeys(CATALOG, "Unknown"), "static estimates")
    require([c["outranked_by"] for c in candidates.values()] == [None, "Quality", "Quality"],
            "static ranking")
    require([c["kv_type"] for c in candidates.values()] == ["F16", "F16", "Q8"], "cache precision")
    require(decision["max_tokens"] == 32 and type(info["reverse"]) is bool, "catalog settings")
    require(len(info["review_ns"]) == 100 and all(map(positive, info["review_ns"])), "review time")
    rounds = []
    for i in range(79):
        group = [row.copy() for row in rows[3*i:3*i+3]]
        start = i//2 % 3
        order = CATALOG[start:] + CATALOG[:start]
        if (i % 2 == 0) != info["reverse"]:
            order.reverse()
        require([r["model"] for r in group] == order, "trial order")
        for row in group:
            require(row["round"] == i, "round number")
            check_turn(row, candidates[row["model"]], i)
        rounds.append({r["model"]: r for r in group})
    train, holdout = rounds[1:61], rounds[61:]
    suggestion, pooled = compare_training(train, candidates, decision)
    result = dict(suggestion=suggestion, review_median_ns=median(info["review_ns"]),
                  review_p95_ns=p95(info["review_ns"]))
    for name in CATALOG:
        held = [r[name] for r in holdout]
        elapsed = [r["reading"]["elapsed_us"] for r in held]
        result[name] = dict(training=pooled[name], held_out=cost(held),
                            caller_p95_us=p95(elapsed), caller_median_us=median(elapsed),
                            under_100ms=sum(t < 100_000 for t in elapsed),
                            peak_process_bytes=max(r["peaks"]["process_bytes"] for r in held),
                            peak_managed_bytes=max(r["peaks"]["managed_bytes"] for r in held))
    return result


def lateness(costs, joint):
    first = max(0, costs["first_visible_p95_us"] - FIRST_US) if joint else 0
    return first, max(0, costs["completion_p95_us"] - COMPLETION_US)


def deadline_windows(turns, challenger):
    def hits(group, name):
        pairs = [(r[name]["first_us"] <= FIRST_US, r[name]["completion_us"] <= COMPLETION_US)
                 for r in group]
        return dict(first_visible=sum(a for a, b in pairs), completion=sum(b for a, b in pairs),
                    both=sum(a and b for a, b in pairs))

    return [dict(control=hits(group, "llama"), challenger=hits(group, challenger))
            for group in (turns[:30], turns[30:])]


def deadline_regressed(windows):
    return any(w["challenger"]["both"] < w["control"]["both"] for w in windows)


def compare_training(train, candidates, decision, *, joint=False):
    pooled = {name: cost([r[name] for r in train]) for name in CATALOG}

    def rank(name):
        total = pooled[name]["completion_p95_us"]
        candidate = candidates[name]
        memory = candidate["admission"]["snapshot"]["memory"]
        return lateness(pooled[name], joint), -candidate["quality"], total, memory["total_mb"], name

    winners = []
    require(len(decision["comparisons"]) == 2, "comparison count")
    for name, row in zip(CATALOG[1:], decision["comparisons"]):
        evidence = prefill_evidence(train, ["llama", name], True)
        require(evidence == row["evidence"], "comparison windows")
        applied = prefill_choice(evidence, "latency") == "Candidate"
        recommendation = {"RankByReply": dict(max_tokens=32, samples_per_variant=60,
                          control=pooled["llama"], challenger=pooled[name])} if applied else "KeepControl"
        require(row["review"] == dict(control_id="llama", challenger_id=name, applied=applied,
                control=None, challenger=None, recommendation=recommendation), "comparison verdict")
        winner = name if applied and rank(name) < rank("llama") else "llama"
        require(row["selected"] == winner, "pair ranking")
        windows = deadline_windows(train, name) if joint else []
        require(row.get("deadline_windows") == windows if joint else "deadline_windows" not in row,
                "training deadline windows")
        if winner == name and not deadline_regressed(windows):
            winners.append(name)
    suggestion = min(winners, key=rank, default=None)
    require(decision["suggested_challenger"] == suggestion, "catalog ranking")
    return suggestion, pooled


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    for path in parser.parse_args().paths:
        print(path.name, json.dumps(replay(path)))
