"""Replay the CPU reply matrix and check decisions against all recorded turns."""
import argparse
import json
from pathlib import Path

from lookup import PINS, cost
from responsiveness import p95, positive, prefill_choice, prefill_evidence, require

MODELS = ["llama", "qwen"]


def replay(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return check(rows)


def check(rows):
    require(len(rows) == 191, "expected one warmup, 60 training and 34 held-out pairs plus the plan")
    rows, info = rows[:-1], rows[-1]
    plan = info["decision"]
    require(info["native"] == "8642541b255bfb5dc39cd351a178be09013a55d6", "native revision")
    require(info["files"] == [PINS[name]["sha256"] for name in ("llama-3.2-3b-instruct", "qwen3-0.6b")],
            "model pins")
    require(info["cap"] == 32 and info["control"] == MODELS[0], "wrong control")
    require(plan["completion"]["target"] == {"secs": 0, "nanos": 100_000_000}, "target")
    require(plan["requirements"]["expected_output_tokens"] == 12, "expected length")
    requirements = plan["requirements"]
    require(requirements["min_quality"] == 90 and requirements["task"] == "Assistant", "quality floor")
    require(requirements["power"] == "Balanced" and requirements["first_visible_target"] is None,
            "ranking policy")
    require(requirements["context"] == 2048 and requirements["gpu_layers"] == 0, "CPU context")
    candidates = {c["id"]: c for c in plan["candidates"]}
    require(set(candidates) == set(MODELS), "catalog")
    for i, name in enumerate(MODELS):
        candidate = candidates[name]
        snapshot = candidate["admission"]["snapshot"]
        memory = snapshot["memory"]
        require(snapshot["already_resident"] and memory["context_tokens"] == requirements["context"]
                and memory["concurrent_sessions"] == 1, "resident context")
        require(candidate["verified_sha256"] == info["files"][i] and not candidate["reasons"]
                and candidate["quality"] == [100, 90][i] and candidate["gpu_layers"] == 0
                and candidate["resident"] and candidate["costs"] is None, "eligible CPU models")
    trials = []
    for i in range(95):
        pair = [r.copy() for r in rows[2*i:2*i+2]]
        start = (MODELS.index(info["first"]) + i//2) % 2
        require([r["arm"] for r in pair] == [start, 1-start], "pair order")
        colors = ["red", "blue", "green"] if i <= 60 else ["black", "white", "yellow"]
        for row in pair:
            arm = row["arm"]
            model = MODELS[arm] if i <= 60 or arm == 0 else plan["selected"]
            require(row["pair"] == i and row["model"] == model, "unexpected selection")
            require(row["color"] == colors[max(i-1, 0) % 3] and row["long"] == (i % 2 == 0),
                    "unexpected input")
            require(row["correct"] and row["tokens"] == (16 if row["long"] else 10),
                    "wrong or clipped reply")
            snapshot = candidates[model]["admission"]["snapshot"]
            limits = row["peaks"]
            require(0 < limits["managed_bytes"] <= snapshot["quota_mb"] * 2**20
                    and 0 < limits["process_bytes"] < snapshot["process_limit_mb"] * 2**20,
                    "sampled memory")
            reading = row["reading"]
            require(positive(reading["energy_nj"]) and positive(reading["elapsed_us"]), "meter")
            sample = row["measurement"]["Success"]
            require(sample["energy_microjoules"] == (reading["energy_nj"] + 500)//1000, "energy")
            require(sample["decode_intervals"] == 0, "unexpected token rate")
            row["first_us"] = sum(sample[k] for k in ("setup_us", "queue_us", "first_visible_us"))
            row["completion_us"] = row["first_us"] + sample["remaining_decode_us"] + sample["validation_us"]
            require(0 < row["first_us"] < row["completion_us"] <= reading["elapsed_us"], "turn timing")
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    for path in parser.parse_args().paths:
        print(path.name, json.dumps(replay(path)))
