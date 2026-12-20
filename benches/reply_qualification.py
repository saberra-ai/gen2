"""Check the recorded copy and extraction decisions against both launches."""
import argparse
import json
from pathlib import Path
from statistics import median

from lookup import cost
from reply_selection import CATALOG, check_measurement, check_policy, compare_training
from responsiveness import p95, positive, prefill_choice, prefill_evidence, require


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def training_windows(windows, candidates):
    train, extraction = [], []
    require(len(windows) == 2, "expected two windows")
    for window, rows in enumerate(windows, 1):
        require(len(rows) == 186, "expected six turns per round")
        for n in range(31):
            i = 30 * (window - 1) + n
            start = i // 2 % 3
            names = CATALOG[start:] + CATALOG[:start]
            if (i % 2 == 0) != (window == 1):
                names.reverse()
            cases = [True, False] if i % 2 == 0 else [False, True]
            group = rows[n*6:n*6+6]
            require([(r["model"], r["holdout"]) for r in group] ==
                    [(name, case) for name in names for case in cases], "model or task order")
            for row in group:
                require((row["window"], row["round"]) == (window, n), "window order")
                require(type(row["holdout"]) is bool and 0 < row["tokens"] <= 32, "trial")
                if not row["holdout"]:
                    require(row["correct"] and row["tokens"] == (16 if i % 2 == 0 else 10),
                            "training copy")
                check_measurement(row, candidates[row["model"]])
            if n:
                for case, target in enumerate((train, extraction)):
                    target.append({r["model"]: r for r in group if r["holdout"] == case})
    return train, extraction


def library_windows(windows, candidates, suggestion):
    holdout = []
    require(len(windows) == 2, "expected two library windows")
    for window, rows in enumerate(windows, 1):
        require(len(rows) == 62, "expected two turns per library round")
        for n in range(31):
            names = ["llama", suggestion]
            if (n % 2 == 0) != (window == 1):
                names.reverse()
            group = rows[n*2:n*2+2]
            require([r["model"] for r in group] == names, "library order")
            for row in group:
                require((row["window"], row["round"]) == (window, n), "library window order")
                require(0 < row["tokens"] <= 32, "library token count")
                check_measurement(row, candidates[row["model"]])
            if n:
                holdout.append({r["model"]: r for r in group})
    return holdout


def check_holdout(gate, rows, suggestion):
    arms = ["llama", suggestion]
    successes = {name: sum(r[name]["correct"] for r in rows) for name in rows[0]}
    evidence = None
    verdict = "Unreliable"
    applied = promoted = False
    if all(successes[a] == 60 for a in arms):
        evidence = prefill_evidence(rows, arms, True)
        applied = prefill_choice(evidence, "latency") == "Candidate"
        verdict = "KeepControl"
        if applied:
            left, right = (cost([r[a] for r in rows]) for a in arms)
            verdict = {"RankByReply": dict(max_tokens=32, samples_per_variant=60,
                                          control=left, challenger=right)}
            promoted = max(100_000, right["completion_p95_us"]) < left["completion_p95_us"]
    selected = suggestion if promoted else "llama"
    review = dict(control_id="llama", challenger_id=suggestion, applied=applied,
                  control=None, challenger=None, recommendation=verdict)
    require(gate["holdout"] == dict(review=review, selected=selected, evidence=evidence),
            "holdout comparison")
    require(gate["outcome"] == ("Qualified" if promoted else "HoldoutRejected"), "outcome")
    return selected, successes


def dispatch(rows, suggestion, selected):
    choices = dict(static="llama", suggested=suggestion, qualified=selected)
    require(len(rows) == 57, "expected one warmup and 18 three-way rounds")
    result = {}
    for n in range(19):
        start = n // 2 % 3
        names = list(choices)
        names = names[start:] + names[:start]
        if n % 2 == 0:
            names.reverse()
        group = rows[3*n:3*n+3]
        require([r["arm"] for r in group] == names, "dispatch order")
        for r in group:
            require(r["round"] == n and r["model"] == choices[r["arm"]], "wrong dispatch")
            require(type(r["correct"]) is bool and 0 < r["tokens"] <= 32, "dispatch result")
            require(all(positive(r["reading"][key]) for key in
                        ("elapsed_us", "energy_nj", "footprint_bytes")), "dispatch meter")
    for arm in choices:
        turns = [r for r in rows[3:] if r["arm"] == arm]
        wall = [r["reading"]["elapsed_us"] for r in turns]
        result[arm] = dict(correct=sum(r["correct"] for r in turns), median_us=median(wall),
                           p95_us=p95(wall), under_100ms=sum(t < 100_000 for t in wall),
                           footprint=max(r["reading"]["footprint_bytes"] for r in turns),
                           mean_j=sum(r["reading"]["energy_nj"] for r in turns)/len(turns)/1e9)
    return result


def check(windows, extraction, library, copies):
    info = extraction[0]
    baseline = info["decision"]
    candidates = check_policy(info, baseline, CATALOG)
    require([c["kv_type"] for c in candidates.values()] == ["F16", "F16", "Q8"], "KV type")
    require([c["outranked_by"] for c in candidates.values()] == [None, "Quality", "Quality"],
            "static quality ranking")
    train, records = training_windows(windows, candidates)
    gate = baseline["reply_qualification"]
    suggestion, pooled = compare_training(train, candidates, gate)
    require(suggestion is not None, "expected a training suggestion")
    books = library_windows(library, candidates, suggestion)
    result = dict(training=pooled, suggestion=suggestion)
    for name, data, holdout in [("extraction", extraction, records), ("copy", copies, books)]:
        meta = data[0]
        plan = meta["decision"]
        require(all(meta[k] == info[k] for k in ("native", "files", "cap")), "run identity")
        require(all(plan[k] == baseline[k] for k in ("host", "requirements")), "policy mismatch")
        times = meta["plan_ns"]
        require(len(times) == 100 and all(map(positive, times)), "plan time")
        decision = plan["reply_qualification"]
        require(decision["control_id"] == "llama" and decision["max_tokens"] == 32, "control or cap")
        require(decision["comparisons"] == gate["comparisons"]
                and decision["suggested_challenger"] == suggestion, "changed training")
        winner, successes = check_holdout(decision, holdout, suggestion)
        require(plan["selected"] == winner, "qualified winner")
        if winner == "llama":
            require(plan["calibration"] is None and "calibration_evidence" not in plan
                    and plan["completion"]["estimates"] == dict.fromkeys(CATALOG, "Unknown"),
                    "static fallback")
        else:
            pair = next(r for r in gate["comparisons"] if r["selected"] == winner)
            require(plan["calibration"] == pair["review"] and plan["calibration_evidence"] ==
                    pair["evidence"], "wrong promoted evidence")
            pair_models = check_policy(meta, plan, ["llama", winner])
            for model, config in pair_models.items():
                require(config["kv_type"] == candidates[model]["kv_type"], "promoted KV type")
                secs, us = divmod(pooled[model]["completion_p95_us"], 1_000_000)
                require(plan["completion"]["estimates"][model] ==
                        {"MeasuredP95": dict(secs=secs, nanos=us*1000)}, "promoted forecast")
        result[name] = dict(accepted=successes, winner=winner, plan_p95_ns=p95(times),
                            dispatch=dispatch(data[1:], suggestion, winner))
    return result


def load(root, decisions=None):
    decisions = decisions or root
    def windows(name):
        return [read(root / f"{name}-{i}.jsonl") for i in (1, 2)]
    return (windows("window"), read(decisions / "decisions.jsonl"),
            windows("library"), read(decisions / "copies.jsonl"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--decisions", type=Path, help="recheck another dispatch using the same profiles")
    args = parser.parse_args()
    print(json.dumps(check(*load(args.directory, args.decisions)), indent=2))
