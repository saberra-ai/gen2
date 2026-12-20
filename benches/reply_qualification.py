"""Check the recorded copy and extraction decisions against both launches."""
import argparse
import json
from pathlib import Path
from statistics import median

from lookup import cost
from reply_selection import (CATALOG, COMPLETION_US, FIRST_US, check_measurement, check_policy,
                             compare_training, deadline_regressed, deadline_windows, lateness)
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


def check_holdout(gate, rows, suggestion, *, joint=False):
    arms = ["llama", suggestion]
    successes = {name: sum(r[name]["correct"] for r in rows) for name in rows[0]}
    evidence = None
    verdict = "Unreliable"
    applied = False
    selected = "llama"
    windows = []
    if all(successes[a] == 60 for a in arms):
        evidence = prefill_evidence(rows, arms, True)
        if joint:
            windows = deadline_windows(rows, suggestion)
        applied = prefill_choice(evidence, "latency") == "Candidate"
        verdict = "KeepControl"
        if applied:
            left, right = (cost([r[a] for r in rows]) for a in arms)
            verdict = {"RankByReply": dict(max_tokens=32, samples_per_variant=60,
                                          control=left, challenger=right)}
            if lateness(right, joint) < lateness(left, joint):
                selected = suggestion
    review = dict(control_id="llama", challenger_id=suggestion, applied=applied,
                  control=None, challenger=None, recommendation=verdict)
    expected = dict(review=review, selected=selected, evidence=evidence)
    if windows:
        expected["deadline_windows"] = windows
    require(gate["holdout"] == expected, "holdout comparison")
    promoted = selected == suggestion and not deadline_regressed(windows)
    require(gate["outcome"] == ("Qualified" if promoted else "HoldoutRejected"), "outcome")
    return suggestion if promoted else "llama", successes


def dispatch(rows, suggestion, selected, *, joint=False):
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
            if joint:
                require(all(type(r.get(k)) is int for k in ("setup_us", "first_us", "completion_us"))
                        and r["setup_us"] >= 0 and 0 < r["first_us"] <= r["completion_us"]
                        and r["setup_us"] + r["completion_us"] <= r["reading"]["elapsed_us"],
                        "dispatch timing")
    for arm in choices:
        turns = [r for r in rows[3:] if r["arm"] == arm]
        wall = [r["reading"]["elapsed_us"] for r in turns]
        result[arm] = dict(correct=sum(r["correct"] for r in turns), median_us=median(wall),
                           p95_us=p95(wall), under_100ms=sum(t < 100_000 for t in wall),
                           footprint=max(r["reading"]["footprint_bytes"] for r in turns),
                           mean_j=sum(r["reading"]["energy_nj"] for r in turns)/len(turns)/1e9)
        if joint:
            timely = [r for r in turns if r["correct"] and r["setup_us"] + r["first_us"] <= FIRST_US]
            result[arm]["first_visible"] = len(timely)
            result[arm]["both"] = sum(r["setup_us"] + r["completion_us"] <= COMPLETION_US for r in timely)
    return result


def check(windows, extraction, library, copies, *, joint=False):
    info = extraction[0]
    baseline = info["decision"]
    candidates = check_policy(info, baseline, CATALOG, joint=joint)
    require([c["kv_type"] for c in candidates.values()] == ["F16", "F16", "Q8"], "KV type")
    require([c["outranked_by"] for c in candidates.values()] == [None, "Quality", "Quality"],
            "static quality ranking")
    train, records = training_windows(windows, candidates)
    gate = baseline["reply_qualification"]
    suggestion, pooled = compare_training(train, candidates, gate, joint=joint)
    require(suggestion is not None, "expected a training suggestion")
    books = library_windows(library, candidates, suggestion)
    result = dict(training=pooled, suggestion=suggestion)
    if joint:
        result["training_deadline_windows"] = {
            row["review"]["challenger_id"]: row["deadline_windows"] for row in gate["comparisons"]
        }
    for name, data, holdout in [("extraction", extraction, records), ("copy", copies, books)]:
        meta = data[0]
        plan = meta["decision"]
        require(all(meta[k] == info[k] for k in ("native", "files", "cap")), "run identity")
        require(all(plan[k] == baseline[k] for k in ("host", "requirements")), "policy mismatch")
        require(plan["completion"]["target"] == baseline["completion"]["target"], "target")
        times = meta["plan_ns"]
        require(len(times) == 100 and all(map(positive, times)), "plan time")
        decision = plan["reply_qualification"]
        require(decision["control_id"] == "llama" and decision["max_tokens"] == 32, "control or cap")
        require(decision["comparisons"] == gate["comparisons"]
                and decision["suggested_challenger"] == suggestion, "changed training")
        winner, successes = check_holdout(decision, holdout, suggestion, joint=joint)
        require(plan["selected"] == winner, "qualified winner")
        if winner == "llama":
            require(plan["calibration"] is None and "calibration_evidence" not in plan
                    and plan["completion"]["estimates"] == dict.fromkeys(CATALOG, "Unknown"),
                    "static fallback")
        else:
            pair = next(r for r in gate["comparisons"] if r["selected"] == winner)
            require(plan["calibration"] == pair["review"] and plan["calibration_evidence"] ==
                    pair["evidence"], "wrong promoted evidence")
            pair_models = check_policy(meta, plan, ["llama", winner], joint=joint)
            for model, config in pair_models.items():
                require(config["kv_type"] == candidates[model]["kv_type"], "promoted KV type")
                secs, us = divmod(pooled[model]["completion_p95_us"], 1_000_000)
                require(plan["completion"]["estimates"][model] ==
                        {"MeasuredP95": dict(secs=secs, nanos=us*1000)}, "promoted forecast")
        result[name] = dict(accepted=successes, winner=winner, plan_p95_ns=p95(times),
                            dispatch=dispatch(data[1:], suggestion, winner, joint=joint))
        if joint:
            result[name]["deadline_windows"] = decision["holdout"].get("deadline_windows")
    return result


def load(root, decisions=None, *, training=None):
    decisions = decisions or root
    def windows(source, name):
        return [read(source / f"{name}-{i}.jsonl") for i in (1, 2)]
    return (windows(training or root, "window"), read(decisions / "decisions.jsonl"),
            windows(root, "library"), read(decisions / "copies.jsonl"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--decisions", type=Path, help="recheck another dispatch using the same profiles")
    parser.add_argument("--training", type=Path, help="reuse saved training and extraction windows")
    parser.add_argument("--joint", action="store_true", help="require 80 ms first text and 100 ms completion targets")
    args = parser.parse_args()
    captures = load(args.directory, args.decisions, training=args.training)
    print(json.dumps(check(*captures, joint=args.joint), indent=2))
