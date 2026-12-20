"""Replay the Metal warm-append comparison and the planner's next decision."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

from resident_prefix import MODELS, PREFIXES, RESULTS, check_controller, check_profile
from responsiveness import adaptive_steps, p95, positive, prefill_choice, prefill_evidence, require

ARMS = ("control", "split")


def check_turn(turn, case, retained, request, declined=None):
    trial = case in ARMS
    split = case == "split" or (case == "planned" and declined is None)
    measured = trial or split
    remaining = 2090 - retained
    batches = [32, remaining - 32] if split else [remaining]
    require(turn["case"] == case and turn["request"] == request and turn["correct"] is True
            and turn["retained"] == retained and turn["prompt"] == 2090, "wrong turn or answer")
    require(turn["policy"] == ("FirstText" if split else "Responsive")
            and turn["trial"] is trial and turn["declined"] == declined, "incorrect dispatch")
    stats, meter, clock = turn["stats"], turn["reading"], turn["controller"]
    adaptive_steps(stats, 0)
    require(stats["batch_tokens"] == batches and stats["steps"] == len(batches)
            and stats["first_text_requests"] == (2 if split else 0)
            and stats["measured_steps"] == (len(batches) if measured else 0)
            and stats["measured_tokens"] == (remaining if measured else 0), "incorrect prompt work")
    check_controller(clock, meter["elapsed_us"], len(batches))
    require(0 < stats["max_step_us"] <= clock["cooperative_prefill_us"]
            <= stats["max_step_us"] * len(batches)
            and clock["cooperative_prefill_us"] <= turn["visible_us"] <= turn["elapsed_us"]
            <= turn["complete_us"] <= meter["elapsed_us"]
            and turn["visible_us"] <= turn["first_us"] <= turn["complete_us"], "wrong clocks")
    require(positive(meter["energy_nj"]) and meter["energy_nj"] >= 500
            and 0 < meter["footprint_bytes"] <= meter["lifetime_peak_bytes"] < 4096 << 20,
            "invalid process reading")


def replay(rows, model, pairs):
    require(len(rows) == pairs + 2 and 0 < pairs <= 60, "missing trials or planner check")
    profile = check_profile(rows, model)
    retained = PREFIXES[model][0]
    maximum = 0
    decision = "InsufficientEvidence"
    evidence = None
    for i, row in enumerate(rows[:-1]):
        require(row["profile"] == profile and row["trial"] == i, "mixed profile or trial order")
        for j, arm in enumerate(ARMS):
            check_turn(row[arm], arm, retained, 4 * (i + 1) + 2 * ((i + j) % 2))
        if i:
            maximum = max(maximum, row["split"]["stats"]["max_step_us"])
        if i == 60:
            trials = [{arm: dict(first_us=r[arm]["visible_us"], completion_us=r[arm]["elapsed_us"],
                                 reading=r[arm]["reading"]) for arm in ARMS} for r in rows[1:-1]]
            evidence = prefill_evidence(trials, ARMS, timed=True)
            decision = prefill_choice(evidence, "first_visible")
        require(row["review"] == dict(objective="FirstText", pairs=i, recommendation=decision,
                                      power_saving=None, prompt_tokens=2090 if i else 0,
                                      retained_tokens=retained if i else 0,
                                      output_cap=4 if i else None, max_step_us=maximum),
                "inconsistent planner review")
    checks = rows[-1]
    require(checks["evidence"] == evidence, "wrong window costs")
    veto = None
    if decision != "Candidate":
        veto = "Unqualified"
    elif maximum > 20_000:
        veto = "StepBudget"
    check_turn(checks["ordinary"], "ordinary", retained, 4 * (pairs + 2))
    check_turn(checks["planned"], "planned", retained, 4 * (pairs + 2) + 2, veto)
    return dict(decision=decision, declined=veto, max_step_us=maximum)


def summary(rows):
    deltas = [r["split"]["first_us"] - r["control"]["first_us"] for r in rows]
    result = dict(pairs=len(rows), faster=sum(d < 0 for d in deltas), median_delta_us=median(deltas))
    for arm in ARMS:
        turns = [r[arm] for r in rows]
        first = [t["first_us"] for t in turns]
        result[arm] = dict(first_p50_us=median(first), first_p95_us=p95(first),
                           under_100ms=sum(t < 100_000 for t in first),
                           complete_p95_us=p95([t["complete_us"] for t in turns]),
                           max_step_us=max(t["stats"]["max_step_us"] for t in turns),
                           process_mj=round(mean(t["reading"]["energy_nj"] for t in turns) / 1e6, 3))
    return result


def report(directory, name):
    runs = []
    combined = []
    for i, pairs in enumerate((60, 21, 21), 1):
        rows = [json.loads(line) for line in (directory / f"{name}{i}.jsonl").read_text().splitlines()]
        checks = replay(rows, MODELS[name], pairs)
        runs.append(dict(**checks, **summary(rows[1:-1])))
        combined.extend(rows[1:-1])
    return dict(runs=runs, combined=summary(combined))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=RESULTS / "tiles")
    args = parser.parse_args()
    print(json.dumps({name: report(args.directory, name) for name in MODELS}, indent=2))
