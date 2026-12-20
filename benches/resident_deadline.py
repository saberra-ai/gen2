"""Recompute resident publication forecasts and check vetoes without access to a model."""
import argparse
import json
from pathlib import Path
from statistics import median, median_low

from resident_prefix import MODELS, PREFIXES, check_controller, check_foreground, check_profile
from responsiveness import adaptive_steps, p95, positive, require


def check_plan(row, history, parent, boundary, rewind):
    plan, report, clock = row["plan"], row["report"], row["timing"]
    veto = row["case"] == "veto"
    lead = 20_000 if veto else 10_000_000
    elapsed, work = row["elapsed_us"], row["work_us"]
    remaining = plan["remaining_us"]
    require(row["lead_us"] == lead and positive(remaining) and remaining <= lead
            and positive(elapsed) and lead - remaining <= elapsed + 1, "invalid deadline clock")
    window = history[-60:]
    qualified = len(window) == 60
    expected = [p95(window[:30]), p95(window[30:])] if qualified else None
    reject = qualified and all(cost * 10 > remaining * 11 for cost in expected)
    require(plan["prefix_tokens"] == boundary and plan["parent_tokens"] == parent
            and plan["rewind_tokens"] == rewind and plan["available_bytes"] == 0
            and plan["observations"] == len(window) and plan["incomplete"] == 0
            and plan["median_us"] == (median_low(window) if qualified else None)
            and plan["p95_us"] == expected and plan["checkpoint_bytes"] == (0 if qualified else None)
            and plan["status"] == ("PredictedLate" if reject else "Eligible") and reject == veto,
            "inconsistent forecast or deadline decision")
    if veto:
        require(report == dict(status="PredictedLate", tokens=0, bytes=0)
                and work is row["stats"] is clock["cancel_to_release_us"] is None
                and row["restored"] == clock["cooperative_steps"] == clock["cooperative_prefill_us"] == 0
                and positive(clock["started_us"]) and positive(clock["slot_released_us"])
                and clock["started_us"] <= clock["slot_released_us"] <= elapsed, "work after veto")
        return
    check_controller(clock, elapsed, 5)
    stats = row["stats"]
    adaptive_steps(stats, 5)
    require(report == dict(status="Prepared", tokens=boundary, bytes=0)
            and row["restored"] == parent and positive(work)
            and stats["batch_tokens"] == [8, 8, 8, 8, boundary - parent - 32]
            and stats["max_step_us"] <= clock["cooperative_prefill_us"] <= work <= remaining
            and lead - remaining + work <= elapsed + 1, "invalid published work")


def replay_deadlines(rows, model):
    require(len(rows) == 95, "incomplete resident deadline run")
    initial, prior, *rolling, veto, repeat, final = rows
    profile = check_profile([final], model)
    parent, boundary, _ = PREFIXES[model]
    require(initial["case"] == "initial" and initial["trial"] == 0
            and prior["case"] == "before_clear" and prior["trial"] == 0, "missing reset")
    check_plan(initial, [], parent, boundary, 2048 - parent)
    check_plan(prior, [], parent, boundary, boundary - parent)
    history = []
    for i, row in enumerate(rolling):
        require(row["case"] == "rolling" and row["trial"] == i, "misordered trial")
        check_plan(row, history, parent, boundary, boundary - parent)
        history.append(row["work_us"])
    for i, row in enumerate([veto, repeat]):
        require(row["case"] == "veto" and row["trial"] == i, "missing veto")
        check_plan(row, history, parent, boundary, boundary - parent)

    before, after = final["control"], final["after"]
    require(before["answer"] == after["answer"] and before["answer"].strip().rstrip(".").lower() == "apple"
            and before["report"]["request_id"] < after["report"]["request_id"], "changed answer")
    for row, case in ((before, "ordinary"), (after, "after_veto")):
        require(row["case"] == case and row["report"]["kv_reuse"] == {"WarmAppend": parent},
                "draft escaped withdrawal")
        check_foreground(row, parent)
    checks = rolling[60:]
    frozen = median_low(history[:60])

    def error(predictions):
        return median(100 * abs(pred - obs) / obs for pred, obs in zip(predictions, history[60:]))

    return dict(profile=profile, samples=len(checks), frozen_us=frozen,
                median_work_us=median(history[60:]), median_worker_us=median(r["elapsed_us"] for r in checks),
                frozen_mdape=error([frozen] * len(checks)), rolling_mdape=error(r["plan"]["median_us"] for r in checks),
                veto_us=[r["elapsed_us"] for r in [veto, repeat]], veto_p95_us=veto["plan"]["p95_us"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    results = {}
    for name, model in MODELS.items():
        path = root / f"{name}.jsonl"
        results[name] = replay_deadlines([json.loads(line) for line in path.read_text().splitlines()], model)
    print(json.dumps(results, indent=2))
