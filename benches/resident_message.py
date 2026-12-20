"""Replay complete-message preparation and cancellations on the pinned writing task."""
import argparse
import json
from math import ceil
from pathlib import Path
from statistics import median

from resident_prefix import MODELS, RESULTS, check_controller, check_device
from responsiveness import p95, positive, require

ROOT = RESULTS / "message"
CASES = ["warm", "prefix", "message"]
ROLES = ("the captain", "a diver", "a journalist", "the cook", "a biologist", "the pilot")
SHAPES = {"qwen": (95, 90, 180, 190), "llama": (109, 109, 198, 204)}
TRIALS = 30


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def scores(values):
    return dict(median=median(values), p95=p95(values), worst=max(values))


def check_ready(row):
    native, clock = row["native"], row["controller"]
    require(native.get("logits_check", {}).get("calls") == 1
            and not {"prefill", "prefill_wait", "restore", "context_create"}.intersection(native)
            and clock["cooperative_steps"] == clock["cooperative_prefill_us"] == 0,
            "missing native match or unexpected foreground prefill")


def check_trial(row, name, case):
    seed, base, prefix, total = SHAPES[name]
    retained = {"warm": base, "prefix": prefix, "message": total}[case]
    reuse = "PreparedMessage" if case == "message" else "WarmAppend"
    require(row["seed_tokens"] == seed and row["reuse"] == {reuse: retained}
            and row["boundary"]["input"] == dict(prompt_tokens=total, retained_tokens=retained,
                                                  max_tokens=16, prefill_policy="Interruptible"),
            "wrong input or reuse")
    worker = row["worker"]
    if case == "warm":
        require(worker is None, "unexpected preparation")
    else:
        require(worker["restored"] == base and worker["tokens"] == retained, "wrong worker boundary")
        check_controller(worker["timing"], worker["elapsed_us"], ceil((retained - base) / 8))
    clock, native = row["controller"], row["native"]
    if case == "message":
        check_ready(row)
    else:
        pending = total - retained
        steps = ceil(pending / 4)
        require("logits_check" not in native and native["prefill"]["submitted_tokens"] == pending
                and native["prefill"]["calls"] == native["prefill_wait"]["calls"] == steps
                and clock["cooperative_steps"] == steps, "wrong submitted input")
    require(row["tokens"] == native["decode"]["submitted_tokens"] == native["sampling"]["calls"] == 16
            and row["outcome"] == "Length" and row["text"].strip(), "incomplete generation")
    require(0 <= clock["started_us"] <= row["boundary"]["observed_us"] <= row["caller_visible_us"]
            < row["caller_complete_us"] and clock["cancel_to_release_us"] is None
            and positive(clock["slot_released_us"]), "invalid caller timing")


def writing(rows, name):
    require(len(rows) == (TRIALS + 1) * 3, "incomplete launch")
    profile = rows[0]["profile"]
    check_device(profile, MODELS[name])
    samples = {case: [] for case in CASES}
    for trial in range(TRIALS + 1):
        group = rows[3 * trial:3 * trial + 3]
        offset = (trial // 2) % 3
        order = CASES[offset:] + CASES[:offset]
        if trial % 2:
            order.reverse()
        for case, row in zip(order, group):
            require(row["profile"] == profile and row["case"] == case and row["trial"] == trial
                    and row["role"] == ROLES[trial % len(ROLES)], "wrong profile or rotation")
            check_trial(row, name, case)
            require(row["text"] == group[0]["text"], "different greedy text")
            if trial:
                samples[case].append(row)
    result = {}
    for case, group in samples.items():
        workers = [(r["worker"] or {}).get("elapsed_us", 0) for r in group]
        visible = [r["caller_visible_us"] for r in group]
        complete = [r["caller_complete_us"] for r in group]
        result[case] = dict(worker=scores(workers), first=scores(visible), complete=scores(complete),
                            after_first=scores([c - v for c, v in zip(complete, visible)]),
                            serial_first=scores([w + v for w, v in zip(workers, visible)]))
    return result


def stops(rows, profile):
    require(len(rows) == TRIALS + 1, "missing stops")
    for trial, row in enumerate(rows):
        check_ready(row)
        clock = row["controller"]
        require(row["profile"] == profile and row["trial"] == trial and row["outcome"] == "Cancelled"
                and row["text"].strip() and positive(row["terminal_us"])
                and positive(clock["cancel_to_release_us"]) and clock["cancel_to_release_us"] <= clock["slot_released_us"]
                and 0 < row["native"]["decode"]["submitted_tokens"] < 16, "invalid stop")
        recovery = row["recovery"]
        if trial % 10 == 0:
            require(recovery["after"] == recovery["control"] and recovery["after"]["text"].strip()
                    and recovery["after"]["reuse"] == "Cold", "different recovery")
        else:
            require(recovery is None, "unexpected recovery")
    return dict(release=scores([r["controller"]["cancel_to_release_us"] for r in rows[1:]]),
                terminal=scores([r["terminal_us"] for r in rows[1:]]))


def replay(root, name):
    first, second, cancelled = [read(root / f"{name}-{run}.jsonl") for run in ("one", "two", "stop")]
    launches = [writing(rows, name) for rows in (first, second)]
    require(first[0]["profile"] == second[0]["profile"] and first != second, "different pin or duplicate launch")
    for summary in launches:
        baseline = summary["prefix"]["first"]["p95"]
        gain = baseline - summary["message"]["first"]["p95"]
        summary["first_gain_us"] = gain
        summary["material"] = gain >= max(2000, baseline / 10)
    return dict(writing=launches, stops=stops(cancelled, first[0]["profile"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=ROOT)
    root = parser.parse_args().root
    print(json.dumps({name: replay(root, name) for name in MODELS}, indent=2))
