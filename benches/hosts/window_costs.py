"""Measure cold loads for a short extraction and test the selected window on new inputs."""
import argparse
import asyncio
import json
import os
import re
from pathlib import Path
from statistics import median_low

from hosts.classify import MODELS, digest, now


TASK = "49c171b8-2623-48ec-94cd-94792b0f4c27"
WINDOWS = (2048, 8192)
TRAIN = ("K R P V", "J D T L", "U G E X", "Q F B S", "Z P L H", "M C A N")
HELD = ("G V W D", "Y T K S", "L A H X")
FLOOR = 80
LIMITS = (300, 1500)


def paths():
    return {"qwen3-0.6b": os.environ["PIO_TEST_MODEL"],
            "llama-3.2-3b-instruct": os.environ["PIO_TEST_SECOND_MODEL"]}


def entry(name):
    return dict(id=name, path=paths()[name], sha256=MODELS[name]["sha256"])


def extraction_prompt(code):
    return ("Extract the active code. Reply with only the four space-separated letters.\n"
            f"Expired: R E D A\nActive: {code}")


async def run(ai, catalog, context, code, budget=8192, *, launch_us=None):
    prompt = extraction_prompt(code)
    start = now()
    with ai.open(catalog, budget_mb=budget, context=context) as chat:
        opened = now()
        plan = chat.explain()
        ready = now()
        chat.load()
        loaded = now()
        first, reply = None, ""
        async for piece in chat.stream(prompt, 16, greedy=True):
            reply += piece
            if first is None and piece.strip():
                first = now()
        done = now()
        if launch_us is not None:
            outcome = chat.report()["outcome"]
            correct = passed(dict(outcome=outcome, reply=reply, code=code))
            checked = now()
        analysis = chat.explain_analyze()
        report, trace = analysis["report"], analysis["load"]
        attempt, = trace["attempts"]
        commit, = trace["commits"]
        if (attempt["status"] != "Loaded" or attempt["attempt"] != commit["attempt"]
                or attempt["explanation"] != {k: v for k, v in plan.items() if k != "completion"}
                or commit.get("completion") != plan.get("completion")
                or commit["admission"]["snapshot"]["memory"]["context_tokens"] != context
                or trace["commits"] != chat.load_report()["commits"]):
            raise ValueError("plan changed during load")
        name = plan["selected"]
        selected, = [c for c in plan["candidates"] if c["id"] == name]
        if launch_us is None:
            approved = MODELS[name]
        else:
            approved, = [m for m in catalog["models"] if m["id"] == name]
        if selected["resident"] or selected["verified_sha256"] != approved["sha256"]:
            raise ValueError("unexpected loaded file or state")
        result = dict(budget=budget, model=name, sha256=selected["verified_sha256"], window=context,
                      code=code, reply=reply, outcome=report["outcome"], tokens=report["completion_tokens"],
                      open_us=opened - start, plan_us=ready - opened, load_us=loaded - ready,
                      first_us=None if first is None else first - ready, finish_us=done - ready)
        if launch_us is not None:
            if outcome != report["outcome"] or correct != passed(result):
                raise ValueError("terminal result changed during analysis")
            result.update(before_open_us=start - launch_us, checked_us=checked - launch_us)
        return result, trace


def schedule():
    variants = [(name, context) for context in WINDOWS for name in MODELS]
    for index, code in enumerate(TRAIN):
        for name, context in variants[::1 if index % 2 == 0 else -1]:
            yield name, context, code


async def train(ai, binary):
    for name, window, code in schedule():
        row, _ = await run(ai, dict(models=[entry(name)], gpu_layers=0), window, code)
        print(json.dumps(dict(row, binary=binary)), flush=True)


def passed(row):
    return row["outcome"] == "Stop" and row["reply"].strip() == row["code"]


def check(row, name, context, code, budget, binary):
    if (not re.fullmatch("[0-9a-f]{64}", binary) or (row["model"], row["window"], row["code"], row["budget"], row["binary"])
            != (name, context, code, budget, binary)
            or row["sha256"] != MODELS[name]["sha256"] or row["outcome"] not in ("Stop", "Length")
            or not isinstance(row["reply"], str) or not 1 <= row["tokens"] <= 16
            or any(type(row[k]) is not int or row[k] <= 0
                   for k in ("open_us", "plan_us", "load_us", "first_us", "finish_us"))
            or not row["load_us"] <= row["first_us"] <= row["finish_us"]):
        raise ValueError("changed input, binary, weights or timings")


def profiles(rows, binary):
    groups = {}
    for row, (name, context, code) in zip(rows, schedule(), strict=True):
        check(row, name, context, code, 8192, binary)
        groups.setdefault((name, context), []).append(row)
    models = {}
    for (name, context), samples in groups.items():
        if any(s["tokens"] != 4 for s in samples):
            raise ValueError("cannot price a four-token response from a different length")
        first = median_low(s["first_us"] for s in samples)
        rest = median_low(s["finish_us"] - s["first_us"] for s in samples)
        costs = dict(first_visible_us=first, per_token_us=(rest + 2) // 3)
        score = 100 * sum(map(passed, samples)) // len(samples)
        models.setdefault(name, []).append(dict(context=context, score=score, cold_costs=costs))
    return models


def trials():
    for i, code in enumerate(HELD):
        for context in WINDOWS:
            for limit in LIMITS[::1 if i % 2 == 0 else -1]:
                yield context, limit, 4096 if context == 8192 and limit == 300 else 8192, code


async def route(ai, binary, models):
    entries = [dict(entry(name), workloads=[dict(workload_id=TASK, quality_by_context=rows)])
               for name, rows in models.items()]
    for context, limit, budget, code in trials():
        catalog = dict(models=entries, workload_id=TASK, min_quality=FLOOR, gpu_layers=0,
                       expected_output_tokens=4, completion_target_ms=limit)
        row, trace = await run(ai, catalog, context, code, budget)
        print(json.dumps(dict(row, binary=binary, limit_ms=limit, trace=trace)), flush=True)


def read(path):
    with path.open() as stream:
        return list(map(json.loads, stream))


def duration(us):
    secs, rem = divmod(us, 1_000_000)
    return dict(secs=secs, nanos=rem * 1000)


def replay(training, routed, require_floor=False):
    if not training or set(TRAIN).intersection(HELD):
        raise ValueError("missing or overlapping cases")
    binary = training[0]["binary"]
    models = profiles(training, binary)
    return assess(models, binary, routed, trials(), require_floor)


def check_plan(plan, models, window, limit, budget):
    req = plan["requirements"]
    if (req["task"] != {"Workload": TASK} or req["min_quality"] != FLOOR
            or req["context"] != window or req["expected_output_tokens"] != 4
            or req["gpu_layers"] != 0 or sorted(c["id"] for c in plan["candidates"]) != sorted(models)):
        raise ValueError("invalid load or request")
    estimates = {}
    for choice in plan["candidates"]:
        name = choice["id"]
        original = next((r for r in models[name] if r["context"] == window), None)
        admission = choice["admission"]
        memory = admission["snapshot"]["memory"]
        reasons = ["MemoryLimit"] if memory["total_mb"] > budget else []
        decision = {"Refused": {"reasons": reasons.copy()}} if reasons else "Eligible"
        score = expected = None
        if original is None:
            reasons.append("UnqualifiedContext")
        else:
            score = original["score"]
            costs = original["cold_costs"]
            first, step = costs["first_visible_us"], costs["per_token_us"]
            expected = dict(first_visible=duration(first), per_token=duration(step), energy_microjoules=None)
            if score < FLOOR:
                reasons.append("BelowQualityFloor")
            if not reasons:
                estimates[name] = dict(Linear=duration(first + 3 * step))
        if (choice["verified_sha256"] != MODELS[name]["sha256"] or choice["costs"] != expected
                or choice["quality"] != score or choice["resident"] is not False
                or choice["gpu_layers"] != 0 or choice["reasons"] != reasons
                or admission["decision"] != decision or memory["context_tokens"] != window
                or memory["admission_budget_mb"] != budget):
            raise ValueError("changed model, timing, approval or admission")
    if (estimates and plan["selected"] not in estimates) or (not estimates and plan["selected"] is not None):
        raise ValueError("ineligible selection")
    return dict(target=duration(limit * 1000), estimates=estimates)


def check_load(trace, models, window, limit, budget):
    attempt, = trace["attempts"]
    commit, = trace["commits"]
    plan = attempt["explanation"]
    admission = commit["admission"]
    memory = admission["snapshot"]["memory"]
    if (trace.get("failure_code") is not None or plan["selected"] is None
            or attempt["attempt"] != 1 or attempt["status"] != "Loaded" or commit["attempt"] != 1
            or admission["decision"] != "Eligible" or memory["context_tokens"] != window
            or memory["admission_budget_mb"] != budget):
        raise ValueError("invalid load or request")
    if commit["completion"] != check_plan(plan, models, window, limit, budget):
        raise ValueError("changed completion comparison")
    return plan["selected"]


def assess(models, binary, routed, schedule, require_floor=False):
    groups = {}
    for row, (window, limit, budget, code) in zip(routed, schedule, strict=True):
        check(row, row["model"], window, code, budget, binary)
        selected = check_load(row["trace"], models, window, limit, budget)
        if row["model"] != selected or row["limit_ms"] != limit:
            raise ValueError("changed selection or deadline")
        groups.setdefault((window, limit, budget), []).append(row)
    results = []
    for (window, limit, budget), rows in groups.items():
        selected, = {row["model"] for row in rows}
        correct = sum(map(passed, rows))
        results.append(dict(window=window, target_ms=limit, budget=budget, selected=selected,
                            correct=correct, meets_floor=100 * correct >= FLOOR * len(rows),
                            correct_on_time=sum(passed(r) and r["finish_us"] <= limit * 1000 for r in rows),
                            correct_from_open=sum(passed(r) and r["open_us"] + r["plan_us"] + r["finish_us"]
                                                  <= limit * 1000 for r in rows)))
    if require_floor and not all(group["meets_floor"] for group in results):
        raise ValueError("held-out extraction missed the quality floor")
    return dict(profiles=models, groups=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path, nargs="?")
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--require-floor", action="store_true")
    args = parser.parse_args()
    if args.replay and not args.training or args.require_floor and not args.replay:
        parser.error("replay needs training and --require-floor needs a replay")
    if args.replay:
        try:
            data = replay(read(args.training), read(args.replay), args.require_floor)
        except ValueError as error:
            parser.error(str(error))
        print(json.dumps(data, indent=2))
        return
    from gen2 import Gen2
    library = os.environ["GEN2_LIBRARY"]
    ai, binary = Gen2(library), digest(library)
    work = route(ai, binary, profiles(read(args.training), binary)) if args.training else train(ai, binary)
    asyncio.run(asyncio.wait_for(work, 300))


if __name__ == "__main__":
    main()
