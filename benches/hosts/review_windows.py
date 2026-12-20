"""Independently review extraction candidates, then exercise the surviving catalog."""
import argparse
import asyncio
import json
import os
from pathlib import Path
from statistics import median

from hosts.classify import digest, now, timed_turn
from hosts.window_costs import (
    FLOOR, HELD, TASK, TRAIN, WINDOWS, assess, check_load, check_plan, entry, extraction_prompt, passed,
    paths, profiles, read, run,
)


NEW = ("N C P T", "Q L Z D", "J H V A", "R E D X", "W A H T", "L G H X")


def schedule(models):
    for condition in range(2):
        for i, code in enumerate(HELD):
            for context in WINDOWS:
                for name in list(models)[::1 if (i + condition) % 2 == 0 else -1]:
                    yield condition, code, context, name


def consumer():
    for i, code in enumerate(NEW):
        for context in WINDOWS[::1 if i % 2 == 0 else -1]:
            yield context, 1500, 8192, code


def sessions():
    for window in WINDOWS:
        for order in range(2):
            for prepared in (bool(order), not order):
                yield window, order, prepared


def indices(order):
    return range(len(NEW))[::1 if order == 0 else -1]


def review(models, binary, rows, files):
    from gen2.qualification import reviewed_candidates
    if set(NEW).intersection(TRAIN + HELD) or len(set(NEW)) != len(NEW):
        raise ValueError("consumer cases must be independent")
    rounds = [[], []]
    for row, (condition, code, context, name) in zip(rows, schedule(models), strict=True):
        if row["condition"] != condition:
            raise ValueError("unexpected review round")
        assess({name: models[name]}, binary, [dict(row, limit_ms=1500)], [(context, 1500, 8192, code)])
        rounds[condition].append((code, row["trace"], passed(row)))
    return reviewed_candidates(TASK, files, cases=HELD, rounds=rounds)


def emit(**row):
    print(json.dumps(row), flush=True)


async def collect(ai, binary, models):
    for condition, code, context, name in schedule(models):
        model = dict(entry(name), workloads=[dict(workload_id=TASK, quality_by_context=models[name])])
        catalog = dict(models=[model], workload_id=TASK, min_quality=FLOOR, gpu_layers=0,
                       expected_output_tokens=4, completion_target_ms=1500)
        row, trace = await run(ai, catalog, context, code)
        emit(**row, binary=binary, condition=condition, trace=trace)


async def measure(ai, binary, catalog, mode):
    from gen2 import Gen2Error
    if mode == "test":
        for context, limit, budget, code in consumer():
            row, trace = await run(ai, catalog, context, code, budget)
            emit(**row, binary=binary, limit_ms=limit, trace=trace)
    elif mode == "reject":
        with ai.open(catalog, budget_mb=4096, context=8192) as chat:
            plan = chat.explain()
            try:
                chat.load()
            except Gen2Error as error:
                emit(plan=plan, code=error.code, trace=chat.load_report(), binary=binary)
            else:
                raise ValueError("the reviewed catalog fits this budget")
    else:
        for window, order, prepared in sessions():
            start = now()
            with ai.open(catalog, budget_mb=8192, context=window) as chat:
                chat.load()
                seed = "".join([s async for s in chat.stream("Reply with only OK.", 16, greedy=True)])
                setup_us = now() - start
                trace = chat.load_report()
                turns = [await timed_turn(chat, extraction_prompt(NEW[i]), i, prepared, 16)
                         for i in indices(order)]
                emit(binary=binary, window=window, order=order, prepared=prepared,
                     seed=seed, setup_us=setup_us, trace=trace, turns=turns)


def check_refusal(record, binary, models):
    plan, trace = record["plan"], record["trace"]
    attempt, = trace["attempts"]
    if (record["binary"] != binary or record["code"] != -3 or trace["commits"] != []
            or trace["failure_code"] != "invalid_request" or attempt["status"] != "Denied"
            or attempt["attempt"] != 1 or plan["selected"] is not None
            or attempt["explanation"] != {k: v for k, v in plan.items() if k != "completion"}
            or not any("MemoryLimit" in c["reasons"] for c in plan["candidates"])
            or plan["completion"] != check_plan(plan, models, 8192, 1500, 4096)):
        raise ValueError("missing budget refusal")


def warm_results(records, binary, models):
    groups = {False: [], True: []}
    for sample, (window, order, prepared) in zip(records, sessions(), strict=True):
        if (sample["binary"] != binary or sample["prepared"] is not prepared
                or sample["order"] != order or sample["window"] != window
                or sample["seed"] != "OK" or sample["setup_us"] <= 0):
            raise ValueError("wrong warm run")
        check_load(sample["trace"], models, window, 1500, 8192)
        for row, i in zip(sample["turns"], indices(order), strict=True):
            receipt, reuse = row["receipt"], row["reuse"]
            if (row["index"] != i or not 0 < row["first_us"] <= row["finish_us"]
                    or not 1 <= row["output"] <= 16 or row["outcome"] not in ("Stop", "Length")):
                raise ValueError("invalid turn")
            if prepared:
                if (not receipt or receipt["status"] != "Prepared" or receipt["tokens"] <= 0
                        or row["prepare_us"] <= 0 or reuse != {"PreparedMessage": receipt["tokens"]}):
                    raise ValueError("missing prepared reuse")
            elif receipt is not None or row["prepare_us"] != 0 or reuse.get("WarmAppend", 0) <= 0:
                raise ValueError("missing ordinary reuse")
            groups[prepared].append(dict(row, code=NEW[i]))
    return {("prepared" if prepared else "ordinary"): dict(
        turns=len(rows), correct=sum(map(passed, rows)),
        median_first_us=median(r["first_us"] for r in rows),
        median_finish_us=median(r["finish_us"] for r in rows),
        median_prepare_us=median(r["prepare_us"] for r in rows),
        median_total_us=median(r["prepare_us"] + r["finish_us"] for r in rows),
        correct_under_100ms=sum(passed(r) and r["finish_us"] < 100000 for r in rows),
        including_preparation=sum(passed(r) and r["prepare_us"] + r["finish_us"] < 100000 for r in rows),
    ) for prepared, rows in groups.items()}


def replay(directory, binary, catalog):
    models = {m["id"]: m["workloads"][0]["quality_by_context"] for m in catalog["models"]}
    cold = assess(models, binary, read(directory / "test.jsonl"), consumer())
    refusal, = read(directory / "reject.jsonl")
    check_refusal(refusal, binary, models)
    warm = warm_results(read(directory / "warm.jsonl"), binary, models)
    result = dict(cold=cold["groups"], warm=warm)
    if (directory / "warm-repeat.jsonl").exists() or (directory / "reject-repeat.jsonl").exists():
        refusal, = read(directory / "reject-repeat.jsonl")
        check_refusal(refusal, binary, models)
        result["repeat"] = warm_results(read(directory / "warm-repeat.jsonl"), binary, models)
    return result


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--measure", choices=["review", "test", "reject", "warm"])
    args = parser.parse_args()
    training = read(args.training)
    binary = training[0]["binary"]
    models = profiles(training, binary)
    if args.measure:
        from gen2 import Gen2
        library = os.environ["GEN2_LIBRARY"]
        if digest(library) != binary:
            raise ValueError("different library from training")
        ai = Gen2(library)
        if args.measure == "review":
            return await collect(ai, binary, models)
    files = paths() if args.measure else {name: name for name in models}
    catalog, failures = review(models, binary, read(args.directory / "review.jsonl"), files)
    if catalog is None:
        raise ValueError(f"all configurations failed: {failures}")
    if args.measure:
        return await measure(ai, binary, catalog, args.measure)
    print(json.dumps(dict(failures=failures, **replay(args.directory, binary, catalog)), indent=2))


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(main(), 300))
