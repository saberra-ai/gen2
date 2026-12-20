"""Compare the original ticket catalog with its independently reviewed export."""
import argparse
import asyncio
import json
import os
from pathlib import Path

from hosts.classify import CASES, classify, digest, now
from hosts.route_tickets import HELD, TASKS, approvals, candidate_catalog, evaluate
from hosts.ticket_results import check_turn, correct

PROBES = (
    ("Please email a receipt for yesterday's purchase.", "B"),
    ("The two-factor authentication code isn't working.", "A"),
    ("My parcel has been sitting at the depot for a week.", "C"),
)


async def measure(directory, catalog_path):
    from gen2 import Gen2
    binary, entries = approvals(directory, require_digests=True)
    library = os.environ["GEN2_LIBRARY"]
    if binary != digest(library):
        raise ValueError("library changed")
    ai = Gen2(library)
    paths = {"qwen3-0.6b": os.environ["PIO_TEST_MODEL"],
             "llama-3.2-3b-instruct": os.environ["PIO_TEST_SECOND_MODEL"]}
    full = dict(workload_id=TASKS["words"], min_quality=80,
                models=[dict(entry, path=paths[entry["id"]]) for entry in entries])
    reviewed = json.loads(catalog_path.read_text())
    if reviewed != candidate_catalog(directory, "words", paths["llama-3.2-3b-instruct"]):
        raise ValueError("expected the reviewed word catalog")
    for pair in range(2):
        for reduced in (bool(pair), not pair):
            start = now()
            with ai.open(reviewed if reduced else full, budget_mb=4096, context=2048) as chat:
                opened = now()
                plan = chat.explain()
                chat.load()
                loaded = now()
                seed = "".join([s async for s in chat.stream("Reply with only OK.", 16, greedy=True)])
                rows = []
                for index in range(len(PROBES)):
                    rows.append(await classify(chat, index, True, True, PROBES))
                trace = chat.explain_analyze()["load"]
                if trace["attempts"] != chat.load_report()["attempts"]:
                    raise ValueError("unexpected load trace")
                print(json.dumps(dict(binary=binary, pair=pair, reduced=reduced, plan=plan, trace=trace,
                                      seed=seed, rows=rows, open_us=opened - start, load_us=loaded - opened)),
                      flush=True)


def replay(directory, stream, *, require_floor=False):
    held, trials = evaluate(directory, require_digests=True)
    if not all(held[f"words {arm}"]["meets_floor"] for arm in ("ordinary", "prepared")):
        raise ValueError("word workload did not qualify for consumer checks")
    approved = trials[-1]["plan"]
    selected = approved["selected"]
    binary = trials[-1]["binary"]
    runs = list(map(json.loads, stream))
    if len(runs) != 4 or {t for t, _ in PROBES} & {t for t, _ in [*CASES, *HELD]}:
        raise ValueError("expected two pairs on new tickets")
    reference = None
    results = []
    for index, run in enumerate(runs):
        plan, trace, rows = run["plan"], run["trace"], run["rows"]
        reduced = index in (1, 2)
        req = plan["requirements"]
        if (run["binary"] != binary or run["reduced"] is not reduced or run["pair"] != index // 2
                or not run["seed"].strip() or len(rows) != len(PROBES)
                or req != approved["requirements"] or plan["version"] != approved["version"]
                or req["context"] != 2048 or plan["selected"] != selected
                or any(type(run[k]) is not int or run[k] <= 0 for k in ("open_us", "load_us"))):
            raise ValueError("unexpected selection or timings")
        wanted = {c["id"]: c for c in approved["candidates"] if not reduced or c["id"] == selected}
        if sorted(c["id"] for c in plan["candidates"]) != sorted(wanted):
            raise ValueError("unexpected catalog")
        for c in plan["candidates"]:
            entry = wanted[c["id"]]
            if any(c[key] != entry[key] for key in ("verified_sha256", "quality", "reasons",
                                                   "gpu_layers", "kv_type", "speculation", "costs")):
                raise ValueError("changed score, file or configuration")
        attempt, = trace["attempts"]
        commit, = trace["commits"]
        if (trace.get("failure_code") is not None or attempt["status"] != "Loaded" or attempt["explanation"] != plan
                or commit["attempt"] != 1 or attempt["attempt"] != 1
                or commit["admission"]["decision"] != "Eligible"
                or commit["admission"]["snapshot"]["memory"]["context_tokens"] != 2048):
            raise ValueError("load did not match preview")
        for i, row in enumerate(rows):
            check_turn(row, i, True)
        response = run["seed"], [(r["reply"], r["output"], r["outcome"]) for r in rows]
        if reference is not None and response != reference:
            raise ValueError("changed answer")
        reference = response
        hits = sum(correct(r, True, PROBES) for r in rows)
        results.append(dict(reduced=reduced, open_us=run["open_us"], load_us=run["load_us"],
                            correct=hits, meets_floor=100 * hits >= req["min_quality"] * len(PROBES),
                            max_first_us=max(r["first_us"] for r in rows),
                            max_finish_us=max(r["finish_us"] for r in rows),
                            max_serial_us=max(r["prepare_us"] + r["finish_us"] for r in rows)))
    if require_floor and not all(row["meets_floor"] for row in results):
        raise ValueError("independent consumer requests missed the quality floor")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--catalog", type=Path)
    mode.add_argument("--replay", type=Path)
    parser.add_argument("--require-floor", action="store_true", help="reject a replay with low accuracy")
    args = parser.parse_args()
    if args.catalog and args.require_floor:
        parser.error("--require-floor requires a replay")
    if args.catalog:
        asyncio.run(asyncio.wait_for(measure(args.directory, args.catalog), 300))
    else:
        with args.replay.open() as source:
            try:
                print(json.dumps(replay(args.directory, source, require_floor=args.require_floor), indent=2))
            except ValueError as error:
                parser.error(str(error))
