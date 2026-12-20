"""Choose verified local weights using frozen ticket scores, then score unseen tickets."""
import argparse
import asyncio
import json
import os
from pathlib import Path

from hosts.classify import CASES, classify, digest
from hosts.ticket_results import check_turn, correct, replay, score

HELD = json.loads((Path(__file__).resolve().parents[1] / "fixtures/embedded/ticket-holdout.json").read_text())
TASKS = {"letters": "45d1d352-623c-46ab-a26d-adae50e5701c",
         "words": "87bf35dc-3988-44d6-ae90-e6bf4668fe4c"}


def approvals(directory, *, require_digests=False):
    manifest = json.loads((directory / "models.json").read_text())
    if set(manifest) != {"qwen3-0.6b", "llama-3.2-3b-instruct"}:
        raise ValueError("unexpected model manifest")
    with (directory / "qualification.jsonl").open() as stream:
        binary = json.loads(next(stream))["binary"]
        stream.seek(0)
        scores = replay(stream, models=manifest, require_digests=require_digests)
    models = []
    for name, meta in manifest.items():
        workloads = []
        for label, task in TASKS.items():
            data = scores[f"{name} {label}"]["ordinary"]
            quality = 100 * data["correct"] // data["turns"]
            workloads.append(dict(workload_id=task, quality_by_context=[dict(context=2048, score=quality)]))
        models.append(dict(id=name, sha256=meta["sha256"], workloads=workloads))
    return binary, models


async def measure(directory):
    from gen2 import Gen2
    binary, models = approvals(directory, require_digests=True)
    paths = {"qwen3-0.6b": os.environ["PIO_TEST_MODEL"],
             "llama-3.2-3b-instruct": os.environ["PIO_TEST_SECOND_MODEL"]}
    library = os.environ["GEN2_LIBRARY"]
    if digest(library) != binary:
        raise ValueError("qualification used a different library")
    ai = Gen2(library)
    with (directory / "held.jsonl").open("x") as stream:
        for label, task in TASKS.items():
            for prepared in (label == "words", label != "words"):
                entries = [dict(model, path=paths[model["id"]]) for model in models]
                catalog = dict(models=entries, workload_id=task, min_quality=80)
                with ai.open(catalog, context=2048, budget_mb=4096) as chat:
                    plan = chat.explain()
                    chat.load()
                    seed = "".join([s async for s in chat.stream("Reply with only OK.", 16, greedy=True)])
                    rows = []
                    for index in range(len(HELD)):
                        rows.append(await classify(chat, index, prepared, label == "words", HELD))
                        analysis = chat.explain_analyze()
                        if analysis["load"]["attempts"] != chat.load_report()["attempts"]:
                            raise ValueError("unexpected change of load trace")
                    print(json.dumps(dict(binary=binary, plan=plan, trace=analysis["load"],
                                          seed=seed, prepared=prepared, rows=rows)), file=stream, flush=True)


def evaluate(directory, *, require_digests=False):
    binary, models = approvals(directory, require_digests=require_digests)
    if {t for t, _ in HELD} & {t for t, _ in CASES}:
        raise ValueError("overlapping fixtures")
    with (directory / "held.jsonl").open() as stream:
        runs = list(map(json.loads, stream))
    if len(runs) != 4:
        raise ValueError("missing held-out runs")
    summary = {}
    for i, (label, task) in enumerate(TASKS.items()):
        responses = []
        for run, prepared in zip(runs[2 * i:2 * i + 2], (bool(i), not i)):
            plan, rows, trace = run["plan"], run["rows"], run["trace"]
            req = plan["requirements"]
            if (run["binary"] != binary or run["prepared"] is not prepared
                    or req["task"] != {"Workload": task} or req["min_quality"] != 80
                    or req["context"] != 2048 or len(rows) != len(HELD)
                    or not run["seed"].strip() or len(trace["attempts"]) != 1
                    or len(trace["commits"]) != 1 or trace["attempts"][0]["explanation"] != plan):
                raise ValueError("invalid selection trace")
            attempt, commit = trace["attempts"][0], trace["commits"][0]
            if (attempt["status"] != "Loaded" or attempt["attempt"] != 1 or commit["attempt"] != 1
                    or commit["admission"]["decision"] != "Eligible"
                    or commit["admission"]["snapshot"]["memory"]["context_tokens"] != 2048):
                raise ValueError("missing committed load")
            expected = {m["id"]: (m["sha256"], m["workloads"][i]["quality_by_context"][0]["score"])
                        for m in models}
            candidates = plan["candidates"]
            if sorted(c["id"] for c in candidates) != sorted(expected):
                raise ValueError("catalog changed")
            for c in candidates:
                artifact, quality = expected[c["id"]]
                if (c["verified_sha256"] != artifact or c["quality"] != quality
                        or c["reasons"] != (["BelowQualityFloor"] if quality < 80 else [])):
                    raise ValueError("unmatched score or artifact")
            eligible = [c["id"] for c in candidates if not c["reasons"]]
            if eligible != [plan["selected"]]:
                raise ValueError("expected one qualified model")
            for index, row in enumerate(rows):
                check_turn(row, index, prepared)
            responses.append((run["seed"], [(r["reply"], r["output"], r["outcome"]) for r in rows]))
            mode = "prepared" if prepared else "ordinary"
            measured = score(rows, label == "words", HELD)
            quality = 100 * measured["correct"] // measured["turns"]
            summary[f"{label} {mode}"] = dict(selected=plan["selected"], score=quality,
                                             meets_floor=quality >= req["min_quality"], **measured)
        if responses[0] != responses[1]:
            raise ValueError("paired replies differ")
    return summary, runs


def results(directory):
    return evaluate(directory)[0]


def candidate_catalog(directory, label, model_path):
    from gen2.qualification import reviewed_catalog
    _, runs = evaluate(directory, require_digests=True)
    task = TASKS[label]
    names = [f"ticket-{i}" for i in range(len(HELD))]
    checks = []
    for run in runs:
        if run["plan"]["requirements"]["task"] == {"Workload": task}:
            verdicts = {name: correct(row, label == "words", HELD)
                        for name, row in zip(names, run["rows"])}
            checks.append((run["trace"], verdicts))
    catalog = reviewed_catalog(task, model_path, cases=names, checks=checks)
    if digest(os.environ["GEN2_LIBRARY"]) != runs[0]["binary"]:
        raise ValueError("qualification used a different library")
    if digest(model_path) != catalog["models"][0]["sha256"]:
        raise ValueError("selected model file changed")
    return catalog


def export_catalog(directory, label, model_path, output):
    catalog = candidate_catalog(directory, label, model_path)
    with output.open("x") as stream:
        print(json.dumps(catalog, indent=2), file=stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--require-floor", action="store_true",
                        help="fail if any held-out run misses the planner quality floor")
    parser.add_argument("--export", choices=TASKS, help="export a candidate for independent consumer testing")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.export:
        if not args.model_path or not args.output or args.measure or args.require_floor:
            parser.error("--export needs --model-path and --output, separately from measurement and replay")
        try:
            export_catalog(args.directory, args.export, args.model_path, args.output)
        except (OSError, ValueError, KeyError) as error:
            parser.error(str(error))
        raise SystemExit(0)
    if args.model_path or args.output:
        parser.error("--model-path and --output require --export")
    if args.measure:
        asyncio.run(asyncio.wait_for(measure(args.directory), 180))
    report = results(args.directory)
    print(json.dumps(report, indent=2))
    if args.require_floor and not all(row["meets_floor"] for row in report.values()):
        raise SystemExit("held-out quality below the requested floor")
