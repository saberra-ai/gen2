"""Measure independent extractions with per-request and shared model loads."""
import argparse
import asyncio
import json
import os
import re
from contextlib import ExitStack
from pathlib import Path
from statistics import median

from hosts.classify import MODELS, digest, now
from hosts.review_windows import NEW
from hosts.window_costs import entry, extraction_prompt, passed, read


def schedule():
    for name in MODELS:
        for reverse in (False, True):
            for shared in (reverse, not reverse):
                yield name, shared, NEW[::-1] if reverse else NEW


async def measure():
    from gen2 import Gen2

    library = os.environ["GEN2_LIBRARY"]
    binary = digest(library)
    ai = Gen2(library)
    for name, shared, codes in schedule():
        model = entry(name)
        with ExitStack() as stack:
            start = now()
            if shared:
                root = stack.enter_context(ai.open(dict(models=[model])))
                root.load()
            setup = now() - start if shared else 0
            rows = []
            for code in codes:
                start = now()
                with (root.new_session() if shared else ai.open(dict(models=[model]))) as chat:
                    opened = now()
                    if not shared:
                        chat.load()
                    ready = now()
                    reply, first = "", None
                    async for piece in chat.stream(extraction_prompt(code), 16, greedy=True):
                        if first is None and piece.strip():
                            first = now()
                        reply += piece
                    done = now()
                    analysis = chat.explain_analyze()
                    report = analysis["report"]
                    load = chat.load_report()
                    candidate, = load["attempts"][0]["explanation"]["candidates"]
                    if (load["id"] != analysis["load"]["id"] or candidate["id"] != name
                            or candidate["verified_sha256"] != model["sha256"]
                            or load["commits"][0]["admission"]["snapshot"]["memory"]["context_tokens"] != 2048
                            or (shared and root.load_report() != load)):
                        raise ValueError("load changed")
                    rows.append(dict(code=code, reply=reply, outcome=report["outcome"],
                                     request=report["request_id"], reuse=report["kv_reuse"],
                                     prompt=report["prompt_tokens"], tokens=report["completion_tokens"],
                                     open_us=opened - start, ready_us=ready - start, first_us=first - start,
                                     finish_us=done - start, backend_us=report["backend_first_token_us"]))
            if shared and root.report() is not None:
                raise ValueError("root acquired a turn")
        print(json.dumps(dict(model=name, sha256=model["sha256"], binary=binary, shared=shared,
                              setup_us=setup, rows=rows)), flush=True)


def summarize(records):
    groups = {}
    binary = records[0]["binary"] if records else ""
    if not re.fullmatch("[0-9a-f]{64}", binary):
        raise ValueError("missing library digest")
    for block, (name, shared, codes) in zip(records, schedule(), strict=True):
        if (block["model"] != name or block["shared"] is not shared or block["binary"] != binary
                or block["sha256"] != MODELS[name]["sha256"] or type(block["setup_us"]) is not int
                or (block["setup_us"] <= 0 if shared else block["setup_us"] != 0)):
            raise ValueError("wrong model, library, arm or setup")
        rows, setup = groups.setdefault((name, shared), ([], []))
        setup.append(block["setup_us"])
        for index, (row, code) in enumerate(zip(block["rows"], codes, strict=True), 1):
            if (row["request"] != (index if shared else 1) or row["code"] != code
                    or row["reuse"] != "Cold" or row["outcome"] not in ("Stop", "Length")
                    or row["prompt"] != {"qwen3-0.6b": 80, "llama-3.2-3b-instruct": 94}[name]
                    or not 1 <= row["tokens"] <= 16):
                raise ValueError("wrong session, prompt or completion")
            times = [row[k] for k in ("open_us", "ready_us", "first_us", "finish_us")]
            if (not all(type(t) is int and t > 0 for t in times + [row["backend_us"]])
                    or times != sorted(times) or row["backend_us"] > row["first_us"] - row["ready_us"]):
                raise ValueError("invalid clocks")
            rows.append(row)

    results = []
    for (name, shared), (rows, setup) in groups.items():
        latencies = {key: median(row[key] for row in rows)
                     for key in ("open_us", "ready_us", "backend_us", "first_us", "finish_us")}
        first = [r["first_us"] for r in rows]
        results.append(dict(model=name, shared=shared, setup_us=setup, count=len(rows),
                            correct=sum(map(passed, rows)), median=latencies,
                            first_range_us=[min(first), max(first)],
                            first_under_100ms=sum(t < 100_000 for t in first),
                            correct_under_100ms=sum(passed(row) and row["finish_us"] < 100_000 for row in rows),
                            mean_including_setup_us=(sum(setup) + sum(r["finish_us"] for r in rows)) / len(rows)))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.replay:
        for summary in summarize(read(args.replay)):
            print(json.dumps(summary))
    else:
        asyncio.run(asyncio.wait_for(measure(), 600))
