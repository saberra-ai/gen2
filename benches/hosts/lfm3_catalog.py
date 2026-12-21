"""Compare local and verified Gen2 registration on the same prechecked LFM3 file."""
import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

from hosts.classify import digest, now, timed_turn
from hosts.cold_launch import TARGETS, catalog, stats
from hosts.window_costs import read

MODEL = "lfm3-1.7b"
PROMPT = "Write 150 words about the history of the bicycle. Begin with the first bicycle."


async def launch(start, verified):
    from gen2 import Gen2
    library = os.environ["GEN2_LIBRARY"]
    ai = Gen2(library)
    config = dict(catalog([MODEL]), gpu_layers=25)
    if not verified:
        config["models"][0].pop("sha256")
    opening = now()
    with ai.open(config, context=4096, budget_mb=8192) as chat:
        opened = now()
        plan = chat.explain()
        planned = now()
        chat.load()
        loaded = now()
        first = None
        async for fragment in chat.stream(PROMPT, 64, greedy=True):
            if first is None and fragment.strip():
                first = now()
        done = now()
        report = chat.report()
        attempt, = chat.explain_analyze()["load"]["attempts"]
        candidate, = attempt["explanation"]["candidates"]
        assert plan["selected"] == MODEL and candidate["gpu_layers"] == 25
        assert candidate.get("verified_sha256") == (TARGETS[MODEL]["sha256"] if verified else None)
        assert first and report["completion_tokens"] == 64
        with chat.new_session() as warm:
            turn = await timed_turn(warm, PROMPT, 0, False, 64)
        assert turn["first_us"] and turn["output"] == 64
        print(json.dumps(dict(binary=digest(library), verified=verified, sha256=candidate.get("verified_sha256"),
            pid=os.getpid(), before_open_us=opening-start, open_us=opened-opening,
            plan_us=planned-opened, load_us=loaded-planned, first_us=first-start,
            finish_us=done-start, warm_first_us=turn["first_us"], warm_finish_us=turn["finish_us"])))


def replay(rows):
    if len(rows) != 10 or len({r["pid"] for r in rows}) != 10 or len({r["binary"] for r in rows}) != 1:
        raise ValueError("expected five pairs on one build")
    deltas = []
    for i in range(5):
        verified, local = rows[2*i:2*i+2][::1 if i % 2 == 0 else -1]
        if (not verified["verified"] or local["verified"] or local["sha256"] is not None
                or verified["sha256"] != TARGETS[MODEL]["sha256"]):
            raise ValueError("unexpected verification or order")
        for row in (verified, local):
            setup = sum(row[k] for k in ("before_open_us", "open_us", "plan_us", "load_us"))
            if not setup <= row["first_us"] <= row["finish_us"]:
                raise ValueError("inconsistent launch clock")
        deltas.append({k: verified[k]-local[k] for k in ("open_us", "first_us")})
    return {name: {k: stats([r[k] for r in group]) for k in ("open_us", "first_us")}
            for name, group in (("local", [r for r in rows if not r["verified"]]),
                                ("verified", [r for r in rows if r["verified"]]),
                                ("paired_difference", deltas))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--child", nargs=2, help=argparse.SUPPRESS)
    mode.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.child:
        name, start = args.child
        asyncio.run(launch(int(start), name == "verified"))
    elif args.replay:
        print(json.dumps(replay(read(args.replay)), indent=2))
    else:
        path = catalog([MODEL])["models"][0]["path"]
        if digest(path) != TARGETS[MODEL]["sha256"]:
            raise ValueError("wrong model")
        for i in range(5):
            for kind in ("verified", "local")[::1 if i % 2 == 0 else -1]:
                subprocess.run([sys.executable, "-B", "-m", "hosts.lfm3_catalog", "--child", kind, str(now())],
                               check=True, timeout=120)
        if digest(path) != TARGETS[MODEL]["sha256"]:
            raise ValueError("changed model")
