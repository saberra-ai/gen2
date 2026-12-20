"""Check paired writing trials on one live context and summarize caller times in microseconds."""
import argparse
import json
from pathlib import Path
from statistics import median

from resident_prefix import MODELS, RESULTS, check_controller, check_device, check_times
from responsiveness import adaptive_steps, positive, reply_deadlines, require

CASES = ("ordinary", "rebuild", "extend")
BOUNDARIES = {"qwen": (90, 155, 178, 190), "llama": (109, 173, 196, 204)}
ROLE_EXTRAS = (0, 0, 0, 0, 2, 1, 0, 0, 0, 0, 0, 2)


def check_update(prep, case, base, first, end):
    if case == "ordinary":
        require(prep is None, "unexpected background work")
        return base
    plan, stats = prep["plan"], prep["stats"]
    start = first if case == "extend" else base
    require(prep["base"] == base and prep["first"] == first
            and plan["status"] == "Eligible" and plan["available_bytes"] == 0
            and plan["parent_tokens"] == start and plan["rewind_tokens"] == first - start
            and plan["prefix_tokens"] == end, "wrong preparation boundary")
    require(positive(prep["first_us"]) and positive(prep["update_us"])
            and stats["max_step_us"] <= prep["update_us"], "invalid worker timing")
    batches, tail = divmod(end - start, 8)
    sizes = [8] * batches + ([tail] if tail else [])
    adaptive_steps(stats, len(sizes))
    require(stats["steps"] == len(sizes) and stats["batch_tokens"] == sizes[:8],
            "unexpected worker steps")
    return end


def verify(rows, name):
    require(len(rows) == len(CASES) * len(ROLE_EXTRAS), "incomplete rotation")
    profile = rows[0]["profile"]
    check_device(profile, MODELS[name])
    base, first, end, prompt = BOUNDARIES[name]
    last_id = 0
    for i, row in enumerate(rows):
        trial, position = divmod(i, len(CASES))
        case = CASES[(trial + position) % len(CASES)]
        require(row["case"] == case and row["trial"] == trial and row["profile"] == profile,
                "wrong order or mixed profile")
        reused = check_update(row["preparation"], case, base, first, end)
        report, stats = row["report"], row["prefill"]
        plan = report["plan"]
        memory = plan["load"]["snapshot"]["memory"]
        require(memory["concurrent_sessions"] == 1 and memory["context_tokens"] == 4096
                and plan["priority"] == "Foreground" and plan["max_tokens"] == 16
                and plan["active_messages"] == plan["session_revision"] == 2
                and plan["staged_messages"] == 1 and plan["grammar"] is False
                and report["request_id"] > last_id and report["prompt_tokens"] == prompt + ROLE_EXTRAS[trial]
                and report["kv_reuse"] == {"WarmAppend": reused}, "unexpected foreground session")
        last_id = report["request_id"]
        require(row["matches_ordinary"] is True and report["outcome"] == "Length"
                and report["first_reasoning_us"] is report["first_tool_call_us"] is None
                and report["completion_tokens"] == report["text_events"] == 16
                and row["decode"]["pulls"] == 17, "generation mismatch")
        check_times(row)
        adaptive_steps(stats, 0)
        check_controller(row["controller"], row["caller_release_us"], stats["steps"])
        unlisted = stats["steps"] - len(stats["batch_tokens"])
        remaining = report["prompt_tokens"] - reused - sum(stats["batch_tokens"])
        require(unlisted <= remaining <= unlisted * stats["max_adaptive_tokens"],
                "inconsistent foreground token count")


def summarize(rows):
    by_case = {case: [r for r in rows if r["case"] == case] for case in CASES}
    summary = {}
    for case, group in by_case.items():
        first = [r["caller_visible_us"] for r in group]
        done = [r["caller_complete_us"] for r in group]
        times = dict(first=median(first), finish=median(done),
                     deadlines=reply_deadlines(zip(first, done)),
                     after_first=median(t - f for t, f in zip(done, first)))
        if case != "ordinary":
            prep = [r["preparation"] for r in group]
            times.update(initial=median(p["first_us"] for p in prep),
                         update=median(p["update_us"] for p in prep),
                         serial_under_100_ms=sum(p["first_us"] + p["update_us"] + t < 100_000
                                                 for p, t in zip(prep, done)),
                         serial_first=median(p["first_us"] + p["update_us"] + f for p, f in zip(prep, first)))
        summary[case] = times
    saved = [r["preparation"]["update_us"] - e["preparation"]["update_us"]
             for r, e in zip(by_case["rebuild"], by_case["extend"])]
    return dict(summary, update_saved=median(saved), faster_updates=sum(t > 0 for t in saved))


def replay(directory):
    results = {}
    for name in MODELS:
        combined = []
        for launch in (1, 2):
            path = directory / f"{name}-{launch}.jsonl"
            rows = list(map(json.loads, path.read_text().splitlines()))
            verify(rows, name)
            combined.extend(rows)
        results[name] = summarize(combined)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=RESULTS / "growing")
    print(json.dumps(replay(parser.parse_args().directory), indent=2))
