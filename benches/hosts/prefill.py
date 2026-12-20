"""Compare time to text and cancellation on independent Python sessions."""
import argparse
import json
import os
import re
import time
from pathlib import Path
from random import Random
from statistics import median

from hosts.classify import MODELS, digest, now
from hosts.review_windows import NEW
from hosts.window_costs import entry, extraction_prompt, passed, read


POLICIES = {"responsive": "Responsive", "first_text": "FirstText", "interruptible": "Interruptible"}
LONG = "Keep reading until the end. " + "The blue train arrived early. " * 180


def schedule():
    order = list(POLICIES)
    for name in MODELS:
        for turn in range(len(order)):
            for policy in order[turn:] + order[:turn]:
                yield name, turn, policy


def cases(turn):
    rng = Random(9824 + turn)
    yield "startup", NEW[0], None
    for index in range(len(NEW)):
        code = NEW[(index + turn) % len(NEW)]
        yield "reply", code, None
        yield "cancel", code, rng.randrange(35_000, 125_000)


def run(root, kind, code, delay):
    prompt = extraction_prompt(code)
    if delay is not None:
        prompt = LONG + prompt
    with root.new_session() as chat:
        start = now()
        chat.start(prompt, 16, greedy=True)
        cancel = first = None
        if delay is not None:
            time.sleep(delay / 1e6)
            cancel = now()
            if not chat.cancel():
                raise ValueError("no active worker")
        reply = ""
        while True:
            event = chat.poll()
            if event is None:
                if now() - start > 60_000_000:
                    raise TimeoutError("turn did not drain")
                time.sleep(0.001)
            elif "finish" in event:
                break
            else:
                reply += event["text"]
                if first is None and event["text"].strip():
                    first = now() - start
        finish = now()
        while (analysis := chat.explain_analyze())["controller"]["slot_released_us"] is None:
            if now() - finish > 10_000_000:
                raise TimeoutError("controller did not release")
            time.sleep(0.001)
        report = analysis["report"]
        native = analysis["native"]
        if report != chat.report() or analysis["load"]["id"] != root.load_report()["id"]:
            raise ValueError("wrong receipt")
        return dict(kind=kind, code=code, delay_us=delay, reply=reply, request=report["request_id"],
                    outcome=report["outcome"], prompt=report["prompt_tokens"], tokens=report["completion_tokens"],
                    first_us=first, finish_us=finish - start, cancel_us=None if cancel is None else cancel - start,
                    controller=analysis["controller"], policy=analysis["schedule"]["prefill_policy"],
                    context_us=native["context_create"]["total_us"], reuse=report.get("kv_reuse"),
                    submitted=native.get("prefill", {}).get("submitted_tokens", 0),
                    stats=analysis["prefill"])


def measure(reverse):
    from gen2 import Gen2

    library = os.environ["GEN2_LIBRARY"]
    binary = digest(library)
    ai = Gen2(library)
    blocks = list(schedule())
    for name, turn, policy in (reversed(blocks) if reverse else blocks):
        model = entry(name)
        start = now()
        with ai.open(dict(models=[model], prefill_policy=policy)) as root:
            root.load()
            setup = now() - start
            candidate, = root.load_report()["attempts"][0]["explanation"]["candidates"]
            if candidate["id"] != name or candidate["verified_sha256"] != model["sha256"]:
                raise ValueError("wrong model")
            rows = [run(root, *case) for case in cases(turn)]
        print(json.dumps(dict(model=name, sha256=model["sha256"], binary=binary, turn=turn,
                              policy=policy, setup_us=setup, rows=rows)), flush=True)


def check_turn(row, name, policy, index, case):
    kind, code, delay = case
    controller = row["controller"]
    stats = row["stats"]
    if ((row["kind"], row["code"], row["delay_us"]) != case or row["request"] != index
            or row["policy"] != POLICIES[policy] or not isinstance(row["reply"], str)):
        raise ValueError("changed request or dispatch")
    if (not all(type(t) is int and t > 0 for t in
                (row["finish_us"], row["context_us"], controller["slot_released_us"]))
            or row["context_us"] > controller["slot_released_us"]
            or type(row["submitted"]) is not int or row["submitted"] < 0):
        raise ValueError("invalid native timing or token count")
    if stats:
        batches = stats.get("batch_tokens", [])
        if (stats["steps"] != controller["cooperative_steps"]
                or len(batches) != min(8, stats["adaptive_steps"])
                or max(batches, default=0) > stats["max_adaptive_tokens"]
                or sum(batches) > row["submitted"]
                or (policy == "interruptible" and stats["max_adaptive_tokens"] > 4)):
            raise ValueError("inconsistent batch observations")
    release = controller["cancel_to_release_us"]
    if kind == "cancel":
        if (row["outcome"] != "Cancelled" or row["first_us"] is not None or row["reply"]
                or type(row["cancel_us"]) is not int or not delay <= row["cancel_us"] <= row["finish_us"]
                or type(release) is not int or not 0 <= release <= controller["slot_released_us"]):
            raise ValueError("cancellation lacks a release measurement")
    else:
        tokens = {"qwen3-0.6b": 80, "llama-3.2-3b-instruct": 94}[name]
        if (row["outcome"] not in ("Stop", "Length") or row["reuse"] != "Cold"
                or row["submitted"] != tokens or row["prompt"] != tokens or not 1 <= row["tokens"] <= 16
                or row["cancel_us"] is not None or release is not None
                or type(row["first_us"]) is not int or not 0 < row["first_us"] <= row["finish_us"]
                or not stats or not stats["adaptive_steps"]):
            raise ValueError("incomplete fresh prompt")


def summarize(forward, reverse):
    blocks = list(schedule())
    groups = {}
    binary = forward[0]["binary"] if forward else ""
    if not re.fullmatch("[0-9a-f]{64}", binary):
        raise ValueError("missing native library digest")
    for run, expected in ((forward, blocks), (reverse, reversed(blocks))):
        for block, (name, turn, policy) in zip(run, expected, strict=True):
            if (block["model"] != name or block["turn"] != turn or block["policy"] != policy
                    or block["sha256"] != MODELS[name]["sha256"] or block["binary"] != binary
                    or type(block["setup_us"]) is not int or block["setup_us"] <= 0):
                raise ValueError("changed order, setup or binary")
            group = groups.setdefault((name, policy), {"startup": [], "reply": [], "cancel": []})
            for index, (row, case) in enumerate(zip(block["rows"], cases(turn), strict=True), 1):
                check_turn(row, name, policy, index, case)
                group[row["kind"]].append(row)

    results = []
    for (name, policy), group in groups.items():
        rows = group["reply"]
        releases = [r["controller"]["cancel_to_release_us"] for r in group["cancel"]]
        results.append(dict(model=name, policy=policy, replies=len(rows), correct=sum(map(passed, rows)),
                            first_us=median(r["first_us"] for r in rows),
                            finish_us=median(r["finish_us"] for r in rows),
                            correct_under_100ms=sum(passed(r) and r["finish_us"] < 100_000 for r in rows),
                            max_batch=max(r["stats"]["max_adaptive_tokens"] for r in rows),
                            cancels=len(releases), under_20ms=sum(t < 20_000 for t in releases),
                            before_prefill=sum(not r["submitted"] for r in group["cancel"]),
                            release_us=median(releases), worst_us=max(releases),
                            initial_context_us=[r["context_us"] for r in group["startup"]]))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reverse", action="store_true")
    mode.add_argument("--replay", type=Path, nargs=2, metavar=("FORWARD", "REVERSE"))
    args = parser.parse_args()
    if args.replay:
        for result in summarize(*map(read, args.replay)):
            print(json.dumps(result))
    else:
        measure(args.reverse)
