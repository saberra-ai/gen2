"""Run or replay paired Gen2 history, draft or binary comparisons on a fixed text workload."""
import argparse
import hashlib
import json
import re
from functools import partial
from math import ceil, isfinite
from pathlib import Path
from statistics import median
import subprocess
from typing import NamedTuple

PAIRS = 6


class Schedule(NamedTuple):
    lengths: tuple[int, ...]
    trials: int

    def launches(self):
        for pair in range(PAIRS):
            step = 1 if pair % 2 == 0 else -1
            for tokens in self.lengths[::step]:
                yield pair, tokens, ["control", "candidate"][::step]


DEFAULT = Schedule((16, 64), 3)
TAIL = Schedule((64,), 10)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def launch(binary, model, draft, tokens, observed, *, scored_trials=DEFAULT.trials):
    args = [binary, model, draft or "-", str(scored_trials), str(tokens)]
    if observed:
        args.append("observe")
    result = subprocess.run(args, check=True, text=True, stdout=subprocess.PIPE)
    load, *trials = [json.loads(line.removeprefix("BENCH_JSON ")) for line in
                     result.stdout.splitlines() if line.startswith("BENCH_JSON ")]
    require(load["phase"] == "load" and load["model"] == str(model)
            and load["draft_model"] == str(draft or "-") and load["observed"] is observed,
            "unexpected load")
    for trial in trials:
        text = trial.pop("output_text")
        require(text.strip(), "empty reply")
        trial["sha256"] = hashlib.sha256(text.encode()).hexdigest()
        gaps = trial.pop("chunk_intervals_ms")
        require(gaps and all(g >= 0 for g in gaps), "missing delivery intervals")
        trial["events"] = len(gaps) + 1
        trial["gap_max_ms"] = max(gaps)
        trial["span_ms"] = sum(gaps)
    return dict(observed=observed, paired=draft is not None, trials=trials,
                **{k: load[k] for k in ("revision", "debug", "offload", "load_s")})


def history_enabled(info, side):
    return "control_binary" not in info and (info["draft"] is not None or side == "candidate")


def run(output, binary, model, draft, control_binary=None, *, tail=False):
    require(draft is None or control_binary is None, "cannot combine draft and control binary")
    info = dict(binary=digest(binary), target=digest(model), draft=digest(draft) if draft else None)
    if control_binary is not None:
        info["control_binary"] = digest(control_binary)
        require(info["control_binary"] != info["binary"], "identical binaries")
    schedule = TAIL if tail else DEFAULT
    start = partial(launch, scored_trials=schedule.trials) if tail else launch
    with output.open("x") as file:
        for pair, length, order in schedule.launches():
            print(pair, length, order, flush=True)
            arms = {}
            for side in order:
                executable = control_binary if control_binary and side == "control" else binary
                arms[side] = start(executable, model, draft if side == "candidate" else None,
                                   length, history_enabled(info, side))
            row = dict(**info, pair=pair, length=length, order=order, **arms)
            file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            file.flush()


def check_step(row, length, observed, paired):
    n = row["generated_tokens"]
    require(n == length and row["prompt_tokens"] > 0 and not row["thinking_requested"]
            and not row["thinking_actual"] and re.fullmatch("[a-f0-9]{64}", row["sha256"]),
            "unexpected workload")
    wall, first, span = row["wall_s"] * 1000, row["ttft_visible_ms"], row["span_ms"]
    require(0 < first < first + span <= wall + 1e-6 and isfinite(wall)
            and row["events"] == n and 0 < row["gap_max_ms"] <= span, "invalid clock")
    require(abs(row["decode_tps"] * span / 1000 - (n - 1)) < 1e-6
            and abs(row["end_to_end_tps"] * wall / 1000 - n) < 1e-6, "invalid throughput")
    counts = row["timings"]
    if not paired:
        require(counts == {"draft_n": 0, "draft_n_accepted": 0}, "unexpected speculation")
    if not observed:
        require(row.keys().isdisjoint({"one_shot", "prefill", "native", "decode", "yields", "kv_reuse", "outcome", "longest_text_gap_us"}),
                "unexpected history")
        return
    require(row["kv_reuse"] == "Cold" and row["outcome"] == "Length"
            and row["longest_text_gap_us"] is not None, "unexpected completion")
    waits = row["yields"]
    require(all(type(waits[k]) is int and waits[k] >= 0
                for k in ("consumer_us", "gpu_permit_us", "host_us", "other_turn_us")),
            "invalid scheduling waits")
    work = row["decode"]
    require(work["pulls"] >= row["events"] and 0 <= work["first_us"] <= work["max_us"]
            and 0 < work["max_us"] <= work["total_us"], "invalid pull clock")
    if "prefill" in row:
        prefill = row["prefill"]
        require(isinstance(prefill, dict) and "native" in row, "missing prompt batch counters")
        sizes = prefill.get("batch_tokens")
        steps = prefill.get("steps")
        require(type(steps) is int and 0 < steps == prefill.get("adaptive_steps")
                and steps == row["native"].get("prefill", {}).get("calls")
                and isinstance(sizes, list) and len(sizes) == min(steps, 8)
                and all(type(n) is int and 0 < n <= prefill["max_adaptive_tokens"] for n in sizes)
                and (steps > 8 or max(sizes) == prefill["max_adaptive_tokens"])
                and (sum(sizes) == row["prompt_tokens"] if steps <= 8 else sum(sizes) < row["prompt_tokens"]),
                "invalid prompt batch sizes")
    if "one_shot" in row:
        require(row["one_shot"] is True and "native" in row, "expected observed one-shot generation")
    if "native" in row:
        phases = row["native"]
        require(isinstance(phases, dict) and {"tokenization", "prefill", "sampling", "decode"} <= phases.keys(),
                "missing native phase")
        for clock in phases.values():
            require(isinstance(clock, dict) and all(type(clock.get(k)) is int for k in ("calls", "total_us", "max_us"))
                    and clock["calls"] > 0
                    and 0 <= clock["max_us"] <= clock["total_us"] <= clock["calls"] * clock["max_us"],
                    "invalid native clock")
        submitted = {phase: clock["submitted_tokens"] for phase, clock in phases.items()
                     if "submitted_tokens" in clock}
        if submitted:
            require(submitted.keys() == {"prefill", "decode"}
                    and all(type(count) is int and count > 0 for count in submitted.values())
                    and submitted["prefill"] == row["prompt_tokens"]
                    and submitted["decode"] == phases["decode"]["calls"] + work.get("draft", {}).get("verified", 0),
                    "invalid submitted token counts")
        require(phases["sampling"]["total_us"] + phases["decode"]["total_us"] <= work["total_us"],
                "native clocks exceed pull time")
        if not paired:
            advances = n - 1 if "one_shot" in row else n
            require(phases["decode"]["calls"] == advances and phases["sampling"]["calls"] == n,
                    "unexpected ordinary native activity")
    if not paired:
        require("draft" not in work, "unexpected blocks")
        return
    d = work.get("draft")
    require(d and d["blocks"] > 0 and d["proposed"] == counts["draft_n"]
            and d["accepted"] == counts["draft_n_accepted"]
            and 0 <= d["accepted"] <= d["verified"] <= d["proposed"]
            and d["verified"] > 0, "missing or inconsistent draft activity")
    block_us = d["proposal_us"] + d["verification_us"]
    require(d["proposal_us"] > 0 and d["verification_us"] > 0
            and 0 < d["max_block_us"] <= min(block_us, work["max_us"])
            and block_us <= work["total_us"], "invalid block clock")


def summarize(rows, *, tail=False):
    schedule = TAIL if tail else DEFAULT
    expected = list(schedule.launches())
    require(len(rows) == len(expected), "incomplete matrix")
    start = rows[0]
    provenance = {"binary", "target", "draft"}
    if "control_binary" in start:
        provenance.add("control_binary")
    keys = provenance | {"pair", "length", "order", "control", "candidate"}
    require(all(row.keys() == keys for row in rows), "unexpected row metadata")
    reference = start["control"]
    require(re.fullmatch("[a-f0-9]{40}", reference["revision"])
            and all(isinstance(start[k], str) and re.fullmatch("[a-f0-9]{64}", start[k])
                    for k in provenance if k != "draft" or start[k] is not None),
            "missing provenance")
    if "control_binary" in start:
        require(start["draft"] is None and start["control_binary"] != start["binary"],
                "invalid control binary")
    groups = {n: {"control": [], "candidate": []} for n in schedule.lengths}
    coverage = None
    for row, (pair, length, order) in zip(rows, expected):
        require((row["pair"], row["length"], row["order"]) == (pair, length, order),
                "wrong launch order")
        require(all(row[k] == start[k] for k in provenance), "mixed binaries or weights")
        for side in order:
            arm = row[side]
            paired = bool(start["draft"]) and side == "candidate"
            observed = history_enabled(start, side)
            require(arm["debug"] is False and arm["revision"] == reference["revision"]
                    and arm["offload"] == reference["offload"] and arm["observed"] is observed
                    and arm["paired"] is paired and arm["load_s"] > 0, "incompatible launch")
            require(len(arm["trials"]) == schedule.trials + 2, "missing trial")
            for index, sample in enumerate(arm["trials"]):
                phase = ["first_request", "warmup_short", "short"][min(2, index)]
                require(sample["trial"] == index - 2 and sample["phase"] == phase, "wrong trial")
                check_step(sample, length, observed, paired)
                if observed:
                    fields = sample.keys() & {"native", "prefill"}
                    if coverage is None:
                        coverage = fields
                    require(fields == coverage, "inconsistent native timing coverage")
                if index >= 2:
                    groups[length][side].append(sample)
        for a, b in zip(row["control"]["trials"], row["candidate"]["trials"]):
            require(a["sha256"] == b["sha256"] and a["prompt_tokens"] == b["prompt_tokens"],
                    f"different greedy replies or prompts for pair {pair}, {length} tokens, trial {a['trial']}, "
                    f"candidate batches {b.get('prefill', {}).get('batch_tokens', 'unrecorded')}")
    return {n: {k: metrics(v) for k, v in groups[n].items()} for n in schedule.lengths}


def metrics(samples):
    def spread(values):
        values = sorted(values)
        return dict(median=median(values), p95=values[ceil(len(values) * .95) - 1],
                    low=values[0], high=values[-1])

    results = dict(trials=len(samples), first_ms=spread(s["ttft_visible_ms"] for s in samples),
                   delivery_span_ms=spread(s["span_ms"] for s in samples),
                   delivery_tps=spread(s["decode_tps"] for s in samples),
                   total_ms=spread(1000 * s["wall_s"] for s in samples),
                   longest_gap_ms=spread(s["gap_max_ms"] for s in samples))
    if "decode" in samples[0]:
        results["turns_with_waits"] = sum(any(s["yields"].values()) for s in samples)
        results["pulls"] = spread(s["decode"]["pulls"] for s in samples)
        results["active_ms"] = spread(s["decode"]["total_us"] / 1000 for s in samples)
        results["active_percent"] = spread(s["decode"]["total_us"] / (s["wall_s"] * 10000)
                                            for s in samples)
        if "native" in samples[0]:
            results["sampling_percent_of_wall"] = spread(
                s["native"]["sampling"]["total_us"] / (s["wall_s"] * 10000) for s in samples)
            results["sampling_percent_of_pulls"] = spread(
                100 * s["native"]["sampling"]["total_us"] / s["decode"]["total_us"] for s in samples)
            results["native_ms"] = {
                phase: spread(s["native"][phase]["total_us"] / 1000 for s in samples)
                for phase in ("tokenization", "prefill", "sampling", "decode")
            }
        drafts = [s["decode"]["draft"] for s in samples if "draft" in s["decode"]]
        if drafts:
            results["draft"] = {k: sum(d[k] for d in drafts) for k in
                                ("blocks", "proposed", "verified", "accepted", "proposal_us", "verification_us")}
            results["draft"]["max_block_us"] = max(d["max_block_us"] for d in drafts)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="existing JSONL for replay or new JSONL with --run")
    parser.add_argument("--run", type=Path, help="path to the release dflash2_bench executable")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--tail", action="store_true",
                        help="run or replay 60 scored trials per arm at 64 tokens")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--draft", type=Path, help="compare both paths with history enabled")
    mode.add_argument("--control-binary", type=Path, help="compare against --run with history off")
    args = parser.parse_args()
    if bool(args.run) != bool(args.model) or ((args.draft or args.control_binary) and not args.run):
        parser.error("use --run and --model together, optionally with --draft or --control-binary")
    if args.run:
        run(args.file, args.run, args.model, args.draft, args.control_binary, tail=args.tail)
    rows = [json.loads(line) for line in args.file.read_text().splitlines()]
    print(json.dumps(summarize(rows, tail=args.tail)))


if __name__ == "__main__":
    main()
