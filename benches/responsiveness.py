"""Validate and summarize Gen2's cancellation, retained-history, pressure and fairness probes."""
import argparse
import json
import re
from itertools import product
from math import ceil
from pathlib import Path
from statistics import mean, median, median_low


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def positive(value):
    return type(value) is int and value > 0


def p95(values):
    return sorted(values)[ceil(0.95 * len(values)) - 1]


def cancel_calls(samples):
    if not any("cancel_call_us" in s for s in samples):
        return []
    calls = [s.get("cancel_call_us") for s in samples]
    require(all(type(t) is int and t >= 0 for t in calls), "missing or invalid cancel call")
    return calls


def cancellation(rows, trials):
    result = {}
    remaining = iter(rows)
    require(len(rows) == 2 * (trials + 1), "expected both phases including warmups")
    calls = iter(cancel_calls(rows))
    for phase in ("prefill", "decode"):
        peaks, releases, terminals, submissions = {}, [], [], []
        for i in range(trials + 1):
            row = next(remaining)
            require(row["phase"] == phase and row["trial"] == i, "phase or trial order")
            require(1 <= row["after"] <= 6 and 0 <= row["offset_us"] < 16000, "offset")
            require(row["waited_us"] >= row["offset_us"], "cancelled before requested offset")
            require(positive(row["steps"]), "no prefill step")
            if phase == "prefill":
                require(row["steps"] >= row["after"], "prefill cancelled too soon")
            require(phase in row["peak_us"], "missing native call")
            require(positive(row["terminal_us"]) and positive(row["release_us"]), "invalid clock")
            if (call := next(calls, None)) is not None:
                require(call <= row["terminal_us"], "cancel call exceeds finish")
                if i:
                    submissions.append(call)
            for name, duration in row["peak_us"].items():
                require(type(duration) is int and duration >= 0, "invalid native clock")
                if i:
                    peaks[name] = max(peaks.get(name, 0), duration)
            if i:
                terminals.append(row["terminal_us"])
                releases.append(row["release_us"])
        result[phase] = dict(release_p95_us=p95(releases), terminal_p95_us=p95(terminals),
                             native_peaks_us=peaks)
        if submissions:
            result[phase]["cancel_call_p95_us"] = p95(submissions)
    return result


def history(rows, trials):
    require(len(rows) == 4 * (trials + 1), "expected complete groups including warmup")
    visible = {key: [] for key in ("retained", "rebuilt", "contended")}
    requests = set()
    remaining = iter(rows)
    for trial in range(trials + 1):
        prompt_tokens = set()
        order = ["retained", "rebuilt"]
        if trial % 2:
            order.reverse()
        for case in [*order, "contended"]:
            row = next(remaining)
            require(row["case"] == case and row["trial"] == trial, "case or trial order")
            report = row["report"]
            rid = report["request_id"]
            require(positive(rid) and rid not in requests, "repeated report")
            requests.add(rid)
            require(report["outcome"] in ("Stop", "Length"), "incomplete output")
            require(report["first_reasoning_us"] is None and positive(report["text_events"]),
                    "unexpected reasoning or missing text")
            require(positive(report["first_visible_us"]) and
                    report["first_visible_us"] <= report["elapsed_us"], "report clock")
            require(positive(row["caller_visible_us"]), "caller clock")
            require(report["plan"]["load"]["snapshot"]["memory"]["context_tokens"] == 4096,
                    "unexpected context capacity")
            require(report["prompt_tokens"] > 2048, "missing conversation history")
            prompt_tokens.add(report["prompt_tokens"])
            reuse = report["kv_reuse"]
            if case == "rebuilt":
                require(reuse == "Cold", "unexpected reuse on rebuild")
            else:
                require(isinstance(reuse, dict) and 2016 <= reuse.get("WarmAppend", 0) <= 2048,
                        "missing retained prefix")
            if trial:
                visible[case].append(row["caller_visible_us"])
        receipt = next(remaining)
        require(len(prompt_tokens) == 1, "different rendered prompt counts")
        matches = receipt["matches"]
        require(receipt["trial"] == trial and isinstance(matches, list)
                and len(matches) == 2 and all(match is True for match in matches),
                "retained output differs from cold reference")
    return {name: dict(median_us=median_low(times), p95_us=p95(times))
            for name, times in visible.items()}


def pressure_steps(row, limited):
    stats = row["stats"]
    require(all(type(v) is int and v >= 0 for v in stats.values()), "invalid counter")
    steps = stats["steps"]
    require(steps == stats["adaptive_steps"] > 0 and stats["max_adaptive_tokens"] > 0,
            "missing adaptive batches")
    require(stats["limited_requests"] == stats["limited_steps"] == limited,
            "unverified batch count")
    maximum = stats["max_limited_tokens"]
    require((0 < maximum <= 8 if limited else maximum == 0)
            and maximum <= stats["max_adaptive_tokens"], "token ceiling")
    if steps == limited:
        require(maximum == stats["max_adaptive_tokens"], "unreported oversized batch")
    overruns = stats["over_target_steps"]
    require(0 < stats["max_step_us"] and overruns <= steps
            and (overruns > 0) == (stats["max_step_us"] > 16_000), "overrun clock")


def pressure(rows):
    """Two build profiles, two models, four ordered conversation pairs and one promotion."""
    require(len(rows) == 36, "incomplete pressure matrix")
    order = [(limit, warm) for limit in (False, True, True, False) for warm in (False, True)]
    result = {}
    launches = product(("debug", "release"), ("qwen", "llama"))
    for index, (build, model) in enumerate(launches):
        group = rows[index * 9:(index + 1) * 9]
        require(all(r["build"] == build and r["model"] == model for r in group),
                "mixed builds or models")
        for row, (limit, warm) in zip(group, order):
            require(row.get("limited") is limit and row.get("warm") is warm, "prompt order")
            require(positive(row["first_visible_us"]) and positive(row["elapsed_us"])
                    and row["first_visible_us"] <= row["elapsed_us"], "visible clock")
            pressure_steps(row, row["stats"]["steps"] if limit else 0)
        promotion = group[-1]
        paused = promotion["paused_at"]
        steps = promotion["stats"]["steps"]
        require(positive(paused) and paused < steps and "MTL" in promotion["offload"],
                "missing paused Metal prompt")
        pressure_steps(promotion, steps - paused)
        metrics = {"promotion": promotion}
        result.setdefault(build, {})[model] = metrics
        for limit, label in [(False, "normal"), (True, "limited")]:
            turns = [r for r in group[:-1] if r["limited"] == limit]
            stats = [r["stats"] for r in turns]
            metrics[label] = dict(
                steps=sum(s["steps"] for s in stats),
                over_target_steps=sum(s["over_target_steps"] for s in stats),
                max_step_us=max(s["max_step_us"] for s in stats),
                new_mean_us=mean(r["first_visible_us"] for r in turns if not r["warm"]),
                append_mean_us=mean(r["first_visible_us"] for r in turns if r["warm"]),
            )
    return result


def fairness_turn(turn, peer, wait_kind):
    clock = turn["controller"]
    batches = turn["prefill"]
    require(clock["cooperative_steps"] == batches["steps"] > 0
            and 0 <= batches["steps"] - batches["adaptive_steps"] <= int(peer),
            "unverified prefill steps")
    require(0 <= turn["queue_us"] <= clock["started_us"] < clock["slot_released_us"]
            and positive(clock["cooperative_prefill_us"]), "missing dispatch or release")
    if peer:
        require(turn["outcome"] == "Cancelled" and turn["first_visible_us"] is None
                and clock["cancel_to_release_us"] is not None
                and 0 <= clock["cancel_to_release_us"] <= clock["slot_released_us"]
                and positive(turn["yields"][wait_kind]), "peer cancellation")
    else:
        require(turn["outcome"] in ("Stop", "Length") and turn["kv_reuse"] == "Cold"
                and positive(turn["completion_tokens"]) and turn["prompt_tokens"] >= 512
                and 0 < turn["first_visible_us"] <= turn["elapsed_us"], "foreground result")
    return batches["adaptive_steps"]


def fairness(rows):
    pins = json.loads((Path(__file__).parent / "fixtures/embedded/models.json").read_text())
    first = rows[0]
    require(first["model"] in pins and first["sha256"] == pins[first["model"]]["sha256"]
            and bool(first["native"]) and bool(first["offload"]), "model provenance")
    measured = {"idle": [], "loaded": []}
    device = "peer_model" in first
    wait_kind = "gpu_permit_us" if device else "other_turn_us"
    peer_count = 1 if device else 2
    progress = [[] for _ in range(peer_count)]
    if device:
        other = first["peer_model"]
        require(other["model"] in pins and other["sha256"] == pins[other["model"]]["sha256"]
                and other["sha256"] != first["sha256"] and other["context"] == 8192
                and all(re.match(r"Some\(GpuOffload \{ layers: [1-9]\d*,", m["offload"])
                        for m in (first, other)),
                "peer model provenance")
    previous_grants, previous_wait = 0, 0
    waits = []
    previous_id = -1
    for trial, row in enumerate(rows):
        require(row["trial"] == trial and row["warmup"] is (trial == 0)
                and row["loaded_first"] is (trial % 2 == 0), "order")
        require(all(row[k] == first[k] for k in ("model", "sha256", "native", "offload", "debug"))
                and (row["context"], row["slots"], row["foreground_words"], row["background_words"])
                == (2048, 3, 512, 7000 if device else 1300), "mixed profiles")
        require(row.get("peer_model") == first.get("peer_model")
                and ("permit" in row) == device, "mixed device profiles")
        if device:
            permit = row["permit"]
            require(previous_grants < permit["contended_grants"] <= permit["grants"]
                    and positive(permit["peak_waiters"]) and previous_wait < permit["wait_us"],
                    "missing permit contention")
            previous_grants, previous_wait = permit["contended_grants"], permit["wait_us"]
        idle, busy = row["idle"], row["loaded"]
        require(row["output_match"] is True and not idle["peers"] and len(busy["peers"]) == peer_count,
                "missing peer or changed reply")
        control, foreground = idle["foreground"], busy["foreground"]
        require(all(control[k] == foreground[k] for k in ("prompt_tokens", "completion_tokens", "outcome")),
                "different foreground work")
        require(control["yields"][wait_kind] == 0
                and positive(foreground["yields"][wait_kind]), "contention")
        ids = [peer["final"]["id"] for peer in busy["peers"]]
        require(previous_id < min(ids[0], control["id"]), "reused request")
        previous_id = max(foreground["id"], control["id"])
        require(all(a < b for a, b in zip(ids, ids[1:] + [foreground["id"]]))
                and (foreground["id"] < control["id"] if row["loaded_first"] else control["id"] < ids[0]),
                "submission order")
        for case, sample in (("idle", idle), ("loaded", busy)):
            steps = fairness_turn(sample["foreground"], False, wait_kind)
            visible = sample["caller_visible_us"]
            require(sample["foreground"]["first_visible_us"] <= visible <= sample["caller_terminal_us"]
                    and sample["foreground"]["elapsed_us"] <= sample["caller_terminal_us"], "caller clock")
            if trial:
                measured[case].append(visible)
            for i, peer in enumerate(sample["peers"]):
                completed = fairness_turn(peer["final"], True, wait_kind)
                require(peer["submission_index"] == i
                        and 0 < peer["prior_steps"] <= peer["after_first_fg_steps"]
                        < peer["observed_steps"] <= peer["steps_at_fg_terminal"] <= completed,
                        "peer progress")
                require(0 < peer["baseline_us"] <= peer["observed_us"] <= visible
                        and 0 < peer["fg_steps_at_observation"] < steps, "unproven overlap")
                if trial:
                    progress[i].append(peer["observed_us"])
        if trial:
            waits.append(foreground["yields"][wait_kind])
    idle_us, loaded_us = (p95(times) for times in measured.values())
    result = dict(idle_p95_us=idle_us, loaded_p95_us=loaded_us, ratio=loaded_us / idle_us,
                  peer_progress_p95_us=list(map(p95, progress)), peer_progress_max_us=list(map(max, progress)))
    if device:
        peers = [r["loaded"]["peers"][0] for r in rows[1:]]
        steps = [p["steps_at_fg_terminal"] - p["after_first_fg_steps"] for p in peers]
        releases = [p["final"]["controller"]["cancel_to_release_us"] for p in peers]
        if calls := cancel_calls([r["loaded"] for r in rows]):
            result["cancel_call_p95_us"] = p95(calls[1:])
        result.update(gpu_permit_p95_us=p95(waits), peer_min_steps=min(steps),
                      peer_median_steps=median(steps),
                      peer_steps_after_terminal_sample=sum(
                          p["final"]["controller"]["cooperative_steps"] - p["steps_at_fg_terminal"]
                          for p in peers),
                      peer_cancel_at_least_20ms=sum(t >= 20_000 for t in releases),
                      peer_cancel_p95_us=p95(releases))
    else:
        result["other_turn_p95_us"] = p95(waits)
    return result


def summarize(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    require(rows, "empty file")
    if path.name == "host-pressure.jsonl":
        return dict(file=path.name, metrics=pressure(rows))
    if "loaded_first" in rows[0]:
        require(len(rows) >= 21, "need at least 20 measured pairs")
        return dict(file=path.name, trials=len(rows) - 1, metrics=fairness(rows))
    cancel = "phase" in rows[0]
    trials = len(rows) // (2 if cancel else 4) - 1
    require(trials >= 20, "need at least 20 measured trials")
    metrics = (cancellation if cancel else history)(rows, trials)
    return dict(file=path.name, trials=trials, metrics=metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", type=Path)
    for path in parser.parse_args().records:
        print(json.dumps(summarize(path)))
