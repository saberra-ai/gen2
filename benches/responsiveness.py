"""Validate and summarize Gen2's cancellation, retained-history and pressure probes."""
import argparse
import json
from itertools import product
from math import ceil
from pathlib import Path
from statistics import mean, median_low


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def positive(value):
    return type(value) is int and value > 0


def p95(values):
    return sorted(values)[ceil(0.95 * len(values)) - 1]


def cancellation(rows, trials):
    result = {}
    remaining = iter(rows)
    require(len(rows) == 2 * (trials + 1), "expected both phases including warmups")
    for phase in ("prefill", "decode"):
        peaks, releases, terminals = {}, [], []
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
            for name, duration in row["peak_us"].items():
                require(type(duration) is int and duration >= 0, "invalid native clock")
                if i:
                    peaks[name] = max(peaks.get(name, 0), duration)
            if i:
                terminals.append(row["terminal_us"])
                releases.append(row["release_us"])
        result[phase] = dict(release_p95_us=p95(releases), terminal_p95_us=p95(terminals),
                             native_peaks_us=peaks)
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


def summarize(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    require(rows, "empty file")
    if path.name == "host-pressure.jsonl":
        return dict(file=path.name, metrics=pressure(rows))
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
