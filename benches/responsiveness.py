"""Validate and summarize Gen2's cancellation, retained-history, pressure and fairness probes."""
import argparse
import hashlib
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


def metal(offload):
    return re.match(r'GpuOffload \{ layers: [1-9]\d*,.*backend: Some\("MTL"\)', offload)


CPU_OFFLOAD = "GpuOffload { layers: 0, total: 29, backend: None, device: None }"


def cancellation(rows, trials):
    result = {}
    remaining = iter(rows)
    require(len(rows) == 2 * (trials + 1), "expected both phases including warmups")
    policy = rows[0].get("policy")
    require(policy in (None, "Responsive", "FirstText", "Interruptible") and all(r.get("policy") == policy for r in rows),
            "mixed cancellation policies")
    calls = iter(cancel_calls(rows))
    for phase in ("prefill", "decode"):
        peaks, releases, terminals, submissions = {}, [], [], []
        for i in range(trials + 1):
            row = next(remaining)
            require(row["phase"] == phase and row["trial"] == i, "phase or trial order")
            require(1 <= row["after"] <= 6 and 0 <= row["offset_us"] < 16000, "offset")
            require(row["waited_us"] >= row["offset_us"], "cancelled before requested offset")
            require(positive(row["steps"]), "no prefill step")
            if policy is not None:
                stats = row.get("prefill", {})
                require(stats.get("steps") == row["steps"] and stats.get("limited_requests") == (row["steps"] if policy == "Interruptible" else 0)
                        and stats.get("first_text_requests") == (row["steps"] if policy == "FirstText" else 0),
                        "missing live cancellation policy")
                if policy == "Interruptible":
                    require(0 < stats["adaptive_steps"] == stats["limited_steps"] <= row["steps"]
                            and 0 < stats["max_adaptive_tokens"] == stats["max_limited_tokens"] <= 4,
                            "unbounded interruptible cancellation")
                if policy == "FirstText":
                    cpu = row["offload"] == f"Some({CPU_OFFLOAD})"
                    if cpu:
                        require(stats.get("measured_on_cpu") is True
                                and stats.get("measured_steps") == stats["adaptive_steps"],
                                "missing CPU first text measurement")
                    else:
                        require("measured_on_cpu" not in stats and metal(row["offload"].removeprefix("Some(")),
                                "expected Metal first text batch")
                    require(row["offload"] == rows[0]["offload"]
                            and 0 < stats["adaptive_steps"] <= row["steps"]
                            and 0 < stats["max_adaptive_tokens"] <= 64
                            and (phase == "decode" or stats["max_adaptive_tokens"] == 64),
                            f"missing {'CPU' if cpu else 'Metal'} first text batch")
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
                             release_max_us=max(releases), terminal_max_us=max(terminals),
                             native_peaks_us=peaks)
        if submissions:
            result[phase]["cancel_call_p95_us"] = p95(submissions)
    return result


def cpu_polling(rows):
    require(len(rows) == 62, "expected one warmup and 30 pairs")
    for trial in range(31):
        a, b = rows[trial * 2:trial * 2 + 2]
        for index, row in enumerate((a, b)):
            require(row["trial"] == trial and row["poll"] is bool((trial + index) % 2),
                    "missing or reordered CPU calls")
            require(row["prompt"] == rows[0]["prompt"] and positive(row["prompt"])
                    and positive(row["prefill_us"]) and positive(row["decode_us"]), "invalid CPU work")
            require(len(row["output"]) == 9 and all(type(t) is int and t >= 0 for t in row["output"]),
                    "invalid greedy sequence")
        require(a["output"] == b["output"], "polling changed greedy output")
    result = {}
    for key in ("prefill_us", "decode_us"):
        ordinary = [r[key] for r in rows[2:] if not r["poll"]]
        polling = [r[key] for r in rows[2:] if r["poll"]]
        changes = [100 * (b / a - 1) for a, b in zip(ordinary, polling)]
        result[key] = dict(ordinary=median(ordinary), polling=median(polling),
                           paired_pct=median(changes), min_pct=min(changes), max_pct=max(changes))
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
    summary = {name: dict(median_us=median_low(times), p95_us=p95(times))
               for name, times in visible.items()}
    if any(row.get("profile") is not None for row in rows[3::4]):
        require(isinstance(rows[3].get("profile"), dict), "missing history profile")
        profiled_history(rows, rows[3]["profile"], summary)
    return summary


def history_profile(profile):
    pins = json.loads((Path(__file__).parent / "fixtures/embedded/models.json").read_text())
    require(profile["attention"] in ("auto", "disabled") and profile["history"] == 2048
            and profile["addition"] == 32, "wrong attention or history shape")
    require(profile["sha256"] == pins[profile["model"]]["sha256"]
            and profile["offload"]["backend"] == "MTL" and positive(profile["offload"]["layers"])
            and re.fullmatch("[0-9a-f]{40}", profile["native"]) and profile["debug"] is False,
            "expected pinned release Metal history")


def retained_stops(rows):
    trials = len(rows) // 4 - 1
    require(trials >= 30 and len(rows) == 4 * (trials + 1), "incomplete stop groups")
    profile, seed = rows[0]["profile"], rows[0]["seed"]
    history_profile(profile)
    require(profile["attention"] == "auto" and profile["offload"]["device"] == "Apple M4 Pro"
            and profile["offload"]["layers"] == profile["offload"]["total"] == 29,
            "unexpected warm stop device")
    model = profile["model"]
    require(model in ("qwen3-0.6b", "llama-3.2-3b-instruct"), "unexpected model")
    retained, window = (2043, 16000) if model == "qwen3-0.6b" else (2048, 64000)
    require(type(seed) is int and 0 <= seed < 2**32, "invalid stop seed")
    graph = any(row.get("policy") == "GraphCheckpoints" for row in rows)
    policies = ("Responsive", "GraphCheckpoints" if graph else "Interruptible")
    rng, previous = seed, 0
    for trial in range(trials + 1):
        rng = (1664525 * rng + 1013904223) % 2**32
        order = policies if trial % 2 == seed % 2 else policies[::-1]
        for i, policy in enumerate(order * 2):
            row = rows[4 * trial + i]
            require(row["trial"] == trial and row["profile"] == profile and row["seed"] == seed
                    and positive(row["request"]) and previous < row["request"], "mixed trial order")
            previous = row["request"]
            if graph:
                require(row.get("policy") == policy and row["prefill"].get("fallback") is None,
                        "graph policy changed or fell back")
            boundary = row["boundary"]
            require(boundary["input"] == dict(prompt_tokens=2090, retained_tokens=retained,
                    max_tokens=4, prefill_policy=policy), "wrong retained boundary")
            ctrl = row["controller"]
            require(0 <= ctrl["started_us"] <= boundary["observed_us"] < ctrl["slot_released_us"]
                    and positive(row["caller_complete_us"]), "invalid dispatch clock")
            _check_stop_work(row, 2090 - retained, policy == "Interruptible")
            stop = row["stop"]
            cancelled = row["outcome"] == "Cancelled"
            require((stop is not None) == (i >= 2), "missing paired stop")
            if stop is not None:
                require(stop["delay_us"] == rng % window <= stop["wait_us"]
                        and boundary["observed_us"] + stop["wait_us"] <= stop["sent_us"]
                        and 0 <= stop["call_us"] <= stop["terminal_us"]
                        and abs(stop["sent_us"] + stop["terminal_us"] - row["caller_complete_us"]) <= 1
                        and 0 <= stop["steps_after_call"] <= ctrl["cooperative_steps"]
                        and row["caller_visible_us"] is None, "incorrect stop timing")
            if cancelled:
                release = ctrl["cancel_to_release_us"]
                require(stop is not None and positive(release)
                        and boundary["observed_us"] + stop["wait_us"] - 1
                        <= ctrl["slot_released_us"] - release <= stop["sent_us"] + stop["call_us"] + 1
                        and row["visible_us"] is None and row["text"] == "", "invalid cancellation")
                if row["reuse"] is not None:
                    require(row["reuse"] == {"WarmAppend": retained}, "incorrect interrupted reuse")
            else:
                require(row["outcome"] == "Stop" and row["text"] == rows[0]["text"]
                        and row["text"].strip().lower() == "apple"
                        and row["reuse"] == {"WarmAppend": retained}
                        and positive(row["visible_us"]), "wrong completed reply")
                if stop is None:
                    require(ctrl["cancel_to_release_us"] is None
                            and row["visible_us"] <= row["caller_visible_us"] <= row["caller_complete_us"],
                            "invalid caller timing")
            check = row["recovery"]
            if cancelled and trial % 10 == 0:
                require(check and check["after"] == check["control"]
                        and check["after"]["reuse"] == "Cold" and check["after"]["text"]
                        and check["after"]["outcome"] in ("Stop", "Length")
                        and positive(check["after"]["tokens"]) and check["after"]["prompt"] >= 2090,
                        "missing or mismatched cold recovery")
            else:
                require(check is None, "unexpected recovery")
    return {p: _stop_times([r for r in rows[4:] if r["boundary"]["input"]["prefill_policy"] == p])
            for p in policies}


def _check_stop_work(row, remaining, limited):
    stats, native = row["prefill"], row["native"]
    steps, done = stats["steps"], stats["adaptive_steps"]
    batches = ([4] * (remaining // 4) + [remaining % 4]) if limited else [remaining]
    calls = native.get("prefill", {}).get("calls", 0)
    wait = native.get("prefill_wait", {}).get("calls", 0)
    for op in native.values():
        require(positive(op["calls"]) and 0 <= op["max_us"] <= op["total_us"] <= op["calls"] * op["max_us"],
                "inconsistent native timing")
    require(row["limit"] == (4 if limited else None)
            and row["controller"]["cooperative_steps"] == steps
            and 0 <= done <= calls <= steps <= len(batches) and steps - done <= 1
            and stats["limited_requests"] == (steps if limited else 0)
            and stats["limited_steps"] == (done if limited else 0)
            and stats["first_text_requests"] == stats["measured_steps"] == 0
            and stats.get("batch_tokens", []) == batches[:min(8, done)]
            and stats["max_adaptive_tokens"] == max(batches[:done], default=0)
            and stats["max_limited_tokens"] == (4 if limited and done else 0), "wrong live batch limit")
    require("restore" not in native and "context_create" not in native
            and native.get("prefill", {}).get("submitted_tokens", 0) == sum(batches[:calls])
            and (min(len(batches), done + 1) <= wait <= min(len(batches), calls + 1)
                 if limited and steps else wait == 0), "unexpected native prompt work")
    if row["outcome"] == "Stop":
        require(done == len(batches) and "sampling" in native and native["decode"]["submitted_tokens"] == 1,
                "unfinished prompt on completed reply")


def _stop_times(rows):
    done = [row for row in rows if row["stop"] is None]
    stops = [row for row in rows if row["outcome"] == "Cancelled"]
    release = [r["controller"]["cancel_to_release_us"] for r in stops]
    submitted = [r["controller"]["cancel_to_release_us"] for r in stops if "prefill" in r["native"]]
    require(submitted, "no acknowledged cancellations after prompt submission")
    return dict(completed=len(done), cancelled=len(stops), races=len(rows) - len(done) - len(stops),
                first_median_us=median(r["caller_visible_us"] for r in done),
                first_p95_us=p95([r["caller_visible_us"] for r in done]),
                complete_p95_us=p95([r["caller_complete_us"] for r in done]),
                call_p95_us=p95([r["stop"]["call_us"] for r in stops]),
                terminal_p95_us=p95([r["stop"]["terminal_us"] for r in stops]),
                release_p95_us=p95(release), release_max_us=max(release),
                below_20_ms=sum(t < 20000 for t in release),
                before_submission=len(stops) - len(submitted), submitted_p95_us=p95(submitted),
                longest_native_us=max(v["max_us"] for r in stops for v in r["native"].values()),
                recovery_checks=sum(r["recovery"] is not None for r in stops))


def profiled_history(rows, profile, summary):
    """Verify the pinned 2K + 32 fixture and the caller's complete turn clock."""
    history_profile(profile)
    split = any("first_sample" in r.get("decode", {}) for r in rows)
    for i, row in enumerate(rows):
        if i % 4 == 3:
            require(row.get("profile") == profile, "mixed history profiles")
            continue
        r, steps, controller = row["report"], row["prefill"], row["controller"]
        require(r["prompt_tokens"] == 2090 and r["plan"]["max_tokens"] == 4
                and r["plan"]["load"]["snapshot"]["memory"]["concurrent_sessions"] == 3
                and r["plan"]["active_messages"] == 2 and r["plan"]["staged_messages"] == 1,
                "unexpected templated history")
        require(type(row["correct"]) is bool and positive(r["completion_tokens"])
                and r["completion_tokens"] <= 4, "missing answer check")
        require(positive(controller["slot_released_us"]) and positive(r["backend_first_token_us"])
                and r["first_visible_us"] <= row["caller_visible_us"] <= row["caller_complete_us"]
                <= row["caller_release_us"] and r["elapsed_us"] <= row["caller_complete_us"],
                "history clock")
        pull = row["decode"]
        require(positive(pull["pulls"]) and positive(pull["first_us"])
                and pull["first_us"] <= pull["max_us"] <= pull["total_us"] <= row["caller_complete_us"]
                and pull["first_us"] <= r["backend_first_token_us"], "invalid backend pull")
        if split:
            first = pull.get("first_sample")
            require(isinstance(first, dict) and positive(first.get("sample_us"))
                    and positive(first.get("advance_us"))
                    and first["sample_us"] + first["advance_us"] <= pull["first_us"]
                    and r["completion_tokens"] == 1 and pull["pulls"] == 2,
                    "invalid first sample timing or changed one-token fixture")
        adaptive_steps(steps, 0)
        require(steps["steps"] == controller["cooperative_steps"]
                and steps["first_text_requests"] == steps["measured_steps"] == 0,
                "unexpected history scheduling")
        if row["case"] != "rebuilt":
            tokens = r["prompt_tokens"] - r["kv_reuse"]["WarmAppend"]
            require(steps["steps"] == 1 and steps["max_adaptive_tokens"] == tokens,
                    "wrong retained work")
    for case, metrics in summary.items():
        samples = [s for s in rows if s.get("case") == case and s["trial"] > 0]
        metrics.update(history_details(samples, split))


def history_details(samples, split):
    metrics = dict(
        complete_p95_us=p95([s["caller_complete_us"] for s in samples]),
        released_p95_us=p95([s["caller_release_us"] for s in samples]),
        backend_first_p95_us=p95([s["report"]["backend_first_token_us"] for s in samples]),
        first_pull_p95_us=p95([s["decode"]["first_us"] for s in samples]),
        median_pull_share=median(s["decode"]["first_us"] / s["caller_visible_us"] for s in samples),
        under_100ms=sum(s["caller_visible_us"] < 100_000 for s in samples),
        correct=sum(s["correct"] and s["report"]["outcome"] == "Stop" for s in samples),
    )
    if split:
        work = [s["decode"]["first_sample"] for s in samples]
        # Subtract per observation. Quantiles of separate intervals need not coincide.
        without_advance = [s["caller_visible_us"] - w["advance_us"]
                           for s, w in zip(samples, work)]
        metrics.update(
            median_sample_share=median(w["sample_us"] / s["caller_visible_us"]
                                       for s, w in zip(samples, work)),
            sample_p50_us=median(w["sample_us"] for w in work),
            sample_p95_us=p95([w["sample_us"] for w in work]),
            advance_p50_us=median(w["advance_us"] for w in work),
            advance_p95_us=p95([w["advance_us"] for w in work]),
            modeled_without_advance_p95_us=p95(without_advance),
            modeled_without_advance_under_100ms=sum(t < 100_000 for t in without_advance),
        )
    return metrics


def history_series(paths):
    """Pool validated launches of one model, retaining every non-warmup group."""
    require(len(paths) >= 3, "need at least three warm probe launches")
    runs, seen = [], set()
    groups = {key: [] for key in ("retained", "rebuilt", "contended")}
    profile = None
    for path in paths:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        trials = len(rows) // 4 - 1
        require(trials >= 20 and trials % 2 == 0, "need balanced trial order in each launch")
        metrics = history(rows, trials)
        require("sample_p95_us" in metrics["retained"], "missing first sample evidence")
        if profile is None:
            profile = rows[3]["profile"]
        require(rows[3]["profile"] == profile, "mixed profiles across launches")
        runs.append(dict(file=path.name, trials=trials, metrics=metrics))
        for first in range(4, len(rows), 4):
            group = {r["case"]: r for r in rows[first:first + 3]}
            clocks = tuple(group[k]["caller_visible_us"] for k in groups)
            require(clocks not in seen, "duplicated measured group")
            seen.add(clocks)
            for case, samples in groups.items():
                samples.append(group[case])

    require(len(seen) >= 100, "need at least 100 measured groups per model")
    pooled = {}
    retained = [s["caller_visible_us"] for s in groups["retained"]]
    for case, samples in groups.items():
        visible = [s["caller_visible_us"] for s in samples]
        metrics = history_details(samples, True)
        metrics.update(median_us=median_low(visible), p95_us=p95(visible))
        if case != "retained":
            delta = [t - base for t, base in zip(visible, retained)]
            metrics.update(delta_from_retained_p50_us=median_low(delta),
                           delta_from_retained_p95_us=p95(delta))
        pooled[case] = metrics
    return dict(profile=profile, launches=runs, groups=len(seen), pooled=pooled,
                busy_p95_ratio=pooled["contended"]["p95_us"] / pooled["retained"]["p95_us"])


def adaptive_steps(stats, limited):
    require(all(type(v) is int and v >= 0 for k, v in stats.items() if k != "batch_tokens"),
            "invalid counter")
    steps = stats["steps"]
    require(steps == stats["adaptive_steps"] > 0 and stats["max_adaptive_tokens"] > 0,
            "missing adaptive batches")
    if "batch_tokens" in stats:
        sizes = stats["batch_tokens"]
        require(isinstance(sizes, list) and len(sizes) == min(steps, 8)
                and all(positive(n) and n <= stats["max_adaptive_tokens"] for n in sizes)
                and (steps > 8 or max(sizes) == stats["max_adaptive_tokens"]), "invalid batch sizes")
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
            adaptive_steps(row["stats"], row["stats"]["steps"] if limit else 0)
        promotion = group[-1]
        paused = promotion["paused_at"]
        steps = promotion["stats"]["steps"]
        require(positive(paused) and paused < steps and "MTL" in promotion["offload"],
                "missing paused Metal prompt")
        adaptive_steps(promotion["stats"], steps - paused)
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


def first_text(rows):
    cases = ("cold", "short", "append", "essay")
    arms = {"control": "Responsive", "optimized": "FirstText"}
    pins = json.loads((Path(__file__).parent / "fixtures/embedded/models.json").read_text())
    require(len(rows) >= 21 * len(cases) and len(rows) % len(cases) == 0, "incomplete first text launch")
    first = rows[0]
    require(first["model"] in pins and first["sha256"] == pins[first["model"]]["sha256"]
            and metal(first["offload"])
            and first["debug"] is False and first["native"], "first text provenance")
    samples = {case: {arm: [] for arm in arms} for case in cases}
    for index, row in enumerate(rows):
        trial, offset = divmod(index, len(cases))
        case = cases[offset]
        require(all(row[k] == first[k] for k in ("model", "sha256", "native", "offload", "debug"))
                and row["trial"] == trial and row["fast_first"] is bool(trial % 2), "mixed runs or order")
        a, b = row["control"], row["optimized"]
        require(row["match"] is True and all(a[k] == b[k] for k in ("prompt", "tokens", "outcome", "reuse")),
                "different replies or prompt work")
        for arm, policy in arms.items():
            sample = row[arm]
            require(sample["case"] == case and sample["id"] == index + 1
                    and sample["policy"] == policy, "wrong case, request or policy")
            require(positive(sample["prompt"]) and positive(sample["tokens"]) and positive(sample["events"])
                    and sample["outcome"] in ("Stop", "Length"), "missing usage or completion")
            reuse = sample["reuse"]
            if case in ("short", "append"):
                require(isinstance(reuse, dict) and positive(reuse.get("WarmAppend"))
                        and reuse["WarmAppend"] < sample["prompt"], "missing warm prefix")
            else:
                require(reuse == "Cold", "expected cold session")
            require(0 < sample["first_us"] <= sample["last_us"] <= sample["total_us"], "first text clock")
            adaptive_steps(sample["prefill"], 0)
            stats = sample["prefill"]
            require(stats["first_text_requests"] == (stats["steps"] if arm == "optimized" else 0),
                    "missing or unexpected live advice")
            if arm == "optimized":
                count = sample["prompt"] - (0 if reuse == "Cold" else reuse["WarmAppend"])
                require(stats["max_adaptive_tokens"] == min(count, 64)
                        and stats["steps"] == ceil(count / 64), "first text batch size")
            if trial:
                samples[case][arm].append(sample)
    result = {}
    for case, groups in samples.items():
        metrics = result[case] = {}
        for arm, group in groups.items():
            first_us = [s["first_us"] for s in group]
            stats = dict(first_median_us=median(first_us), first_p95_us=p95(first_us),
                         total_median_us=median([s["total_us"] for s in group]),
                         steps_median=median(s["prefill"]["steps"] for s in group),
                         longest_step_us=max(s["prefill"]["max_step_us"] for s in group))
            if case == "essay" and all(s["tokens"] == s["events"] == 64 for s in group):
                require(all(s["last_us"] > s["first_us"] for s in group), "empty decode interval")
                stats["visible_tps_median"] = median(63e6 / (s["last_us"] - s["first_us"]) for s in group)
            metrics[arm] = stats
        metrics["first_reduction_pct"] = 100 * (1 - metrics["optimized"]["first_median_us"]
                                               / metrics["control"]["first_median_us"])
    return result


def prompt_comparisons(rows, field, names):
    require(len(rows) >= 21, "need at least 20 measured prompt comparisons")
    first = rows[0]
    pins = json.loads((Path(__file__).parent / "fixtures/embedded/models.json").read_text())
    require(first["model"] in pins and first["sha256"] == pins[first["model"]]["sha256"]
            and metal(first["offload"]) and first["debug"] is False and first["native"]
            and first["budget"] == 128 * 1024 * 1024 and first["limit"] == 64, "prompt provenance")
    for trial, row in enumerate(rows):
        require(row["trial"] == trial and all(row[k] == first[k] for k in
                ("model", "sha256", "offload", "debug", "native", "budget", "limit")), "mixed prompt runs")
        arms = row[field]
        i = trial % 4
        order = names[i:] + names[:i]
        if trial // 4 % 2:
            order.reverse()
        require([a["route"] for a in arms] == order, "prompt route order")
        require(row["match"] is True and all(a[k] == arms[0][k] for a in arms
                for k in ("tokens", "prompt", "outcome")), "different prompt replies or work")
        require(positive(arms[0]["prompt"]) and positive(arms[0]["tokens"])
                and arms[0]["tokens"] < first["limit"] and arms[0]["outcome"] == "Stop"
                and all(a["correct"] is True for a in arms), "expected a correct natural stop")
        for sample in arms:
            require(positive(sample["first_us"]) and positive(sample["total_us"])
                    and sample["first_us"] <= sample["total_us"], "visible prompt clock")
        yield trial, {a["route"]: a for a in arms}


def verify_worker(worker, count, restored, budget):
    result, timing = worker["result"], worker["timing"]
    require(result["status"] == "Prepared" and positive(result["bytes"])
            and result["bytes"] <= budget and result["tokens"] == count, "prompt publication")
    require(positive(timing["cooperative_steps"]) and timing["cooperative_steps"] * 32 == count - restored > 0
            and timing["cancel_to_release_us"] is None and positive(timing["cooperative_prefill_us"])
            and 0 <= timing["started_us"] <= timing["slot_released_us"] <= worker["us"]
            and timing["cooperative_prefill_us"] <= timing["slot_released_us"], "prompt preparation clock")


def prompt_routes(rows):
    """Replay rotating cold, ready and withdrawn routes for one pinned GGUF."""
    names = ["ordinary", "shared", "ready", "withdrawn"]
    groups = {name: [] for name in names}
    for trial, arms in prompt_comparisons(rows, "prompt_routes", names):
        for name, sample in arms.items():
            prep = sample["prepare"]
            ready, discarded = name == "ready", name == "withdrawn"
            n = 0
            if name in ("ordinary", "shared"):
                require(prep is None, "ordinary preparation")
            else:
                n = prep["result"]["tokens"]
                require(704 <= n < sample["prompt"], "prompt publication")
                verify_worker(prep, n, 0, rows[0]["budget"])
            require(sample["reuse"] == ({"SharedPrompt": n} if ready else "Cold")
                    and sample["offered"] == int(ready) and sample["discarded"] == int(discarded)
                    and sample["skipped"] == (n if ready else 0)
                    and sample["unused"] == (n if discarded else 0), "prompt use or withdrawal")
            if trial:
                groups[name].append(sample)
    result = {}
    for name, group in groups.items():
        times = [s["first_us"] for s in group]
        stats = dict(first_median_us=median(times), first_p95_us=p95(times),
                     total_median_us=median(s["total_us"] for s in group),
                     total_p95_us=p95([s["total_us"] for s in group]),
                     total_mean_us=mean(s["total_us"] for s in group),
                     after_first_median_us=median(s["total_us"] - s["first_us"] for s in group),
                     first_under_100ms=sum(t < 100_000 for t in times),
                     total_under_100ms=sum(s["total_us"] < 100_000 for s in group))
        if name in ("ready", "withdrawn"):
            stats.update(prepare_median_us=median(s["prepare"]["us"] for s in group),
                         prepare_p95_us=p95([s["prepare"]["us"] for s in group]),
                         serial_first_median_us=median(s["prepare"]["us"] + s["first_us"] for s in group),
                         serial_total_median_us=median(s["prepare"]["us"] + s["total_us"] for s in group),
                         peak_bytes=max(s["prepare"]["result"]["bytes"] for s in group),
                         skipped=sum(s["skipped"] for s in group), unused=sum(s["unused"] for s in group))
        result[name] = stats
    result["ready_wins"] = sum(a["first_us"] < b["first_us"]
                               for a, b in zip(groups["ready"], groups["ordinary"]))
    result["completion_wins"] = sum(a["total_us"] < b["total_us"]
                                    for a, b in zip(groups["ready"], groups["ordinary"]))
    return result


def prompt_deadlines(rows):
    """Replay each forecast from prior publications, including the final vetoes."""
    require(len(rows) == 92, "incomplete deadline run")
    header, *trials, last = rows
    pins = json.loads((Path(__file__).parent / "fixtures/embedded/models.json").read_text())
    model = header["model"]
    shapes = {"qwen3-0.6b": (288, 544, 579), "llama-3.2-3b-instruct": (320, 576, 593)}
    budget = header["budget"]
    offload = header["offload"]
    require(model in shapes and header["sha256"] == pins[model]["sha256"] and header["debug"] is False
            and re.fullmatch("[0-9a-f]{40}", header["native"]) and budget == 128 * 1024 * 1024
            and offload["backend"] == "MTL" and offload["layers"] == offload["total"] == 29
            and isinstance(offload.get("device"), str) and offload["device"].strip(),
            "deadline provenance")
    early, full, prompt = shapes[model]
    expired = header["expired"]
    require(expired["plan"] is None and expired["lead_us"] == expired["timing"]["cooperative_steps"] == 0
            and expired["timing"]["started_us"] is None and expired["work_us"] is None
            and expired["report"] == dict(status="DeadlineExceeded", tokens=0, bytes=0), "late admission")

    def check(worker, count, parent, available, samples, status):
        plan, timing, report = worker["plan"], worker["timing"], worker["report"]
        lead = 10_000_000 if status == "Prepared" else 50_000
        require(worker["lead_us"] == lead and 0 < plan["remaining_us"] <= lead
                and plan["available_bytes"] == available and plan["prefix_tokens"] == count
                and plan["parent_tokens"] == parent and report["status"] == status,
                "deadline plan inputs")
        history = samples[-60:]
        times = [s["work_us"] for s in history]
        qualified = len(history) == 60
        tails = [p95(times[:30]), p95(times[30:])] if qualified else None
        require(plan["observations"] == len(history) and plan["incomplete"] == 0
                and plan["median_us"] == (median_low(times) if qualified else None)
                and plan["p95_us"] == tails
                and plan["checkpoint_bytes"] == (max(s["report"]["bytes"] for s in history) if qualified else None),
                "forecast differs from prior observations")
        veto = qualified and all(t * 10 > plan["remaining_us"] * 11 for t in tails)
        require(plan["status"] == ("PredictedLate" if veto else "Eligible")
                and veto == (status == "PredictedLate"), "wrong deadline decision")
        elapsed = worker["elapsed_us"]
        require(0 <= timing["started_us"] <= timing["slot_released_us"] <= elapsed
                and timing["started_us"] <= lead - plan["remaining_us"] <= elapsed + 1,
                "deadline clock order")
        if status == "Prepared":
            require(worker["restored"] == parent and report["tokens"] == count
                    and 0 < report["bytes"] <= available and positive(worker["work_us"])
                    and worker["work_us"] <= plan["remaining_us"]
                    and lead - plan["remaining_us"] + worker["work_us"] <= elapsed + 1,
                    "publication outside budget")
            verify_worker(dict(result=report, timing=timing, us=elapsed), count, parent, available)
        else:
            require(worker["restored"] == report["tokens"] == report["bytes"] == 0
                    and worker["work_us"] is None, "unsuccessful worker published")
            steps = timing["cooperative_steps"]
            if veto:
                require(steps == timing["cooperative_prefill_us"] == 0, "veto ran work")
            else:
                require(0 < steps < count // 32 and elapsed >= lead, "not interrupted during prefill")

    interrupted = header["interrupted"]
    check(interrupted, full, 0, budget, [], "DeadlineExceeded")
    base, update = [], []
    for i, trial in enumerate(trials):
        require(trial["trial"] == i, "deadline trial order")
        check(trial["base"], early, 0, budget, base, "Prepared")
        check(trial["update"], full, early, budget - trial["base"]["report"]["bytes"], update, "Prepared")
        base.append(trial["base"])
        update.append(trial["update"])
    check(last["veto"], early, 0, budget, base, "PredictedLate")
    check(last["base"], early, 0, budget, base, "Prepared")
    check(last["update"], full, early, budget - last["base"]["report"]["bytes"], update, "PredictedLate")
    check(last["after_clear"], early, 0, budget, [], "Prepared")
    require(last["reuse"] == {"SharedPrompt": early} and last["correct"] is True
            and last["matches_cold"] is True and last["tokens"] == 1 and last["outcome"] == "Stop"
            and last["prompt"] == prompt, "deadline fallback")

    def score(samples):
        checks = samples[60:]
        measured = [s["work_us"] for s in checks]
        forecast = [s["plan"]["median_us"] for s in checks]
        def error(predictions):
            return median(100 * abs(pred - obs) / obs for pred, obs in zip(predictions, measured))
        return dict(samples=len(checks), frozen_us=forecast[0], actual_median_us=median(measured),
                    frozen_mdape=error([forecast[0]] * len(checks)), rolling_mdape=error(forecast),
                    caller_median_us=median(s["elapsed_us"] for s in checks))

    return dict(model=model, device=offload["device"], native=header["native"],
                base=score(base), update=score(update), interrupted_us=interrupted["elapsed_us"],
                veto_us=[last[k]["elapsed_us"] for k in ("veto", "update")])


def growth_routes(launches):
    """Pool individual turns after checking each process and dropping its warmup."""
    require(launches and all(launches), "missing growing prompt trials")
    first = launches[0][0]
    require(re.fullmatch("[0-9a-f]{40}", first["native"]), "unknown native revision")
    shapes = {"qwen3-0.6b": (288, 544, 579), "llama-3.2-3b-instruct": (320, 576, 593)}
    require(first["model"] in shapes, "unknown growing prompt")
    parent, full, prompt = shapes[first["model"]]
    routes = {"cold": [], "early": [parent], "extend": [parent, full], "replace": [parent, full]}
    groups = {name: [] for name in routes}
    seen = set()
    for rows in launches:
        require(all(rows[0][key] == first[key] for key in ("model", "sha256", "native", "offload")),
                "mixed growing profiles")
        for trial, arms in prompt_comparisons(rows, "growth_routes", list(routes)):
            clocks = tuple(arms[k]["first_us"] for k in routes)
            require(clocks not in seen, "duplicate growing trial")
            seen.add(clocks)
            for name, sample in arms.items():
                counts = routes[name]
                workers = sample["workers"]
                require(sample["prompt"] == prompt and sample["tokens"] == 1
                        and len(workers) == len(counts), "growing prompt shape")
                for step, (worker, count) in enumerate(zip(workers, counts)):
                    restored = parent if step and name == "extend" else 0
                    require(type(worker["restored"]) is int and worker["restored"] == restored,
                            "wrong worker restore")
                    verify_worker(worker, count, restored, first["budget"])
                sizes = [w["result"]["bytes"] for w in workers]
                charged = sum(sizes) if name == "extend" else max(sizes, default=0)
                require(charged <= first["budget"], "overlapping checkpoints exceed budget")
                n = counts[-1] if counts else 0
                require(sample["extended"] == int(name == "extend")
                        and sample["extended_tokens"] == (parent if name == "extend" else 0)
                        and sample["discarded"] == int(name == "replace")
                        and sample["unused"] == (parent if name == "replace" else 0)
                        and sample["reuse"] == ({"SharedPrompt": n} if n else "Cold")
                        and sample["offered"] == int(bool(n)) and sample["skipped"] == n,
                        "growing prompt accounting")
                if trial:
                    groups[name].append((sample, charged))
    result = {}
    for name, group in groups.items():
        firsts = [s["first_us"] for s, _ in group]
        totals = [s["total_us"] for s, _ in group]
        work = [sum(w["us"] for w in s["workers"]) for s, _ in group]
        stats = dict(first_median_us=median(firsts), first_p95_us=p95(firsts),
                     total_median_us=median(totals), total_p95_us=p95(totals),
                     first_under_100ms=sum(t < 100_000 for t in firsts),
                     total_under_100ms=sum(t < 100_000 for t in totals),
                     work_median_us=median(work), checkpoint_bytes=max(n for _, n in group),
                     serial_total_median_us=median(t + w for t, w in zip(totals, work)))
        if name in ("replace", "extend"):
            updates = [s["workers"][1]["us"] for s, _ in group]
            stats.update(update_median_us=median(updates), update_p95_us=p95(updates))
        result[name] = stats
    savings = [r["workers"][1]["us"] - e["workers"][1]["us"]
               for (e, _), (r, _) in zip(groups["extend"], groups["replace"])]
    return dict(results=result, trials=len(savings), update_wins=sum(t > 0 for t in savings),
                paired_update_saving_us=median(savings))


def prefill_holdout(rows, fast, reason, verify, start_id):
    """Check fresh default and planned turns after freezing the profile."""
    pairs, cancellations = rows[:35], rows[35:]
    policy = "FirstText" if fast else "Responsive"
    for i, row in enumerate(pairs):
        require(row["held_out"] == i and row["equal"] is True, "wrong holdout order or output")
        a, b = row["default"], row["planned"]
        require(a["id"] == start_id + 2*i + i%2 and b["id"] == start_id + 1 + 2*i - i%2,
                "holdout arms ran out of order")
        require(a["one_word"] is b["one_word"] and type(a["one_word"]) is bool
                and 0 < a["tokens"] == b["tokens"] <= 32, "holdout quality mismatch")
        require(a["dispatch_fallback"] is None and b["dispatch_fallback"] == reason,
                "wrong budget decision")
        verify(a, "Responsive", False)
        adaptive_steps(a["stats"], 0)
        verify(b, policy, fast)
        if not fast:
            adaptive_steps(b["stats"], 0)
    for i, row in enumerate(cancellations):
        require(row["cancel"] == i and row["policy"] == policy and row["outcome"] == "Cancelled"
                and row["text_events"] == 0, "missing prefill cancellation")
        require(0 <= row["offset_us"] < 16_000 and row["offset_us"] <= row["waited_us"]
                and positive(row["release_us"]) and positive(row["terminal_us"]), "bad cancellation clock")
        stats = row["stats"]
        require(stats["steps"] >= 1 and (stats["first_text_requests"] > 0) == fast
                and (stats["measured_steps"] > 0) == fast, "unexpected cancellation policy")
    times = {}
    for arm in ("default", "planned"):
        group = [row[arm] for row in pairs[1:]]
        releases = [s["reading"]["elapsed_us"] for s in group]
        times[arm] = dict(caller_p95_us=p95([s["caller_us"] for s in group]),
                          release_p50_us=median(releases), release_p95_us=p95(releases),
                          under_100ms=sum(t < 100_000 for t in releases),
                          one_word=sum(s["one_word"] for s in group),
                          process_mj=mean(s["reading"]["energy_nj"] for s in group) / 1e6,
                          live_veto=sum("fallback" in s["stats"] for s in group))
        if "completion_us" in group[0]:
            complete = [s["completion_us"] for s in group]
            times[arm].update(first_p50_us=median([s["first_us"] for s in group]),
                              first_p95_us=p95([s["first_us"] for s in group]),
                              after_first_p50_us=median([s["completion_us"] - s["first_us"] for s in group]),
                              completion_p50_us=median(complete), completion_p95_us=p95(complete),
                              completed_under_100ms=sum(t < 100_000 for t in complete))
    delta = [r["planned"]["reading"]["elapsed_us"] - r["default"]["reading"]["elapsed_us"]
             for r in pairs[1:]]
    if "completion_us" in pairs[0]["planned"]:
        for clock in ("first", "completion"):
            key = clock + "_us"
            changes = [r["planned"][key] - r["default"][key] for r in pairs[1:]]
            times["paired_" + clock + "_median_us"] = median(changes)
            times["planned_faster_" + clock] = sum(v < 0 for v in changes)
    if cancellations:
        times["cancel_p95_us"] = p95([r["release_us"] for r in cancellations[1:]])
        times["terminal_p95_us"] = p95([r["terminal_us"] for r in cancellations[1:]])
    return dict(policy=policy, paired_median_us=median(delta), **times)


def prefill_evidence(trials, arms, timed):
    def change(a, b):
        if b * 100 <= a * 90:
            return "MeetsGain"
        return "WithinLimit" if b * 100 <= a * 105 else "ExceedsLimit"

    def costs(group, arm):
        items = [row[arm] for row in group]
        energy = sum((s["reading"]["energy_nj"] + 500) // 1000 for s in items)
        result = dict(first_visible_p95_us=p95([s["first_us"] for s in items]),
                      total_energy_microjoules=str(energy))
        if timed:
            result["completion_p95_us"] = p95([s["completion_us"] for s in items])
        return result

    windows = []
    for lo in (0, 30):
        left, right = (costs(trials[lo:lo+30], arm) for arm in arms)
        window = dict(control=left, challenger=right,
                      first_visible=change(left["first_visible_p95_us"], right["first_visible_p95_us"]),
                      energy=change(int(left["total_energy_microjoules"]), int(right["total_energy_microjoules"])))
        if timed:
            window["latency"] = change(left["completion_p95_us"], right["completion_p95_us"])
        windows.append(window)
    return dict(samples_per_window=30, required_gain_percent=10, maximum_regression_percent=5, windows=windows)


def prefill_choice(evidence, metric):
    windows = evidence["windows"]
    latency = all(w[metric] == "MeetsGain" and w["energy"] != "ExceedsLimit" for w in windows)
    energy = all(w["energy"] == "MeetsGain" and w[metric] != "ExceedsLimit" for w in windows)
    return "Candidate" if latency or energy else "KeepControl"


def measured_prefill(rows):
    """Replay one warmup, two qualification windows and the live decisions."""
    short = bool(rows) and rows[0].get("responsive", {}).get("prompt", 0) in range(33, 65)
    require(len(rows) in ((97,) if short else (62, 128)), "expected 60 measured pairs and final checks")
    rows, holdout = rows[:62], rows[62:]
    first, checks = rows[0], rows[-1]
    objective = first["review"].get("objective", "FirstText")
    copying = objective == "Completion"
    require((copying and short) or objective == "FirstText", "unknown prefill objective")
    cap = 32 if holdout and not short else 4
    if copying:
        cap = 16
    timed = "objective" in first["review"]
    require(timed == ("completion_us" in first["responsive"]), "missing prefill objective")
    pins = json.loads((Path(__file__).parent / "fixtures/embedded/models.json").read_text())
    cpu = first["offload"] == CPU_OFFLOAD
    require(first["sha256"] == pins[first["model"]]["sha256"]
            and ((cpu and short and timed) or metal(first["offload"]))
            and first["debug"] is False and re.fullmatch("[0-9a-f]{40}", first["native"]),
            "expected pinned release Metal or short CPU build")
    prompt = first["responsive"]["prompt"]
    context = first["responsive"].get("generation_context")
    if context is not None:
        require(context == "Reused" and short and "warm_responsive" not in checks
                and "warm_first_text" not in checks, "invalid independent generation")
    version = checks.get("warm_comparison_version", 1)
    require(version in (1, 2), "unknown warm comparison version")

    def verify_cpu_marker(record, measured):
        if cpu and measured:
            require(record.get("measured_on_cpu") is True, "missing CPU measurement")
        else:
            require("measured_on_cpu" not in record, "unexpected CPU measurement")

    def verify(s, policy, total, skipped=0, measured=True, held=False):
        require(s.get("generation_context") == context, "mixed generation contexts")
        if copying:
            expected = " ".join(["blue" if held else "apple"] * cap)
            require(s["tokens"] == cap and s["one_word"] is False
                    and s["output_sha256"] == hashlib.sha256(expected.encode()).hexdigest(),
                    "wrong copy output")
        elif not held or short:
            require(s["tokens"] == 1 and s.get("one_word", not holdout) is True, "wrong calibration reply")
            if cpu or context:
                expected = b"blue" if held else b"apple"
                require(s.get("output_sha256") == hashlib.sha256(expected).hexdigest(), "wrong CPU output")
        require(s["policy"] == policy and s["prompt"] == total
                and s["outcome"] == ("Length" if copying else "Stop")
                and s["reuse"] == ({"WarmAppend": skipped} if skipped else "Cold"),
                "wrong policy, prompt or reply")
        meter = s["reading"]
        if timed:
            require(positive(s.get("completion_us")) and s["first_us"] <= s["completion_us"] <= meter["elapsed_us"],
                    "invalid completion time")
        require(0 < s["first_us"] <= s["caller_us"] <= meter["elapsed_us"]
                and 0 < s["managed_mb"] <= 4096 and 0 < meter["lifetime_peak_bytes"] < 4096 << 20
                and positive(meter["energy_nj"]), "invalid time, memory or energy")
        stats = s["stats"]
        verify_cpu_marker(stats, measured)
        remaining = total - skipped
        if short:
            require("batch_tokens" in stats, "missing batch sizes")
        if "batch_tokens" in stats:
            sizes = stats["batch_tokens"]
            require(isinstance(sizes, list) and len(sizes) == min(stats["steps"], 8)
                    and stats["adaptive_steps"] == stats["steps"] > 0
                    and all(positive(n) and n <= stats["max_adaptive_tokens"] for n in sizes)
                    and (stats["steps"] > 8 or max(sizes) == stats["max_adaptive_tokens"])
                    and (sum(sizes) == remaining if stats["steps"] <= 8 else sum(sizes) < remaining),
                    "batch token accounting")
        if held:
            require(s["dispatch_fallback"] is None or not measured, "unexpected dispatch veto")
        if measured and (held or s is checks.get("interactive")) and stats.get("fallback") == "StepBudget":
            require(policy == "FirstText" and stats["max_step_us"] > 20_000
                    and 0 < stats["first_text_requests"] == stats["measured_steps"] < stats["steps"]
                    and stats["measured_tokens"] == 64 * stats["measured_steps"] < remaining,
                    "bad live overrun")
            return
        if measured:
            require(stats.get("fallback") is None, "unexpected live veto")
            adaptive_steps({k: v for k, v in stats.items() if k != "measured_on_cpu"}, 0)
            require(s["dispatch_fallback"] is None and stats["steps"] == stats["measured_steps"]
                    and stats["measured_tokens"] == remaining, "incomplete synchronized prefill")
            if not cpu and version == 2 and skipped and 33 <= remaining <= 48:
                split = policy == "FirstText"
                expected = [32, remaining - 32] if split else [remaining]
                require(stats.get("batch_tokens") == expected
                        and stats["first_text_requests"] == (2 if split else 0), "wrong warm batches")
            elif policy == "FirstText":
                require(stats["max_adaptive_tokens"] == min(remaining, 64)
                        and stats["first_text_requests"] == stats["steps"] == ceil(remaining / 64),
                        "missing larger batches")
            else:
                require(stats["first_text_requests"] == 0, "unexpected larger batches")
        else:
            require(stats["steps"] > 0 and stats["first_text_requests"] == stats["measured_steps"]
                    == stats["measured_tokens"] == 0, "expected responsive fallback")

    maximum = 0
    for i, row in enumerate(rows[:-1]):
        require(row["trial"] == i and row["equal"] is True and all(row[k] == first[k]
                for k in ("model", "native", "sha256", "offload", "debug")), "mixed prefill pairs")
        a, b = row["responsive"], row["first_text"]
        require(a["id"] == 2*i + 1 + i%2 and b["id"] == 2*i + 2 - i%2, "trial ordering")
        verify(a, "Responsive", prompt)
        verify(b, "FirstText", prompt)
        require(a["stats"]["steps"] > 1, "no larger batch to compare")
        if i:
            maximum = max(maximum, b["stats"]["max_step_us"])
        review = row["review"]
        verify_cpu_marker(review, i > 0)
        require(review.get("generation_context") == (context if i else None), "wrong context review")
        require(review.get("objective") == first["review"].get("objective")
                and (i == 60 or row.get("evidence") is None), "mixed objective or premature evidence")
        require(review["pairs"] == i and review["max_step_us"] == maximum
                and review["retained_tokens"] == 0 and review["power_saving"] is None
                and review["prompt_tokens"] == (prompt if i else 0) and review["output_cap"] == (cap if i else None),
                "invalid review")
        if i < 60:
            require(review["recommendation"] == row["shadow"] == "InsufficientEvidence", "early promotion")

    arms = ("responsive", "first_text")
    metrics = {}
    evidence = prefill_evidence(rows[1:-1], arms, timed)
    if timed:
        require(rows[-2]["evidence"] == evidence, "wrong prefill window costs")
        metrics["objective"] = objective
        metrics["first_text_recommendation"] = prefill_choice(evidence, "first_visible")
    choice = prefill_choice(evidence, "latency" if copying else "first_visible")
    require(review["recommendation"] == choice and rows[-2]["shadow"] == "UnmeasuredEnergy",
            "wrong prefill recommendation")
    for arm in arms:
        samples = [r[arm] for r in rows[1:-1]]
        times = [s["caller_us"] for s in samples]
        released = [s["reading"]["elapsed_us"] for s in samples]
        metrics[arm] = dict(caller_p50_us=median(times), caller_p95_us=p95(times),
                            release_p95_us=p95(released),
                            under_100ms=sum(t < 100_000 for t in released),
                            first_p95_us=p95([s["first_us"] for s in samples]),
                            process_mj=mean(s["reading"]["energy_nj"] for s in samples) / 1e6,
                            max_step_us=max(s["stats"]["max_step_us"] for s in samples),
                            steps_median=median(s["stats"]["steps"] for s in samples))
        if timed:
            metrics[arm]["completion_p95_us"] = p95([s["completion_us"] for s in samples])
    apply = choice == "Candidate" and maximum <= 250_000
    verify(checks["matched"], "FirstText" if apply else "Responsive", prompt, measured=apply)
    verify(checks["edited"], "FirstText" if apply else "Responsive", prompt+1, measured=False)
    verify(checks["zero_budget"], "Responsive", prompt, measured=False)
    require(checks["zero_budget"]["dispatch_fallback"] ==
            ("StepBudget" if choice == "Candidate" else "Unqualified"), "expected budget veto")
    if apply:
        require(checks["edited"]["stats"].get("fallback") == "PromptShape", "expected live veto")
    if "interactive" in checks:
        interactive = checks["interactive"]
        fast = choice == "Candidate" and maximum <= 20_000
        verify(interactive, "FirstText" if fast else "Responsive", prompt, measured=fast)
        if not fast:
            require(interactive["dispatch_fallback"] == checks["zero_budget"]["dispatch_fallback"],
                    "expected interactive fallback")
        metrics["interactive"] = interactive["policy"]
    if context:
        metrics["generation_context"] = context
        for n, key in enumerate(("matched", "edited", "zero_budget", "interactive"), 123):
            require(checks[key]["id"] == n, "wrong generation check order")
    else:
        warm = checks["warm_responsive"]
        skipped = warm["reuse"]["WarmAppend"]
        require(0 < skipped < warm["prompt"], "expected warm prefix")
        for key, policy in zip(arms, ("Responsive", "FirstText")):
            sample = checks["warm_" + key]
            verify(sample, policy, warm["prompt"], skipped)
            if cpu:
                remaining = warm["prompt"] - skipped
                require(remaining <= 64 and (sample["stats"]["steps"] > 1) ==
                        (policy == "Responsive" and remaining > 32), "wrong CPU warm batches")
            elif short and (version == 1 or not 33 <= warm["prompt"] - skipped <= 48):
                require(sample["stats"]["steps"] == 1, "expected one warm batch")
    if holdout:
        require("interactive" in checks, "missing interactive gate")
        budget = holdout[0].get("step_budget_us", 20_000)
        allowed = (250_000,) if cpu else (20_000, 100_000) if copying else (20_000,)
        require(budget in allowed
                and all(r.get("step_budget_us") == holdout[0].get("step_budget_us") for r in holdout[:35]),
                "inconsistent holdout budget")
        planned = choice == "Candidate" and maximum <= budget
        reason = None if planned else checks["zero_budget"]["dispatch_fallback"]
        metrics["holdout"] = prefill_holdout(
            holdout, planned, reason,
            lambda s, policy, measured: verify(s, policy, prompt, measured=measured, held=True),
            start_id=127 if context else 131)
        metrics["holdout"]["step_budget_us"] = budget
    return dict(recommendation=choice, **metrics)


def checked_labels(rows):
    """Replay each label against its known answer, independently of schema acceptance."""
    require(len(rows) == 63, "expected one warmup and 20 measured triples")
    first = rows[0]
    pins = json.loads((Path(__file__).parent / "fixtures/embedded/models.json").read_text())
    require(first["sha256"] == pins[first["model"]]["sha256"] and first["debug"] is False
            and first["offload"]["backend"] == "MTL" and positive(first["offload"]["layers"])
            and re.fullmatch("[0-9a-f]{40}", first["native"]), "expected pinned Metal release")
    for i, row in enumerate(rows):
        require(all(row[k] == first[k] for k in ("model", "sha256", "native", "debug", "offload")),
                "mixed label runs")
        require((row["sample"], row["case"]) == divmod(i, 3) and row["warmup"] is (i < 3),
                "bad label order")
        selected = row["selected"]
        require(type(selected) is int and 0 <= selected < 3 and row["verified"] is (selected == i % 3),
                "incorrect label verdict")
        r, v, controller = row["report"], row["validation"], row["controller"]
        plan = r["plan"]
        require(r["request_id"] == i+1 and plan["grammar"] and plan["full_context"]
                and plan["active_messages"] == 0 and plan["max_tokens"] == 32
                and row["policy"] == "Responsive" and r["outcome"] == "Stop"
                and v["kind"] == "Json" and v["outcome"] == "Accepted", "expected checked stop")
        require(positive(r["prompt_tokens"]) and 0 < r["completion_tokens"] <= 32
                and positive(controller["slot_released_us"])
                and 0 < row["grammar_setup_us"] <= r["first_visible_us"] <= r["elapsed_us"]
                <= row["task_us"] <= row["release_us"], "invalid label timing")
    samples = rows[3:]
    times = {}
    for key in ("grammar_setup_us", "task_us", "release_us"):
        values = [s[key] for s in samples]
        times[key] = dict(p50=median(values), p95=p95(values))
    return dict(correct=sum(s["verified"] for s in samples),
                correct_under_100ms=sum(s["verified"] and s["task_us"] < 100_000 for s in samples),
                first_setup_us=first["grammar_setup_us"], **times)


def reply_forecast(starts, ends, attempts, recorded):
    def duration(us):
        return dict(secs=us // 1_000_000, nanos=(us % 1_000_000) * 1000)

    if len(ends) < 30:
        return None
    expected = dict(successes=len(ends), failures=attempts - len(ends), cancellations=0,
                    first_visible_p50=duration(median_low(starts)), first_visible_p95=duration(p95(starts)),
                    completion_p50=duration(median_low(ends)), completion_p95=duration(p95(ends)))
    if isinstance(recorded, dict) and "after_first_p50" in recorded:
        after = [t - f for f, t in zip(starts, ends)]
        expected.update(after_first_p50=duration(median_low(after)), after_first_p95=duration(p95(after)))
    return expected


def reply_deadlines(pairs):
    first, done = zip(*pairs)
    after = [t - f for f, t in zip(first, done)]
    return dict(turns=len(done), first_p95_us=p95(first), completion_p95_us=p95(done),
                after_first_p95_us=p95(after), first_under_100_ms=sum(t < 100_000 for t in first),
                complete_under_100_ms=sum(t < 100_000 for t in done),
                after_first_at_least_100_ms=sum(t >= 100_000 for t in after))


def digit_completion(rows):
    """Re-score the held-out digits and freeze both forecasts at trial 60."""
    require(len(rows) == 97, "incomplete digit series")
    header, frozen = rows[0], rows[62]
    model, meta = header["model"], header["meta"]
    device = header["offload"]
    pins = json.loads((Path(__file__).parent / "fixtures/embedded/models.json").read_text())
    require(type(meta) is bool and model in ("qwen3-0.6b", "llama-3.2-3b-instruct")
            and header["sha256"] == pins[model]["sha256"] and header["debug"] is False
            and header["warm"] is True and header["context"] == 2048 and header["expected"] == 1
            and re.fullmatch("[0-9a-f]{40}", header["native"]) and device["device"]
            and device["backend"] == "MTL" and device["layers"] == device["total"] == 29,
            "digit provenance")
    train, check = rows[2:62], rows[63:]
    prompt = rows[1]["prompt"]
    for i, row in enumerate([rows[1], *train, *check]):
        require(row["trial"] == i and row["tokens"] == row["events"] == 1
                and row["outcome"] == "Stop" and row["prompt"] == prompt and positive(prompt),
                "unexpected digit trial")
        want = max(i - 1, 0) % 6 if i <= 60 else 6 + (i - 61) % 4
        correct = row["answer"].strip() == str(want)
        require(row["correct"] is correct, "digit verdict")
        first, end = row["report_first_us"], row["report_elapsed_us"]
        require(0 < first <= row["first_us"] <= row["elapsed_us"]
                and first < end <= row["elapsed_us"], "digit clocks")
        if not correct:
            require(row["measurement"] == "Failed", "incorrect reply trained timing")
            continue
        sample = row["measurement"]["Success"]
        require(sample["setup_us"] == sample["validation_us"] == sample["decode_intervals"] == 0
                and 0 <= sample["queue_us"] <= first
                and sample["queue_us"] + sample["first_visible_us"] == first
                and sample["remaining_decode_us"] == end - first
                and sample["energy_microjoules"] is None, "digit timing split")

    starts = [r["report_first_us"] for r in train if r["correct"]]
    ends = [r["report_elapsed_us"] for r in train if r["correct"]]
    linear = median_low(starts) if starts else None
    forecast = reply_forecast(starts, ends, len(train), frozen.get("forecast"))
    require(frozen == dict(forecast=forecast, linear_us=linear), "digit forecast differs from training")
    correct = [r for r in check if r["correct"]]
    metrics = dict(model=model, meta=meta, device=device["device"], native=header["native"],
                   prompt=prompt, training=len(starts), correct=len(correct))
    if correct:
        metrics.update(first_p95_us=p95([r["first_us"] for r in correct]),
                       complete_p50_us=median(r["elapsed_us"] for r in correct),
                       complete_p95_us=p95([r["elapsed_us"] for r in correct]))
        if forecast:
            def error(prediction):
                return median(abs(prediction - r["elapsed_us"]) * 100 / r["elapsed_us"] for r in correct)
            limit = p95(ends)
            metrics.update(linear_mdape=error(linear), empirical_mdape=error(median_low(ends)),
                           training_p95_us=limit,
                           within_p95=sum(r["elapsed_us"] <= limit for r in correct))
    return metrics


def writing_with_peer(rows):
    require(len(rows) == 21, "expected a warmup and 20 writing pairs")
    profile = rows[0]["writing_peer"]
    pins = json.loads((Path(__file__).parent / "fixtures/embedded/models.json").read_text())
    require(profile["model"] in pins and profile["sha256"] == pins[profile["model"]]["sha256"]
            and profile["attention"] == "auto" and profile["offload"]["backend"] == "MTL"
            and positive(profile["offload"]["layers"]) and profile["debug"] is False
            and re.fullmatch("[0-9a-f]{40}", profile["native"]), "wrong writing configuration")
    repeated = "prior_periods" in rows[0]["runs"][0]
    arms = {False: [], True: []}
    for trial, row in enumerate(rows):
        require(row["trial"] == trial and row["matched"] is True and len(row["runs"]) == 2
                and row["writing_peer"] == profile and row["lead_us"] == 16000
                and row["hold_us"] == 500000, "wrong writing comparison")
        require(row["runs"][0]["reuse"] == row["runs"][1]["reuse"], "different prepared inputs")
        for position, run in enumerate(row["runs"]):
            advance = (trial + position) % 2 == 1
            require(run["advance"] is advance and run["outcome"] == "Length" and run["tokens"] == 16
                    and positive(run["reuse"].get("PreparedMessage")), "wrong writing path")
            periods = 12 + trial // 2 % 4 if repeated else 0
            for key in ("prior_periods", "notice_us", "spaced", "retries"):
                require((key in run) == repeated, "mixed writing cadences")
            if repeated:
                require(run["prior_periods"] == periods
                        and len(run["notice_us"]) == periods + advance
                        and all(positive(t) and t <= row["lead_us"] for t in run["notice_us"])
                        and type(run["retries"]) is int and run["retries"] >= 0
                        and type(run["spaced"]) is int and 0 <= run["spaced"] <= run["limited"],
                        "inconsistent writing cadence")
            require(all(positive(run[k]) for k in ("worker_us", "visible_us", "complete_us"))
                    and run["visible_us"] <= run["complete_us"]
                    and all(type(run[k]) is int and run[k] >= 0
                            for k in ("lag_us", "overlap_us", "wait_us", "limited"))
                    and run["lag_us"] < row["hold_us"] and run["overlap_us"] <= row["hold_us"] + periods * 8000
                    and positive(run["steps"]) and run["steps"] >= 2
                    and run["limited"] <= min(run["steps"], periods + advance), "inconsistent writing times or peer steps")
            if trial:
                arms[advance].append(run)

    def summary(arm):
        result = {key: p95([r[key] for r in arm])
                  for key in ("visible_us", "complete_us", "worker_us", "overlap_us", "lag_us")}
        if repeated:
            result.update(spaced_turns=sum(r["spaced"] > 0 for r in arm),
                          retries=sum(r["retries"] for r in arm),
                          shortest_notice_us=min(min(r["notice_us"]) for r in arm))
        combined = [r["worker_us"] + r["complete_us"] for r in arm]
        return dict(**result, after_first_us=p95([r["complete_us"] - r["visible_us"] for r in arm]),
                    worker_plus_completion_us=p95(combined),
                    combined_under_100ms=sum(t < 100000 for t in combined),
                    under_100ms=sum(r["complete_us"] < 100000 for r in arm),
                    limited=sum(r["limited"] for r in arm),
                    overlap_free=sum(r["overlap_us"] == 0 for r in arm))

    return dict(reactive=summary(arms[False]), advance=summary(arms[True]),
                earlier_text=sum(b["visible_us"] < a["visible_us"] for a, b in zip(arms[False], arms[True])),
                earlier_finish=sum(b["complete_us"] < a["complete_us"] for a, b in zip(arms[False], arms[True])))


def periodic_deferrals(rows):
    require(len(rows) == 4, "expected four matched pairs")
    model, placement = rows[0]["model"], rows[0]["offload"]
    shape = None
    first = rows[0]["runs"][0]
    fingerprinted = "reply_sha256" in first
    comparison = "advance" in first
    interruptible = first["prefill"]["limited_steps"] > 0
    arms = {False: [], True: []}
    for index, row in enumerate(rows):
        require(row["model"] == model and row["offload"] == placement, "mixed placement or model")
        require(row["period_ns"] == 16_666_667 and row["hold_us"] == 8000, "mixed cadence")
        require(row["pair"] == index and row["matched"] is True and len(row["runs"]) == 2,
                "unmatched pair")
        for position, run in enumerate(row["runs"]):
            require(("reply_sha256" in run) == fingerprinted, "missing reply fingerprint")
            if fingerprinted:
                digest = run["reply_sha256"]
                require(isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest)
                        and digest == row["runs"][0]["reply_sha256"], "different replies")
            arm = (index + position) % 2 == 1
            advance = comparison and arm
            require(("advance" in run) == comparison and run.get("advance", False) is advance,
                    "mixed modes or wrong comparison arm")
            defer = comparison or arm
            require(run["defer"] is defer, "wrong order")
            shape = shape or (run["prompt"], run["tokens"])
            require((run["prompt"], run["tokens"]) == shape and run["outcome"] == "Stop"
                    and all(map(positive, shape)), "changed workload")
            stats = run["prefill"]
            steps = stats["steps"]
            limited = stats["limited_steps"]
            require(stats["adaptive_steps"] == steps and type(limited) is int, "mixed prefill")
            spaced = stats.get("spaced_steps", 0)
            require(type(spaced) is int and 0 <= spaced <= limited <= steps
                    and (not spaced or advance), "inconsistent spaced steps")
            if interruptible:
                require(limited == steps and 0 < stats["max_limited_tokens"] <= 4, "mixed prefill")
            elif advance:
                require(0 < limited < steps and positive(stats["max_limited_tokens"]), "missing limits")
            else:
                require(limited == 0, "unexpected limits")
            require(positive(steps) and run["windows"] and positive(run["release_us"]), "missing work")
            previous, accepted, available, valid, progressed = 0, 0, 0, 0, 0
            early = 0
            for window in run["windows"]:
                require(len(window) == 6 + comparison, "wrong sampling format")
                begin, sent, end, ok, before, after = window[:6]
                observed = window[6] if comparison else sent
                require(all(type(t) is int for t in (begin, sent, observed, end, before, after))
                        and (begin >= 0 or advance and begin >= -16_666)
                        and begin <= sent <= observed <= end and observed >= 0
                        and previous <= before <= after <= steps, "inconsistent window")
                require(type(ok) is bool and (not ok or (defer and begin < 8000)), "invalid acceptance")
                early += ok and sent < 0
                previous = after
                accepted += ok
                if ok:
                    available += 8000 - max(0, begin)
                if end < 8000 and ok == defer:
                    valid += 1
                    progressed += after > before
            require(("terminal_reservation" in run) == advance, "wrong terminal reservation")
            if advance:
                begin, sent, ok = run["terminal_reservation"]
                require(type(begin) is type(sent) is int and -16_666 <= begin <= sent
                        and type(ok) is bool and (not ok or begin < 8000) and early > 0,
                        "invalid terminal reservation or missing advance notice")
                if ok:
                    accepted += 1
                    available += 8000 - max(0, begin)
                    early += sent < 0
            prefill = run["prefill"].get("deferral_overlap_us", 0)
            decode = run["decode"].get("deferral_overlap_us", 0)
            wait = run["waits"]["host_us"]
            require(min(prefill, decode, wait) >= 0 and prefill + decode <= available
                    and prefill + decode + wait <= run["release_us"], "impossible overlap or wait")
            require((accepted > 0) == defer and (prefill + decode + wait > 0) == defer,
                    "missing or unexpected deferral")
            record = dict(release_us=run["release_us"], wait_us=wait, prefill_us=prefill,
                          decode_us=decode, scheduled=len(run["windows"]) + advance,
                          accepted=accepted, sampled=valid, progressed=progressed)
            if comparison:
                record.update(early=early, steps=steps, spaced_steps=spaced,
                              max_step_us=stats["max_step_us"])
            arms[arm].append(record)

    def summary(arm):
        return {key: (median if key.endswith("_us") else sum)(r[key] for r in arm)
                for key in arm[0]}

    if comparison:
        def totals(arm):
            overlap = sum(r["prefill_us"] + r["decode_us"] for r in arm)
            requested = sum(r["accepted"] for r in arm) * 8000
            totals = summary(arm)
            totals["max_step_us"] = max(r["max_step_us"] for r in arm)
            return dict(**totals, overlap_us=overlap, requested_us=requested,
                        release_range_us=[f(r["release_us"] for r in arm) for f in (min, max)],
                        overlap_range_us=[f(r["prefill_us"] + r["decode_us"] for r in arm)
                                          for f in (min, max)],
                        overlap_pct=100 * overlap / requested)
        return dict(policy="interruptible" if interruptible else "responsive",
                    reactive=totals(arms[False]), advance=totals(arms[True]))

    overlap = sum(r["prefill_us"] + r["decode_us"] for r in arms[True])
    requested = sum(r["accepted"] for r in arms[True]) * 8000
    return dict(policy="interruptible" if interruptible else "responsive",
                ordinary=summary(arms[False]), deferred=summary(arms[True]),
                overlap_us=overlap, requested_us=requested, overlap_pct=100 * overlap / requested)


def compare_periodic(before, after):
    base = periodic_deferrals(before)
    current = periodic_deferrals(after)
    require("advance" in base and "advance" in current and base["policy"] == current["policy"],
            "different periodic policies")
    for left, right in zip(before, after):
        require(left["model"] == right["model"] and left["offload"] == right["offload"],
                "different model or placement")
        for a, b in zip(left["runs"], right["runs"]):
            require("reply_sha256" in a and "reply_sha256" in b
                    and all(a[k] == b[k] for k in ("prompt", "tokens", "reply_sha256")),
                    "response equality not established across revisions")
    return dict(model=before[0]["model"], checked_replies=2 * len(before),
                before=base["advance"], after=current["advance"])


def emergency(rows):
    """Five fresh launches per model, each interrupted during prefill and decode."""
    expected = set(product(("qwen", "llama"), range(1, 6), ("prefill", "decode")))
    require(len(rows) == len(expected), "incomplete emergency runs")
    binary = rows[0]["binary_sha256"]
    require(re.fullmatch(r"[0-9a-f]{64}", binary), "invalid emergency binary")
    for row in rows:
        key = (row["model"], row["launch"], row["phase"])
        require(key in expected and type(row["launch"]) is int, "duplicate or invalid emergency case")
        expected.remove(key)
        require(row["binary_sha256"] == binary and positive(row["cooperative_steps"]),
                "emergency case mixed builds or reached no work")
        events = row["text_events"]
        require(type(events) is int and (events == 0 if row["phase"] == "prefill" else events > 0),
                "wrong emergency phase")
    return dict(launches_per_model=5, interruptions=len(rows), binary_sha256=binary)


def summarize(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    require(rows, "empty file")
    if "writing_peer" in rows[0]:
        return dict(file=path.name, pairs=20, metrics=writing_with_peer(rows))
    if "period_ns" in rows[0]:
        return dict(file=path.name, pairs=4, metrics=periodic_deferrals(rows))
    if "poll" in rows[0]:
        return dict(file=path.name, trials=30, metrics=cpu_polling(rows))
    if "boundary" in rows[0] and "stop" in rows[0]:
        return dict(file=path.name, metrics=retained_stops(rows))
    if "meta" in rows[0] and "expected" in rows[0]:
        return dict(file=path.name, metrics=digit_completion(rows))
    if "selected" in rows[0] and "validation" in rows[0]:
        return dict(file=path.name, trials=60, metrics=checked_labels(rows))
    if "responsive" in rows[0] and "first_text" in rows[0]:
        summary = dict(file=path.name, trials=60, metrics=measured_prefill(rows))
        if "holdout" in summary["metrics"]:
            cancellations = sum("cancel" in row and row["cancel"] > 0 for row in rows)
            summary.update(held_out_pairs=34, planned_cancellations=cancellations)
        return summary
    if path.name == "emergency.jsonl":
        return dict(file=path.name, metrics=emergency(rows))
    if path.name == "host-pressure.jsonl":
        return dict(file=path.name, metrics=pressure(rows))
    if "interrupted" in rows[0] and "expired" in rows[0]:
        return dict(file=path.name, metrics=prompt_deadlines(rows))
    if "growth_routes" in rows[0]:
        return dict(file=path.name, **growth_routes([rows]))
    if "prompt_routes" in rows[0]:
        return dict(file=path.name, trials=len(rows) - 1, metrics=prompt_routes(rows))
    if "fast_first" in rows[0]:
        return dict(file=path.name, trials=len(rows) // 4 - 1, metrics=first_text(rows))
    if "loaded_first" in rows[0]:
        require(len(rows) >= 21, "need at least 20 measured pairs")
        return dict(file=path.name, trials=len(rows) - 1, metrics=fairness(rows))
    cancel = "phase" in rows[0]
    trials = len(rows) // (2 if cancel else 4) - 1
    require(trials >= 20, "need at least 20 measured trials")
    metrics = (cancellation if cancel else history)(rows, trials)
    summary = dict(file=path.name, trials=trials, metrics=metrics)
    if cancel and "policy" in rows[0]:
        summary["policy"] = rows[0]["policy"]
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", type=Path)
    series = parser.add_mutually_exclusive_group()
    series.add_argument("--compare-periodic", action="store_true",
                        help="compare earlier and later periodic runs with reply fingerprints")
    series.add_argument("--growth-series", action="store_true",
                        help="pool at least 100 growing user prefix trials from three or more launches")
    series.add_argument("--warm-series", action="store_true",
                        help="pool three or more matched first-sample launches of one model")
    args = parser.parse_args()
    if args.compare_periodic:
        require(len(args.records) == 2, "expected earlier and later archives")
        launches = [[json.loads(line) for line in path.read_text().splitlines()] for path in args.records]
        print(json.dumps(compare_periodic(*launches)))
    elif args.growth_series:
        launches = [[json.loads(line) for line in path.read_text().splitlines()] for path in args.records]
        require(len(launches) >= 3 and sum(len(rows) - 1 for rows in launches) >= 100,
                "need three launches and 100 growing prompt comparisons")
        print(json.dumps(growth_routes(launches)))
    elif args.warm_series:
        print(json.dumps(history_series(args.records)))
    else:
        for path in args.records:
            print(json.dumps(summarize(path)))
