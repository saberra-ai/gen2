"""Check warm appends or interrupted preparations, including unscored trial zero."""
import argparse
import json
from pathlib import Path
from statistics import median

from responsiveness import adaptive_steps, p95, positive, require

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results/embedded/latency/resident"
NATIVE = (HERE.parent / "vendor/llama-cpp-sys-2/native-revision").read_text().strip()
PINS = json.loads((HERE / "fixtures/embedded/models.json").read_text())
MODELS = {"qwen": "qwen3-0.6b", "llama": "llama-3.2-3b-instruct"}
PREFIXES = {"qwen3-0.6b": (2043, 2078, 2061), "llama-3.2-3b-instruct": (2048, 2082, 2065)}
CASES = ("ordinary", "prepared", "revoked", "edited")


def check_controller(clock, elapsed, steps=1, cancelled=False):
    start, work, end = (clock[k] for k in ("started_us", "cooperative_prefill_us", "slot_released_us"))
    require(type(start) is int and start >= 0 and positive(work) and positive(end)
            and start + work <= end <= elapsed and (clock["cancel_to_release_us"] is None) == (not cancelled)
            and positive(clock["cooperative_steps"]) and clock["cooperative_steps"] == steps,
            "invalid controller timing or work")


def check_hint(row, model, steps):
    case = row["case"]
    baseline, boundary, edited = PREFIXES[model]
    worker, revoke = row["worker_us"], row["revoke_us"]
    prepared, restored = row["prepared_tokens"], row["restored_tokens"]
    require(all(type(v) is int and v >= 0 for v in (worker, revoke, prepared, restored))
            and (case == "revoked" or revoke == 0), "invalid preparation or revoke")
    if case == "ordinary":
        require(worker == prepared == restored == 0 and row["worker_timing"] is None,
                "ordinary turn did preparation")
    else:
        require(prepared == boundary and restored == baseline, "wrong worker token counts")
        check_controller(row["worker_timing"], worker, steps)
    reused = {"ordinary": baseline, "revoked": baseline, "prepared": boundary, "edited": edited}[case]
    require(row["report"]["kv_reuse"] == {"WarmAppend": reused}, "wrong retained prefix")
    return reused


def check_foreground(row, reused):
    require(row["prompt_tokens"] == row["report"]["prompt_tokens"]
            and positive(row["completion_tokens"])
            and row["completion_tokens"] == row["report"]["completion_tokens"], "inconsistent counts")
    check_append(row, reused)


def check_append(row, reused):
    report, decode, stats = row["report"], row["decode"], row["prefill"]
    plan = report["plan"]
    memory = plan["load"]["snapshot"]["memory"]
    require(memory["concurrent_sessions"] == 1 and memory["context_tokens"] == 4096
            and plan["priority"] == "Foreground" and plan["max_tokens"] == 4
            and plan["active_messages"] == plan["session_revision"] == 2
            and plan["staged_messages"] == 1 and plan["grammar"] is False
            and report["prompt_tokens"] == 2090,
            "unexpected session or templated prompt")
    require(row["correct"] is True and positive(report["completion_tokens"]) and report["completion_tokens"] == 1
            and report["outcome"] == "Stop" and report["text_events"] == 1
            and report["first_reasoning_us"] is report["first_tool_call_us"] is None
            and decode["pulls"] == 2, "unexpected answer or decode work")
    check_times(row)
    adaptive_steps(stats, 0)
    require(stats["steps"] == 1 and stats["batch_tokens"] == [2090 - reused]
            and stats["measured_steps"] == stats["measured_tokens"] == stats["first_text_requests"] == 0
            and stats["max_step_us"] == row["controller"]["cooperative_prefill_us"],
            "wrong foreground work")
    check_controller(row["controller"], row["caller_release_us"])


def check_times(row):
    report, decode = row["report"], row["decode"]
    visible, complete, release = (row[k] for k in ("caller_visible_us", "caller_complete_us", "caller_release_us"))
    backend, first, elapsed = (report[k] for k in ("backend_first_token_us", "first_visible_us", "elapsed_us"))
    sample = decode["first_sample"]
    require(all(positive(v) for v in (visible, complete, release, backend, first, elapsed,
                                      decode["first_us"], decode["max_us"], decode["total_us"],
                                      sample["sample_us"], sample["advance_us"]))
            and sample["sample_us"] + sample["advance_us"] <= decode["first_us"]
            <= decode["max_us"] <= decode["total_us"] <= elapsed <= complete
            and decode["first_us"] <= backend <= first <= visible <= complete <= release
            and first <= elapsed, "invalid foreground timing")


def metric(times, baseline):
    changes = [t - b for t, b in zip(times, baseline)]
    return dict(median=median(times), p95=p95(times), under_100_ms=sum(t < 100_000 for t in times),
                paired_delta_vs_ordinary=median(changes), faster=sum(t < 0 for t in changes))


def summarize(samples, ordinary):
    first = samples[0]
    result = dict(reused_tokens=first["report"]["kv_reuse"]["WarmAppend"],
                  foreground_tokens=first["prefill"]["max_adaptive_tokens"],
                  worker_tokens=first["prepared_tokens"] - first["restored_tokens"])
    for key in ("caller_visible_us", "caller_complete_us", "worker_us", "revoke_us"):
        result[key] = metric([s[key] for s in samples], [s[key] for s in ordinary])
    for key in ("visible_us", "complete_us"):
        serial = [s["worker_us"] + s["revoke_us"] + s["caller_" + key] for s in samples]
        result["serial_" + key] = metric(serial, [s["caller_" + key] for s in ordinary])
    for key in ("sample_us", "advance_us"):
        result[key] = p95([s["decode"]["first_sample"][key] for s in samples])
    return result


def replay(rows, model, trials=20, single_batch=False):
    require(positive(trials) and len(rows) == len(CASES) * (trials + 1),
            "expected one warmup and all scored trials")
    profile = check_profile(rows, model)
    scored = {case: [] for case in CASES}
    last_id = 0
    answer = rows[0]["answer"]
    require(isinstance(answer, str) and answer.strip().rstrip(".").lower() == "apple", "wrong answer")
    for i, row in enumerate(rows):
        trial, position = divmod(i, len(CASES))
        case = CASES[(position + trial) % len(CASES)]
        require(row["profile"] == profile and type(row["trial"]) is int
                and row["trial"] == trial and row["case"] == case, "mixed profile or wrong rotation")
        require(row["answer"] == answer, "answer mismatch")
        report = row["report"]
        require(positive(report["request_id"]) and report["request_id"] > last_id,
                "duplicate or reordered request")
        last_id = report["request_id"]
        reused = check_hint(row, model, 1 if single_batch else 5)
        check_foreground(row, reused)
        if trial:
            scored[case].append(row)
    return dict(profile=profile, trials=trials,
                cases={case: summarize(samples, scored["ordinary"]) for case, samples in scored.items()})


def check_profile(rows, model):
    profile = rows[0]["profile"]
    check_device(profile, model)
    require(profile["history"] == 2048 and profile["addition"] == 32, "unexpected history or addition")
    return profile


def check_device(profile, model):
    check_metal(profile, model)
    require(profile["attention"] == "auto", "expected automatic attention")


def check_metal(profile, model):
    offload = profile["offload"]
    require(profile["model"] == model and profile["sha256"] == PINS[model]["sha256"]
            and profile["native"] == NATIVE and profile["debug"] is False
            and offload["backend"] == "MTL" and offload["device"] == "Apple M4 Pro" and offload["layers"] == 29
            and offload["layers"] == offload["total"], "expected pinned release Metal workload")


def interruptions(rows, model, trials=20):
    require(positive(trials) and len(rows) == 2 * (trials + 1), "incomplete interruption pairs")
    profile = check_profile(rows, model)
    baseline, boundary, _ = PREFIXES[model]
    expected = [8] * 4 + [boundary - baseline - 32]
    releases, waits, workers, longest = [], [], [], []
    for i, row in enumerate(rows):
        trial, complete = divmod(i, 2)
        require(row["profile"] == profile and type(row["trial"]) is int
                and row["trial"] == trial and row["interrupt"] is (not complete)
                and row["status"] == ("Prepared" if complete else "Revoked")
                and row["restored"] == baseline and row["tokens"] == (boundary if complete else 0),
                "unexpected preparation or trial")
        stats, clock, duration = row["stats"], row["timing"], row["worker_us"]
        steps = stats["steps"]
        adaptive_steps(stats, steps)
        check_controller(clock, duration, steps, not complete)
        require(stats["batch_tokens"] == expected[:steps] and (steps == 5 if complete else steps <= 4)
                and stats["first_text_requests"] == stats["measured_tokens"] == stats["measured_steps"] == 0
                and stats["max_step_us"] <= clock["cooperative_prefill_us"] <= steps * stats["max_step_us"],
                "unexpected preparation work")
        wait = row["cancel_to_wait_us"]
        if complete:
            require(wait is None, "cancelled successful worker")
            if trial:
                workers.append(duration)
                longest.append(stats["max_step_us"])
        else:
            release = clock["cancel_to_release_us"]
            require(type(wait) is type(release) is int and 0 <= release <= wait <= duration
                    and release <= clock["slot_released_us"] - clock["started_us"], "invalid withdrawal")
            if trial:
                releases.append(release)
                waits.append(wait)

    def summary(times):
        return dict(median=median(times), p95=p95(times), maximum=max(times))
    return dict(profile=profile, trials=trials, cancel_to_release_us=summary(releases),
                cancel_to_wait_us=summary(waits), under_20_ms=sum(t < 20_000 for t in releases),
                worker_us=summary(workers), longest_step_us=summary(longest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--directory", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--single-batch", action="store_true", help="replay the earlier one-step build")
    group.add_argument("--interruptions", action="store_true", help="check cancellation and re-preparation")
    args = parser.parse_args()
    directory = args.directory or (RESULTS if args.single_batch else RESULTS / "capped")
    results = {}
    for name, model in MODELS.items():
        suffix = "-interrupt" if args.interruptions else ""
        path = directory / f"{name}{suffix}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if args.interruptions:
            results[name] = interruptions(rows, model, args.trials)
        else:
            results[name] = replay(rows, model, args.trials, args.single_batch)
    print(json.dumps(results, indent=2))
