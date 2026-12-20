"""Replay paired turns with no user text available at preparation time."""
import argparse
import json
from pathlib import Path

from resident_message import read, scores
from resident_prefix import MODELS, PREFIXES, RESULTS, check_append, check_controller, check_profile, metric
from responsiveness import adaptive_steps, positive, require

ROOT = RESULTS / "opening"
OPENINGS = {"qwen3-0.6b": 6, "llama-3.2-3b-instruct": 5}
LAUNCHES = {"first": 5, "series1": 20, "series2": 20, "confirmed": 20}


def check_worker(worker, baseline, extra):
    require(isinstance(worker, dict) and worker["restored"] == baseline
            and worker["report"] == dict(status="Prepared", tokens=baseline + extra, bytes=0)
            and positive(worker["elapsed_us"]), "wrong preparation")
    stats = worker["prefill"]
    adaptive_steps(stats, 1)
    require(stats["batch_tokens"] == [extra]
            and stats["max_step_us"] == worker["timing"]["cooperative_prefill_us"],
            "wrong opening batch")
    check_controller(worker["timing"], worker["elapsed_us"])


def replay(rows, model, trials):
    require(positive(trials) and len(rows) == 2 * (trials + 1), "incomplete pairs")
    profile = check_profile(rows, model)
    baseline, extra = PREFIXES[model][0], OPENINGS[model]
    ordinary, opening, workers = [], [], []
    last = 0
    for i, row in enumerate(rows):
        trial, position = divmod(i, 2)
        prepared = (trial + position) % 2
        require(row["profile"] == profile and type(row["trial"]) is int and row["trial"] == trial
                and row["case"] == ("opening" if prepared else "ordinary"), "wrong trial or profile")
        report, worker = row["report"], row["worker"]
        require(positive(report["request_id"]) and report["request_id"] > last, "reordered request")
        last = report["request_id"]
        if prepared:
            check_worker(worker, baseline, extra)
        else:
            require(worker is None, "unexpected preparation")
        kept = baseline + prepared * extra
        require(report["kv_reuse"] == {"WarmAppend": kept}, "wrong retained prefix")
        check_append(row, kept)
        if trial:
            (opening if prepared else ordinary).append(row)
            if prepared:
                workers.append(worker["elapsed_us"])
    result = dict(trials=trials, worker_tokens=extra, worker_us=scores(workers))
    for case, group in (("ordinary", ordinary), ("opening", opening)):
        result[case] = dict(sample_us=scores([r["decode"]["first_sample"]["sample_us"] for r in group]),
                            prefill_us=scores([r["controller"]["cooperative_prefill_us"] for r in group]))
    for key in ("caller_visible_us", "caller_complete_us"):
        base = [r[key] for r in ordinary]
        times = [r[key] for r in opening]
        serial = [a + b for a, b in zip(times, workers)]
        result[key] = dict(ordinary=scores(base), opening=metric(times, base), serial=metric(serial, base))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT)
    root = parser.parse_args().directory
    for launch, trials in LAUNCHES.items():
        for tag, model in MODELS.items():
            path = root / f"{launch}-{tag}.jsonl"
            print(json.dumps(dict(file=path.name, **replay(read(path), model, trials))))
