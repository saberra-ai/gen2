"""Replay the paired Metal generation and retrieval runs."""

import json
import re
from pathlib import Path
from statistics import median

from responsiveness import p95, positive, require

ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT / "results/embedded/latency/retrieval/paired.jsonl"
MODELS = {
    "text": json.loads((ROOT / "fixtures/embedded/models.json").read_text())["qwen3-0.6b"]["sha256"],
    "embedding": "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439",
    "ranking": "e186a244ed455b4ab66ec64339ce7427a6ae13f5c0b5e544de96e50f0f8b3673",
}


def validate(rows):
    require(len(rows) == 20, "expected ten paired launches")
    binary = rows[0]["sha256"]["binary"]
    require(re.fullmatch("[0-9a-f]{64}", binary), "missing binary digest")
    for i, run in enumerate(rows):
        shared = i % 4 in (1, 2)
        require(run["pair"] == 1 + i // 2 and run["shared"] is shared, "pair order")
        require(run["scope"] == ("GenerationAndRetrieval" if shared else "Off"), "scope")
        require(run["debug"] is False and run["sha256"] == dict(MODELS, binary=binary), "build")
        require(run["native"] == "8642541b255bfb5dc39cd351a178be09013a55d6", "native revision")
        require(run["device"] == rows[0]["device"] and "layers: 29, total: 29" in run["device"]
                and 'Some("MTL")' in run["device"] and "Apple M4 Pro" in run["device"], "device")
        require(run["texts"] == 384 and run["documents"] == 192, "retrieval counts")
        require(positive(run["embedding_us"]) and positive(run["ranking_us"]), "worker time")
        for phase in ("idle", "busy"):
            require(len(run[phase]) == 10, "incomplete phase")
            for row in run[phase]:
                require(row["prompt"] == 38 and row["output"] == 4, "token counts")
                require(positive(row["visible_us"]) and positive(row["finished_us"])
                        and type(row["queue_us"]) is int
                        and 0 <= row["queue_us"] <= row["visible_us"] <= row["finished_us"], "clock")
        require(all(type(r["both_running"]) is bool for r in run["busy"]), "overlap flag")
        grants = [r["retrieval_grants"] for r in run["busy"]]
        before, after = run["before"], run["after"]
        if not shared:
            require(before is after is None and grants == [None] * 10, "unrestricted grants")
            continue
        require(all(s["busy"] is False and s["waiters"] == 0 for s in (before, after)), "leaked grant")
        require(before["retrieval_grants"] == 2 and after["retrieval_grants"] == 242
                and after["grants"] - before["grants"] >= 250, "missing grants")
        require(all(positive(g) and 2 <= g <= 242 for g in grants)
                and grants == sorted(grants) and grants[-1] > 2, "worker progress")
        require(after["contended_grants"] > before["contended_grants"]
                and after["max_wait_us"] > 0 and after["max_held_us"] > 0, "contention")


def spread(times):
    return " / ".join(f"{f(times) / 1000:.2f}" for f in (median, min, max))


def report(rows):
    validate(rows)
    off = [r for r in rows if not r["shared"]]
    shared = [r for r in rows if r["shared"]]
    print("Times in ms. Launch statistics show median / min / max.")
    for runs in (off, shared):
        print(runs[0]["scope"], "both unfinished", sum(r["both_running"] for x in runs for r in x["busy"]))
        for phase in ("idle", "busy"):
            for key in ("visible_us", "finished_us", "queue_us"):
                groups = [[r[key] for r in x[phase]] for x in runs]
                times = [t for g in groups for t in g]
                print(phase, key, "pooled median %.2f p95 %.2f under 100 %d" %
                      (median(times)/1000, p95(times)/1000, sum(t < 100000 for t in times)),
                      "launch medians", spread([median(g) for g in groups]))
        for key in ("embedding_us", "ranking_us"):
            print(key, spread([x[key] for x in runs]))
    for key in ("max_wait_us", "max_held_us"):
        print(key, spread([x["after"][key] for x in shared]))
    for key in ("visible_us", "finished_us"):
        def busy_time(run):
            return median(r[key] for r in run["busy"])
        deltas = [busy_time(b) - busy_time(a) for a, b in zip(off, shared)]
        print("paired busy", key, spread(deltas), "shared faster", sum(d < 0 for d in deltas))


if __name__ == "__main__":
    report([json.loads(line) for line in SAMPLES.read_text().splitlines()])
