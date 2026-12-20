"""Verify the two-window input-size decision and the forecasts frozen before dispatch."""
import argparse
import json
from pathlib import Path
from statistics import median, median_low

from independent_replies import CONTEXTS, check_native, forecast, read
from resident_prefix import MODELS, NATIVE, PINS
from responsiveness import p95, positive, require


def prompt(i):
    j = max(0, i-1)//2
    if i <= 60:
        color = "red blue green black white".split()[j%5]
        animal = "dog cat fox horse bird rabbit".split()[j//5]
        suffix = "" if i%2 else " at the other end of the garden"
        text = f"The {color} {animal} is waiting near the gate{suffix}."
    else:
        color = "gray pink brown".split()[j%3]
        animal = "cow sheep bear duck goat".split()[(j-30)//3]
        suffix = "" if i%2 else " on the far side of the river"
        text = f"A {color} {animal} is standing by the bridge{suffix}."
    return "Repeat exactly this sentence and nothing else: " + text


def duration(us):
    return dict(secs=us // 1_000_000, nanos=(us % 1_000_000)*1000)


def nearest(rows, bucket):
    for radius in (0, 1):
        times = [r["completion_us"] for r in rows if abs(r["input_bucket"] - bucket) <= radius]
        if len(times) >= 10:
            return median_low(times), len(times)
    return None


def errors(window):
    baseline, local = [], []
    for i, row in enumerate(window):
        other = window[:i] + window[i+1:]
        fit = nearest(other, row["input_bucket"])
        if fit is None:
            return None
        actual = row["completion_us"]
        baseline.append(10_000 * abs(median_low(r["completion_us"] for r in other) - actual) // actual)
        local.append(10_000 * abs(fit[0] - actual) // actual)
    return median_low(baseline), median_low(local)


def forward_error(older, newer):
    values = []
    for r in newer:
        estimate = nearest(older, r["input_bucket"])
        if estimate is None:
            return None
        actual = r["completion_us"]
        values.append(abs(estimate[0] - actual) * 10_000 // actual)
    values.sort()
    return (values[14] + values[15] + 1) // 2


def predict(rows, bucket, guarded):
    if len(rows) < 60:
        return None, None
    ordinary = median_low(r["completion_us"] for r in rows)
    windows = [errors(rows[:30]), errors(rows[30:])]
    fit = nearest(rows, bucket)
    if None in windows or fit is None:
        return None, ordinary
    applied = all(base > 0 and local * 10 <= base * 9 for base, local in windows)
    report = dict(completion=duration(fit[0]), samples=fit[1], applied=applied,
                  baseline_error_bps=[pair[0] for pair in windows],
                  local_error_bps=[pair[1] for pair in windows])
    if guarded:
        error = forward_error(rows[:30], rows[30:])
        report["forward_error_bps"] = error
        report["applied"] = applied and error is not None and error < 1500
    return report, fit[0] if report["applied"] else ordinary


def assess(train, held):
    typical = median_low(r["completion_us"] for r in train)
    def error(estimate):
        return median(100 * abs(estimate(r) - r["completion_us"]) / r["completion_us"] for r in held)

    def latency(turns):
        elapsed = [r["reading"]["elapsed_us"] for r in turns]
        after_first = [r["completion_us"] - r["first_us"] for r in turns]
        return dict(first_p95_us=p95([r["first_us"] for r in turns]),
                    caller_p95_us=p95(elapsed), caller_under_100=sum(t < 100_000 for t in elapsed),
                    after_first_median_us=median(after_first),
                    after_first_over_budget=sum(t >= 100_000 for t in after_first))

    guarded = {r["input_bucket"]: predict(train, r["input_bucket"], True)[1] for r in held}
    return dict(baseline_error=error(lambda r: typical), forecast_error=error(lambda r: r["estimate"]),
                forward_error_bps=forward_error(train[:30], train[30:]),
                guarded_replay_error=error(lambda r: guarded[r["input_bucket"]]),
                coverage=sum(r["estimate"] is not None for r in held),
                applied=sum(r["forecast"].get("size_estimate", {}).get("applied", False) for r in held),
                forecast_p95_us=p95([r["forecast_ns"] for r in held])/1000,
                latency=latency(held),
                by_tokens={n: latency([r for r in held if r["tokens"] == n]) for n in (9, 16)},
                completion_by_bucket={b: median_low(r["completion_us"] for r in held
                                                   if r["input_bucket"] == b)
                                      for b in sorted({r["input_bucket"] for r in held})})


def check(rows, name, metal, guarded):
    require(len(rows) == 183, "warmup, 90 pairs and metadata required")
    meta = rows[-1]
    require(meta["native"] == NATIVE and meta["model"] == name
            and meta["file"] == PINS[MODELS[name]]["sha256"], "identity")
    require((meta["cap"], meta["expected"], meta["context_tokens"]) == (32, 12, 2048), "limits")
    gpu = meta["offload"]
    if metal:
        require(gpu["backend"] == "MTL" and gpu["layers"] == gpu["total"] == 29, "Metal placement")
    else:
        require(gpu["layers"] == 0, "CPU placement")
    train = {c: [] for c in CONTEXTS}
    held = {c: [] for c in CONTEXTS}
    for i in range(91):
        bucket = (len(prompt(i).encode())+15)//16
        order = CONTEXTS if (i//2 + (name == "qwen")) % 2 else CONTEXTS[::-1]
        for context, original in zip(order, rows[i*2:i*2+2]):
            row = original.copy()
            require(row["tokens"] == (9 if i % 2 else 16), "output length")
            require(row["input_bucket"] == bucket and positive(row["forecast_ns"]), "input size or timer")
            check_native(row, i, context, name)
            pool = train[context]
            report = dict(version=1, verified_load=True, expected_context=context, max_tokens=32,
                          outcome=forecast(pool))
            local = None
            estimate = None
            if len(pool) == 60:
                local, estimate = predict(pool, bucket, guarded)
                if local is not None:
                    report["size_estimate"] = local
            elif len(pool) >= 30:
                estimate = median_low(r["completion_us"] for r in pool)
            require(row["forecast"] == report, "forecast or window errors")
            require(row["prediction"] == (None if estimate is None else duration(estimate)), "prediction")
            row["estimate"] = estimate
            if i:
                (pool if i <= 60 else held[context]).append(row)
    return {c: assess(train[c], held[c]) for c in CONTEXTS}


def replay(directory, guarded):
    return {prefix + name: check(read(directory / f"{prefix}{name}.jsonl"), name, bool(prefix), guarded)
            for prefix in ("", "metal-") for name in MODELS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--initial", action="store_true", help="check measurements before forward validation")
    args = parser.parse_args()
    print(json.dumps(replay(args.directory, not args.initial), indent=2))
