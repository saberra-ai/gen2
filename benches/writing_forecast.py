"""Replay paired writing trials and score predictions made before dispatch."""
import argparse
import json
import re
from pathlib import Path
from statistics import median, median_low

from resident_prefix import MODELS, NATIVE, PINS, RESULTS
from responsiveness import p95, positive, require

SAVED = RESULTS / "writing"
TRAIN, CHECK = 60, 30
SHAPES = {"qwen": (13, 44, 57), "llama": (42, 67, 79)}


def duration(us):
    return dict(secs=us // 1_000_000, nanos=us % 1_000_000 * 1000)


def forecast(training):
    good = [r for r in training if r["accepted"]]
    if len(good) < 30:
        return None
    first = [r["first_report_us"] for r in good]
    end = [r["elapsed_us"] for r in good]
    return dict(successes=len(good), failures=len(training) - len(good), cancellations=0,
                first_visible_p50=duration(median_low(first)), first_visible_p95=duration(p95(first)),
                completion_p50=duration(median_low(end)), completion_p95=duration(p95(end)))


def check_timing(row):
    first, end = row["first_report_us"], row["elapsed_us"]
    decode = row["decode"]
    require(positive(first) and first <= end and 0 < row["first_us"] <= row["wall_us"]
            and row["all_us"] >= row["prep_us"] + row["wall_us"] and row["wall_us"] >= end,
            "invalid delivery clocks")
    require(positive(decode["pulls"]) and 0 <= decode["first_us"] <= decode["max_us"]
            <= decode["total_us"] <= end and "draft" not in decode, "invalid backend clocks")
    cost = row["measurement"]
    if row["accepted"]:
        sample = cost["Success"]
        require(positive(sample["setup_us"]) and sample["decode_intervals"] == 0
                and sample["validation_us"] == 0 and sample["energy_microjoules"] is None
                and 0 <= sample["queue_us"] <= first
                and sample["queue_us"] + sample["first_visible_us"] == first
                and first + sample["remaining_decode_us"] == end, "invalid whole reply")
    else:
        require(row["accepted"] is False and cost == "Failed", "unqualified success")


def check(profile, rows, name, korean):
    model = MODELS[name]
    require(profile["model"] == model and profile["sha256"] == PINS[model]["sha256"]
            and profile["native"] == NATIVE and profile["korean"] is korean
            and profile["debug"] is False and profile["warm"] is True
            and profile["offload"] == dict(backend="MTL", device="Apple M4 Pro", layers=29, total=29)
            and profile["context"] == 2048 and profile["expected"] == 16, "different build or model")
    require(len(rows) == 2 * (1 + TRAIN + CHECK), "incomplete pairs")
    retained, en, ko = SHAPES[name]
    prompt = ko if korean else en
    training = {False: [], True: []}
    for i, row in enumerate(rows):
        index, position = divmod(i, 2)
        prepared = position == index % 2
        topic = max(0, index - 1) % 6 + 6 * (index > TRAIN)
        require(row["index"] == index and row["topic"] == topic and row["prepared"] is prepared
                and row["prompt"] == prompt and row["retained"] == (prompt if prepared else retained)
                and (positive(row["prep_us"]) if prepared else row["prep_us"] == 0), "wrong pair")
        require(positive(row["events"]) and 0 < row["tokens"] <= 16
                and (row["stop"] == "Stop" or row["stop"] == "Length" and row["tokens"] == 16)
                and re.fullmatch("[a-f0-9]{64}", row["text_hash"]), "invalid output")
        check_timing(row)
        require(row["forecast"] == forecast(training[prepared]), "forecast differs from past evidence")
        if 1 <= index <= TRAIN:
            training[prepared].append(row)
    return training, rows[2 * (TRAIN + 1):]


def summarize(training, held):
    qualified = [r for r in training if r["accepted"]]
    ordinary = sum(r["tokens"] == r["events"] for r in qualified)
    errors = []
    for key, clock in [("first_visible_p50", "first_report_us"), ("completion_p50", "elapsed_us")]:
        values = []
        for row in held:
            if row["forecast"]:
                d = row["forecast"][key]
                estimate = d["secs"] * 1_000_000 + d["nanos"] // 1000
                values.append(100 * abs(estimate - row[clock]) / row[clock])
        errors.append(round(median(values), 2) if values else None)
    return dict(accepted=len(qualified), one_event_per_token=ordinary,
                forecast_count=sum(r["forecast"] is not None for r in held),
                median_abs_pct_error=errors, held_accepted=sum(r["accepted"] for r in held),
                p95_us={k: p95([r[k] for r in held]) for k in ("prep_us", "first_us", "wall_us", "all_us")},
                backend_p95_us=p95([r["decode"]["total_us"] for r in held]))


def replay(directory):
    for name in MODELS:
        for language in ("en", "ko"):
            tag = f"{name}-{language}"
            profile, *rows = map(json.loads, (directory / f"{tag}.jsonl").read_text().splitlines())
            training, held = check(profile, rows, name, language == "ko")
            different = sum(a["text_hash"] != b["text_hash"] for a, b in zip(held[::2], held[1::2]))
            for prepared in (False, True):
                arm = [r for r in held if r["prepared"] == prepared]
                yield dict(tag=tag, prepared=prepared, different=different,
                           **summarize(training[prepared], arm))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=SAVED)
    for result in replay(parser.parse_args().directory):
        print(json.dumps(result))
