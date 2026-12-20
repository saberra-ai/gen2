"""Compare short writing requests across two Gen2 Metal builds."""
import argparse
import json
import re
from pathlib import Path
from statistics import median
from subprocess import run
from os import environ

from resident_prefix import MODELS, check_device
from responsiveness import p95, positive, require

TOPICS = ("rain", "snow", "music", "fire", "light", "birds")
PAIRS = 6


def launches():
    for pair in range(PAIRS):
        for flag in ((0, 1) if pair % 2 == 0 else (1, 0)):
            yield pair, flag


def measure(output, binaries, model, name):
    scratch = output.with_suffix(".tmp")
    with output.open("x") as stream:
        for pair, flag in launches():
            env = dict(environ, PIO_TEST_MODEL=str(model), GEN2_FIRST_TEXT_MODEL=MODELS[name],
                       GEN2_WARM_ATTENTION="auto", PIO_SCHEDULER_TRIALS=str(len(TOPICS)),
                       GEN2_LATENCY_OUTPUT=str(scratch))
            run([binaries[flag].resolve(), "--ignored", "--exact", "message::short_writing",
                 "--test-threads=1"], env=env, check=True)
            rows = [json.loads(line) for line in scratch.read_text().splitlines()]
            require(len(rows) == len(TOPICS) + 1, "incomplete launch")
            for row in rows:
                print(json.dumps(dict(row, pair=pair), separators=(",", ":")), file=stream)
            stream.flush()
            scratch.unlink()


def compare(rows, name):
    require(len(rows) == PAIRS * 2 * (len(TOPICS) + 1), "incomplete comparison")
    it = iter(rows)
    check_device(rows[0]["profile"], MODELS[name])
    samples = ({}, {})
    for pair, flag in launches():
        for trial in range(len(TOPICS) + 1):
            row = next(it)
            require(row["profile"] == rows[0]["profile"] and row["pair"] == pair
                    and row["short_prefill"] is bool(flag) and row["trial"] == trial
                    and row["topic"] == TOPICS[trial % len(TOPICS)], "unexpected build or workload")
            added, stats = row["added"], row["prefill"]
            require(positive(row["retained"]) and positive(added) and 33 <= added <= 48
                    and stats["batch_tokens"] == [added] and stats["steps"] == 1,
                    "expected one short warm append")
            require(row["tokens"] == 16 and re.fullmatch("[0-9a-f]{64}", row["sha256"])
                    and positive(row["first_us"]) and positive(row["complete_us"])
                    and positive(row["release_us"])
                    and row["first_us"] <= row["complete_us"] <= row["release_us"],
                    "invalid 16-token reply")
            samples[flag][pair, trial] = row
    for key, row in samples[0].items():
        require(all(row[k] == samples[1][key][k] for k in ("retained", "added", "sha256")),
                "input shape or greedy text changed")
    return {metric: summarize(samples, metric) for metric in ("first_us", "after_first_us", "complete_us")}


def summarize(samples, metric):
    def value(row):
        if metric == "after_first_us":
            return row["complete_us"] - row["first_us"]
        return row[metric]

    control, short = [[value(row) for (_, trial), row in arm.items() if trial] for arm in samples]
    changes = [b - a for a, b in zip(control, short)]
    return dict(pairs=len(changes), median=list(map(median, (control, short))),
                p95=list(map(p95, (control, short))), delta=median(changes),
                faster=sum(d < 0 for d in changes),
                under_100ms=[sum(t < 100000 for t in times) for times in (control, short)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=MODELS)
    parser.add_argument("file", type=Path)
    parser.add_argument("--run", nargs=3, type=Path, metavar=("CONTROL", "SHORT", "MODEL"))
    args = parser.parse_args()
    if args.run:
        measure(args.file, args.run[:2], args.run[2], args.name)
    print(json.dumps(compare([json.loads(s) for s in args.file.read_text().splitlines()], args.name)))
