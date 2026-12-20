"""Check in-flight forecasts and measure actual response times on the same requests."""
import argparse
import json
from pathlib import Path
from statistics import median

from resident_prefix import MODELS
from responsiveness import p95, positive, require
from retained_forecast import SAVED, TRAIN, frozen, times, verify

LIVE = SAVED / "live"


def checked(rows, name, *, complete=False):
    held = verify(rows, name, complete=complete)
    train = rows[:2 * TRAIN]
    profiles = {p: frozen([r for r in train if r["prepared"] == p]) for p in (False, True)}
    for row in rows:
        live = row["live"]
        boundary = live["boundary"]
        observed = boundary["observed_us"]
        require(boundary["input"] == row["input"], "boundary disagrees with native work")
        require(positive(observed) and positive(live["read_us"]) and observed <= live["read_us"]
                and row["cost"]["queue_us"] <= observed < times(row)[0], "invalid observation")
        expected = profiles[row["prepared"]] if row["pair"] >= TRAIN else None
        require(live["prediction"] == expected, "wrong live forecast")
    return held


def summary(rows):
    def latency(values):
        return dict(median=median(values), p95=p95(values))

    def error(estimates):
        return [round(median(100 * abs(e[i] - times(r)[i]) / times(r)[i]
                             for e, r in zip(estimates, rows)), 2) for i in (0, 1)]

    reads = [r["live"]["read_us"] for r in rows]
    return dict(count=len(rows), early=sum(t < times(r)[0] for t, r in zip(reads, rows)),
                observed_us=latency([r["live"]["boundary"]["observed_us"] for r in rows]),
                read_us=latency(reads), first_us=latency([times(r)[0] for r in rows]),
                remaining_us=latency([r["cost"]["remaining_decode_us"] for r in rows]),
                finish_us=latency([times(r)[1] for r in rows]),
                within_100_ms=[sum(times(r)[i] < 100_000 for r in rows) for i in (0, 1)],
                preview=error([r["prediction"]["selected"] for r in rows]),
                live=error([r["live"]["prediction"] for r in rows]))


def replay(directory):
    results = {}
    for name in MODELS:
        launches = []
        for launch in (1, 2):
            path = directory / f"{name}-{launch}.jsonl"
            launches.append(checked(list(map(json.loads, path.read_text().splitlines())), name))
        held = [row for run in launches for row in run]
        results[name] = dict(launches=list(map(summary, launches)), all=summary(held),
                             unprepared=summary([r for r in held if not r["prepared"]]),
                             ordinary=summary([r for r in held if not r["prepared"] and not r["revoked"]]),
                             prepared=summary([r for r in held if r["prepared"]]),
                             withdrawn=summary([r for r in held if r["revoked"]]))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=LIVE)
    print(json.dumps(replay(parser.parse_args().directory), indent=2))
