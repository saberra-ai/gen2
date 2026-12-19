"""Validate one complete JSONL log from embedded_soak, with bounded memory."""
import argparse
import json
from collections import deque

RELEASE_MS = 72 * 60 * 60 * 1000
MAX_GAP_MS = 300_000


class Audit:
    def __init__(self):
        self.last = {"cycle": 0, "elapsed_ms": 0}
        self.max_charge = 0
        self.max_rss = 0
        self.windows = deque(maxlen=4)
        self.window = 0
        self.floor = None
        self.growth = False

    def accept(self, row):
        fields = ("cycle", "elapsed_ms", "cancelled", "recovered", "refused", "reloaded",
                  "rss_kib", "peak_rss_kib", "descriptors", "threads", "idle_mb",
                  "active_sessions", "resident_models", "working_mb", "peak_charge_mb", "budget_mb")
        for field in fields:
            if type(row.get(field)) is not int or row[field] < 0:
                raise ValueError(f"invalid {field}")
        cycle = self.last["cycle"] + 1
        for field in ("cycle", "cancelled", "recovered", "refused", "reloaded"):
            if row[field] != cycle:
                raise ValueError(f"missed {field} at cycle {cycle}")
        if not 0 < row["elapsed_ms"] - self.last["elapsed_ms"] <= MAX_GAP_MS:
            raise ValueError("missing or stalled activity")
        if any(row[k] for k in ("idle_mb", "active_sessions", "resident_models", "working_mb")):
            raise ValueError("unreleased runtime resources")
        if not 0 < row["peak_charge_mb"] <= row["budget_mb"]:
            raise ValueError("invalid budget observation")
        if self.last.get("budget_mb", row["budget_mb"]) != row["budget_mb"]:
            raise ValueError("budget changed")
        host = [row[k] for k in ("rss_kib", "descriptors", "threads")]
        if not all(host) or not row["peak_rss_kib"]:
            raise ValueError("missing host measurements")
        self.max_charge = max(self.max_charge, row["peak_charge_mb"])
        self.max_rss = max(self.max_rss, row["peak_rss_kib"])
        hour = row["elapsed_ms"] // 3_600_000
        if hour != self.window:
            self.windows.append(self.floor)
            if len(self.windows) == 4:
                for values in zip(*self.windows):
                    if all(a < b for a, b in zip(values, values[1:])):
                        self.growth = True
            self.window, self.floor = hour, None
        self.floor = host if self.floor is None else list(map(min, host, self.floor))
        self.last = row

    def finish(self, teardown, require_72h):
        if not teardown or self.last["cycle"] < 2:
            raise ValueError("incomplete run")
        if self.growth:
            raise ValueError("investigate four increasing hourly idle minima")
        if require_72h and self.last["elapsed_ms"] < RELEASE_MS:
            raise ValueError("less than 72 hours of continuous activity")
        return dict(status="72h_observed" if require_72h else "smoke",
                    cycles=self.last["cycle"], elapsed_ms=self.last["elapsed_ms"],
                    peak_charge_mb=self.max_charge, peak_rss_kib=self.max_rss)


def check(lines, require_72h):
    audit = Audit()
    end = None
    for line in lines:
        if end is not None:
            raise ValueError("data after teardown")
        row = json.loads(line)
        if row.get("teardown") is True:
            for key in ("rss_kib", "peak_rss_kib", "descriptors", "threads"):
                if type(row.get(key)) is not int or row[key] <= 0:
                    raise ValueError("missing teardown measurements")
            end = row
        else:
            audit.accept(row)
    return audit.finish(end is not None, require_72h)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=argparse.FileType("r"))
    parser.add_argument("--require-72h", action="store_true")
    args = parser.parse_args()
    try:
        print(json.dumps(check(args.log, args.require_72h)))
    except ValueError as error:
        parser.error(str(error))
