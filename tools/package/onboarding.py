"""Observer stopwatch and acceptance check for the independent integration study."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time


def assess(records):
    attempts = []
    seen = set()
    for row in records:
        if row.get("version") != 1 or row.get("protocol") not in ("fresh", "bundle"):
            raise ValueError("invalid trial version or protocol")
        subject = row.get("participant")
        elapsed = row.get("elapsed_ms")
        reasons = []
        if not subject or subject in seen:
            reasons.append("missing or repeated participant")
        seen.add(subject)
        if row["protocol"] != "fresh":
            reasons.append("prepared bundle")
        for field in ("first_use", "existing_app", "empty_cache", "no_installed_model",
                      "offline_restart", "correct_answer"):
            if row.get(field) is not True:
                reasons.append(field)
        if row.get("assistance") != []:
            reasons.append("assistance")
        if type(elapsed) is not int or not 0 < elapsed < 600000:
            reasons.append("incomplete or over time")
        if not all(row.get(k) for k in ("device", "model", "start_utc")) or not isinstance(row.get("errors"), list):
            reasons.append("missing observations")
        if not all(type(row.get(k)) in (int, float) and 0 < row[k] < float("inf")
                   for k in ("bandwidth_mbps", "download_ms", "build_ms")):
            reasons.append("missing measurements")
        elif type(elapsed) is int and max(row["download_ms"], row["build_ms"]) > elapsed:
            reasons.append("invalid duration")
        attempts.append(dict(participant=subject, elapsed_ms=elapsed, reasons=reasons))
    n = sum(not item["reasons"] for item in attempts)
    return dict(attempts=attempts, successful=n, total=len(records),
                proportion=n / len(records) if records else None,
                qualified=n == len(records) and n >= 5)


def observe(path, participant, protocol):
    with path.open("x") as out:
        input("Press Enter when the developer opens the guide. ")
        start = time.monotonic_ns()
        row = dict(version=1, protocol=protocol, participant=participant,
                   start_utc=datetime.now(timezone.utc).isoformat(), elapsed_ms=None)
        json.dump(row, out)
    input("Press Enter on the first correct offline answer after restart, or when the trial ends. ")
    row["elapsed_ms"] = (time.monotonic_ns() - start) // 1_000_000
    for field in ("first_use", "existing_app", "empty_cache", "no_installed_model",
                  "offline_restart", "correct_answer"):
        row[field] = input(f"{field} [y/N] ").strip().lower() == "y"
    for field in ("device", "model"):
        row[field] = input(f"{field} ").strip()
    for field in ("bandwidth_mbps", "download_ms", "build_ms"):
        row[field] = float(input(f"{field} ").strip() or 0)
    for field in ("errors", "assistance"):
        answer = input(f"{field} (blank for none) ").strip()
        row[field] = [answer] if answer else []
    path.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    timer = commands.add_parser("observe")
    timer.add_argument("record", type=Path)
    timer.add_argument("participant", help="anonymous study ID")
    timer.add_argument("--protocol", choices=["fresh", "bundle"], default="fresh")
    gate = commands.add_parser("check")
    gate.add_argument("files", nargs="+", type=Path)
    args = cli.parse_args()
    if args.action == "observe":
        observe(args.record, args.participant, args.protocol)
    else:
        report = assess([json.loads(p.read_text()) for p in args.files])
        print(json.dumps(report, indent=2))
        if not report["qualified"]:
            raise SystemExit(2)
