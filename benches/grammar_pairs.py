"""Replay alternating strict decode requests to the same resident model."""
import argparse
import json
from pathlib import Path

from grammar_decode import END, MODELS, check_header, check_row, digest, require, summarize


LOOKAHEAD = ("terminal", "lookahead")


def check_preview(row, model, long):
    if row["arm"] == "terminal":
        require(row["grammar_preview"] == row["forced_token"] == 0, "preview in control")
        return
    samples, advances = (2, 1) if model == "qwen" or not long else (5, 9)
    require(row["samples"] == samples and row["advances"] == row["submitted"] == advances,
            "lookahead model calls")
    require(row["forced_token"] == row["tokens"] - samples and row["grammar_preview"] == advances + 1,
            "forced token accounting")


def replay(path, arms=END):
    header, *rows = [json.loads(line) for line in path.read_text().splitlines()]
    require(header.get("model") in MODELS.values(), "unknown model")
    model = next(key for key, name in MODELS.items() if name == header["model"])
    binary = header["executable"]
    native = header["native"]
    device = header["offload"]["device"]
    require(len(binary) == 64 and len(native) == 40 and device, "missing identity")
    check_header(header, model, binary, native, device)
    require(len(rows) == 205 * 4, "incomplete pairs")
    groups = {long: {arm: [] for arm in arms} for long in (False, True)}
    for i in range(0, len(rows), 2):
        trial, position = divmod(i // 2, 2)
        long = (trial + position) % 2 == 1
        pair = rows[i:i+2]
        first = pair[0]["arm"]
        if (trial // 2 % 2 == 1) ^ long:
            pair.reverse()
        for arm, row in zip(arms, pair):
            require(row["arm"] == arm, "arm order")
            check_row(row, model, arm, trial, long)
            if arms == LOOKAHEAD:
                check_preview(row, model, long)
        require(pair[0]["answer"] == pair[1]["answer"], "output bytes differ")
        if trial:
            groups[long][first].append(pair)
    report = dict(model=model, binary=binary, native=native, device=device, sha256=digest(path))
    for long, ordered in groups.items():
        pairs = ordered[arms[0]] + ordered[arms[1]]
        def elapsed(row):
            return row["elapsed_us"]

        def later(row):
            return row["decode"]["total_us"] - row["decode"]["first_us"]

        report["id" if long else "label"] = dict(
            pairs=len(pairs), task=summarize(arms, pairs, elapsed),
            first=summarize(arms, pairs, lambda row: row["first_us"]),
            remaining=summarize(arms, pairs, later),
            by_first={arm: summarize(arms, group, elapsed) for arm, group in ordered.items()})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--lookahead", action="store_true", help="compare singleton suffix preview")
    args = parser.parse_args()
    print(json.dumps(replay(args.trace, LOOKAHEAD if args.lookahead else END), indent=2))
