"""Compare fresh and cleared allocations for independent checked answers."""
import argparse
import gzip
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from statistics import median

from grammar_decode import MODELS, ROUNDS, check_header, check_row, digest, order, require, summarize
from grammar_pairs import check_preview

ARMS = ("fresh", "cleared")


def capture(folder, binary, weights):
    folder.mkdir(parents=True, exist_ok=False)
    build = digest(binary)
    with (folder / "launches.jsonl").open("x") as index:
        for model, arm, run in order(ARMS):
            name = f"{model}-{arm}-{run}.jsonl"
            path = folder / name
            start, load = time.time_ns(), os.getloadavg()[0]
            subprocess.run([str(binary.resolve()), "--ignored", "--exact", "checked_one_shot",
                            "--test-threads=1"], check=True, stdout=subprocess.DEVNULL,
                           env=dict(os.environ, GEN2_FIRST_TEXT_MODEL=MODELS[model],
                                    GEN2_CONTEXT_REUSE=str(ARMS.index(arm)),
                                    GEN2_GRAMMAR_OUTPUT=str(path.resolve()),
                                    PIO_TEST_MODEL=str(weights[model].resolve())))
            end = time.time_ns()
            data = path.read_bytes()
            print(json.dumps(dict(file=name, start_ns=start, end_ns=end, load=load,
                                  executable=build, sha256=digest(path))), file=index, flush=True)
            path.with_suffix(".jsonl.gz").write_bytes(gzip.compress(data, mtime=0))
            path.unlink()


def read_rows(folder, entry, model, arm, run, identity):
    name = f"{model}-{arm}-{run}.jsonl"
    require(entry["file"] == name, "unexpected launch")
    data = gzip.decompress((folder / (name + ".gz")).read_bytes())
    require(hashlib.sha256(data).hexdigest() == entry["sha256"], "trace digest")
    header, *rows = map(json.loads, data.splitlines())
    reuse = arm == "cleared"
    require(header.pop("reuse") is reuse and header.pop("lookahead") is True, "wrong settings")
    build, native, device = entry["executable"], header["native"], header["offload"]["device"]
    require(len(build) == 64 and len(native) == 40 and device, "missing build identity")
    require(identity.setdefault("binary", (build, native, device)) == (build, native, device),
            "changed executable, revision or device")
    check_header(header, model, build, native, device)
    require(len(rows) == 70, "incomplete run")
    for i, row in enumerate(rows):
        trial, position = divmod(i, 2)
        long = (trial + position) % 2 == 1
        check_row(row, model, "one_shot", trial, long)
        check_preview(row, model, long)
        require(row["arm"] == "one_shot" and row["elapsed_us"] <= row["released_us"],
                "invalid one-shot timing")
        phases = row["native"]
        hit = reuse and i > 0
        for phase, expected in [("context_create", not hit), ("context_reuse", hit),
                                ("context_reset", reuse), ("grammar_setup", True)]:
            require(phases.get(phase, {}).get("calls") == (1 if expected else None), phase)
        require("restore" not in phases and phases["prefill"]["submitted_tokens"] == row["prompt"],
                "missing full prompt")
        require(phases["decode"]["submitted_tokens"] == row["submitted"], "decode length")
    return rows[2:]


def replay(folder):
    entries = [json.loads(line) for line in (folder / "launches.jsonl").read_text().splitlines()]
    identity, runs = {}, {}
    end = 0
    for (model, arm, run), entry in zip(order(ARMS), entries, strict=True):
        require(end <= entry["start_ns"] < entry["end_ns"], "overlapping runs")
        end = entry["end_ns"]
        runs[model, arm, run] = read_rows(folder, entry, model, arm, run, identity)
    report = dict(build=identity["binary"])
    for model in MODELS:
        for long in (False, True):
            groups = []
            for run in range(1, ROUNDS + 1):
                group = []
                for a, b in zip(*(runs[model, arm, run] for arm in ARMS)):
                    require(a["answer"] == b["answer"], "different output bytes")
                    if a["long"] is long:
                        group.append((a, b))
                groups.append(group)
            pairs = [pair for group in groups for pair in group]

            def elapsed(row):
                return row["elapsed_us"]

            report[model + ("_id" if long else "_label")] = dict(
                pairs=len(pairs), answer=summarize(ARMS, pairs, elapsed),
                first=summarize(ARMS, pairs, lambda row: row["first_us"]),
                released=summarize(ARMS, pairs, lambda row: row["released_us"]),
                create_us=median(a["native"]["context_create"]["total_us"] for a, _ in pairs),
                reset_us=median(b["native"]["context_reset"]["total_us"] for _, b in pairs),
                by_run=[summarize(ARMS, group, elapsed) for group in groups])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--capture", nargs=3, type=Path, metavar=("BINARY", "QWEN", "LLAMA"))
    args = parser.parse_args()
    if args.capture:
        exe, qwen, llama = args.capture
        capture(args.folder, exe, dict(qwen=qwen, llama=llama))
    print(json.dumps(replay(args.folder), indent=2))
