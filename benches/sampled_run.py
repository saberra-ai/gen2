"""Measure visible decode throughput against direct llama.cpp sampling."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import time

from embedded_run import fingerprint, command


def summarize(launches, native):
    if not launches or not all(launches):
        raise ValueError("missing launch")
    rates = {"native": [], "embedded": []}
    shape = launches[0][0]
    for rows in launches:
        for index, row in enumerate(rows, 1):
            if (row["version"] != 1 or row["pair"] != index
                    or row["native_first"] is not (index % 2 == 0)
                    or row["decode_intervals"] != 127 or not row["optimized"]
                    or row["native_revision"] != native
                    or row["offload"] != shape["offload"]
                    or row["prompt_tokens"] != shape["prompt_tokens"]):
                raise ValueError("incompatible sampled control")
            for case in rates:
                duration = row[case + "_us"]
                if not isinstance(duration, int) or duration <= 0:
                    raise ValueError("invalid clock")
                rates[case].append(127e6 / duration)
    baseline = median(rates["native"])
    public = median(rates["embedded"])
    overhead = 100 * (1 - public / baseline)
    covered = len(launches) >= 3 and len(rates["native"]) >= 100
    return dict(pairs=len(rates["native"]), native_tps=baseline, embedded_tps=public,
                overhead_percent=overhead, sample_coverage=covered, within_target=covered and overhead < 3)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--launches", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=34)
    parser.add_argument("--require-target", action="store_true")
    args = parser.parse_args()
    if args.launches < 1 or args.pairs not in range(1, 1001) or args.output.exists():
        parser.error("use a new output path and positive counts, at most 1000 pairs per process")
    source = fingerprint()
    with args.model.open("rb") as model:
        artifact = hashlib.file_digest(model, "sha256").hexdigest()
    build = command("cargo", "test", "--release", "--locked", "--lib", "--no-run",
                    "--message-format=json-render-diagnostics")
    binaries = [data["executable"] for data in map(json.loads, build.splitlines())
                if data.get("executable") and data["target"]["name"] == "gen2"]
    if len(binaries) != 1:
        raise ValueError("expected one Gen2 unit test executable")
    env = dict(os.environ, PIO_TEST_MODEL=str(args.model.resolve()), GEN2_CONTROL_PAIRS=str(args.pairs))
    launches = []
    for _ in range(args.launches):
        output = subprocess.check_output([binaries[0], "paired_sampled_decode", "--ignored", "--nocapture"], env=env, text=True)
        rows = [json.loads(line.split("sampled ", 1)[1]) for line in output.splitlines() if "sampled {" in line]
        if len(rows) != args.pairs:
            raise ValueError("incomplete control pairs")
        launches.append(rows)
    if fingerprint() != source:
        raise ValueError("candidate changed during measurement")
    summary = summarize(launches, source["native"])
    with args.output.open("x") as out:
        json.dump(dict(version=1, **source, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       artifact=artifact, host=platform.platform(), rust=command("rustc", "--version"),
                       threads=4, batch=32, context=2048, greedy=True, history=False,
                       launches=launches, summary=summary), out, indent=2)
    print(json.dumps(summary))
    if args.require_target and not summary["within_target"]:
        raise SystemExit(2)


if __name__ == "__main__":
    run()
