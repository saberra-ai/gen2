"""Run or replay paired release tests or candidate context timings for capped one-shot generation on Metal."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

from decode import digest, require
from responsiveness import metal, p95, positive

ARMS = ("control", "candidate")
CAPS = (1, 4, 16)
PAIRS = 6
PINS = json.loads((Path(__file__).parent / "fixtures/embedded/models.json").read_text())


def launch(binary, baseline):
    env = os.environ.copy()
    env.pop("GEN2_ONESHOT_BASELINE", None)
    if baseline:
        env["GEN2_ONESHOT_BASELINE"] = "1"
    with TemporaryDirectory() as folder:
        path = Path(folder) / "run.jsonl"
        env["GEN2_ONESHOT_OUTPUT"] = str(path)
        subprocess.run([binary.resolve(), "--ignored", "--exact", "capped_generation",
                        "--test-threads=1"], check=True, env=env)
        return [json.loads(line) for line in path.read_text().splitlines()]


def run(path, control, candidate):
    binaries = dict(zip(ARMS, (control, candidate)))
    hashes = {key: digest(value) for key, value in binaries.items()}
    require(hashes["control"] != hashes["candidate"], "expected distinct release builds")
    with path.open("x") as output:
        for pair in range(PAIRS):
            order = ARMS if pair % 2 == 0 else ARMS[::-1]
            arms = {arm: launch(binaries[arm], arm == "control") for arm in order}
            row = dict(pair=pair, order=order, binaries=hashes, **arms)
            print(json.dumps(row, separators=(",", ":")), file=output, flush=True)


def check_launch(rows, baseline, reference):
    require(len(rows) == 23, "expected two warmups and five trials per length")
    head, *samples, end = rows
    require(head["baseline"] is baseline and head["debug"] is False
            and all(head[k] == reference[k] for k in ("model", "sha256", "native", "offload")),
            "mixed model, build or backend")
    initial, resumed = head["initial"], end["resumed"]
    prompt = reference["initial"]["prompt"]
    require(initial["sessions"] == 1 and initial["reuse"] == "Cold"
            and 0 < initial["prompt"] == prompt < resumed["prompt"]
            and positive(initial["elapsed_us"]) and positive(resumed["elapsed_us"]),
            "invalid retained conversation")
    if baseline:
        require(resumed["reuse"] == "Cold" and resumed["sessions"] == 2, "expected control eviction")
    else:
        prefix = resumed["reuse"].get("WarmAppend") if isinstance(resumed["reuse"], dict) else None
        require(positive(prefix) and prefix <= prompt + 1 and resumed["sessions"] == 1,
                "expected retained prefix")
    for i, row in enumerate(samples):
        trial, position = divmod(i, len(CAPS))
        cap = (CAPS if trial % 2 == 0 else CAPS[::-1])[position]
        require(row["trial"] == trial and row["id"] == i + 2 and row["cap"] == cap,
                "unexpected trial order")
        expected = hashlib.sha256(" ".join(["apple"] * cap).encode()).hexdigest()
        require(row["batch"] == [prompt] and row["prompt"] == prompt and row["outcome"] == "Length"
                and positive(row["tokens"]) and row["tokens"] == cap and row["output_sha256"] == expected,
                "unexpected workload or output")
        require(row["one_shot"] is (None if baseline else True)
                and row["sessions"] == (2 if baseline else 1), "wrong session lifetime")
        require(positive(row["samples"]) and row["samples"] == cap
                and type(row["advances"]) is int and row["advances"] == cap - int(not baseline),
                "unexpected native pass count")
        first = row["first"]
        require(positive(first["sample_us"]) and (positive(first["advance_us"]) if baseline or cap > 1
                else first["advance_us"] is None), "unexpected first advance")
        require(0 < row["first_us"] <= row["elapsed_us"] <= row["caller_us"] <= row["barrier_us"]
                and 0 < row["released_us"] <= row["barrier_us"], "invalid turn clocks")


def check_release(reference, builds):
    require(reference["sha256"] == PINS[reference["model"]]["sha256"] and metal(reference["offload"])
            and re.fullmatch(r"[0-9a-f]{40}", reference["native"])
            and all(isinstance(b, str) and re.fullmatch(r"[0-9a-f]{64}", b) for b in builds),
            "expected pinned releases")


def run_contexts(path, binary):
    build = digest(binary)
    with path.open("x") as output:
        for index in range(PAIRS):
            row = dict(binary=build, launch=index, candidate=launch(binary, False))
            print(json.dumps(row, separators=(",", ":")), file=output, flush=True)


def summarize_contexts(rows):
    require(len(rows) == PAIRS, "expected six candidate launches")
    build = rows[0]["binary"]
    reference = None
    for index, row in enumerate(rows):
        require(type(row["launch"]) is int and row["launch"] == index and row["binary"] == build,
                "mixed candidate launches")
        candidate = row["candidate"]
        if reference is None:
            require(candidate, "missing candidate launch")
            reference = candidate[0]
            check_release(reference, [build])
        check_launch(candidate, False, reference)
        head, *samples, end = candidate
        initial = head["initial"]
        require(positive(initial.get("context_us")) and initial["context_us"] <= initial["elapsed_us"],
                "invalid initial context timing")
        require(end["resumed"].get("context_us", False) is None, "expected null resumed context timing")
        for sample in samples:
            require(positive(sample.get("context_us")) and sample["context_us"] <= sample["first_us"],
                    "invalid sample context timing")

    result = {}
    for cap in CAPS:
        launches = [[s for s in row["candidate"][1:-1] if s["cap"] == cap and s["trial"] >= 2]
                    for row in rows]
        metrics = {}
        for key in ("first_us", "caller_us", "context_us", "context_fraction"):
            values = [[s["context_us"] / s["first_us"] if key == "context_fraction" else s[key]
                       for s in samples] for samples in launches]
            medians = list(map(median, values))
            metrics[key] = dict(median=median(v for group in values for v in group),
                                min_launch_median=min(medians), max_launch_median=max(medians))
        result[cap] = metrics
    return result


def summarize(rows):
    require(len(rows) == PAIRS, "expected six process pairs")
    reference, builds = rows[0]["control"][0], rows[0]["binaries"]
    check_release(reference, [builds[k] for k in ARMS])
    require(builds["control"] != builds["candidate"], "expected pinned releases")
    for pair, row in enumerate(rows):
        require(row["pair"] == pair and row["binaries"] == builds
                and tuple(row["order"]) == (ARMS if pair % 2 == 0 else ARMS[::-1]), "mixed launch order")
        for arm in ARMS:
            check_launch(row[arm], arm == "control", reference)
    result = {}
    for cap in CAPS:
        def group(arm):
            return [s for row in rows for s in row[arm][1:-1] if s["cap"] == cap and s["trial"] >= 2]
        a, b = map(group, ARMS)
        metrics = {}
        for key in ("first_us", "caller_us", "released_us", "barrier_us"):
            x, y = ([s[key] for s in group] for group in (a, b))
            changes = [j - i for i, j in zip(x, y)]
            launches = [changes[i:i+5] for i in range(0, len(changes), 5)]
            by_order = {arm: median(t for group in launches[i::2] for t in group)
                        for i, arm in enumerate(ARMS)}
            metrics[key] = dict(median=[median(x), median(y)], p95=[p95(x), p95(y)],
                                under_100_ms=[sum(t < 100_000 for t in times) for times in (x, y)],
                                paired_change=median(changes), paired_change_by_first_arm=by_order,
                                faster_launches=sum(median(group) < 0 for group in launches))
        result[cap] = metrics
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", type=Path, nargs=2, metavar=("CONTROL", "CANDIDATE"))
    mode.add_argument("--contexts", type=Path, nargs="?", const=True, metavar="BINARY",
                      help="replay candidate context timings or record them with BINARY")
    args = parser.parse_args()
    if args.run:
        run(args.path, *args.run)
    elif isinstance(args.contexts, Path):
        run_contexts(args.path, args.contexts)
    replay = summarize_contexts if args.contexts else summarize
    print(json.dumps(replay([json.loads(line) for line in args.path.read_text().splitlines()])))
