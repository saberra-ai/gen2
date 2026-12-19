"""Run and replay strict greedy decoding on two pinned Metal models."""
import argparse
import hashlib
import json
import os
import subprocess
import time
from math import ceil
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent
MODELS = {"qwen": "qwen3-0.6b", "llama": "llama-3.2-3b-instruct"}
SHAPES = {"qwen": [(25, 3), (77, 16)], "llama": [(48, 3), (80, 11)]}
LABELS = ["green", "blue", "red"]
IDENTIFIERS = ["green-2026-0042-18", "blue-2026-0051-22", "red-2026-0077-31"]
ROUNDS = 3


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def order():
    for run in range(1, ROUNDS + 1):
        for model in MODELS:
            reverse = (model == "llama") != (run % 2 == 0)
            for arm in (["sparse", "dense"] if reverse else ["dense", "sparse"]):
                yield model, arm, run


def capture(folder, binaries, weights):
    folder.mkdir(parents=True, exist_ok=False)
    builds = {arm: digest(path) for arm, path in binaries.items()}
    require(len(set(builds.values())) == 2, "identical builds")
    with (folder / "launches.jsonl").open("x") as index:
        for model, arm, run in order():
            name = f"{model}-{arm}-{run}.jsonl"
            path = folder / name
            print(name, flush=True)
            started = time.time_ns()
            load = os.getloadavg()[0]
            subprocess.run([str(binaries[arm].resolve()), "--ignored", "--exact",
                            "checked_greedy_decode", "--nocapture", "--test-threads=1"],
                           env=dict(os.environ, GEN2_FIRST_TEXT_MODEL=MODELS[model],
                                    GEN2_GRAMMAR_OUTPUT=str(path.resolve()),
                                    PIO_TEST_MODEL=str(weights[model].resolve())), check=True)
            stop = time.time_ns()
            row = dict(file=name, start_ns=started, end_ns=stop, load=load,
                       executable=builds[arm], sha256=digest(path))
            print(json.dumps(row), file=index, flush=True)


def read_trial(path, model, build, native, device):
    header, *rows = [json.loads(line) for line in path.read_text().splitlines()]
    pins = json.loads((ROOT / "fixtures/embedded/models.json").read_text())
    require(header == dict(schema_decode=1, model=MODELS[model], executable=build, native=native,
                           sha256=pins[MODELS[model]]["sha256"], debug=False,
                           offload=dict(layers=29, total=29, backend="MTL", device=device)),
            "incompatible build, device or model")
    require(len(rows) == 70, "missing warmup or trial")
    for i, row in enumerate(rows):
        trial, position = divmod(i, 2)
        long = (trial + position) % 2 == 1
        prompt, tokens = SHAPES[model][long]
        require(row["trial"] == trial and row["long"] is long, "trial order")
        require((row["prompt"], row["tokens"]) == (prompt, tokens), "token counts")
        expected = (IDENTIFIERS if long else LABELS)[trial % 3]
        require(row["correct"] is True and json.loads(row["answer"]) == expected,
                "incorrect answer")
        require(row["validated"] == "Accepted" and row["stop"] == "Stop", "unfinished output")
        decode = row["decode"]
        require(decode["pulls"] == tokens + 1 and "draft" not in decode, "decode shape")
        sample = decode["first_sample"]
        require(0 < sample["sample_us"] + sample["advance_us"] <= decode["first_us"]
                <= decode["max_us"] < decode["total_us"] <= row["elapsed_us"]
                and 0 < row["first_us"] < row["elapsed_us"], "decode clocks")
    return rows


def summarize(pairs, metric):
    dense, sparse = zip(*[(metric(a), metric(b)) for a, b in pairs])
    def side(values):
        return dict(p50_us=median(values), p95_us=sorted(values)[ceil(.95 * len(values)) - 1])
    return dict(dense=side(dense), sparse=side(sparse),
                paired_saving_us=median(a - b for a, b in zip(dense, sparse)),
                faster=sum(a > b for a, b in zip(dense, sparse)))


def replay(folder):
    index = [json.loads(line) for line in (folder / "launches.jsonl").read_text().splitlines()]
    require(len(index) == 4 * ROUNDS, "incomplete launches")
    builds = {}
    runs = {}
    previous = 0
    first = json.loads((folder / "qwen-dense-1.jsonl").read_text().splitlines()[0])
    native, device = first["native"], first["offload"]["device"]
    require(len(native) == 40 and device, "missing native revision or device")
    for entry, (model, arm, run) in zip(index, order()):
        name = f"{model}-{arm}-{run}.jsonl"
        require(entry["file"] == name and previous <= entry["start_ns"] < entry["end_ns"],
                "launch order or overlap")
        previous = entry["end_ns"]
        require(digest(folder / name) == entry["sha256"], "trace digest")
        build = builds.setdefault(arm, entry["executable"])
        require(build == entry["executable"] and len(build) == 64, "mixed builds")
        runs[model, arm, run] = read_trial(folder / name, model, build, native, device)
    require(builds["dense"] != builds["sparse"], "same control and candidate")
    result = dict(builds=builds, device=device, native=native)
    for model in MODELS:
        for long in (False, True):
            groups = []
            for run in range(1, ROUNDS + 1):
                group = []
                for a, b in zip(runs[model, "dense", run], runs[model, "sparse", run]):
                    require(a["answer"] == b["answer"], "output bytes differ")
                    if a["trial"] and a["long"] == long:
                        group.append((a, b))
                groups.append(group)
            pairs = sum(groups, [])
            def after_first(row):
                return row["decode"]["total_us"] - row["decode"]["first_us"]
            result[model + ("_id" if long else "_label")] = dict(
                pairs=len(pairs), task=summarize(pairs, lambda r: r["elapsed_us"]),
                first=summarize(pairs, lambda r: r["first_us"]),
                remaining=summarize(pairs, after_first),
                per_run=[summarize(g, lambda r: r["elapsed_us"]) for g in groups])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    for arg in ("dense", "sparse", *MODELS):
        parser.add_argument("--" + arg, type=Path)
    args = parser.parse_args()
    paths = [args.dense, args.sparse, args.qwen, args.llama]
    if any(paths):
        if not all(paths):
            parser.error("collection needs both executables and both GGUF paths")
        capture(args.folder, dict(dense=args.dense, sparse=args.sparse),
                dict(qwen=args.qwen, llama=args.llama))
    print(json.dumps(replay(args.folder), indent=2))
