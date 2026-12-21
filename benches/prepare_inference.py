"""Compare GPU preparation modes in separate processes, one request per load."""
import argparse
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

from decode import require
from native_revision import ARCHIVED, CURRENT


ROOT = Path(__file__).resolve().parent
MODELS = {"qwen3-0.6b": "PIO_TEST_MODEL", "llama-3.2-3b-instruct": "PIO_TEST_SECOND_MODEL"}
MODES = ("0", "empty", "compute")
EXPECTED = hashlib.sha256(b"apple apple apple apple").hexdigest()


def schedule():
    for index, order in enumerate(permutations(MODES), 1):
        for model in MODELS if index % 2 else reversed(MODELS):
            for mode in order:
                yield index, model, mode


def measure(binary):
    with TemporaryDirectory() as folder:
        for index, model, mode in schedule():
            path = Path(folder) / f"{model}-{index}-{mode}.json"
            env = dict(os.environ, PIO_TEST_MODEL=os.environ[MODELS[model]],
                       GEN2_FIRST_TEXT_MODEL=model, GEN2_PREPARE_FIRST=mode,
                       GEN2_PREPARE_OUTPUT=str(path))
            subprocess.run([binary.resolve(), "--exact", "prepare::live_preparation", "--ignored"],
                           env=env, check=True)
            row = json.loads(path.read_text())
            require(not row.pop("pairs"), "expected only the first request")
            yield dict(round=index, mode=mode, **row)


def summarize(rows, native=ARCHIVED):
    pins = json.loads((ROOT / "fixtures/embedded/models.json").read_text())
    for row, condition in zip(rows, schedule(), strict=True):
        model = row["model"]
        require((row["round"], model, row["mode"]) == condition, "launch order")
        require(row["native"] == native and row["sha256"] == pins[model]["sha256"], "identity")
        require("MTL" in row["device"], "expected Metal")
        sample = row["initial"]
        require(sample["output_sha256"] == EXPECTED and sample["prompt_tokens"] > 0, "workload")
        cold = row["mode"] == "0"
        require((sample["prepare_us"] is None) == (sample["reuse_us"] is None)
                == (sample["create_us"] is not None) == cold, "allocation")
        require(0 < sample["first_us"] <= sample["complete_us"] <= sample["settled_us"], "clocks")
    for model in MODELS:
        runs = [row for row in rows if row["model"] == model]
        require(len({(r["device"], r["initial"]["prompt_tokens"]) for r in runs}) == 1,
                "device or token count changed")
        print(model, runs[0]["device"], runs[0]["initial"]["prompt_tokens"], "tokens")
        for mode in MODES:
            samples = [r["initial"] for r in runs if r["mode"] == mode]
            print(mode, len(samples), "requests, median and range in ms")
            for metric in ("first", "complete", "settled", "prepare", "serial", "create",
                           "prefill", "prefill_wait", "sampling", "decode"):
                if metric == "serial":
                    times = [(s["prepare_us"] or 0) + s["complete_us"] for s in samples]
                else:
                    times = [s[metric + "_us"] for s in samples]
                if all(t is None for t in times):
                    continue
                print(f"  {metric} {median(times)/1000:.2f} ({min(times)/1000:.2f}–{max(times)/1000:.2f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--record", type=Path, metavar="RELEASE_TEST_BINARY")
    args = parser.parse_args()
    if args.record:
        with args.capture.open("x") as target:
            rows = list(measure(args.record))
            target.write("[\n" + ",\n".join(map(json.dumps, rows)) + "\n]\n")
    else:
        rows = json.loads(args.capture.read_text())
    archive = ROOT / "results/embedded/generation/warm"
    archived = args.capture.resolve() in {archive / "runs.json", archive / "repeat.json"}
    summarize(rows, ARCHIVED if archived else CURRENT)
