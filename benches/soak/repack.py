"""Replay cold CPU model restores and the separate eight-token reply trials."""
import argparse
import csv
import json
from math import ceil
from pathlib import Path
from statistics import median

from reloads import replay, require


PINS = json.loads((Path(__file__).parents[1] / "fixtures/embedded/models.json").read_text())
NATIVE = "8642541b255bfb5dc39cd351a178be09013a55d6"


def replies(path, prompt):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 9, "expected a warmup and eight restores")
    result = []
    for cycle, row in enumerate(rows):
        row = {key: int(n) for key, n in row.items()}
        require(row["cycle"] == cycle, "unexpected cycle")
        require(row["prompt"] == prompt and row["completion"] == 8, "wrong workload")
        require(0 < row["first_visible_us"] <= row["answer_us"], "first text outside answer")
        require(row["preload_us"] > 0 and
                row["total_us"] - row["preload_us"] - row["answer_us"] in (0, 1),
                "invalid preload or total")
        if cycle:
            result.append(row)
    return result


def compare(root):
    ids = set()
    summary = {}
    for model, pin, prompt in (("qwen", "qwen3-0.6b", 79), ("llama", "llama-3.2-3b-instruct", 93)):
        for arm in ("earlier", "candidate"):
            reloads = []
            answers = []
            for run in (1, 2):
                name = f"{model}-{arm}-{run}"
                rows = list(map(json.loads, (root / (name + ".jsonl")).read_text().splitlines()))
                report = replay(rows)
                require(report["mode"] == "managed" and report["cycles"] == 8, "wrong reload mode")
                require(report["model_sha256"] == PINS[pin]["sha256"] and
                        report["native"] == NATIVE, "wrong model or native build")
                require(rows[0]["run_id"] not in ids, "duplicate process")
                ids.add(rows[0]["run_id"])
                reloads.append([row["operation_us"] for row in rows[2:-1]])
            for run in (1, 2, 3, 4):
                path = root / "replies" / f"{model}-{arm}-{run}.csv"
                answers.append(replies(path, prompt))
            metrics = {"reload_us": reloads}
            for key in ("preload_us", "answer_us", "total_us"):
                metrics[key] = [[row[key] for row in process] for process in answers]
            summary[f"{model}-{arm}"] = {
                key: [median(group) for group in groups] +
                     [median(value for group in groups for value in group)]
                for key, groups in metrics.items()
            }
            for key in ("preload_us", "total_us"):
                values = sorted(value for group in metrics[key] for value in group)
                summary[f"{model}-{arm}"][f"p95_{key}"] = values[ceil(len(values) * 0.95) - 1]
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(compare(parser.parse_args().root), indent=2))
