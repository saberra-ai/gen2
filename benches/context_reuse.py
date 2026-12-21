"""Record or replay paired fresh and reused one-shot contexts on Metal."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

from decode import digest, require
from native_revision import ARCHIVED, CURRENT as NATIVE
from one_shot import CAPS, PAIRS, check_release
from responsiveness import positive, p95

ARMS = ("control", "reuse")
CLOCKS = ("first_us", "caller_us", "released_us", "barrier_us")
WORDS = ("apple", "blue", "green")


def order(pair):
    return ARMS if pair % 2 == 0 else ARMS[::-1]


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def launch(binary, reuse):
    with TemporaryDirectory() as folder:
        path = Path(folder) / "run.jsonl"
        env = dict(os.environ, GEN2_CONTEXT_OUTPUT=str(path), GEN2_CONTEXT_REUSE=str(int(reuse)))
        subprocess.run([binary.resolve(), "--ignored", "--exact", "paired_context_reuse",
                        "--test-threads=1"], check=True, env=env)
        return read_rows(path)


def run(path, binary):
    build = digest(binary)
    with path.open("x") as output:
        for pair in range(PAIRS):
            row = dict(binary=build, pair=pair, order=order(pair))
            for arm in order(pair):
                row[arm] = launch(binary, arm == "reuse")
                require(digest(binary) == build, "release binary changed")
            print(json.dumps(row, separators=(",", ":")), file=output, flush=True)


def check_launch(rows, reuse, reference, prompts, native):
    require(len(rows) == 23, "expected two warmups and five scored trials per cap")
    head, *samples, end = rows
    require(head["reuse"] is reuse and head["debug"] is False and head["native"] == native
            and all(head[k] == reference[k] for k in ("model", "sha256", "offload")),
            "mixed arm, model, release or backend")
    for i, row in enumerate(samples):
        trial, position = divmod(i, len(CAPS))
        cap = (CAPS if trial % 2 == 0 else CAPS[::-1])[position]
        case = (trial + CAPS.index(cap)) % len(WORDS)
        expected = dict(trial=trial, cap=cap, case=case, tokens=cap, samples=cap,
                        advances=cap-1, sessions=1)
        require(all(type(row[k]) is int and row[k] == v for k, v in expected.items()),
                "unexpected trial order, session or native pass count")
        prompt = row["prompt"]
        text = " ".join([WORDS[case]] * cap)
        require(positive(prompt) and prompt == prompts.setdefault(case, prompt)
                and row["batch"] == [prompt] and row["kv_reuse"] == "Cold"
                and row["output_sha256"] == hashlib.sha256(text.encode()).hexdigest(),
                "unexpected workload or output")
        require(all(positive(row[k]) for k in CLOCKS)
                and row["first_us"] <= row["caller_us"] <= row["barrier_us"]
                and row["released_us"] <= row["barrier_us"], "invalid clocks")
        hit = reuse and i > 0
        for key, present in (("create_us", not hit), ("reset_us", reuse), ("reuse_us", hit)):
            timing = row.get(key, False)
            limit = row["released_us"] if key == "reset_us" else row["first_us"]
            minimum = 0 if key == "reuse_us" else 1
            require((type(timing) is int and minimum <= timing <= limit)
                    if present else timing is None, f"invalid or missing {key}")
    initial, resumed = head["initial"], end["resumed"]
    warm = resumed["reuse"]
    prefix = warm.get("WarmAppend") if isinstance(warm, dict) else None
    require(initial["reuse"] == "Cold" and positive(prefix) and prefix <= prompts[0] + 1
            and all(positive(s["sessions"]) and s["sessions"] == 1 for s in (initial, resumed)),
            "expected retained prefix")


def metric(pairs, key):
    x, y = ([sample[key] for launch in pairs for sample in launch[arm]] for arm in ARMS)
    changes = [[b[key] - a[key] for a, b in zip(group["control"], group["reuse"])]
               for group in pairs]
    medians = list(map(median, changes))
    by_order = {arm: median(t for group in changes[i::2] for t in group)
                for i, arm in enumerate(ARMS)}
    return dict(median=[median(x), median(y)], p95=[p95(x), p95(y)],
                under_100_ms=[sum(t < 100_000 for t in times) for times in (x, y)],
                paired_change=median(t for group in changes for t in group),
                paired_change_by_first_arm=by_order,
                launch_median_range=[min(medians), max(medians)],
                faster_launches=sum(t < 0 for t in medians))


def summarize(rows, native=NATIVE):
    require(len(rows) == PAIRS, "expected six process pairs")
    prompts = {}
    try:
        build, reference = rows[0]["binary"], rows[0]["control"][0]
        check_release(reference, [build])
        for pair, row in enumerate(rows):
            require(type(row["pair"]) is int and row["pair"] == pair and row["binary"] == build
                    and tuple(row["order"]) == order(pair), "mixed launch order or binary")
            for arm in ARMS:
                check_launch(row[arm], arm == "reuse", reference, prompts, native)
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError(f"invalid context record: {error}") from error
    result = {}
    for cap in CAPS:
        pairs = [{arm: [s for s in row[arm][1:-1] if s["trial"] >= 2 and s["cap"] == cap]
                  for arm in ARMS} for row in rows]
        result[cap] = {key: metric(pairs, key) for key in CLOCKS}
    return result


def replay(path):
    archive = Path(__file__).resolve().parent / "results/embedded/decode"
    archived = path.resolve() in {archive / f"{model}-reuse.jsonl" for model in ("qwen", "llama")}
    return summarize(read_rows(path), ARCHIVED if archived else NATIVE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--run", type=Path, metavar="BINARY")
    args = parser.parse_args()
    if args.run:
        run(args.path, args.run)
    print(json.dumps(replay(args.path)))
