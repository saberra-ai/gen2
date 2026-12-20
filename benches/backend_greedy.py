"""Compare ordinary and backend greedy sampling in matched native Metal contexts."""
import argparse
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess

from decode import digest, require
from responsiveness import p95, positive

PINS = json.loads((Path(__file__).parent / "fixtures/embedded/models.json").read_text())
LAUNCHES = 3
PAIRS = 10
WARMUPS = 2


def launch(binary, model):
    env = dict(os.environ, PIO_TEST_MODEL=str(model.resolve()), GEN2_CONTROL_PAIRS=str(PAIRS))
    output = subprocess.check_output(
        [binary.resolve(), "paired_backend_greedy", "--ignored", "--nocapture", "--test-threads=1"],
        env=env, text=True)
    return [json.loads(line.partition("BACKEND ")[2])
            for line in output.splitlines() if "BACKEND " in line]


def summarize(data):
    require(len(data) == LAUNCHES, "incomplete process series")
    first = data[0]
    require(first["model"] in PINS and first["sha256"] == PINS[first["model"]]["sha256"]
            and re.fullmatch("[0-9a-f]{64}", first["binary"]), "unverified model or binary")
    rows = []
    for number, process in enumerate(data):
        require(process["launch"] == number
                and all(process[k] == first[k] for k in ("model", "sha256", "binary"))
                and len(process["pairs"]) == PAIRS + WARMUPS, "mixed or incomplete launches")
        for i, pair in enumerate(process["pairs"]):
            reference = first["pairs"][0]
            require(pair["index"] == i and pair["warmup"] is (i < WARMUPS)
                    and pair["first"] == ("trial" if i % 2 else "control"), "bad pair order")
            require(pair["optimized"] is True and pair["backend"] == "MTL"
                    and pair["offload"]["backend"] == "MTL" and pair["offload"]["device"]
                    and positive(pair["offload"]["layers"])
                    and pair["offload"]["layers"] == pair["offload"]["total"]
                    and re.fullmatch("[0-9a-f]{40}", pair["native_revision"])
                    and positive(pair["prompt_tokens"]) and pair["prompt_tokens"] <= 128
                    and all(re.fullmatch("[0-9a-f]{64}", pair[k])
                            for k in ("prompt_sha256", "reply_sha256"))
                    and all(pair[k] == reference[k] for k in (
                        "offload", "native_revision", "prompt_tokens", "prompt_sha256", "reply_sha256")),
                    "different native configuration, prompt or reply")
            for key in ("control_us", "trial_us"):
                times = pair[key]
                require(len(times) == 3 and all(map(positive, times))
                        and times[0] < times[1] < times[2], "invalid cumulative clocks")
            if not pair["warmup"]:
                rows.append(pair)

    def distribution(values):
        return dict(min=min(values), median=median(values), p95=p95(values), max=max(values),
                    under_100_ms=sum(t < 100_000 for t in values))

    result = {}
    for label, clock in (("first", lambda t: t[0]), ("16", lambda t: t[1]),
                         ("64", lambda t: t[2]), ("after_first", lambda t: t[2] - t[0])):
        control = [clock(row["control_us"]) for row in rows]
        trial = [clock(row["trial_us"]) for row in rows]
        savings = [a - b for a, b in zip(control, trial)]
        result[label] = dict(control_us=distribution(control), trial_us=distribution(trial),
                             median_saved_us=median(savings), trial_wins=sum(s > 0 for s in savings),
                             by_first_arm_saved_us=dict(control=median(savings[::2]), trial=median(savings[1::2])),
                             launch_medians_saved_us=[median(savings[i:i + PAIRS])
                                                      for i in range(0, len(rows), PAIRS)])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if args.binary or args.model:
        if not (args.binary and args.model):
            parser.error("supply both --binary and --model to collect new trials")
        sha = digest(args.model)
        model = next((key for key, pin in PINS.items() if pin["sha256"] == sha), None)
        require(model is not None, "expected a pinned model")
        binary = digest(args.binary)
        with args.archive.open("x") as output:
            for i in range(LAUNCHES):
                pairs = launch(args.binary, args.model)
                require(digest(args.binary) == binary, "binary changed during collection")
                require(digest(args.model) == sha, "model changed during collection")
                print(json.dumps(dict(launch=i, model=model, sha256=sha, binary=binary, pairs=pairs),
                                 separators=(",", ":")), file=output, flush=True)
    print(json.dumps(summarize([json.loads(row) for row in args.archive.read_text().splitlines()]),
                     indent=2))


if __name__ == "__main__":
    main()
