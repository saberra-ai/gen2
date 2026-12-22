"""Exercise an installed index through the public ABI with approved local models."""

import argparse
import json
from pathlib import Path
import statistics
import sys
import time


def exercise(ai, catalog, error, rounds):
    eager = catalog.copy()
    index = eager.pop("index")
    unpinned = dict(catalog["models"][0])
    del unpinned["sha256"]
    for invalid in (dict(catalog, index=None), dict(catalog, models=[unpinned]),
                    dict(catalog, index=dict(index, sha256="0" * 64)),
                    dict(catalog, index=[index["directory"], index["sha256"]])):
        try:
            with ai.open(invalid):
                raise AssertionError("Accepted a malformed or unapproved index")
        except error:
            pass

    timings = {"eager": [], "indexed": []}
    selected = None
    for i in range(rounds):
        pair = [("eager", eager), ("indexed", catalog)]
        for key, config in pair[::(-1 if i % 2 else 1)]:
            start = time.perf_counter_ns()
            with ai.open(config) as chat:
                plan = chat.explain()
                timings[key].append((time.perf_counter_ns() - start) / 1e6)
                choice = plan["selected"]
                if not choice or (selected and choice != selected):
                    raise AssertionError("The two catalog modes must select the same model")
                selected = choice
                for candidate in plan["candidates"]:
                    if bool(candidate.get("verified_sha256")) != (key == "eager"):
                        raise AssertionError("Unexpected verification state at preview")

    with ai.open(catalog) as chat:
        start = time.perf_counter_ns()
        chat.load()
        load_ms = (time.perf_counter_ns() - start) / 1e6
        chat.start("Say hello.", 8, greedy=True)
        deadline = time.monotonic() + 120
        text = ""
        while time.monotonic() < deadline:
            event = chat.poll()
            if event is None:
                time.sleep(0.005)
            elif "finish" in event:
                break
            else:
                text += event["text"]
        else:
            raise TimeoutError("Stream did not complete")
        if not text:
            raise AssertionError("Expected a response")
    print(json.dumps(dict(models=len(catalog["models"]), rounds=rounds,
                          median_open_explain_ms={k: statistics.median(v) for k, v in timings.items()},
                          indexed_load_ms=load_ms)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--rounds", type=int, default=3, choices=range(1, 21))
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/gen2-python/src"))
    from gen2 import Gen2, Gen2Error

    exercise(Gen2(), json.loads(args.catalog.read_text()), Gen2Error, args.rounds)
