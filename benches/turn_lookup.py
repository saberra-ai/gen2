"""Compare conversational copying with prepared input and target-verified decoding."""
import argparse
import json
from pathlib import Path
from statistics import median

from resident_prefix import MODELS, NATIVE, PINS
from responsiveness import p95, positive, require

RESULTS = Path(__file__).resolve().parent / "results/embedded/lookup/turn"
DEVICE = 'GpuOffload { layers: 29, total: 29, backend: Some("MTL"), device: Some("Apple M4 Pro") }'
PASSAGE = "The old bridge crosses the river just north of the market. At noon the last boat leaves for the island."
CASES = [(False, False), (True, False), (True, True), (False, True)]
TRIALS = 36


def check_turn(row, name, prepared, lookup):
    seed, prompt, cold_append, ready_append, following, retained = {
        "qwen": (17, 62, 13, 52, 105, 58),
        "llama": (40, 85, 42, 79, 128, 107),
    }[name]
    require(row["prepared"] is prepared and row["lookup"] is lookup, "incorrect arm rotation")
    require(row["seed"] == dict(text="OK.", prompt=seed, tokens=2, reuse="Cold", outcome="Stop")
            and row["text"] == PASSAGE and row["prompt"] == prompt
            and row["tokens"] == 22 and row["outcome"] == "Stop", "wrong copy or seed")
    nxt = row["next"]
    require(row["reused"] == (ready_append if prepared else cold_append)
            and nxt["reuse"] == {"WarmAppend": retained} and nxt["prompt"] == following
            and nxt["outcome"] == "Stop" and nxt["tokens"] == 1 and nxt["text"].strip(),
            "incorrect retained history")
    require(all(positive(row[k]) for k in ("first_us", "complete_us", "released_us", "max_gap_us"))
            and row["first_us"] + row["max_gap_us"] <= row["complete_us"] <= row["released_us"]
            and type(row["worker_us"]) is int and (row["worker_us"] > 0 if prepared else row["worker_us"] == 0),
            "invalid clocks")
    draft = row["draft"]
    require(set(draft) == {"accepted", "proposed", "verified", "blocks", "proposal_us",
                           "verification_us", "max_block_us"}
            and all(type(n) is int and n >= 0 for n in draft.values()), "invalid draft counters")
    accepted, verified, blocks = draft["accepted"], draft["verified"], draft["blocks"]
    require(positive(row["calls"]) and row["calls"] + accepted == row["tokens"]
            and accepted <= verified == draft["proposed"] and blocks <= verified <= blocks * 4
            and draft["max_block_us"] <= draft["proposal_us"] + draft["verification_us"] + 2
            and draft["proposal_us"] + draft["verification_us"] <= row["complete_us"]
            and (blocks > 0 and accepted > 0 if lookup else not any(draft.values())),
            "invalid verification work")


def groups(lines, name):
    profile, *rows = lines
    model = MODELS[name]
    require(profile == dict(model=model, sha256=PINS[model]["sha256"], native=NATIVE, device=DEVICE),
            "different model or device")
    require(len(rows) == (TRIALS + 1) * len(CASES), "incomplete launch")
    for i in range(TRIALS + 1):
        group = {}
        for j in range(len(CASES)):
            case = CASES[(i + j) % len(CASES)]
            entry = rows[i * len(CASES) + j]
            require(type(entry["trial"]) is int and entry["trial"] == i, "wrong trial")
            row = entry["result"]
            check_turn(row, name, *case)
            group[case] = row
        control = group[False, False]["next"]
        require(all(row["next"] == control for row in group.values()), "follow-up changed")
        if i:
            yield group


def compare(launches):
    require(len(launches) == 3, "expected three launches")
    pooled = [group for launch in launches for group in launch]
    require(len({tuple(group[c]["complete_us"] for c in CASES) for group in pooled})
            == len(pooled) == TRIALS * 3, "missing or duplicate trial")
    result = {}
    for prepared, lookup in CASES:
        case = prepared, lookup
        arm = {(False, False): "ordinary", (True, False): "prepared",
               (False, True): "lookup", (True, True): "both"}[case]
        rows = [g[case] for g in pooled]
        values = {k: median(r[k] for r in rows) for k in
                  ("first_us", "complete_us", "max_gap_us", "worker_us", "calls")}
        for key in ("first_us", "complete_us", "worker_us"):
            values[key.replace("_us", "_p95_us")] = p95([r[key] for r in rows])
        for key in ("first_us", "complete_us"):
            differences = [g[case][key] - g[False, False][key] for g in pooled]
            values[key.replace("_us", "_paired_us")] = median(differences)
            values[key.replace("_us", "_faster")] = sum(v < 0 for v in differences)
        values.update(samples=len(rows), under_100_ms=sum(r["complete_us"] < 100_000 for r in rows),
                      serial_us=median(r["worker_us"] + r["complete_us"] for r in rows),
                      gap_p95_us=p95([r["max_gap_us"] for r in rows]),
                      correct_direction=sum(r["next"]["text"].strip().lower().rstrip(".") == "north" for r in rows),
                      accepted=sum(r["draft"]["accepted"] for r in rows),
                      proposed=sum(r["draft"]["proposed"] for r in rows))
        if lookup:
            gains = [median(100 * (1 - g[case]["complete_us"] / g[prepared, False]["complete_us"])
                            for g in launch) for launch in launches]
            values.update(gains_pct=gains, all_launches_gain_10_pct=min(gains) >= 10)
        result[arm] = values
    return result


def replay(root, name):
    def load(i):
        raw = (root / str(i) / f"{name}.jsonl").read_text().splitlines()
        return list(groups(list(map(json.loads, raw)), name))
    return compare([load(i) for i in [1, 2, 3]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default=RESULTS, type=Path)
    root = parser.parse_args().root
    print(json.dumps({name: replay(root, name) for name in MODELS}, indent=2))
