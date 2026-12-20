"""Check three-arm lookup recordings and independently replay the two planner windows."""
import argparse
import json
from pathlib import Path

from responsiveness import metal, p95, positive, require

PINS = json.loads((Path(__file__).parent / "fixtures/embedded/models.json").read_text())
ORDERS = [[0, 1, 2], [2, 0, 1], [1, 2, 0], [0, 2, 1], [1, 0, 2], [2, 1, 0]]
WIDTHS = [None, "Two", "Four"]
FIRST_US = 100_000
BLOCK_US = 20_000


def change(control, challenger):
    if challenger * 100 <= control * 90:
        return "MeetsGain"
    if challenger * 100 <= control * 105:
        return "WithinLimit"
    return "ExceedsLimit"


def cost(rows):
    return dict(first_visible_p95_us=p95([r["first_us"] for r in rows]),
                completion_p95_us=p95([r["completion_us"] for r in rows]),
                total_energy_microjoules=str(sum((r["reading"]["energy_nj"] + 500) // 1000
                                                for r in rows)))


def window(left, right):
    a, b = cost(left), cost(right)
    return dict(control=a, challenger=b,
                first_visible=change(a["first_visible_p95_us"], b["first_visible_p95_us"]),
                latency=change(a["completion_p95_us"], b["completion_p95_us"]),
                energy=change(int(a["total_energy_microjoules"]), int(b["total_energy_microjoules"])))


def compare(control, rows, width):
    windows = [window(control[i:i+30], rows[i:i+30]) for i in (0, 30)]
    longest = max(r["draft"]["max_block_us"] for r in rows)
    if not any(all(w[gain] == "MeetsGain" and w[other] != "ExceedsLimit" for w in windows)
               for gain, other in (("energy", "latency"), ("latency", "energy"))):
        decision = {"Costs": "KeepControl"}
    elif any(w["challenger"]["first_visible_p95_us"] > FIRST_US for w in windows):
        decision = "FirstVisibleLimit"
    elif longest > BLOCK_US:
        decision = "BlockLimit"
    else:
        decision = "Qualified"
    return dict(width=width, decision=decision, longest_block_us=longest,
                accepted=sum(r["draft"]["accepted"] for r in rows),
                verified=sum(r["draft"]["verified"] for r in rows),
                evidence=dict(samples_per_window=30, required_gain_percent=10,
                              maximum_regression_percent=5, windows=windows))


def check_row(row, expected_id, batches, case):
    arm, work, reading = row["arm"], row["draft"], row["reading"]
    require(row["id"] == expected_id, "request order")
    require(row["batches"] == batches, "prefill shape")
    require(positive(row["managed_mb"]) and row["managed_mb"] <= 4096, "managed budget")
    require(positive(row["first_us"]) and positive(row["completion_us"]) and
            row["first_us"] <= row["completion_us"] <= reading["elapsed_us"], "completion clock")
    require(positive(row["longest_gap_us"]) and
            row["longest_gap_us"] <= row["completion_us"] - row["first_us"], "delivery gap")
    require(positive(reading["energy_nj"]) and reading["energy_nj"] >= 500, "energy reading")
    require(0 < reading["footprint_bytes"] <= reading["lifetime_peak_bytes"], "memory reading")
    counts = (row["decodes"], work["accepted"], work["verified"], work["blocks"])
    expected = {
        "copy": [(15, 0, 0, 0), (6, 10, 10, 5), (4, 12, 12, 3)],
        "edit": [(15, 0, 0, 0), (8, 8, 9, 5), (6, 10, 10, 3)],
    }.get(case, [(15, 0, 0, 0), (7, 8, 12, 6), (5, 11, 11, 4)])
    require(counts == expected[arm], "lookup work")
    require(work["proposed"] == work["verified"] and "lookup" not in work, "fixed trial")
    total = work["proposal_us"] + work["verification_us"]
    require(0 <= work["max_block_us"] <= total <= row["completion_us"]
            and bool(work["max_block_us"]) == bool(arm), "block timing")


def replay(lines):
    require(len(lines) == 123, "expected two complete series")
    meta = lines[0]
    require(meta["model"] in PINS and PINS[meta["model"]]["sha256"] == meta["sha256"]
            and metal(meta["device"]) and "Apple M4 Pro" in meta["device"]
            and meta["native"] == "8642541b255bfb5dc39cd351a178be09013a55d6", "model or device")
    require(meta["first"] == dict(secs=0, nanos=FIRST_US * 1000)
            and meta["block"] == dict(secs=0, nanos=BLOCK_US * 1000)
            and meta["cap"] == 16, "workload settings")
    result = {}
    transfer = lines[1].get("word") == "copy"
    frozen = "Four" if transfer and meta["model"] == "qwen3-0.6b" else None
    cases = ("copy", "edit") if transfer else ("apple", "blue")
    expected_id = 4
    for word, start in zip(cases, (1, 62)):
        arms = [[], [], []]
        batches = lines[start]["rows"][0]["batches"]
        require(batches and all(map(positive, batches)), "empty prompt")
        for i, group in enumerate(lines[start:start+60]):
            require((group["word"], group["group"]) == (word, i), "group identity")
            require([r["arm"] for r in group["rows"]] == ORDERS[(meta["offset"] + i) % 6],
                    "arm order")
            for row in group["rows"]:
                check_row(row, expected_id, batches, word)
                arms[row["arm"]].append(row)
                expected_id += 1
        comparisons = [compare(arms[0], arms[i], WIDTHS[i]) for i in (1, 2)]
        eligible = [c for c in comparisons if c["decision"] == "Qualified"]
        preferred = None
        if eligible:
            preferred = min(eligible, key=lambda c: max(w["challenger"]["completion_p95_us"]
                                                        for w in c["evidence"]["windows"]))["width"]
        review = dict(groups=60, first_visible_limit=meta["first"], block_limit=meta["block"],
                      comparisons=comparisons, preferred=preferred)
        require(lines[start+60] == dict(word=word, review=review, frozen=frozen), "review or freeze")
        result[word] = dict(preferred=preferred, frozen=frozen,
                            decisions=[c["decision"] for c in comparisons],
                            arms=[dict(**cost(rows), longest_gap_p95_us=p95(
                                [r["longest_gap_us"] for r in rows]), longest_block_us=max(
                                r["draft"]["max_block_us"] for r in rows)) for rows in arms])
        if not transfer:
            frozen = preferred
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    for path in parser.parse_args().files:
        print(path, json.dumps(replay([json.loads(line) for line in path.read_text().splitlines()])))
