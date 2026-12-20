"""Recompute frozen live-append predictions and held-out errors without loading either model."""
import argparse
import json
import re
from pathlib import Path
from statistics import median, median_low

from resident_growing import BOUNDARIES
from resident_prefix import MODELS, RESULTS, check_device
from responsiveness import positive, require

TRAIN, HOLDOUT = 30, 15
SEEDS = ("the captain", "a diver", "a journalist")
ROLES = ("the cook", "a biologist", "the pilot", "a sailor", "the medic")
SAVED = RESULTS / "forecast"


def times(row):
    cost = row["cost"]
    require(positive(cost["setup_us"]) and type(cost["queue_us"]) is int and cost["queue_us"] >= 0
            and positive(cost["first_visible_us"]) and positive(cost["remaining_decode_us"])
            and cost["decode_intervals"] == 15 and cost["validation_us"] == 0, "invalid cost")
    visible = cost["queue_us"] + cost["first_visible_us"]
    return visible, visible + cost["remaining_decode_us"]


def frozen(rows):
    return [median_low(column) for column in zip(*map(times, rows))]


def verify(rows, name, *, complete=False):
    require(len(rows) == 2 * (TRAIN + HOLDOUT), "missing trial")
    profile = rows[0]["profile"]
    check_device(profile, MODELS[name])
    base, _, end, prompt = BOUNDARIES[name]
    if complete:
        end = prompt
    keys = {}
    last = 0
    for i, row in enumerate(rows):
        pair, position = divmod(i, 2)
        prepared = pair % 2 == position
        revoked = not prepared and pair >= TRAIN and (pair - TRAIN) % 3 == 0
        roles = SEEDS if pair < TRAIN else ROLES
        require(row["role"] == roles[pair % len(roles)], "wrong prompt role")
        retained = end if prepared else base
        require(row["profile"] == profile and row["pair"] == pair and row["prepared"] is prepared
                and row["revoked"] is revoked and row["request_id"] > last, "wrong trial or rotation")
        last = row["request_id"]
        hit = complete and prepared
        require(row["input"] == dict(prompt_tokens=prompt, retained_tokens=retained, max_tokens=16,
                                     prefill_policy="Interruptible" if complete else "Responsive")
                and row["submitted"] == (None if hit else prompt - retained)
                and row["reused"] == {"PreparedMessage" if hit else "WarmAppend": retained},
                "wrong native boundary")
        key = row["workload"]
        require(re.fullmatch("[0-9a-f]{64}", key) and keys.setdefault(prepared, key) == key
                and keys.get(not prepared) != key, "mixed calibration profiles")
        require(re.fullmatch("[0-9a-f]{64}", row["digest"])
                and (not position or row["digest"] == rows[i - 1]["digest"]), "reply changed")
        times(row)
        if pair < TRAIN:
            require(row["prediction"] is None, "forecast before qualification")
    train = rows[:2 * TRAIN]
    split = {p: frozen([r for r in train if r["prepared"] == p]) for p in (False, True)}
    pooled = frozen(train)
    held = rows[2 * TRAIN:]
    for role in ROLES:
        group = [r for r in held if r["role"] == role]
        require(len(group) == 6 and sum(r["prepared"] for r in group) == 3
                and sum(r["revoked"] for r in group) == 1, "unbalanced prompt cases")
    for row in held:
        expected = split[row["prepared"] or row["revoked"]]
        require(row["prediction"] == {"selected": expected, "pooled": pooled},
                "forecast disagrees with pre-dispatch evidence")
    return held


def errors(rows):
    def score(policy, column):
        values = []
        for row in rows:
            estimate = row["prediction"][policy][column]
            actual = times(row)[column]
            values.append(100 * abs(estimate - actual) / actual)
        return round(median(values), 2)
    return dict(count=len(rows), **{policy: [score(policy, i) for i in (0, 1)]
                                   for policy in ("selected", "pooled")})


def replay(directory):
    results = {}
    for name in MODELS:
        held = []
        refreshed = []
        runs = []
        for launch in (1, 2):
            path = directory / f"{name}-{launch}.jsonl"
            rows = list(map(json.loads, path.read_text().splitlines()))
            run = verify(rows, name)
            runs.append(errors(run))
            held.extend(run)
            ordinary = frozen([r for r in rows[:2 * TRAIN] if not r["prepared"]])
            for row in run:
                if row["revoked"]:
                    prediction = dict(row["prediction"], selected=ordinary)
                    refreshed.append(dict(row, prediction=prediction))
        results[name] = dict(launches=runs, all=errors(held),
                             ordinary=errors([r for r in held if not r["prepared"] and not r["revoked"]]),
                             prepared=errors([r for r in held if r["prepared"]]),
                             withdrawn=errors([r for r in held if r["revoked"]]),
                             withdrawal_replay=errors(refreshed)["selected"])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=SAVED)
    print(json.dumps(replay(parser.parse_args().directory), indent=2))
