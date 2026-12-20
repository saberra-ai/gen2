"""Check three-arm lookup recordings and independently replay the two planner windows."""
import argparse
from itertools import count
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


def compare(control, rows, width, block_us=BLOCK_US):
    windows = [window(control[i:i+30], rows[i:i+30]) for i in (0, 30)]
    longest = max(r["draft"]["max_block_us"] for r in rows)
    if not any(all(w[gain] == "MeetsGain" and w[other] != "ExceedsLimit" for w in windows)
               for gain, other in (("energy", "latency"), ("latency", "energy"))):
        decision = {"Costs": "KeepControl"}
    elif any(w["challenger"]["first_visible_p95_us"] > FIRST_US for w in windows):
        decision = "FirstVisibleLimit"
    elif longest > block_us:
        decision = "BlockLimit"
    else:
        decision = "Qualified"
    return dict(width=width, decision=decision, longest_block_us=longest,
                accepted=sum(r["draft"]["accepted"] for r in rows),
                verified=sum(r["draft"]["verified"] for r in rows),
                evidence=dict(samples_per_window=30, required_gain_percent=10,
                              maximum_regression_percent=5, windows=windows))


def check_row(row, expected_id, batches, case, cancelled=False):
    arm, work, reading = row["arm"], row["draft"], row["reading"]
    require(all(type(n) is int and n >= 0 for n in
                (row["id"], arm, row["decodes"], reading["elapsed_us"], *work.values())),
            "invalid counter or clock")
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
        "retained": [(16, 0, 0, 0), (6, 10, 10, 5), (4, 12, 12, 3)],
        "edit": [(15, 0, 0, 0), (8, 8, 9, 5), (6, 10, 10, 3)],
    }.get(case, [(15, 0, 0, 0), (7, 8, 12, 6), (5, 11, 11, 4)])
    if cancelled:
        decodes, accepted, verified, blocks = counts
        width = arm * 2
        queued = width if blocks and decodes == blocks + 1 else 0
        advanced = decodes + accepted
        visible = row["events"] if case == "retained" else row["text_events"]
        require(positive(visible) and row["tokens"] in (None, visible)
                and 0 < decodes <= expected[arm][0] and 0 <= blocks <= expected[arm][3]
                and blocks < decodes and bool(blocks) == bool(arm)
                and accepted == verified == blocks * width
                and visible - int(visible == 16 and case != "retained") <= advanced
                <= min(16, visible + queued + 1), "cancelled lookup work")
    else:
        require(counts == expected[arm], "lookup work")
    require(work["proposed"] == work["verified"] and "lookup" not in work, "fixed trial")
    total = work["proposal_us"] + work["verification_us"]
    require(0 <= work["max_block_us"] <= total <= row["completion_us"]
            and bool(work["max_block_us"]) == bool(arm), "block timing")


def choose(comparisons):
    eligible = [c for c in comparisons if c["decision"] == "Qualified"]
    if eligible:
        return min(eligible, key=lambda c: max(w["challenger"]["completion_p95_us"]
                                               for w in c["evidence"]["windows"]))["width"]


def check_interrupt(row, after, delay):
    release = row["release_us"]
    require(type(row["cancelled"]) is bool and positive(row["text_events"])
            and after <= row["text_events"] <= 16
            and (row["cancelled"] or row["tokens"] == row["text_events"] == 16), "cancellation outcome")
    require(all(type(row[k]) is int and row[k] >= 0 for k in ("pause_us", "cancel_us", "terminal_us"))
            and row["pause_us"] >= delay and row["cancel_us"] <= row["terminal_us"]
            and positive(row["terminal_us"]), "cancellation clock")
    elapsed = row["reading"]["elapsed_us"] - row["first_us"] - row["pause_us"]
    require(row["terminal_us"] <= elapsed and
            ((not row["cancelled"] and release is None) or positive(release) and release <= elapsed),
            "release clock")
    require(all(row[k] == row["draft"][k] for k in ("accepted", "max_block_us")),
            "cancellation counters")


def window_p95(arms, key):
    return [[p95([row[key] for row in rows[i:i+30]]) for rows in arms] for i in (0, 30)]


def delivery_review(arms, gaps, releases, limit, *, block=BLOCK_US, cancellation=20_000):
    def duration(us):
        return dict(secs=0, nanos=us * 1000)

    comparisons = [compare(arms[0], arms[i], WIDTHS[i], block) for i in (1, 2)]
    for i, candidate in enumerate(comparisons, 1):
        if candidate["decision"] != "Qualified":
            continue
        if any(w[i] > limit for w in gaps):
            candidate["decision"] = "DeliveryGapLimit"
        elif any(w[i] >= cancellation for w in releases):
            candidate["decision"] = "CancellationLimit"
    return dict(groups=60, first_visible_limit=duration(FIRST_US), block_limit=duration(block),
                comparisons=comparisons, preferred=choose(comparisons),
                delivery=dict(gap_limit=duration(limit), cancellation_limit=duration(cancellation),
                              cancellation_groups=60, gap_p95_us=gaps, release_p95_us=releases))


def replay_delivery(lines):
    meta = lines[0]
    require(type(meta["seed"]) is int and 0 <= meta["seed"] < 2**64, "random seed")
    groups = lines[1:-2]
    require(60 <= len(groups) - 60 <= 75, "incomplete delivery series")
    batches = [38 if meta["model"] == "qwen3-0.6b" else 61]
    arms, stops = [[], [], []], [[], [], []]
    records = iter(groups)
    ids = count(4)
    attempts = 0

    def next_group(index, interrupt):
        group = next(records, {})
        require(group.get("group") == index and ("attempt" in group) == interrupt,
                "delivery group identity")
        order = ORDERS[(meta["offset"] + index + int(interrupt)) % 6]
        require([r["arm"] for r in group["rows"]] == order, "arm order")
        return group

    for i in range(60):
        full = next_group(i, False)
        for row in full["rows"]:
            require("cancelled" not in row and row["tokens"] == row["text_events"] == 16,
                    "completed copy")
            check_row(row, next(ids), batches, "copy")
            arms[row["arm"]].append(row)

        trigger = None
        while True:
            group = next_group(i, True)
            attempts += 1
            after, delay = group["after"], group["offset_us"]
            require(group["attempt"] == attempts and type(after) is type(delay) is int
                    and 4 <= after <= 6 and 0 <= delay <= 2500
                    and trigger in (None, (after, delay)), "cancellation attempt")
            trigger = after, delay
            for row in group["rows"]:
                check_row(row, next(ids), batches, "copy", row["cancelled"])
                check_interrupt(row, after, delay)
            matched = all(r["cancelled"] for r in group["rows"])
            require(group["matched"] is matched, "cancellation match")
            if matched:
                for row in group["rows"]:
                    stops[row["arm"]].append(row)
                break
    require(next(records, None) is None, "extra delivery group")
    gaps = window_p95(arms, "longest_gap_us")
    releases = window_p95(stops, "release_us")
    result = dict(attempts=attempts, gap_p95_us=gaps, release_p95_us=releases, reviews={})
    for limit, record in zip((20_000, 10_000), lines[-2:]):
        review = delivery_review(arms, gaps, releases, limit)
        require(record == dict(review=review), "delivery review")
        result["reviews"][limit] = dict(preferred=review["preferred"],
                                        decisions=[c["decision"] for c in review["comparisons"]])
    return result


def retained_measurements(groups, ids, retained, batch, answer):
    records = iter(groups)
    arms, stops = [[], [], []], [[], [], []]
    for index in range(60):
        for interrupt in (False, True):
            trigger = None
            for attempt in range(4):
                group = next(records, {})
                require(group.get("group") == index and group["attempt"] == attempt, "group identity")
                rows = group["rows"]
                require([r["arm"] for r in rows] == ORDERS[(index + int(interrupt)) % 6], "arm order")
                if interrupt:
                    after, offset = group["stop"]
                    require(type(after) is type(offset) is int and 4 <= after <= 6
                            and 0 <= offset <= 2500 and trigger in (None, group["stop"]), "trigger")
                    trigger = group["stop"]
                else:
                    require(group["stop"] is None, "unexpected interrupt")
                for row in rows:
                    cancelled = row["cancelled"]
                    require(type(cancelled) is bool and (interrupt or not cancelled), "outcome")
                    require(row["reuse"] == {"WarmAppend": retained}
                            and (row["prompt"] == retained + batch or cancelled and row["prompt"] is None),
                            "retained prefix")
                    check_row(row, next(ids), [batch], "retained", cancelled)
                    if cancelled:
                        require(positive(row["release_us"]) and row["release_us"] <=
                                row["reading"]["elapsed_us"] - row["first_us"], "release clock")
                        require(after <= row["events"] <= 16 and row["text"]
                                and answer.startswith(row["text"]), "partial copy")
                    else:
                        require(row["events"] == row["tokens"] == 16 and row["text"] == answer
                                and row["release_us"] is None, "complete copy")
                if not interrupt or all(row["cancelled"] for row in rows):
                    for row in rows:
                        (stops if interrupt else arms)[row["arm"]].append(row)
                    break
            else:
                raise ValueError("unmatched cancellation group")
    require(next(records, None) is None, "extra group")
    gaps = window_p95(arms, "longest_gap_us")
    releases = window_p95(stops, "release_us")
    return arms, gaps, releases


def retained_task(meta):
    require(meta["seed"] == 9217 and meta["offset"] == 0, "retained trial settings")
    retained, batch, prepared, cold = {
        "qwen3-0.6b": (13, 42, 45, 38),
        "llama-3.2-3b-instruct": (42, 36, 72, 61),
    }[meta["model"]]
    answer = "The old bridge crosses the river north of the market. At noon we left."
    return retained, batch, prepared, cold, answer


def replay_retained(lines):
    retained, batch, prepared, cold, answer = retained_task(lines[0])
    arms, gaps, releases = retained_measurements(lines[1:-2], count(8, 2), retained, batch, answer)
    result = dict(first_us=window_p95(arms, "first_us"), completion_us=window_p95(arms, "completion_us"),
                  gap_us=gaps, release_us=releases, reviews={})
    for ms, record in zip((20, 100), lines[-2:]):
        limit = ms * 1000
        review = delivery_review(arms, gaps, releases, limit, block=limit, cancellation=limit)
        require(record["ms"] == ms and record["review"] == review, "retained delivery review")
        width = review["preferred"]
        choice = dict(groups=60, cancellation_groups=60, expected_retained_tokens=retained,
                      width=width, fallback=None if width else "NoQualifiedWidth")
        checks = record["checks"]
        shapes = {
            "matched": ({"WarmAppend": retained}, [batch], None),
            "prepared": ({"WarmAppend": prepared}, [retained + batch - prepared], "Context"),
            "cold": ("Cold", [cold], "Context"),
            "edited": ({"WarmAppend": retained}, [batch + 1], "Prefill"),
        }
        require([c["case"] for c in checks] == list(shapes), "check order")
        for check in checks:
            reuse, batches, reason = shapes[check["case"]]
            require(check["selection"] == choice and check["text"] == answer.replace("market", "castle"),
                    "held-out answer or selection")
            require(check["fallback"] == (reason if width else None)
                    and check["accepted"] == (0 if reason else [0, 10, 12][WIDTHS.index(width)]),
                    "held-out lookup work")
            require(check["reuse"] == reuse and check["batches"] == batches, "held-out prefill")
        result["reviews"][ms] = dict(preferred=width,
                                    decisions=[c["decision"] for c in review["comparisons"]])
    return result


def held_out_costs(arms, limit):
    result = window(*arms)
    gaps = [p95([r["longest_gap_us"] for r in arm]) for arm in arms]
    blocks = [max(r["draft"]["max_block_us"] for r in arm) for arm in arms]
    faster = result["latency"] == "MeetsGain" and result["energy"] != "ExceedsLimit"
    cheaper = result["energy"] == "MeetsGain" and result["latency"] != "ExceedsLimit"
    return dict(**result, gap_us=gaps, longest_block_us=blocks,
                meets_cost_goal=faster or cheaper,
                within_delivery_limits=(result["challenger"]["first_visible_p95_us"] <= FIRST_US
                                        and max(gaps[1], blocks[1]) <= limit),
                under_100=[sum(r["completion_us"] < FIRST_US for r in arm) for arm in arms])


def replay_prefixes(lines):
    retained, batch, prepared, cold, answer = retained_task(lines[0])
    timed = lines[0].get("timed_preview", False)
    require(type(timed) is bool, "preview settings")
    prompt = retained + batch
    boundary = lines.index({"prepared": True})
    ids = count(8, 2)
    shorter = retained_measurements(lines[1:boundary], ids, retained, batch, answer)
    for _ in range(3):
        next(ids)
    longer = retained_measurements(lines[boundary + 1:-2], ids, prepared, prompt - prepared, answer)
    last = next(ids) - 2
    result = {}
    for ms, record in zip((20, 100), lines[-2:]):
        limit = ms * 1000
        reviews = [delivery_review(*rows, limit, block=limit, cancellation=limit)
                   for rows in (shorter, longer)]
        require(record["ms"] == ms and record["reviews"] == reviews, "prefix reviews")
        widths = [review["preferred"] for review in reviews]
        choices = [dict(groups=60, cancellation_groups=60, expected_retained_tokens=n,
                        width=w, fallback=None if w else "NoQualifiedWidth")
                   for n, w in zip((retained, prepared), widths)]

        def check(row, case, measured):
            nonlocal last
            last += 1 if case == "cold" else 2
            require(row["case"] == case and row["measured"] is measured, "submission order")
            require(positive(row.get("preview_ns")) if timed else "preview_ns" not in row,
                    "preview duration")
            require(row["selection"] == (choices if measured else [None, None]), "prefix selection")
            total = cold if case == "cold" else prompt + int(case == "edited")
            kept = retained
            reason = None
            if case == "partial":
                kept = row["reuse"]["WarmAppend"]
                require(retained < kept < prepared, "partial prefix")
                reason = "Context"
            elif case == "cold":
                kept, reason = 0, "Context"
            elif case == "edited":
                reason = "Prefill"
            elif case == "prepared":
                kept = prepared
            require(row["reuse"] == ({"WarmAppend": kept} if kept else "Cold")
                    and row["prompt"] == total, "actual input")
            width = widths[int(case == "prepared")] if measured and not reason else None
            fallback = (reason or "NoQualifiedWidth") if measured and any(widths) and not width else None
            require(row["width"] == width and row["arm"] == WIDTHS.index(width)
                    and row["fallback"] == fallback, "matched width")
            check_row(row, last, [total - kept], "retained")
            require(row["tokens"] == row["events"] == 16
                    and row["text"] == answer.replace("market", "castle"), "held-out copy")

        require(len(record["probes"]) == 3 and len(record["pairs"]) == 90, "held-out sample count")
        for row, case in zip(record["probes"], ("partial", "cold", "edited")):
            check(row, case, True)
        samples = {case: [[], []] for case in ("ordinary", "prepared", "withdrawn")}
        pairs = iter(record["pairs"])
        for i in range(30):
            for case, arms in samples.items():
                pair = next(pairs)
                require(len(pair) == 2, "held-out pair")
                for row, measured in zip(pair, (i % 2 == 0, i % 2 == 1)):
                    check(row, case, measured)
                    arms[int(measured)].append(row)
        result[ms] = dict(widths=widths, decisions=[[c["decision"] for c in r["comparisons"]]
                                                   for r in reviews],
                          cases={case: held_out_costs(arms, limit)
                                 for case, arms in samples.items()})
        if timed:
            result[ms]["preview_p95_ns"] = [
                p95([r["preview_ns"] for arms in samples.values() for r in arms[i]])
                for i in (0, 1)
            ]
    return result


def replay(lines):
    require(lines, "expected complete series")
    meta = lines[0]
    require(meta["model"] in PINS and PINS[meta["model"]]["sha256"] == meta["sha256"]
            and metal(meta["device"]) and "Apple M4 Pro" in meta["device"]
            and meta["native"] == "8642541b255bfb5dc39cd351a178be09013a55d6", "model or device")
    require(type(meta["offset"]) is int and 0 <= meta["offset"] < 6 and meta["cap"] == 16,
            "workload settings")
    if meta.get("prefixes") is True:
        return replay_prefixes(lines)
    if meta.get("retained") is True:
        return replay_retained(lines)
    if "seed" in meta:
        return replay_delivery(lines)
    require(len(lines) == 123, "expected two complete series")
    require(meta["first"] == dict(secs=0, nanos=FIRST_US * 1000)
            and meta["block"] == dict(secs=0, nanos=BLOCK_US * 1000), "workload settings")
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
        preferred = choose(comparisons)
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
