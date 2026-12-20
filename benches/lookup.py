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
REPLIES = (
    "The old bridge crosses the river north of the market . At noon we left .".split(),
    "The bridge crosses the river north of the market . We left .".split(),
)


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


def check_row(row, expected_id, batches, case, cancelled=False, *, budget=None):
    reading = row["reading"]
    require(all(type(n) is int and n >= 0 for n in (row["id"], row["arm"], reading["elapsed_us"])),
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
    check_work(row, row["arm"], case, cancelled, budget)


def check_work(row, arm, case, cancelled, budget):
    work = row["draft"]
    decodes = row["decodes"]
    accepted, verified, blocks = work["accepted"], work["verified"], work["blocks"]
    require(positive(decodes) and all(type(n) is int and n >= 0 for k, n in work.items() if k != "lookup"),
            "invalid counter or clock")
    recorded = row.get("lookup_block_budget_us")
    require(recorded == budget and (budget is None or positive(recorded)), "lookup block budget")
    width = arm * 2
    longest = work["max_block_us"]
    total = work["proposal_us"] + work["verification_us"]
    require(work["proposed"] == verified, "lookup proposals")
    require(longest <= total <= min(row["completion_us"], blocks * longest)
            and bool(longest) == bool(arm), "block timing")
    overrun = budget is not None and longest > budget
    if budget is not None and blocks:
        feedback = work.get("lookup")
        require(feedback == dict(overruns=int(overrun), proposal_limit=0 if overrun else width)
                and all(type(n) is int for n in feedback.values()), "lookup feedback")
        require(total <= longest + (blocks - 1) * min(longest, budget), "block timing")
    else:
        require("lookup" not in work, "unexpected lookup feedback")

    long_reply = [(16, 0, 0, 0), (6, 10, 10, 5), (4, 12, 12, 3)]
    expected = {
        "copy": [(15, 0, 0, 0), (6, 10, 10, 5), (4, 12, 12, 3)],
        "retained": long_reply,
        "reply": long_reply,
        "short": [(13, 0, 0, 0), (5, 8, 8, 4), (4, 9, 12, 3)],
        "edit": [(15, 0, 0, 0), (8, 8, 9, 5), (6, 10, 10, 3)],
    }.get(case, [(15, 0, 0, 0), (7, 8, 12, 6), (5, 11, 11, 4)])
    length = 13 if case == "short" else 16
    if cancelled or overrun:
        require(bool(blocks) == bool(arm) and blocks <= expected[arm][3], "lookup blocks")
        require(verified == blocks * width and accepted == min(verified, expected[arm][1]), "lookup work")
    if cancelled:
        queued = width if blocks and decodes == blocks + 1 else 0
        advanced = decodes + accepted
        visible = row["events"] if case == "retained" else row["text_events"]
        require(positive(visible) and row["tokens"] in (None, visible)
                and blocks < decodes and (overrun or decodes <= expected[arm][0])
                and visible - int(visible == 16 and case == "copy") <= advanced
                <= min(length, visible + queued + 1), "cancelled lookup work")
    elif overrun:
        require(decodes + accepted == length, "lookup work after overrun")
    else:
        require((decodes, accepted, verified, blocks) == expected[arm], "lookup work")


def choose(comparisons):
    eligible = [c for c in comparisons if c["decision"] == "Qualified"]
    if eligible:
        return min(eligible, key=lambda c: max(w["challenger"]["completion_p95_us"]
                                               for w in c["evidence"]["windows"]))["width"]


def valid_release(release, elapsed, cancelled):
    if release is None:
        return not cancelled
    return type(release) is int and 0 <= release <= elapsed


def check_interrupt(row, after, delay, length=16):
    release = row["release_us"]
    require(type(row["cancelled"]) is bool and positive(row["text_events"])
            and after <= row["text_events"] <= length
            and (row["cancelled"] or row["tokens"] == row["text_events"] == length), "cancellation outcome")
    require(all(type(row[k]) is int and row[k] >= 0 for k in ("pause_us", "cancel_us", "terminal_us"))
            and row["pause_us"] >= delay and row["cancel_us"] <= row["terminal_us"]
            and positive(row["terminal_us"]), "cancellation clock")
    elapsed = row["reading"]["elapsed_us"] - row["first_us"] - row["pause_us"]
    require(row["terminal_us"] <= elapsed and valid_release(release, elapsed, row["cancelled"]),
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


def reply_words(index):
    return REPLIES[(index // 6 + index) % 2]


def check_delivery_row(row, request_id, batches, words, *, held=False, budget=None):
    cancelled = row.get("cancelled", False)
    if not words:
        check_row(row, request_id, batches, "copy", cancelled)
        require(cancelled or row["tokens"] == row["text_events"] == 16, "completed copy")
        return
    check_row(row, request_id, batches, "short" if len(words) == 13 else "reply", cancelled, budget=budget)
    visible = row["text_events"]
    require(positive(visible) and visible <= len(words)
            and (cancelled or row["tokens"] == visible == len(words)), "reply length")
    text = " ".join(words[:visible]).replace(" .", ".")
    if held:
        text = text.replace("market", "castle")
    require(row["text"] == text and row["outcome"] == ("Cancelled" if cancelled else "Stop"),
            "reply text or outcome")


def held_replies(pairs, ids, batches, choice, live):
    arms = [[], []]
    for i, pair in enumerate(pairs):
        require(pair["held"] == i and len(pair["rows"]) == 2, "held-out pair")
        for row, planned in zip(pair["rows"], (i % 2, 1 - i % 2)):
            require("cancelled" not in row and row["selection"] == (choice if planned else None)
                    and row["arm"] == (WIDTHS.index(choice["width"]) if planned else 0),
                    "held-out selection")
            check_delivery_row(row, next(ids), batches, reply_words(i), held=True,
                               budget=BLOCK_US if live and planned else None)
            arms[planned].append(row)
    return dict(**held_out_costs(arms, BLOCK_US), pairs=len(pairs),
                width=choice["width"], fallback=choice["fallback"],
                planned_faster=sum(b["completion_us"] < a["completion_us"] for a, b in zip(*arms)))


def replay_delivery(lines):
    meta = lines[0]
    require(type(meta["seed"]) is int and 0 <= meta["seed"] < 2**64, "random seed")
    replies = meta.get("replies") is True
    if replies:
        lines, pairs = lines[:-24], lines[-24:]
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
        words = reply_words(i) if replies else None
        full = next_group(i, False)
        for row in full["rows"]:
            require("cancelled" not in row and row.get("selection") is None, "expected trial completion")
            check_delivery_row(row, next(ids), batches, words)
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
                check_delivery_row(row, next(ids), batches, words)
                check_interrupt(row, after, delay, len(words) if replies else 16)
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
        if replies:
            review["reply_cap"] = meta["cap"]
        require(record == dict(review=review), "delivery review")
        result["reviews"][limit] = dict(preferred=review["preferred"],
                                        decisions=[c["decision"] for c in review["comparisons"]])
    if replies:
        choice = selection(meta, None, lines[-2]["review"])
        result["held"] = held_replies(pairs, ids, batches, choice, meta.get("live_block_budget"))
    return result


def check_message_work(row, pending, prepared):
    native = row["native"]
    require(positive(row["preparation_us"]) if prepared else row["preparation_us"] is None,
            "missing or unexpected preparation time")
    cold = row.get("case") == "cold"
    require(native.get("context_create", {}).get("calls", 0) == int(cold)
            and not {"context_reuse", "context_reset", "restore", "draft_injection"}.intersection(native),
            "wrong native context")
    if pending:
        require("logits_check" not in native and native["prefill"]["calls"] == 1
                and native["prefill"]["submitted_tokens"] == pending,
                "foreground prompt work")
    else:
        require(native.get("logits_check", {}).get("calls") == 1 and "prefill" not in native,
                "expected live prepared scores")
    work = row["draft"]
    cancelled = row.get("cancelled", row.get("stop", {}).get("cancelled", False))
    submitted = native["decode"]["submitted_tokens"] - row["decodes"]
    unfinished = submitted - work["verified"]
    attempts = native.get("draft", {}).get("calls", 0)
    require(native["decode"]["calls"] == row["decodes"] and attempts >= work["blocks"] and
            (unfinished == 0 or cancelled and unfinished == 2 * row["arm"]
             and attempts > work["blocks"]), "native verification work")
    if work.get("lookup", {}).get("overruns"):
        require(unfinished == 0 and attempts == work["blocks"], "verification after overrun")
    if "stop" in row:
        require(row["stop"]["native_max_us"] == max(n["max_us"] for n in native.values())
                and row["stop"]["decode_max_us"] == native["decode"]["max_us"], "stop evidence")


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
                    require(row["reuse"] == {("WarmAppend" if batch else "PreparedMessage"): retained}
                            and (row["prompt"] == retained + batch or cancelled and row["prompt"] is None),
                            "retained prefix")
                    check_row(row, next(ids), [batch] if batch else [], "retained", cancelled)
                    if not batch:
                        check_message_work(row, 0, True)
                    if interrupt:
                        require(valid_release(row["release_us"], row["reading"]["elapsed_us"] - row["first_us"],
                                              cancelled), "release clock")
                    if cancelled:
                        require(after <= row["events"] <= 16 and row["text"]
                                and answer.startswith(row["text"]), "partial copy")
                    else:
                        require(row["events"] == row["tokens"] == 16 and row["text"] == answer
                                and (interrupt or row["release_us"] is None), "complete copy")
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


def selection(meta, retained, review):
    width = review["preferred"]
    result = dict(groups=60, cancellation_groups=60,
                  width=width, fallback=None if width else "NoQualifiedWidth")
    if retained is not None:
        result["expected_retained_tokens"] = retained
    if "reply_cap" in review:
        result["reply_cap"] = review["reply_cap"]
    if "reply_cap" in review or meta.get("width_decisions") is True:
        two, four = review["comparisons"]
        result.update(two_proposals=two["decision"], four_proposals=four["decision"])
    return result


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
        choice = selection(lines[0], retained, review)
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
            arm = WIDTHS.index(width) if not reason else 0
            if lines[0].get("live_block_budget"):
                require("draft" in check and "decodes" in check and positive(check.get("completion_us")),
                        "missing held-out lookup evidence")
                check_work(check, arm, "retained", False, limit)
                accepted = check["draft"]["accepted"]
            else:
                require("draft" not in check and check.get("lookup_block_budget_us") is None,
                        "unexpected lookup evidence")
                accepted = [0, 10, 12][arm]
            require(check["fallback"] == (reason if width else None) and check["accepted"] == accepted,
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


def check_stop(row, expected, first):
    stop = row["stop"]
    after, delay = stop["after"], stop["delay_us"]
    require(type(after) is type(delay) is int and 4 <= after <= 6 and 0 <= delay <= 2500,
            "held-out trigger")
    require(type(stop["cancelled"]) is bool and after <= row["events"] <= 16
            and stop["seen"] == " ".join(expected.split()[:after]) and row["text"].startswith(stop["seen"])
            and expected.startswith(row["text"]), "interrupted text")
    elapsed = row["reading"]["elapsed_us"]
    require(all(type(stop[k]) is int and stop[k] >= 0 for k in ("pause_us", "call_us", "terminal_us"))
            and stop["pause_us"] >= delay and stop["call_us"] <= stop["terminal_us"]
            and positive(stop["terminal_us"]), "stop clock")
    available = elapsed - row["first_us"] - stop["pause_us"]
    release = stop["release_us"]
    require(stop["terminal_us"] <= available and valid_release(release, available, stop["cancelled"]),
            "held-out release")
    require(positive(stop["decode_max_us"]) and positive(stop["native_max_us"])
            and stop["decode_max_us"] <= stop["native_max_us"] <= elapsed, "native clocks")
    require(("recovery" in row) == (first and stop["cancelled"]), "missing recovery or extra turn")
    if "recovery" in row:
        successor = row["recovery"]["after"]
        require(successor == row["recovery"]["control"] and successor["reuse"] == "Cold"
                and successor["text"] and successor["outcome"] in ("Stop", "Length")
                and positive(successor["prompt"]) and positive(successor["tokens"]) and successor["tokens"] <= 8,
                "history rebuild")


def stop_costs(arms, limit):
    def summary(rows):
        def values(name):
            return [r["stop"][name] for r in rows]
        release = values("release_us")
        return dict(call_p95_us=p95(values("call_us")), terminal_p95_us=p95(values("terminal_us")),
                    release_p95_us=p95(release), release_max_us=max(release),
                    native_max_us=max(values("native_max_us")), decode_max_us=max(values("decode_max_us")),
                    longest_block_us=max(r["draft"]["max_block_us"] for r in rows),
                    released_under_20_ms=sum(x < 20_000 for x in release),
                    meets_limit=p95(release) < limit)
    return dict(control=summary(arms[0]), challenger=summary(arms[1]))


def prefix_pairs(record, check, interrupt, paired):
    require(len(record["probes"]) == 3, "held-out probe count")
    for row, case in zip(record["probes"], ("partial", "cold", "edited")):
        check(row, case, True)
    samples = {case: [[], []] for case in ("ordinary", "prepared", "withdrawn")}
    complete = {case: [[], []] for case in samples}
    require(len(record.get("completions", [])) == (90 if paired else 0), "completion sample count")
    completions = iter(record.get("completions", []))
    pairs = iter(record["pairs"])
    for i in range(30):
        for case, arms in samples.items():
            if paired:
                completion = next(completions)
                require(len(completion) == 2, "matching completion")
                for row, measured in zip(completion, (i % 2 == 1, i % 2 == 0)):
                    check(row, case, measured)
                    complete[case][int(measured)].append(row)
            for _ in range(4):
                pair = next(pairs, [])
                require(len(pair) == 2, "held-out pair")
                for row, measured in zip(pair, (i % 2 == 0, i % 2 == 1)):
                    check(row, case, measured, i)
                if not interrupt or all(r["stop"]["cancelled"] for r in pair):
                    for row in pair:
                        arms[int(row["measured"])].append(row)
                    break
            else:
                raise ValueError("too many held-out completion races")
    require(next(pairs, None) is None, "extra held-out pairs")
    return samples, complete


def replay_prefixes(lines):
    retained, batch, prepared, cold, answer = retained_task(lines[0])
    timed = lines[0].get("timed_preview", False)
    interrupt = lines[0].get("interrupt", False)
    paired = lines[0].get("paired_completion", False)
    verify_commit = lines[0].get("verify_commit", False)
    require(type(paired) is type(verify_commit) is bool and paired == verify_commit
            and (not paired or interrupt), "paired trial settings")
    require(type(interrupt) is bool and (not interrupt or timed and lines[0].get("width_decisions") is True),
            "interruption settings")
    require(type(timed) is bool, "preview settings")
    prompt = retained + batch
    message = lines[0].get("complete_message", False)
    require(type(message) is bool and (not message or paired), "complete message settings")
    if message:
        require("layers: 29, total: 29," in lines[0]["device"], "unexpected offload")
        prepared = prompt
    boundary = lines.index({"prepared": True})
    ids = count(8, 2)
    shorter = retained_measurements(lines[1:boundary], ids, retained, batch, answer)
    for _ in range(3):
        next(ids)
    longer = retained_measurements(lines[boundary + 1:-2], ids, prepared, prompt - prepared, answer)
    last = next(ids) - 2
    result = {}
    triggers = {}
    for ms, record in zip((20, 100), lines[-2:]):
        limit = ms * 1000
        reviews = [delivery_review(*rows, limit, block=limit, cancellation=limit)
                   for rows in (shorter, longer)]
        require(record["ms"] == ms and record["reviews"] == reviews, "prefix reviews")
        widths = [review["preferred"] for review in reviews]
        choices = [selection(lines[0], n, review) for n, review in zip((retained, prepared), reviews)]

        def check(row, case, measured, index=None):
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
            stopping = interrupt and index is not None
            require(("stop" in row) == stopping, "missing stop or extra signal")
            cancelled = stopping and row["stop"]["cancelled"]
            reuse = "PreparedMessage" if kept == total else "WarmAppend"
            require(row["reuse"] == ({reuse: kept} if kept else "Cold")
                    and (row["prompt"] == total or cancelled and row["prompt"] is None), "actual input")
            width = widths[int(case == "prepared")] if measured and not reason else None
            fallback = (reason or "NoQualifiedWidth") if measured and any(widths) and not width else None
            require(row["width"] == width and row["arm"] == WIDTHS.index(width)
                    and row["fallback"] == fallback, "matched width")
            check_row(row, last, [total - kept] if kept != total else [], "retained", cancelled,
                      budget=limit if measured and lines[0].get("live_block_budget") else None)
            if message:
                check_message_work(row, total - kept, case in ("partial", "prepared", "withdrawn"))
            expected = answer.replace("market", "castle")
            if stopping:
                check_stop(row, expected, index == 0)
                require(("committed" in row["stop"]) == verify_commit and
                        (not verify_commit or row["stop"]["committed"] == row["text"]),
                        "committed partial reply")
                trigger = (row["stop"]["after"], row["stop"]["delay_us"])
                require(triggers.setdefault(index, trigger) == trigger, "unmatched stop")
                if "recovery" in row:
                    last += 2
            if not cancelled:
                require(row["tokens"] == row["events"] == 16 and row["text"] == expected,
                        "held-out copy")

        samples, complete = prefix_pairs(record, check, interrupt, paired)
        score = stop_costs if interrupt else held_out_costs
        result[ms] = dict(widths=widths, decisions=[[c["decision"] for c in r["comparisons"]]
                                                   for r in reviews],
                          cases={case: score(arms, limit)
                                 for case, arms in samples.items()})
        if interrupt:
            result[ms]["completion_races"] = len(record["pairs"]) - 90
        if paired:
            for case, arms in complete.items():
                outcome = result[ms]["cases"][case]
                costs = held_out_costs(arms, limit)
                if message and case in ("prepared", "withdrawn"):
                    costs["preparation_p95_us"] = [p95([r["preparation_us"] for r in arm]) for arm in arms]
                    costs["combined_p95_us"] = [
                        p95([r["preparation_us"] + r["completion_us"] for r in arm]) for arm in arms]
                if message:
                    outcome["interrupted_verifications"] = [
                        sum(r["native"]["decode"]["submitted_tokens"] > r["decodes"] + r["draft"]["verified"]
                            for r in arm) for arm in samples[case]]
                outcome["completion"] = costs
                outcome["met_all_limits"] = (
                    widths[int(case == "prepared")] is not None
                    and outcome["challenger"]["meets_limit"]
                    and outcome["challenger"]["longest_block_us"] <= limit
                    and costs["within_delivery_limits"] and costs["meets_cost_goal"]
                )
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
    replies = meta.get("replies") is True
    require(type(meta.get("live_block_budget", False)) is bool, "lookup budget setting")
    require(type(meta["offset"]) is int and 0 <= meta["offset"] < 6
            and meta["cap"] == (24 if replies else 16), "workload settings")
    if replies:
        require("seed" in meta, "random seed")
        return replay_delivery(lines)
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
