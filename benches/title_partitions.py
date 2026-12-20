"""Replay the public and native Metal prefill controls for title 80."""
import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median

from independent_replies import CONTEXTS
from resident_prefix import MODELS, NATIVE, PINS
from responsiveness import p95, positive, require
from titles import prompt, read

ARMS = [(p, c) for p in ("Responsive", "FirstText") for c in CONTEXTS]
PARTITIONS = [
    [8] * 7 + [3], [8] * 6 + [9, 2], [8] * 6 + [10, 1], [8] * 6 + [11],
    [8, 8, 8, 9, 8, 9, 8, 1], [8, 8, 9, 8, 8, 8, 8, 2], [8, 9, 8, 9, 8, 9, 8],
    [16, 16, 16, 11], [32, 27], [59],
]
PROMPT_IDS = json.loads((Path(__file__).parent / "fixtures/embedded/llama-title-tokens.json").read_text())


def rotation(rows, arms, groups, revision):
    require(len(rows) == groups * len(arms), "incomplete launch")
    for index, row in enumerate(rows):
        group, offset = divmod(index, len(arms))
        require(row["group"] == group, "group order")
        require(row["file"] == PINS[MODELS["llama"]]["sha256"] and row[revision] == NATIVE
                and row["offload"] == dict(backend="MTL", device="Apple M4 Pro", layers=29, total=29),
                "model, native revision or placement")
        batches = row["batches"]
        require(all(map(positive, batches)) and sum(batches) == 59, "incomplete prefill")
        yield row, arms[(group + offset) % len(arms)]


def check_public(rows):
    for row, arm in rotation(rows, ARMS, 30, "native"):
        policy, context = arm
        require((row["policy"], row["context"]) == arm, "policy or context rotation")
        require(row["model"] == "llama" and row["round"] == 80 and row["prompt"] == prompt(80),
                "title input")
        require(row["outcome"] == "Stop" and isinstance(row["text"], str) and row["text"].strip()
                and positive(row["tokens"]) and row["tokens"] <= 32, "reply")
        used, other = ("create", "reuse") if context == "Created" else ("reuse", "create")
        timing = row[used]
        require(row["kv"] == "Cold" and row[other] is None and timing and timing["calls"] == 1
                and timing["total_us"] == timing["max_us"] >= 0, "allocation")
        batches = row["batches"]
        if policy == "FirstText":
            require(batches == [59], "FirstText batch")
        else:
            # Metal starts at eight, can double each step and only clips the last batch below eight.
            require(batches[0] == 8 and min(batches[:-1]) >= 8
                    and all(b <= 2 * a for a, b in zip(batches, batches[1:])), "Responsive batches")
        prefill = row["prefill"]
        require(prefill["calls"] == len(batches) and prefill["submitted_tokens"] == 59
                and 0 < prefill["max_us"] <= prefill["total_us"] <= len(batches) * prefill["max_us"],
                "prefill totals")
        require(positive(row["first_us"]) and positive(row["completion_us"])
                and timing["total_us"] + prefill["total_us"] <= row["first_us"] <= row["completion_us"],
                "reply clocks")


def summarize_public(rows):
    result = []
    for policy, context in ARMS:
        turns = [r for r in rows if r["policy"] == policy and r["context"] == context]
        counts = {}
        for row in turns:
            counts.setdefault(row["batches"][-1], Counter())[row["text"]] += 1
        first = [r["first_us"] for r in turns]
        completion = [r["completion_us"] for r in turns]
        after_first = [r["completion_us"] - r["first_us"] for r in turns]
        # Apply hypothetical timings to each turn before counting deadline hits.
        hypothetical = {
            "zero_to_first": sum(rest < 100000 for rest in after_first),
            "half_after_first": sum(2 * start + rest < 200000 for start, rest in zip(first, after_first)),
            "both": sum(rest < 200000 for rest in after_first),
        }
        result.append(dict(hypothetical_under_100=hypothetical, policy=policy, context=context, titles_by_last_batch=dict(sorted(counts.items())),
                           first_under_100=sum(t < 100000 for t in first),
                           completion_under_100=sum(t < 100000 for t in completion),
                           first_median_us=median(first), first_p95_us=p95(first),
                           after_first_median_us=median(after_first), after_first_p95_us=p95(after_first),
                           completion_median_us=median(completion), completion_p95_us=p95(completion)))
    return result


def native(launches):
    pieces = {66875: "Tre", 2059: "Sh"}
    scores = {}
    hashes = {}
    counts = {tuple(p): Counter() for p in PARTITIONS}
    for rows in launches:
        for row, partition in rotation(rows, PARTITIONS, 12, "native_revision"):
            require(row["batches"] == partition, "partition rotation")
            require(len(row["prompt_ids"]) == 59 and row["prompt_ids"] == PROMPT_IDS
                    and all(map(positive, row["prompt_ids"])), "prompt IDs")
            require(len(row["steps"]) == 3, "native steps")
            winners = []
            for i, step in enumerate(row["steps"]):
                top = step["top"]
                require(step["step"] == i and len(top) == 2, "step order or candidates")
                for candidate in top:
                    token, piece, logit = candidate["id"], candidate["piece"], candidate["logit"]
                    require(type(token) is int and token >= 0 and isinstance(piece, str)
                            and pieces.setdefault(token, piece) == piece, "token piece")
                    require(type(logit) in (float, int) and isfinite(logit), "logit")
                a, b = top
                require(a["id"] != b["id"] and (a["logit"], -a["id"]) > (b["logit"], -b["id"])
                        and step["token_id"] == a["id"], "greedy order or sample")
                winners.append(a["id"])
                # Only the top two scores are archived. Compare the reported full-row digests.
                digest = step["sha256"]
                require(re.fullmatch("[0-9a-f]{64}", digest) and scores.setdefault(digest, top) == top,
                        "inconsistent score digest")
            key = tuple(partition)
            signature = [step["sha256"] for step in row["steps"]]
            require(hashes.setdefault(key, signature) == signature, "partition digests changed")
            require(row["token_ids"] == winners and row["text"] == "".join(pieces[t] for t in winners),
                    "winner IDs or text")
            counts[key][row["text"]] += 1

    results = []
    for partition, replies in counts.items():
        second = hashes[partition][1]
        logits = {c["id"]: c["logit"] for c in scores[second]}
        margin = logits[66875] - logits[2059] if logits.keys() == {66875, 2059} else None
        results.append(dict(batches=list(partition), prefixes=replies, step_two_winner=scores[second][0]["piece"],
                            tre_minus_sh=margin, step_two_sha256=second))
    return dict(partitions=results, distinct_hashes_by_step=[len(set(s)) for s in zip(*hashes.values())])


def replay(directory):
    launches = {}
    pooled = []
    for i in range(1, 6):
        rows = read(directory / f"public-{i}.jsonl")
        check_public(rows)
        launches[f"public-{i}"] = summarize_public(rows)
        pooled.extend(rows)
    return dict(public=launches, pooled=summarize_public(pooled),
                native=native(read(directory / f"native-{i}.jsonl") for i in range(1, 4)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(replay(parser.parse_args().directory), indent=2))
