"""Compare measured Metal policies on the same model and prompt rounds."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from reply_qualification import METAL_POLICIES, check, load
from reply_selection import FIRST_US, COMPLETION_US
from responsiveness import prefill_choice, prefill_evidence, require


def groups(training, library):
    result = {}
    for windows, copying in ((training, False), (library, True)):
        for window in windows:
            for row in window:
                if row["round"] == 0:
                    continue
                task = "copy" if copying else "extraction" if row["holdout"] else "training"
                result.setdefault((task, row["model"]), []).append(row)
    return result


def clocks(rows):
    return dict(
        replies=len(rows),
        first_median_us=median(r["first_us"] for r in rows),
        after_first_median_us=median(r["completion_us"] - r["first_us"] for r in rows),
        completion_median_us=median(r["completion_us"] for r in rows),
        both=sum(r["first_us"] <= FIRST_US and r["completion_us"] <= COMPLETION_US for r in rows),
        caller_under_100=sum(r["reading"]["elapsed_us"] < COMPLETION_US for r in rows),
    )


def compare(left, right):
    require(len(left) == len(right) == 60, "expected two complete windows")
    for a, b in zip(left, right):
        for field in ("window", "round", "model", "prompt_tokens"):
            require(a[field] == b[field], f"unmatched {field}")
    result = {}
    for policy, rows in zip(METAL_POLICIES, (left, right)):
        accepted = [r for r in rows if r["correct"]]
        result[policy] = dict(
            correct=len(accepted),
            calls=Counter(r["prefill_calls"] for r in rows),
            by_output_tokens={n: clocks([r for r in accepted if r["tokens"] == n])
                              for n in sorted({r["tokens"] for r in accepted})},
        )
    if any(not r["correct"] for r in left + right):
        return dict(result, skipped="incorrect replies")
    if any(a["tokens"] != b["tokens"] for a, b in zip(left, right)):
        return dict(result, skipped="different output lengths")
    trials = [dict(zip(METAL_POLICIES, pair)) for pair in zip(left, right)]
    evidence = prefill_evidence(trials, METAL_POLICIES, True)
    return dict(result, evidence=evidence, first_visible=prefill_choice(evidence, "first_visible"),
                completion=prefill_choice(evidence, "latency"))


def replay(directory):
    measurements = []
    dispatch = {}
    for policy in METAL_POLICIES:
        root = directory / policy.lower()
        data = load(root)
        initial = check(*data, joint=True, metal=policy)
        repeat = check(*load(root, root / "repeat"), joint=True, metal=policy)
        measurements.append(groups(data[0], data[2]))
        dispatch[policy] = {
            task: [s[task]["dispatch"]["qualified"] for s in (initial, repeat)]
            for task in ("copy", "extraction")
        }
    left, right = measurements
    comparisons = {}
    for task, model in sorted(left.keys() | right.keys()):
        key = (task, model)
        if key in left and key in right:
            result = compare(left[key], right[key])
        else:
            result = dict(skipped="different holdout models")
        comparisons.setdefault(task, {})[model] = result
    return dict(comparisons=comparisons, dispatch=dispatch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(replay(parser.parse_args().directory), indent=2))
