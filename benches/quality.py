"""Score one complete synthetic quality run, preserving failures in each denominator."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

FIXTURE = Path(__file__).parent / "fixtures" / "quality" / "v1.jsonl"


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def score(run, previous=None):
    variant = run["variant"]
    for key in ("sha256", "template_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", variant[key]):
            raise ValueError("missing model or template digest")
    for key in ("quantization", "reasoning", "backend", "native_revision"):
        if not isinstance(variant[key], str) or not variant[key].strip():
            raise ValueError(f"missing {key}")
    cases = [json.loads(line) for line in FIXTURE.read_text().splitlines()]
    answers = run["answers"]
    if set(answers) != {c["id"] for c in cases}:
        raise ValueError("submit one outcome for every case, including failures")
    stats = {}
    receipts = {}
    changes = []
    for case in cases:
        key = case["id"]
        response = answers[key]
        status = response["status"]
        if status not in ("completed", "invalid", "refused", "cancelled", "failed"):
            raise ValueError(f"invalid status for {key}")
        counts = stats.setdefault(case["split"], {}).setdefault(case["task"], Counter())
        counts["submitted"] += 1
        counts[status] += 1
        if status == "completed":
            counts["correct"] += int(canonical(response["value"]) == canonical(case["expected"]))
        digest = hashlib.sha256(canonical(response).encode()).hexdigest()
        receipts[key] = digest
        if previous is not None and previous["receipts"].get(key) != digest:
            changes.append(key)
    for split in stats.values():
        for counts in split.values():
            counts["score"] = 100 * counts["correct"] // counts["submitted"]
    return dict(version=1, variant=variant, receipts=receipts, stats=stats,
                ranking={k: v["score"] for k, v in stats["qualification"].items()},
                review_required=changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    result = score(json.loads(args.run.read_text()),
                   json.loads(args.baseline.read_text()) if args.baseline else None)
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["review_required"]:
        raise SystemExit(2)
