import json
import re
from itertools import product

from resident_message import read
from resident_prefix import HERE, NATIVE, PINS
from responsiveness import positive, require

SAVED = HERE / "results/embedded/generation/variants"
Q4 = PINS["qwen3-0.6b"]["sha256"]
Q8 = "93144122b012cc924d8c5e19828b6ab90ba93d4dcf172f841f4e015a5c80ffac"
VARIANTS = {"q4-f16": (Q4, "F16"), "q4-q8": (Q4, "Q8"), "q8-f16": (Q8, "F16")}
CONTEXTS = ("Created", "Reused", "Prepared")
TRAIN = 30


def check_sample(sample, context):
    native = sample["native"]
    cost = sample["cost"]
    require(sample["text"] == "apple" and native["sampling"]["calls"] == 1
            and positive(cost["first_visible_us"]) and cost["decode_intervals"] == 0,
            "expected a visible single-token answer")
    calls = {name: timing["calls"] for name, timing in native.items()
             if name in ("context_create", "context_reuse", "logits_check")}
    if context == "Prepared":
        require(sample["input"] == dict(prompt_tokens=75, retained_tokens=75, max_tokens=1,
                                        prefill_policy="Responsive")
                and calls == {"logits_check": 1} and "prefill" not in native
                and native["decode"]["submitted_tokens"] == 1, "missing prepared message")
    else:
        phase = "context_create" if context == "Created" else "context_reuse"
        require(sample["input"] == 38 and calls == {phase: 1}
                and native["prefill"]["submitted_tokens"] == 38, "wrong allocation")


def verify(rows):
    models, seen = {}, set()
    profiles = set(product(CONTEXTS, VARIANTS))
    for row in rows[:len(CONTEXTS) * len(VARIANTS)]:
        model, samples, context = row["model"], row["samples"], row["context"]
        name = model["id"]
        require((context, name) in profiles, "unexpected profile")
        profiles.remove((context, name))
        require((model["sha256"], model["kv"]) == VARIANTS[name] and model["native"] == NATIVE
                and model["offload"] == dict(layers=29, total=29, backend="MTL", device="Apple M4 Pro")
                and model["memory"]["context_tokens"] == 2048
                and model["memory"]["concurrent_sessions"] == 1
                and re.fullmatch("[0-9a-f]{64}", model["variant"])
                and models.setdefault(name, model) == model, "wrong model configuration")
        require(len(samples) == TRAIN, "incomplete calibration")
        for i, sample in enumerate(samples):
            request = name, sample["request"]
            require(sample["i"] == i and request not in seen, "duplicate or unordered sample")
            seen.add(request)
            check_sample(sample, context)
    require(not profiles and len({m["variant"] for m in models.values()}) == len(VARIANTS),
            "missing or aliased variants")
    pending = set(product(CONTEXTS, VARIANTS, VARIANTS))
    matches = rejected = 0
    for row in rows[len(CONTEXTS) * len(VARIANTS):]:
        case = row["context"], row["actual"], row["source"]
        require(case in pending and row["qualified"] == TRAIN, "unexpected comparison")
        pending.remove(case)
        expected = row["actual"] == row["source"]
        fields = ("returned", "retained", "watch", "observed") if case[0] == "Prepared" else ("returned",)
        require(all(row[field] is expected for field in fields), "wrong forecast decision")
        matches += expected
        rejected += not expected
    require(not pending, "incomplete matrix")
    return dict(samples=len(seen), matches=matches, rejected=rejected)


if __name__ == "__main__":
    for path in (SAVED / "1.jsonl", SAVED / "2.jsonl"):
        print(path.name, json.dumps(verify(read(path))))
