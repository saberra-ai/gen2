"""Check the public embedded benchmark contract without a model or toolchain."""
import json
import re
import argparse
from math import ceil
from statistics import median
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).parent
FIXTURE = json.loads((ROOT / "fixtures/embedded/workload.json").read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(path):
    header, *rows = map(json.loads, path.read_text().splitlines())
    require(header["version"] == 1 and header["kind"] == "launch", "missing launch")
    for field, size in (("base", 40), ("native", 40), ("patch", 64), ("artifact", 64)):
        require(re.fullmatch("[a-f0-9]{%d}" % size, header[field]), field)
    for field in ("features", "os", "device", "backend", "load_us", "context", "cache_state"):
        require(header[field], field)
    models = json.loads((ROOT / "fixtures/embedded/models.json").read_text())
    model = models[header["model"]]
    require(model["sha256"] == header["artifact"], "unrecognized GGUF")
    require(model["quantization"] == header["quantization"], "quantization")
    require(header["backend"] == "llama.cpp" and "backend-llamacpp" in header["features"], "backend")
    counts = Counter({case: 1 for case in FIXTURE["expected"]})
    counts.update(retained=FIXTURE["rounds"] - 1, rebuilt=FIXTURE["rounds"] - 1)
    require(Counter(row["case"] for row in rows) == counts, "missing or extra case")
    seen = set()
    for row in rows:
        case, report = row["case"], row["report"]
        rid = report["request_id"]
        require(rid not in seen, "duplicate report")
        seen.add(rid)
        require(row["version"] == report["version"] == report["plan"]["version"] == 1, "version")
        require(report["outcome"] in FIXTURE["expected"][case], (case, report["outcome"]))
        require(row["finished"] == int(case not in ("refusal", "peer_drop")), "terminal count")
        require(report["plan"]["load"]["decision"] == "Eligible", "unexpected admission")
        require(row["tool_us"] is None, "unexpected tool proposal")
        visible = row["visible_us"]
        require((visible is None) == (report["first_visible_us"] is None), case)
        if visible is not None:
            require(0 <= visible <= row["elapsed_us"], "clock order")
        if report["outcome"] in ("Stop", "Length"):
            require(visible is not None and report["completion_tokens"] > 0, case)
        if case in ("peer_cancel", "decode_cancel"):
            require(0 <= row["cancel_to_terminal_us"] <= row["elapsed_us"], case)
            if "controller" in row:
                clock = row["controller"]
                if clock["started_us"] is not None:
                    require(clock["slot_released_us"] is not None, "unreleased cancellation")
                    require(clock["started_us"] <= clock["slot_released_us"], "slot clock order")
                    active = clock["slot_released_us"] - clock["started_us"]
                    require(0 <= clock["cooperative_prefill_us"] <= active, "prefill clock order")
                    delay = clock["cancel_to_release_us"]
                    require(delay is not None and 0 <= delay <= clock["slot_released_us"],
                            "invalid cancellation stamp")
        if case in ("foreground", "idle"):
            require(row["deadline_miss"] == (visible > FIXTURE["deadline_us"]), case)
        if case in ("first", "restored"):
            require(report["prompt_tokens"] == 512 and report["plan"]["max_tokens"] == 128, "first run lengths")
        if case == "restored":
            require(report["plan"]["requires_restore"], case)
    for index in range(FIXTURE["rounds"]):
        pair = [row for row in rows if row["round"] == index]
        require({r["case"] for r in pair} == {"rebuilt", "retained"}, "bad pair")
        require(pair[1]["equal_text"] in (True, False) and pair[0]["equal_text"] is None, "comparison")
        require((pair[0]["case"] == "rebuilt") == (bool(index % 2) ^ header["reverse"]), "pair order")
        for row in pair:
            require(row["tool_revision"] == int(index >= FIXTURE["rounds"] // 2), "tool revision")
            require(row["has_tool_result"] == (index >= 4), "tool result")
            require(row["report"]["plan"]["max_tokens"] == FIXTURE["max_tokens"], "output limit")
        require(pair[0]["report"]["plan"]["active_messages"] == pair[1]["report"]["plan"]["active_messages"], "history")
    return header, rows


def summarize(runs, require_series):
    first_header = runs[0][0]
    print(f"{first_header['model']} {len(runs)} launches, {sum(len(rows) for _, rows in runs)} attempts")
    times = defaultdict(list)
    misses = Counter()
    mismatches = Counter()
    for header, rows in runs:
        for row in rows:
            case = row["case"]
            if case == "first" and header.get("launch_to_main_us") is not None:
                times["spawn to visible"].append(header["launch_to_main_us"] + row["dispatch_us"] + row["visible_us"])
            if case in ("peer_cancel", "decode_cancel"):
                times[case + " to terminal"].append(row["cancel_to_terminal_us"])
                clock = row.get("controller")
                if clock and clock["cancel_to_release_us"] is not None:
                    times[case + " to release"].append(clock["cancel_to_release_us"])
            if case in ("retained", "rebuilt", "idle", "foreground", "restored"):
                times[case].append(row["visible_us"])
            if row["equal_text"] is False:
                mismatches[row["round"]] += 1
            if row["deadline_miss"]:
                misses[case] += 1
        times["load"].append(header["load_us"])
    for a, b in (("retained", "rebuilt"), ("foreground", "idle")):
        times[a + " minus " + b] = [x - y for x, y in zip(times[a], times[b])]
    for key, values in times.items():
        values.sort()
        tail = values[ceil(.95 * len(values)) - 1]
        print(f"{key} us n={len(values)} median={median(values)} p95={tail} range={values[0]}..{values[-1]}")
    print(f"deadline misses foreground={misses['foreground']} idle={misses['idle']}")
    print(f"greedy text mismatches by round {dict(sorted(mismatches.items()))}")
    if require_series:
        require(not mismatches, "greedy replies diverged")
        require(len(set(h["utc"] for h, _ in runs)) >= 100, "need 100 fresh launches")
        require(len(times["spawn to visible"]) >= 10, "missing cold launches")
        require(all(a[0]["reverse"] != b[0]["reverse"] for a, b in zip(runs, runs[1:])), "order")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="*")
    parser.add_argument("--require-series", action="store_true")
    parser.add_argument("--require-parity", action="store_true",
                        help="require matching text and the requested context, even for a single pilot")
    args = parser.parse_args()
    paths = args.files or sorted((ROOT / "results/embedded").glob("*.jsonl"))
    require(paths, "no embedded pilot files")
    groups = defaultdict(list)
    for path in paths:
        header, rows = check(path)
        if args.require_parity or args.require_series:
            require(header["context"] == header["requested"]["ctx_size"], "configured context mismatch")
            require(not any(r["equal_text"] is False for r in rows), "greedy replies diverged")
        fixed = {k: v for k, v in header.items() if k not in
                 ("utc", "load_us", "load_average", "launch_to_main_us", "reverse")}
        groups[json.dumps(fixed, sort_keys=True)].append((header, rows))
    for runs in groups.values():
        summarize(runs, args.require_series)
