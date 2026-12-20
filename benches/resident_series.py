"""Replay three launches of resident_prefix and test worker lead time on the last one."""
import argparse
import json
from pathlib import Path

from resident_prefix import CASES, MODELS, replay, summarize
from responsiveness import p95, require

TRIALS = 34


def series(launches, model):
    require(len(launches) == 3, "expected three launches")
    metrics = [replay(rows, model, TRIALS) for rows in launches]
    seen = set()
    pooled = {case: [] for case in CASES}
    for rows in launches:
        require(rows[0]["profile"] == launches[0][0]["profile"]
                and rows[0]["answer"] == launches[0][0]["answer"], "different profile or answer")
        for start in range(len(CASES), len(rows), len(CASES)):
            group = {r["case"]: r for r in rows[start:start + len(CASES)]}
            clocks = tuple(group[case]["caller_visible_us"] for case in CASES)
            require(clocks not in seen, "duplicate trial across launches")
            seen.add(clocks)
            for case, samples in pooled.items():
                samples.append(group[case])

    result = {}
    for case, samples in pooled.items():
        summary = summarize(samples, pooled["ordinary"])
        for key in ("caller_visible_us", "caller_complete_us"):
            delta = [r[key] - b[key] for r, b in zip(samples, pooled["ordinary"])]
            summary[key]["paired_delta_p95_us"] = p95(delta)
        result[case] = summary

    lead = max(m["cases"]["prepared"]["worker_us"]["p95"] for m in metrics[:2])
    held_out = {}
    for case in ("prepared", "edited", "revoked"):
        times = [s["worker_us"] for s in pooled[case][-TRIALS:]]
        held_out[case] = dict(worker_p95_us=p95(times), ready=sum(t <= lead for t in times),
                              attempts=len(times), worst_overrun_us=max(0, max(times) - lead))
    return dict(profile=metrics[0]["profile"], trials=len(seen), pooled=result,
                launches=[m["cases"] for m in metrics], lead_us=lead, held_out=held_out)


def replay_directory(root):
    result = {}
    for name, model in MODELS.items():
        files = [root / str(i) / f"{name}.jsonl" for i in (1, 2, 3)]
        rows = [[json.loads(line) for line in path.read_text().splitlines()] for path in files]
        result[name] = series(rows, model)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(replay_directory(parser.parse_args().directory), indent=2))
