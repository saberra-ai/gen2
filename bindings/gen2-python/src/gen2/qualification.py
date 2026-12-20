import os
import re
from uuid import UUID


def _committed(trace, task):
    if (trace.get("failure_code") is not None or type(trace["id"]) is not int or trace["id"] <= 0
            or len(trace["attempts"]) != 1 or len(trace["commits"]) != 1):
        raise ValueError("expected one successful load without a retry")
    attempt, = trace["attempts"]
    commit, = trace["commits"]
    if (any(type(item["attempt"]) is not int or item["attempt"] != 1 for item in (attempt, commit))
            or attempt["status"] != "Loaded" or commit["admission"]["decision"] != "Eligible"):
        raise ValueError("unmatched load commit")

    plan = attempt["explanation"]
    req = plan["requirements"]
    if (type(plan["version"]) is not int or plan["version"] != 1
            or req["task"] != {"Workload": task}):
        raise ValueError("expected a v1 plan for this workload")
    floor = req["min_quality"]
    if type(floor) is not int or not 0 <= floor <= 100:
        raise ValueError("an explicit quality floor is required")
    selected = plan["selected"]
    if not isinstance(selected, str) or not re.fullmatch(r"[a-zA-Z0-9._-]{1,96}", selected):
        raise ValueError("missing selected model")
    model, = [c for c in plan["candidates"] if c["id"] == selected]
    digest, score = model["verified_sha256"], model["quality"]
    if (not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)
            or type(score) is not int or not floor <= score <= 100 or model["reasons"] != []):
        raise ValueError("missing verified model or eligible score")
    window = commit["admission"]["snapshot"]["memory"]["context_tokens"]
    preview = model["admission"]
    if (type(window) is not int or not 0 < window < 2**32 or preview["decision"] != "Eligible"
            or window != preview["snapshot"]["memory"]["context_tokens"] or req["context"] != window):
        raise ValueError("load and approved window differ")
    layers = model["gpu_layers"]
    if (layers is not None and (type(layers) is not int or not 0 <= layers < 2**32)
            or req["gpu_layers"] != layers or model["kv_type"] is not None
            or model["speculation"] != "Off" or model.get("capabilities_pending")
            or req.get("required_capability_bits", 0) or req.get("power", "Balanced") != "Balanced"
            or any(req.get(k) is not None for k in (
                "reservation", "memory_budget_mb", "context_at_least", "backend", "kv_type",
                "quantization", "speculation", "expected_output_tokens", "first_visible_target"))):
        raise ValueError("the catalog cannot preserve this configuration")
    return selected, digest, window, score, floor, layers


def reviewed_catalog(workload_id, path, *, cases, checks):
    """Freeze a verified local selection after independent host checks.

    Supply distinct held-out case IDs and one (load trace, verdicts) pair per
    tested condition. Each verdict map must cover every case. Count refusals,
    errors and wrong answers as False. The host owns the checks and model path.
    The native client verifies the file on open.
    """
    task = UUID(workload_id)
    path = os.fspath(path)
    if not task.int or not isinstance(path, str) or not path or "\0" in path:
        raise ValueError("expected a non-nil task UUID and a model path")
    if isinstance(cases, str):
        raise ValueError("expected a collection of case IDs")
    names = tuple(cases)
    if (not names or not all(isinstance(n, str) and n.strip() for n in names)
            or len(set(names)) != len(names)):
        raise ValueError("expected distinct held-out case IDs")
    expected = set(names)
    selection = None
    for trace, verdicts in checks:
        if (not isinstance(verdicts, dict) or verdicts.keys() != expected
                or any(type(value) is not bool for value in verdicts.values())):
            raise ValueError("expected one boolean verdict per held-out case")
        try:
            current = _committed(trace, str(task))
        except (KeyError, TypeError, AttributeError, IndexError) as error:
            raise ValueError("incomplete load evidence") from error
        if selection is not None and selection != current:
            raise ValueError("checks cover different model configurations or quality policies")
        selection = current
        selected, digest, window, score, floor, layers = current
        correct = sum(verdicts.values())
        if 100 * correct < floor * len(names):
            raise ValueError(f"held-out quality below {floor} ({correct}/{len(names)} correct)")
    if selection is None:
        raise ValueError("expected independent checks")
    approval = dict(workload_id=str(task), quality_by_context=[dict(context=window, score=score)])
    model = dict(id=selected, path=path, sha256=digest, workloads=[approval])
    catalog = dict(workload_id=str(task), min_quality=floor, models=[model])
    if layers is not None:
        catalog["gpu_layers"] = layers
    return catalog
