import os
import re
from uuid import UUID


def _unsigned(value, bits):
    if type(value) is not int or not 0 <= value < 2**bits:
        raise ValueError(f"expected an unsigned {bits}-bit integer")
    return value


def _duration(value, nanos_per_unit):
    if not isinstance(value, dict) or value.keys() != {"secs", "nanos"}:
        raise ValueError("expected a duration in seconds and nanoseconds")
    secs = _unsigned(value["secs"], 64)
    nanos = _unsigned(value["nanos"], 32)
    if nanos >= 10**9 or nanos % nanos_per_unit:
        raise ValueError("duration cannot be represented exactly in the catalog")
    return _unsigned((secs * 10**9 + nanos) // nanos_per_unit, 64)


def _timing(plan, model, commit):
    if plan.get("calibration") is not None:
        raise ValueError("the catalog cannot preserve calibration")
    req = plan["requirements"]
    settings = {}
    if req.get("expected_output_tokens") is not None:
        settings["expected_output_tokens"] = _unsigned(req["expected_output_tokens"], 32)
    if req.get("first_visible_target") is not None:
        settings["first_visible_target_ms"] = _duration(req["first_visible_target"], 1_000_000)
    if commit.get("completion") is not None:
        settings["completion_target_ms"] = _duration(commit["completion"]["target"], 1_000_000)

    costs = model.get("costs")
    if costs is None:
        return settings, None
    if (model["resident"] is not False
            or model["admission"]["snapshot"]["already_resident"] is not False
            or commit["admission"]["snapshot"]["already_resident"] is not False):
        raise ValueError("expected cold load evidence")
    cold = dict(first_visible_us=_duration(costs["first_visible"], 1000),
                per_token_us=_duration(costs["per_token"], 1000))
    if costs.get("energy_microjoules") is not None:
        cold["energy_microjoules"] = _unsigned(costs["energy_microjoules"], 64)
    return settings, cold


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
                "quantization", "speculation"))):
        raise ValueError("the catalog cannot preserve this configuration")
    settings, cold = _timing(plan, model, commit)
    row = dict(context=window, score=score)
    if cold is not None:
        row["cold_costs"] = cold
    settings.update(workload_id=task, min_quality=floor)
    if layers is not None:
        settings["gpu_layers"] = layers
    return selected, digest, row, settings


def _evidence(trace, task):
    try:
        return _committed(trace, task)
    except (KeyError, TypeError, AttributeError, IndexError) as error:
        raise ValueError("incomplete load evidence") from error


def _path(path):
    path = os.fspath(path)
    if not isinstance(path, str) or not path or "\0" in path:
        raise ValueError("expected a model path")
    return path


def _review(workload_id, cases):
    task = UUID(workload_id)
    if not task.int:
        raise ValueError("expected a non-nil task UUID")
    if isinstance(cases, str):
        raise ValueError("expected a collection of case IDs")
    names = tuple(cases)
    if (not names or not all(isinstance(n, str) and n.strip() for n in names)
            or len(set(names)) != len(names)):
        raise ValueError("expected distinct held-out case IDs")
    return str(task), set(names)


def _model(task, name, path, digest, rows):
    approval = dict(workload_id=task, quality_by_context=rows)
    return dict(id=name, path=path, sha256=digest, workloads=[approval])


def reviewed_catalog(workload_id, path, *, cases, checks):
    """Freeze a verified local selection after independent host checks.

    Supply distinct held-out case IDs and one (load trace, verdicts) pair per
    tested condition. Each verdict map must cover every case. Count refusals,
    errors and wrong answers as False. The host owns the checks and model path.
    The native client verifies the file on open.
    """
    task, expected = _review(workload_id, cases)
    path = _path(path)
    selection = None
    for trace, verdicts in checks:
        if (not isinstance(verdicts, dict) or verdicts.keys() != expected
                or any(type(value) is not bool for value in verdicts.values())):
            raise ValueError("expected one boolean verdict per held-out case")
        current = _evidence(trace, task)
        if selection is not None and selection != current:
            raise ValueError("checks cover different model configurations or quality policies")
        selection = current
        selected, digest, row, settings = current
        floor = settings["min_quality"]
        correct = sum(verdicts.values())
        if 100 * correct < floor * len(expected):
            raise ValueError(f"held-out quality below {floor} ({correct}/{len(expected)} correct)")
    if selection is None:
        raise ValueError("expected independent checks")
    return dict(settings, models=[_model(task, selected, path, digest, [row])])


def reviewed_candidates(workload_id, paths, *, cases, rounds):
    """Return (catalog or None, failed rounds) for independently tested models.

    Each round supplies (case ID, successful load trace, boolean verdict) for
    every case at each tested model and context. Maintain the same coverage
    across rounds. A missing load trace aborts the review.
    """
    task, expected = _review(workload_id, cases)
    if not isinstance(paths, dict) or not 1 <= len(paths) <= 256:
        raise ValueError("expected paths for 1 to 256 models")
    files = {name: _path(path) for name, path in paths.items()}
    settings, digests, rows = None, {}, {}
    failures = []
    for number, samples in enumerate(rounds, 1):
        verdicts = {}
        for case, trace, passed in samples:
            if not isinstance(case, str) or case not in expected or type(passed) is not bool:
                raise ValueError("expected a named case and boolean verdict")
            name, digest, row, policy = _evidence(trace, task)
            if settings is not None and settings != policy:
                raise ValueError("checks have different workload policies")
            settings = policy
            if name not in files or digests.setdefault(name, digest) != digest:
                raise ValueError("unrecognized or changed model")
            key = name, row["context"]
            if number == 1:
                rows.setdefault(key, row)
            if rows.get(key) != row:
                raise ValueError("changed window, score or costs")
            group = verdicts.setdefault(key, {})
            if case in group:
                raise ValueError("duplicate case for this model and window")
            group[case] = passed
        if verdicts.keys() != rows.keys() or digests.keys() != files.keys():
            raise ValueError("incomplete model and window coverage")
        for (name, context), group in verdicts.items():
            if group.keys() != expected:
                raise ValueError("incomplete case coverage")
            correct = sum(group.values())
            if 100 * correct < settings["min_quality"] * len(expected):
                failures.append(dict(model=name, context=context, round=number,
                                     correct=correct, total=len(expected)))
    if not rows or len(set(digests.values())) != len(files):
        raise ValueError("expected checks for distinct verified artifacts")
    rejected = {(f["model"], f["context"]) for f in failures}
    models = []
    for name, path in files.items():
        windows = [key for key in rows if key[0] == name]
        if len(windows) > 16:
            raise ValueError("expected at most 16 windows per model")
        approved = [rows[key] for key in sorted(windows) if key not in rejected]
        if approved:
            models.append(_model(task, name, path, digests[name], approved))
    return (dict(settings, models=models) if models else None), failures
