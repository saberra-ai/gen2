"""Validate one complete JSONL log from embedded_soak, with bounded memory."""
import argparse
import json
from collections import deque

HOUR_MS = 3_600_000
RELEASE_MS = 72 * HOUR_MS
MAX_GAP_MS = 300_000
IDLE_METRICS = ("rss_kib", "descriptors", "threads")
HEAP_METRICS = ("blocks_in_use", "bytes_in_use")


PERSISTENT = {"runtimes", "model_handles", "controllers", "utility_workers"}
TRANSIENT = {"reservations", "streams", "llama_models", "llama_contexts",
             "llama_sessions", "llama_pullers"}
HELD = {"reservations", "llama_models", "llama_sessions", "llama_contexts"}
PER_REQUEST = {"llama_sessions", "llama_contexts", "streams", "llama_pullers"}
STAGES = ("before", "capped", "cancelled", "dropped")


def validate_owners(owners, live, *, spare_context=False):
    if not isinstance(owners, dict) or set(owners) != PERSISTENT | TRANSIENT:
        raise ValueError("incomplete owner counters")
    for name, counts in owners.items():
        if not isinstance(counts, dict):
            raise ValueError(f"invalid counts for {name}")
        created, released = counts.get("created"), counts.get("released")
        if type(created) is not int or type(released) is not int or released < 0:
            raise ValueError(f"invalid counts for {name}")
        expected = 2 if spare_context and name == "llama_contexts" else int(name in live)
        if created - released != expected:
            raise ValueError(f"unreconciled {name}")


def replay_one_shot(previous, row):
    evidence = row.get("one_shot")
    if previous["cycle"] and (evidence is None) != (previous.get("one_shot") is None):
        raise ValueError("one-shot mode changed")
    if evidence is None:
        return None
    if row.get("owners") is None:
        raise ValueError("one-shot checks require resource-audit")
    if not isinstance(evidence, dict):
        raise ValueError("invalid one-shot evidence")
    reuse = "repeated" in evidence
    if previous["cycle"] and reuse != ("repeated" in previous["one_shot"]):
        raise ValueError("context reuse mode changed")
    stages = ("before", "capped", "repeated", "cancelled", "dropped") if reuse else STAGES
    if set(evidence) != {*stages, "reused_tokens"}:
        raise ValueError("invalid one-shot evidence")
    reused = evidence["reused_tokens"]
    if type(reused) is not int or reused <= 0:
        raise ValueError("missing retained chat token reuse")

    prior = evidence["before"]
    for stage in stages:
        snapshot = evidence[stage]
        validate_owners(snapshot, PERSISTENT | HELD,
                        spare_context=reuse and stage in ("capped", "repeated"))
        for name in PERSISTENT:
            if snapshot[name] != row["owners"][name]:
                raise ValueError(f"changed {name} during one-shot checks")
        if stage != "before":
            for name in TRANSIENT:
                delta = snapshot[name]["created"] - prior[name]["created"]
                borrowed = reuse and name == "llama_contexts" and stage in ("repeated", "cancelled")
                if delta != int(name in PER_REQUEST and not borrowed):
                    raise ValueError(f"unexpected {name} activity at {stage}")
        prior = snapshot

    for start, end in ((previous["owners"], evidence["before"]),
                       (evidence["dropped"], row["owners"])):
        for name in TRANSIENT:
            minimum = 2 if name in {"streams", "llama_pullers"} else 1
            if end[name]["created"] - start[name]["created"] < minimum:
                raise ValueError(f"missing {name} activity around one-shot checks")
    return reused


def reconcile(previous, row, *, baseline=False, teardown=False):
    owners = row.get("owners")
    if not baseline and owners is None and previous.get("owners") is None:
        return
    if not baseline and previous.get("owners") is None:
        raise ValueError("missing baseline")
    run_id = row.get("run_id")
    if not isinstance(run_id, str) or not run_id or previous.get("run_id", run_id) != run_id:
        raise ValueError("missing or changed run ID")
    idle = not (baseline or teardown)
    if idle and (type(row.get("kv_bytes")) is not int or row["kv_bytes"] != 0):
        raise ValueError("missing or retained KV cache")
    validate_owners(owners, PERSISTENT if idle else set())
    for name, counts in owners.items():
        created = counts["created"]
        prior = 0 if baseline else previous["owners"][name]["created"]
        if name in PERSISTENT:
            valid = created == (1 if baseline else 2)
        elif teardown:
            valid = created == prior
        else:
            valid = created > prior
        if not valid:
            raise ValueError(f"unexpected creation count for {name}")


def validate_offload(value):
    if value is None:
        return
    if not isinstance(value, dict) or set(value) != {"layers", "total", "backend", "device"}:
        raise ValueError("invalid offload record")
    layers, total = value["layers"], value["total"]
    if type(layers) is not int or type(total) is not int or total <= 0 or not 0 <= layers <= total:
        raise ValueError("invalid offload layers")
    for label in (value["backend"], value["device"]):
        if label is not None and (not isinstance(label, str) or not label.strip()):
            raise ValueError("invalid offload label")
    if bool(layers) != bool(value["backend"]) or (not layers and value["device"] is not None):
        raise ValueError("inconsistent offload backend")


def validate_heap(heap):
    fields = {"blocks_in_use", "bytes_in_use", "bytes_allocated"}
    if (not isinstance(heap, dict) or set(heap) != fields or
            any(type(n) is not int or n <= 0 for n in heap.values()) or
            not heap["blocks_in_use"] <= heap["bytes_in_use"] <= heap["bytes_allocated"]):
        raise ValueError("invalid heap sample")


class Audit:
    def __init__(self):
        self.last = {"cycle": 0, "elapsed_ms": 0}
        self.baseline = None
        self.min_reused_tokens = None
        self.max_charge = 0
        self.max_rss = 0
        self.idle_min = None
        self.idle_max = 0
        self.windows = deque(maxlen=4)
        self.window = 0
        self.floor = None
        self.growth = {}
        self.heap_deltas = deque(maxlen=5)
        self.repeat_growth = None

    def accept(self, row):
        fields = ("cycle", "elapsed_ms", "cancelled", "recovered", "refused", "reloaded",
                  "rss_kib", "peak_rss_kib", "descriptors", "threads", "idle_mb",
                  "active_sessions", "resident_models", "working_mb", "peak_charge_mb", "budget_mb")
        for field in fields:
            if type(row.get(field)) is not int or row[field] < 0:
                raise ValueError(f"invalid {field}")
        cycle = self.last["cycle"] + 1
        validate_offload(row.get("offload"))
        if cycle > 1 and row.get("offload") != self.last.get("offload"):
            raise ValueError("offload changed between cycles")
        for field in ("cycle", "cancelled", "recovered", "refused", "reloaded"):
            if row[field] != cycle:
                raise ValueError(f"missed {field} at cycle {cycle}")
        analyzed = row.get("analyzed", 0)
        if type(analyzed) is not int or analyzed not in (0, cycle * 3):
            raise ValueError("missing turn analysis")
        if cycle > 1 and bool(analyzed) != bool(self.last.get("analyzed", 0)):
            raise ValueError("analysis mode changed")
        trims = row.get("pressure_trims", 0)
        resumes = row.get("cache_resumes", None if trims else 0)
        before = row.get("kv_before_trim", 0)
        if type(trims) is not int or trims not in (0, cycle):
            raise ValueError("missing pressure trim")
        if type(resumes) is not int or resumes != max(trims - 1, 0):
            raise ValueError("missing cache readmission")
        if type(before) is not int or not 0 <= before <= 128 * 1024 * 1024 or bool(before) != bool(trims):
            raise ValueError("invalid snapshot size before trim")
        if trims and (type(row.get("kv_bytes")) is not int or row["kv_bytes"] != 0):
            raise ValueError("retained snapshot after trim")
        if cycle > 1 and bool(trims) != bool(self.last.get("pressure_trims", 0)):
            raise ValueError("pressure mode changed")
        if not 0 < row["elapsed_ms"] - self.last["elapsed_ms"] <= MAX_GAP_MS:
            raise ValueError("missing or stalled activity")
        if any(row[k] for k in ("idle_mb", "active_sessions", "resident_models", "working_mb")):
            raise ValueError("unreleased runtime resources")
        if not 0 < row["peak_charge_mb"] <= row["budget_mb"]:
            raise ValueError("invalid budget observation")
        if self.last.get("budget_mb", row["budget_mb"]) != row["budget_mb"]:
            raise ValueError("budget changed")
        host = [row[k] for k in IDLE_METRICS]
        if not all(host) or not row["peak_rss_kib"]:
            raise ValueError("missing host measurements")
        reconcile(self.last, row)
        reused = replay_one_shot(self.last, row)
        if reused is not None and (self.min_reused_tokens is None or reused < self.min_reused_tokens):
            self.min_reused_tokens = reused
        self.max_charge = max(self.max_charge, row["peak_charge_mb"])
        self.max_rss = max(self.max_rss, row["peak_rss_kib"])
        rss = row["rss_kib"]
        self.idle_min = rss if self.idle_min is None else min(self.idle_min, rss)
        self.idle_max = max(self.idle_max, rss)
        metrics = IDLE_METRICS
        if "heap" in row:
            metrics += tuple(f"heap_{key}" for key in HEAP_METRICS)
            host.extend(row["heap"][key] for key in HEAP_METRICS)
            # The historical token leak added seven live blocks and 112 bytes
            # every cycle even when RSS stayed flat. Detect any fixed positive
            # pair of increments across six idle samples, excluding warmup.
            if "heap" in self.last and self.repeat_growth is None:
                delta = tuple(row["heap"][key] - self.last["heap"][key] for key in HEAP_METRICS)
                self.heap_deltas.append(delta)
                if (len(self.heap_deltas) == self.heap_deltas.maxlen and min(delta) > 0
                        and all(d == delta for d in self.heap_deltas)):
                    self.repeat_growth = (cycle - len(self.heap_deltas), cycle, *delta)
        hour = row["elapsed_ms"] // HOUR_MS
        if hour != self.window:
            self.windows.append(self.floor)
            if len(self.windows) == 4:
                for metric, values in zip(metrics, zip(*self.windows)):
                    if all(a < b for a, b in zip(values, values[1:])):
                        self.growth.setdefault(metric, (hour - len(values), values))
            self.window, self.floor = hour, None
        self.floor = host if self.floor is None else list(map(min, host, self.floor))
        self.last = row

    def finish(self, teardown, required_hours):
        if not teardown or self.last["cycle"] < 2:
            raise ValueError("incomplete run")
        reconcile(self.last, teardown, teardown=True)
        tracked = self.last.get("owners") is not None
        if tracked:
            for key in ("descriptors", "threads"):
                if teardown[key] > self.baseline[key]:
                    raise ValueError(f"{key} above warmed baseline at teardown")
        if required_hours and not tracked:
            raise ValueError(f"{required_hours}-hour observations require resource-audit")
        if self.growth:
            evidence = ", ".join(
                f"{metric} hours {start}-{start + len(values) - 1} {list(values)}"
                for metric, (start, values) in self.growth.items()
            )
            raise ValueError(f"investigate four increasing hourly idle minima ({evidence})")
        if self.repeat_growth:
            start, end, blocks, size = self.repeat_growth
            raise ValueError(f"repeated live heap growth in cycles {start}-{end}: "
                             f"+{blocks} blocks and +{size} bytes per cycle")
        if self.last["elapsed_ms"] < required_hours * HOUR_MS:
            raise ValueError(f"less than {required_hours} hours of continuous activity")
        peak = max(self.max_rss, teardown["peak_rss_kib"])
        delta = None
        if self.baseline:
            peak = max(peak, self.baseline["peak_rss_kib"])
            delta = teardown["rss_kib"] - self.baseline["rss_kib"]
        reuse = "repeated" in (self.last.get("one_shot") or {})
        return dict(status=f"{required_hours}h_observed" if required_hours else "smoke",
                    analyzed=self.last.get("analyzed", 0), owners_checked=tracked, cycles=self.last["cycle"], elapsed_ms=self.last["elapsed_ms"],
                    one_shot_checks=(4 if reuse else 3) * self.last["cycle"] if self.min_reused_tokens else 0,
                    context_reuse_checks=self.last["cycle"] if reuse else 0,
                    min_reused_tokens=self.min_reused_tokens,
                    pressure_trims=self.last.get("pressure_trims", 0),
                    cache_resumes=self.last.get("cache_resumes", 0),
                    peak_charge_mb=self.max_charge, peak_rss_kib=peak,
                    idle_min_rss_kib=self.idle_min, idle_max_rss_kib=self.idle_max,
                    teardown_rss_delta_kib=delta)


class RegionSamples:
    def __init__(self):
        self.page_bytes = None
        self.window = None
        self.count = 0
        self.first = self.last = None

    def observe(self, row, boundary):
        sample = row.get("empty_regions")
        if not boundary:
            window = row["elapsed_ms"] // (HOUR_MS // 4)
            if self.window == window:
                if sample is not None:
                    raise ValueError("duplicate region sample")
                return
            self.window = window
        fields = {"page_bytes", "large_pages", "small_pages"}
        if (not isinstance(sample, dict) or set(sample) != fields or
                any(type(n) is not int or n < 0 for n in sample.values())):
            raise ValueError("missing or invalid region sample")
        size = sample["page_bytes"]
        if size < 1024 or size & (size - 1) or self.page_bytes not in (None, size):
            raise ValueError("invalid or inconsistent region page size")
        self.page_bytes = size
        self.last = (sample["large_pages"] + sample["small_pages"]) * (size // 1024)
        if not self.count:
            self.first = self.last
        self.count += 1


def read_checkpoints(lines, *, require_one_shot=False, require_context_reuse=False,
                     require_regions=False, require_heap=False, require_gpu_layers=None,
                     require_pressure=False, require_analysis=False):
    if require_gpu_layers is not None and (type(require_gpu_layers) is not int or require_gpu_layers < 0):
        raise ValueError("required GPU layers must be a nonnegative integer")
    heap_min = heap_max = None
    audit = Audit()
    regions = RegionSamples() if require_regions else None
    end = None
    for line in lines:
        if end is not None:
            raise ValueError("data after teardown")
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError("expected a checkpoint object")
        baseline = row.get("baseline") is True
        teardown = row.get("teardown") is True
        if "heap" in row:
            validate_heap(row["heap"])
            if not baseline and (audit.baseline is None or "heap" not in audit.baseline):
                raise ValueError("heap comparison requires a warmed heap baseline")
            if not baseline and not teardown:
                used = row["heap"]["bytes_in_use"]
                heap_min = used if heap_min is None else min(heap_min, used)
                heap_max = used if heap_max is None else max(heap_max, used)
        elif require_heap or (audit.baseline is not None and "heap" in audit.baseline):
            raise ValueError("missing heap sample")
        if baseline or teardown:
            if baseline and (teardown or audit.baseline is not None or audit.last["cycle"]):
                raise ValueError("unexpected baseline")
            for key in ("rss_kib", "peak_rss_kib", "descriptors", "threads"):
                if type(row.get(key)) is not int or row[key] <= 0:
                    raise ValueError("missing host measurements")
            if baseline:
                reconcile(audit.last, row, baseline=True)
                audit.baseline = row
                audit.last.update(owners=row["owners"], run_id=row["run_id"])
            else:
                end = row
        else:
            if require_one_shot and row.get("one_shot") is None:
                raise ValueError("missing required one-shot checks")
            audit.accept(row)
            if require_pressure and not row.get("pressure_trims"):
                raise ValueError(f"missing required pressure trim at cycle {row['cycle']}")
            if require_analysis and not row.get("analyzed"):
                raise ValueError(f"missing required turn analysis at cycle {row['cycle']}")
            if require_gpu_layers is not None:
                if row.get("offload") is None or row["offload"]["layers"] != require_gpu_layers:
                    raise ValueError(f"expected {require_gpu_layers} GPU layers at cycle {row['cycle']}")
            if require_context_reuse and "repeated" not in (row.get("one_shot") or {}):
                raise ValueError("missing required context reuse checks")
        if regions is not None:
            regions.observe(row, baseline or teardown)
    return audit, end, regions, heap_min, heap_max


def check(lines, require_72h, *, require_24h=False, **requirements):
    if require_72h and require_24h:
        raise ValueError("choose a single qualification duration")
    required_hours = 72 if require_72h else 24 if require_24h else 0
    audit, end, regions, heap_min, heap_max = read_checkpoints(lines, **requirements)
    result = audit.finish(end, required_hours)
    if heap_min is not None:
        before, after = audit.baseline["heap"], end["heap"]
        result.update(idle_min_heap_bytes_in_use=heap_min,
                      idle_max_heap_bytes_in_use=heap_max,
                      teardown_heap_bytes_in_use_delta=after["bytes_in_use"] - before["bytes_in_use"],
                      teardown_heap_blocks_in_use_delta=after["blocks_in_use"] - before["blocks_in_use"])
    if "offload" in audit.last:
        result["offload"] = audit.last["offload"]
    if regions is not None:
        if audit.baseline is None:
            raise ValueError("region comparison requires a warmed baseline")
        result.update(region_samples=regions.count,
                      empty_region_delta_kib=regions.last - regions.first)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=argparse.FileType("r"))
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--require-24h", action="store_true")
    duration.add_argument("--require-72h", action="store_true")
    parser.add_argument("--require-pressure", action="store_true")
    parser.add_argument("--require-analysis", action="store_true")
    parser.add_argument("--require-one-shot", action="store_true")
    parser.add_argument("--require-context-reuse", action="store_true")
    parser.add_argument("--require-regions", action="store_true")
    parser.add_argument("--require-heap", action="store_true")
    parser.add_argument("--require-gpu-layers", type=int, metavar="N")
    args = parser.parse_args()
    try:
        print(json.dumps(check(args.log, args.require_72h, require_24h=args.require_24h,
                               require_pressure=args.require_pressure,
                               require_analysis=args.require_analysis,
                               require_one_shot=args.require_one_shot,
                               require_context_reuse=args.require_context_reuse,
                               require_regions=args.require_regions, require_heap=args.require_heap,
                               require_gpu_layers=args.require_gpu_layers)))
    except ValueError as error:
        parser.error(str(error))
