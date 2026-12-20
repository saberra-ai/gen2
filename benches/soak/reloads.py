"""Replay isolated reload measurements separately from sustained inference checks."""
import argparse
import json
from pathlib import Path
import re
from statistics import median
from uuid import UUID

from check import PERSISTENT, RegionSamples, validate_heap, validate_offload


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(value):
    return type(value) is int and value > 0


def verify_operation(mode, op):
    require(isinstance(op, dict), "missing operation")
    if mode in ("vocab", "native"):
        require(positive(op.get("n_vocab")) and op.get("vocab_only") is (mode == "vocab")
                and type(op.get("gpu_layers")) is int and op["gpu_layers"] == 0,
                "wrong native operation")
    else:
        require(type(op.get("idle_mb")) is int and op["idle_mb"] == 0, "idle charge")
        if mode == "inspect":
            require(op == dict(offload=None, resident_mb=None, idle_mb=0), "unexpected model load")
        else:
            offload = op.get("offload")
            validate_offload(offload)
            require(offload is not None and offload["layers"] == 0
                    and positive(op.get("resident_mb")) and op["resident_mb"] <= 4096,
                    "wrong managed placement or charge")


def verify_owners(mode, row, loads, final):
    expected = {}
    if mode in ("managed", "inspect"):
        live = PERSISTENT if mode == "managed" else {"runtimes"}
        expected = {key: dict(created=1, released=int(final)) for key in live}
    if mode == "managed":
        expected["llama_models"] = dict(created=loads, released=loads)
    require(row.get("owners") == expected
            and all(type(n) is int for counts in row["owners"].values() for n in counts.values()),
            "unexpected or unreleased owner")


def replay(rows):
    require(len(rows) >= 4, "incomplete reload probe")
    meta, *samples, teardown = rows
    mode = meta.get("reload_only")
    require(mode in ("inspect", "vocab", "native", "managed"), "unknown operation")
    require(positive(meta.get("cycles")) and len(samples) == meta["cycles"] + 1
            and teardown.get("teardown") is True and "cycle" not in teardown,
            "missing cycle or teardown")
    require(meta.get("debug") is False and positive(meta.get("model_bytes"))
            and re.fullmatch("[0-9a-f]{64}", meta.get("model_sha256", ""))
            and re.fullmatch("[0-9a-f]{40}", meta.get("native", "")), "invalid build or model")
    run_id = str(UUID(meta.get("run_id", "")))
    regions = RegionSamples()
    for i, row in enumerate(rows[1:]):
        require(row.get("run_id") == run_id, "mixed processes")
        require(all(positive(row.get(k)) for k in ("rss_kib", "peak_rss_kib", "threads", "descriptors")),
                "invalid process sample")
        validate_heap(row.get("heap"))
        regions.observe(row, True)
        final = i == len(samples)
        verify_owners(mode, row, min(i + 1, len(samples)), final)
        if not final:
            require(type(row.get("cycle")) is int and row["cycle"] == i
                    and "teardown" not in row and positive(row.get("operation_us")),
                    "cycle order or duration")
            verify_operation(mode, row.get("operation"))
            require(row["operation"] == samples[0]["operation"], "operation changed")

    warm = samples[0]

    def change(row):
        delta = dict(rss_kib=row["rss_kib"] - warm["rss_kib"])
        for name in ("large_pages", "small_pages"):
            pages = row["empty_regions"][name] - warm["empty_regions"][name]
            delta[name.removesuffix("_pages") + "_empty_kib"] = pages * (regions.page_bytes // 1024)
        for name in ("bytes_in_use", "blocks_in_use"):
            delta[name] = row["heap"][name] - warm["heap"][name]
        return delta

    return dict(mode=mode, cycles=meta["cycles"], model_sha256=meta["model_sha256"],
                native=meta["native"], median_operation_us=median(r["operation_us"] for r in samples[1:]),
                last=change(samples[-1]), teardown=change(teardown))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    for path in parser.parse_args().files:
        with path.open() as stream:
            print(path, json.dumps(replay(list(map(json.loads, stream)))))
