"""Run or verify one pinned embedded_soak process with all available checks."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time

from check import check, read_checkpoints

DURATIONS = {"smoke": 0, "24h": 86400, "72h": 259200}
MODELS = json.loads((Path(__file__).parent.parent / "fixtures/embedded/models.json").read_text())


def digest(path):
    with path.open("rb") as source:
        result = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
        return result.hexdigest()


def write(path, record):
    with path.open("x") as target:
        print(json.dumps(record, sort_keys=True), file=target)


def profile(binary, model, name, duration, layers):
    model_hash = digest(model)
    if model_hash != MODELS[name]["sha256"]:
        raise ValueError(f"wrong model file for {name}")
    if layers < 0:
        raise ValueError("negative GPU layer count")
    return dict(model=name, model_sha256=model_hash, binary_sha256=digest(binary),
                seconds=DURATIONS[duration], gpu_layers=layers,
                system=platform.system(), machine=platform.machine())


def run(directory, binary, model, expected):
    directory.mkdir()
    write(directory / "profile.json", expected)
    mac = expected["system"] == "Darwin"
    env = dict(os.environ, PIO_TEST_MODEL=str(model), GEN2_SOAK_ANALYSIS="1",
               GEN2_SOAK_PRESSURE="1", GEN2_SOAK_CONTEXT_REUSE="1",
               GEN2_SOAK_HEAP=str(int(mac)), GEN2_SOAK_REGIONS=str(int(mac)),
               GEN2_SOAK_GPU_LAYERS=str(expected["gpu_layers"]))
    log = directory / "run.jsonl"
    with log.open("xb") as out, (directory / "stderr").open("xb") as err:
        start = time.monotonic_ns()
        with subprocess.Popen([str(binary.resolve()), str(expected["seconds"])],
                              stdout=out, stderr=err, env=env) as child:
            write(directory / "process.json", dict(pid=child.pid, started_utc=time.time()))
            code = child.wait()
        elapsed_ms = (time.monotonic_ns() - start) // 1_000_000
    write(directory / "exit.json", dict(code=code, elapsed_ms=elapsed_ms,
          log_sha256=digest(log), binary_sha256=digest(binary), model_sha256=digest(model)))


def requirements(directory, expected):
    saved = json.loads((directory / "profile.json").read_text())
    if json.dumps(saved, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("profile does not match the requested run")
    process = json.loads((directory / "process.json").read_text())
    if not isinstance(process, dict):
        raise ValueError("invalid process record")
    pid, started = process.get("pid"), process.get("started_utc")
    if (type(pid) is not int or pid <= 0 or type(started) not in (int, float)
            or not 0 < started < math.inf):
        raise ValueError("invalid process record")
    mac = expected["system"] == "Darwin"
    return dict(require_heap=mac, require_regions=mac, require_gpu_layers=expected["gpu_layers"],
                require_pressure=True, require_analysis=True, require_context_reuse=True)


def progress(directory, expected):
    required = requirements(directory, expected)
    partial_line = False

    def complete_lines():
        nonlocal partial_line
        with (directory / "run.jsonl").open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    partial_line = True
                    break
                yield line

    if (directory / "exit.json").exists():
        raise ValueError("process exit already recorded, use --verify")
    audit, end, regions, _, _ = read_checkpoints(complete_lines(), **required)
    if end is not None:
        raise ValueError("teardown recorded, wait for process exit and use --verify")
    row = audit.last
    if not row["cycle"]:
        raise ValueError("no complete timed checkpoint yet")
    result = {key: row[key] for key in ("run_id", "elapsed_ms", "rss_kib", "pressure_trims",
                                        "analyzed", "cache_resumes", "offload", "idle_mb")}
    result.update(status="incomplete", cycles=row["cycle"], partial_line=partial_line,
                  growth={key: dict(start_hour=hour, minima=values)
                          for key, (hour, values) in audit.growth.items()})
    if "heap" in row:
        result["heap"] = row["heap"]
    if regions:
        result.update(region_samples=regions.count,
                      latest_empty_region_delta_kib=regions.last - regions.first)
    return result


def verify(directory, expected):
    required = requirements(directory, expected)
    if not (directory / "exit.json").exists():
        raise ValueError("no process exit recorded")
    exit_record = json.loads((directory / "exit.json").read_text())
    if not isinstance(exit_record, dict):
        raise ValueError("invalid exit record")
    if type(exit_record.get("code")) is not int or exit_record["code"] != 0:
        raise ValueError("soak process failed, inspect stderr")
    for key in ("binary_sha256", "model_sha256"):
        if exit_record.get(key) != expected[key]:
            raise ValueError(f"{key} changed during the run")
    elapsed = exit_record.get("elapsed_ms")
    if type(elapsed) is not int or elapsed < expected["seconds"] * 1000:
        raise ValueError("process ended before the requested duration")
    log = directory / "run.jsonl"
    if exit_record.get("log_sha256") != digest(log):
        raise ValueError("log changed after exit")
    with log.open() as stream:
        result = check(stream, expected["seconds"] == DURATIONS["72h"],
                       require_24h=expected["seconds"] == DURATIONS["24h"],
                       **required)
    if result["elapsed_ms"] > elapsed:
        raise ValueError("checkpoint exceeds process duration")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--duration", choices=DURATIONS, required=True)
    parser.add_argument("--gpu-layers", type=int, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--verify", action="store_true")
    action.add_argument("--progress", action="store_true")
    args = parser.parse_args()
    if not os.getenv("PIO_TEST_MODEL"):
        parser.error("set PIO_TEST_MODEL to the pinned GGUF")
    model = Path(os.environ["PIO_TEST_MODEL"])
    try:
        expected = profile(args.binary, model, args.model, args.duration, args.gpu_layers)
        if args.progress:
            print(json.dumps(progress(args.directory, expected), sort_keys=True))
            return
        if not args.verify:
            run(args.directory, args.binary, model, expected)
        result = verify(args.directory, expected)
        if not args.verify:
            write(args.directory / "summary.json", result)
        print(json.dumps(result, sort_keys=True))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
