"""Run a release benchmark against a local text GGUF without downloading weights."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from hosts.classify import MODELS, digest
import responsiveness
from soak.check import check

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {
    "cold": ("--example", "embedded_runtime"),
    "parity": ("--bench", "backend_parity"),
    "contention": ("--test", "fairness"),
    "memory": ("--example", "embedded_soak"),
    "cancellation": ("--test", "responsiveness"),
    "soak": ("--example", "embedded_soak"),
}


def duration(value):
    if value == "smoke":
        return 0
    match = re.fullmatch(r"([0-9]+)([smh]?)", value)
    if not match:
        raise argparse.ArgumentTypeError("use smoke, whole seconds, or a duration like 30s, 5m, 24h")
    return int(match[1]) * {"": 1, "s": 1, "m": 60, "h": 3600}[match[2]]


def pinned_name(model):
    sha = digest(model)
    for name, pin in MODELS.items():
        if pin["sha256"] == sha:
            return name
    raise ValueError("contention requires a GGUF pinned in benches/fixtures/embedded/models.json "
                     f"({', '.join(MODELS)})")


def plan(args):
    suite = args.suite
    model = args.model
    if not args.dry_run and not (model and model.is_file() and model.suffix.lower() == ".gguf"):
        raise ValueError("supply a local .gguf file with --model or PIO_TEST_MODEL")
    path = str(model.resolve()) if model else "<local.gguf>"
    kind, target = TARGETS[suite]
    features = "backend-llamacpp"
    env = {"PIO_TEST_MODEL": path}
    records = str(args.output / "records.jsonl")
    if suite == "cold":
        command = [path, str(args.output / "sessions"), "Write a short paragraph about the history of the bicycle."]
    elif suite == "parity":
        reference = Path(os.environ.get("GEN2_LLAMA_BENCH") or ROOT / "target/llama-bench/llama-bench")
        if not args.dry_run and not (reference.is_file() and os.access(reference, os.X_OK)):
            raise ValueError(f"missing reference at {reference}. Run benches/build-llama-bench.sh or set GEN2_LLAMA_BENCH")
        env.update(GEN2_LLAMA_BENCH=str(reference.resolve()), GEN2_BENCH_NO_WRITE="1")
        command = []
    elif kind == "--test":
        env["PIO_SCHEDULER_TRIALS"] = "20"
        if suite == "contention":
            env.update(GEN2_FAIRNESS_OUTPUT=records,
                       GEN2_FAIRNESS_MODEL="<pinned GGUF id>" if args.dry_run else pinned_name(model))
            test = "foreground_and_peer_progress"
        else:
            env["GEN2_LATENCY_OUTPUT"] = records
            test = "randomized_cancel"
        command = ["--ignored", "--exact", test, "--nocapture", "--test-threads=1"]
    else:
        features += ",resource-audit"
        env["GEN2_SOAK_ANALYSIS"] = "1"
        if suite == "memory":
            env["GEN2_SOAK_PRESSURE"] = "1"
        command = [str(args.duration or 0)]
    build = ["cargo", "build", "--release", "--locked", "--offline", "--no-default-features",
             "--features", features, kind, target, "--message-format=json-render-diagnostics"]
    return dict(suite=suite, output=str(args.output), build=build, env=env, probe=[target, *command])


def cold(command, env, output, log):
    start = time.monotonic_ns()
    with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=log,
                          encoding="utf-8") as child:
        prefix = ""
        while char := child.stdout.read(1):
            prefix += char
            if not char.isspace():
                break
        visible = (time.monotonic_ns() - start) // 1000
        reply = prefix + child.stdout.read()
        (output / "reply.txt").write_text(reply, encoding="utf-8")
        if child.wait():
            raise subprocess.CalledProcessError(child.returncode, command)
    report = next((json.loads(line) for line in (output / "probe.log").read_text().splitlines()
                   if line.startswith("{") and '"first_visible_us":' in line), None)
    if (not reply.strip() or not report or report.get("outcome") not in ("Stop", "Length")
            or not report.get("first_visible_us")):
        raise ValueError("missing completed cold turn with visible text")
    return dict(launch_to_first_text_us=visible, turn_first_visible_us=report["first_visible_us"],
                backend_first_token_us=report["backend_first_token_us"], turn_elapsed_us=report["elapsed_us"])


def run(args, spec):
    out = args.output
    out.mkdir(parents=True)
    print(f"Evidence in {out}", file=sys.stderr, flush=True)
    (out / "run.json").write_text(json.dumps(spec, indent=2) + "\n")
    build = subprocess.check_output(spec["build"], cwd=ROOT, text=True)
    target, *params = spec["probe"]
    executable = next((row["executable"] for row in map(json.loads, build.splitlines())
                       if row.get("executable") and row["target"]["name"] == target), None)
    if not executable:
        raise ValueError(f"Cargo produced no {target} executable")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("GEN2_SOAK_", "GEN2_CANCEL_", "GEN2_EXPLAIN_ANALYZE", "GEN2_FAIRNESS_PEER"))}
    env.update(spec["env"])
    command = [executable, *params]
    records = out / "records.jsonl"
    log_path = out / "probe.log"
    with log_path.open("wb") as log:
        if args.suite == "cold":
            return dict(metrics=cold(command, env, out, log))
        if target == "embedded_soak":
            with records.open("wb") as stream:
                subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=log, check=True)
            seconds = args.duration or 0
            with records.open() as stream:
                result = check(stream, seconds == 72 * 3600, require_24h=seconds == 24 * 3600,
                               require_analysis=True, require_pressure=args.suite == "memory")
            if not result["owners_checked"] or result["elapsed_ms"] < seconds * 1000:
                raise ValueError("incomplete duration or missing resource audit")
            return dict(metrics=result)
        subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=log, check=True)
    if args.suite == "parity":
        text = log_path.read_text()
        ratio = re.search(r"^tg128: gen2 is ([0-9.]+)% of llama-bench +pp512: ([0-9.]+)%", text, re.M)
        if not ratio:
            raise ValueError("no llama-bench comparison. Check the reference binary and pin in probe.log")
        if "INVALID:" in text:
            raise ValueError("invalid comparison. See probe.log for noise or throttling")
        warnings = [line.removeprefix("warning: ") for line in text.splitlines()
                    if line.startswith("warning: ")]
        return dict(metrics=dict(tg128_percent=float(ratio[1]), pp512_percent=float(ratio[2])),
                    warnings=warnings)
    return responsiveness.summarize(records)


def main():
    cli = argparse.ArgumentParser(prog="gen2")
    parser = cli.add_subparsers(required=True).add_parser("bench", help=__doc__, description=__doc__)
    parser.add_argument("--suite", required=True, choices=TARGETS)
    parser.add_argument("--model", type=Path, default=os.getenv("PIO_TEST_MODEL"), help="local GGUF (default PIO_TEST_MODEL)")
    parser.add_argument("--duration", type=duration, help="soak only, e.g. smoke (default), 300, 5m, 24h, 72h")
    parser.add_argument("--output", type=Path, help="new evidence directory (default target/gen2-bench/<suite>-<UTC>)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan without building, reading weights or writing files")
    args = cli.parse_args()
    if args.duration is not None and args.suite != "soak":
        parser.error("--duration applies only to soak")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    args.output = (args.output or ROOT / "target/gen2-bench" / f"{args.suite}-{stamp}").resolve()
    try:
        spec = plan(args)
        if args.dry_run:
            print(json.dumps(spec, indent=2))
            return
        summary = run(args, spec)
        result = json.dumps(dict(suite=args.suite, output=str(args.output), **summary), indent=2)
        (args.output / "summary.json").write_text(result + "\n")
        print(result)
    except subprocess.CalledProcessError as error:
        log = args.output / "probe.log"
        if log.is_file():
            parser.exit(1, f"gen2 bench: {args.suite} exited with {error.returncode}. See {log}\n")
        parser.exit(1, f"gen2 bench: build failed with exit code {error.returncode}\n")
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"gen2 bench: {error}\n")


if __name__ == "__main__":
    main()
