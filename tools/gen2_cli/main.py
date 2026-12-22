"""Operate Gen2 from a checkout or an offline installation."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import models

ROOT = Path(__file__).resolve().parents[2]
if not __file__.endswith("__main__.py"):
    sys.path.insert(0, str(ROOT / "bindings/gen2-python/src"))
from gen2 import Gen2, Gen2Error


def library():
    if "GEN2_LIBRARY" in os.environ:
        return Path(os.environ["GEN2_LIBRARY"]).resolve(strict=True)
    name = "libgen2_ffi.dylib" if sys.platform == "darwin" else "libgen2_ffi.so"
    for folder in (models.root() / "lib", ROOT / "bindings/gen2-ffi/target/release"):
        if (folder / name).is_file():
            return folder / name
    raise ValueError("Run ./gen2 install or set GEN2_LIBRARY to the ABI v1 library")


def install(args):
    if args.from_sdk:
        directory = args.from_sdk / "lib"
    else:
        subprocess.run(["cargo", "build", "--release", "--offline", "--locked",
                        "--manifest-path", str(ROOT / "bindings/gen2-ffi/Cargo.toml")], check=True)
        directory = ROOT / "bindings/gen2-ffi/target/release"
    import tempfile
    from zipfile import ZipFile, ZIP_DEFLATED

    src = directory / ("libgen2_ffi.dylib" if sys.platform == "darwin" else "libgen2_ffi.so")
    Gen2(src)
    dest = models.root()
    for name in ("bin", "lib"):
        (dest / name).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        copy = Path(tmp) / src.name
        shutil.copyfile(src, copy)
        Gen2(copy)
        app = Path(tmp) / "gen2"
        app.write_bytes(b"#!/usr/bin/env python3\n")
        with ZipFile(app, "a", compression=ZIP_DEFLATED) as archive:
            for path in (ROOT / "tools/gen2_cli").glob("*.py"):
                if not path.name.startswith("test_"):
                    archive.write(path, "__main__.py" if path.name == "main.py" else path.name)
            for path in (ROOT / "bindings/gen2-python/src/gen2").glob("*.py"):
                archive.write(path, "gen2/" + path.name)
        app.chmod(0o755)
        os.replace(copy, dest / "lib" / src.name)
        os.replace(app, dest / "bin/gen2")
    return {"command": str(dest / "bin/gen2"), "abi": 1}


def hardware():
    info = dict(os=platform.system(), release=platform.release(), machine=platform.machine(),
                cpus=os.cpu_count(), python=platform.python_version())
    if sys.platform == "darwin":
        def sysctl(key):
            return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
        info.update(cpu=sysctl("machdep.cpu.brand_string"), memory_mb=int(sysctl("hw.memsize")) >> 20,
                    build=sysctl("kern.osversion"))
    elif sys.platform == "linux":
        info["memory_mb"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") >> 20
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["cpu"] = line.partition(":")[2].strip()
                break
    return info


def doctor(args):
    status = dict(version=1, hardware=hardware(), installed=len(models.state()["models"]))
    try:
        lib = library()
        Gen2(lib)
        status.update(abi=1, library_sha256=models.sha(lib))
    except (ValueError, OSError, Gen2Error) as exc:
        status.update(error=str(exc), recovery="Install a matching trusted Gen2 SDK")
    return status


def source(args):
    if args.model:
        return dict(models=[dict(id="local", path=str(args.model.resolve(strict=True)))])
    if args.catalog:
        return json.loads(args.catalog.read_text())
    return models.catalog()


def describe(plan):
    lines = [f"Selected  {plan['selected'] or 'none'}"]
    for entry in plan["candidates"]:
        admission = entry.get("admission") or {}
        snapshot = admission.get("snapshot", {})
        memory = snapshot.get("memory", {})
        why = entry["reasons"] or entry.get("outranked_by") or admission.get("decision")
        layers = entry["gpu_layers"]
        lines.append(f"{entry['id']}  {entry['quantization'] or 'unknown'}  "
                     f"{memory.get('total_mb', '?')} MiB  {memory.get('context_tokens', '?')} context  "
                     f"GPU layers {layers if layers is not None else 'auto'}  "
                     f"speculation {entry['speculation']}  {why}")
    if plan["selected"] is None:
        lines.append("Check file approvals, capability requirements, context and available memory.")
    return "\n".join(lines)


def turn(chat, prompt, tokens, emit=False):
    start = time.monotonic_ns()
    chat.start(prompt, tokens, greedy=True)
    first = None
    while True:
        event = chat.poll()
        if event is None:
            if time.monotonic_ns() - start > 300_000_000_000:
                chat.cancel()
                raise TimeoutError("Generation exceeded five minutes")
            time.sleep(0.001)
        elif "finish" in event:
            break
        else:
            text = event.get("text", "")
            if first is None and text.strip():
                first = time.monotonic_ns()
            if emit:
                print(text, end="", flush=True)
    end = time.monotonic_ns()
    report = chat.report()
    if report["outcome"] not in ("Length", "Stop") or first is None or not report["completion_tokens"]:
        raise ValueError("No completed visible generation")
    if emit:
        print()
    return dict(first_us=(first-start)//1000, elapsed_us=(end-start)//1000,
                tokens=report["completion_tokens"], native_first_us=report["backend_first_token_us"],
                queue_us=report["queue_delay_us"], kv=report["kv_reuse"])


def inspect(args):
    ai = Gen2(library())
    config = source(args)
    def preview(budget, context):
        with ai.open(config, budget_mb=budget, context=context) as chat:
            return chat.explain()
    if args.command == "plan":
        plan = preview(args.budget, args.context)
        result = dict(version=1, budget_mb=args.budget, context=args.context, plan=plan)
        if args.what_if is not None or args.what_if_context is not None:
            budget = args.budget if args.what_if is None else args.what_if
            context = args.context if args.what_if_context is None else args.what_if_context
            result["alternative_input"] = dict(budget_mb=budget, context=context)
            result["alternative"] = preview(budget, context)
        if args.output:
            models.write(args.output, result)
        return result if args.json else render(result)
    with ai.open(config, budget_mb=args.budget, context=args.context) as chat:
        if args.command == "run":
            chat.load()
            turn(chat, args.prompt, args.tokens, True)
            return
        print("Commands: plan, load, ask TEXT, metrics, quit")
        while True:
            try:
                line = input("> ").strip()
            except EOFError:
                return
            if line in ("quit", "exit"):
                return
            try:
                if line == "plan":
                    print(describe(chat.explain()))
                elif line == "load":
                    chat.load()
                    print("Loaded")
                elif line.startswith("ask "):
                    chat.load()
                    print(turn(chat, line[4:], args.tokens, True))
                elif line == "metrics":
                    print(json.dumps(chat.explain_analyze(), indent=2))
                else:
                    print("Use plan, load, ask TEXT, metrics or quit")
            except Gen2Error as error:
                print(recovery(error))


def render(result):
    if result.get("version") != 1:
        raise ValueError("Expected version 1 diagnostic export")
    text = describe(result["plan"])
    if "alternative" in result:
        other = result["alternative"]
        label = "Alternative budget"
        if "alternative_input" in result:
            params = result["alternative_input"]
            label = f"Alternative with {params['budget_mb']} MiB and {params['context']} context tokens"
        text += f"\n{label}\n" + describe(other)
        before, after = result["plan"]["selected"], other["selected"]
        if before != after:
            text += f"\nSelection changed from {before or 'none'} to {after or 'none'}"
    return text


def recovery(exc):
    tip = {"resource_limit": "Reduce context or use a smaller approved model",
           "busy": "Retry after the active turn finishes",
           "load_failed": "Check model format, file integrity and device support",
           "invalid_request": "Check the model path, approval manifest and request bounds",
           "unsupported": "Use a backend with the required capabilities"}.get(
               exc.failure_kind, "Run gen2 doctor and inspect the plan")
    return f"{exc} ({exc.failure_kind}). {tip}"


def main():
    from matrix import add_matrix
    parser = argparse.ArgumentParser(prog="gen2", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    if not __file__.endswith("__main__.py"):
        commands.add_parser("bench", help="Run the six checkout benchmark suites")
        p = commands.add_parser("install", help="Install the standalone CLI and runtime")
        p.add_argument("--from-sdk", type=Path, help="directory of a trusted extracted SDK")
        p.set_defaults(handler=install)
    models.add(commands)
    commands.add_parser("doctor", help="Inspect hardware and ABI").set_defaults(handler=doctor)
    replay = commands.add_parser("replay", help="Inspect an exported plan offline")
    replay.add_argument("file", type=Path)
    replay.set_defaults(handler=lambda args: render(json.loads(args.file.read_text())))
    for name in ("plan", "run", "shell"):
        p = commands.add_parser(name)
        choice = p.add_mutually_exclusive_group()
        choice.add_argument("--model", type=Path)
        choice.add_argument("--catalog", type=Path)
        p.add_argument("--budget", type=int, default=4096)
        p.add_argument("--context", type=int, default=2048)
        if name == "plan":
            p.add_argument("--what-if", type=int, help="compare another memory budget in MiB")
            p.add_argument("--what-if-context", type=int, help="compare another context size in tokens")
            p.add_argument("--json", action="store_true")
            p.add_argument("--output", type=Path)
        else:
            p.add_argument("--tokens", type=int, default=128)
            if name == "run":
                p.add_argument("prompt")
        p.set_defaults(handler=inspect)
    add_matrix(commands, sys.modules[__name__])
    args = parser.parse_args()
    try:
        value = args.handler(args)
        if value is not None:
            print(value if isinstance(value, str) else json.dumps(value, indent=2, allow_nan=False))
            if args.command == "doctor" and "error" in value:
                parser.exit(1)
    except Gen2Error as exc:
        parser.exit(1, recovery(exc) + "\n")
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"gen2 {args.command}: {exc}\n")


if __name__ == "__main__":
    main()
