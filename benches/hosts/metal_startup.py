"""Compare first and second Metal turns in fresh Python processes."""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from statistics import median

from hosts.classify import MODELS, digest, now
from hosts.prefill import check_turn, run
from hosts.review_windows import NEW
from hosts.window_costs import entry, passed, read


def schedule():
    for pair, code in enumerate(NEW):
        for name in MODELS:
            for mode in (("source", "compiled") if pair % 2 == 0 else ("compiled", "source")):
                yield mode, name, code


def measure(name, code):
    from gen2 import Gen2

    library = Path(os.environ["GEN2_LIBRARY"])
    ai = Gen2(library)
    model = entry(name)
    start = now()
    with ai.open(dict(models=[model], prefill_policy="first_text", gpu_layers=29)) as root:
        root.load()
        setup = now() - start
        candidate, = root.load_report()["attempts"][0]["explanation"]["candidates"]
        if candidate["verified_sha256"] != model["sha256"] or candidate["gpu_layers"] != 29:
            raise ValueError("unexpected model or offload request")
        rows = [run(root, kind, code, None) for kind in ("startup", "reply")]
    return dict(model=name, sha256=model["sha256"], binary=digest(library),
                size=library.stat().st_size, setup_us=setup, rows=rows)


def collect(source, compiled):
    paths = {"source": source, "compiled": compiled}
    for mode, library in paths.items():
        names = subprocess.check_output(["xcrun", "nm", "-j", library], text=True).splitlines()
        if (("_gen2_metallib_start" in names) != (mode == "compiled")
                or "_ggml_metallib_fa_aux_start" not in names):
            raise ValueError(f"unexpected embedded libraries in {library}")
    for mode, name, code in schedule():
        command = [sys.executable, "-B", "-m", "hosts.metal_startup", "--child", name, code]
        result = subprocess.check_output(command, env=dict(os.environ, GEN2_LIBRARY=str(paths[mode].resolve())),
                                         timeout=120)
        print(json.dumps(dict(mode=mode, **json.loads(result))), flush=True)


def summarize(records):
    builds = {}
    groups = {}
    for block, (mode, name, code) in zip(records, schedule(), strict=True):
        build = (block["binary"], block["size"])
        if (block["mode"] != mode or block["model"] != name or block["sha256"] != MODELS[name]["sha256"]
                or not re.fullmatch("[0-9a-f]{64}", build[0]) or type(build[1]) is not int or build[1] <= 0
                or builds.setdefault(mode, build) != build or type(block["setup_us"]) is not int
                or block["setup_us"] <= 0):
            raise ValueError("changed model, order or build")
        for index, (row, kind) in enumerate(zip(block["rows"], ("startup", "reply"), strict=True), 1):
            check_turn(row, name, "first_text", index, (kind, code, None))
        groups.setdefault((name, mode), []).append(block)
    if builds["source"][0] == builds["compiled"][0]:
        raise ValueError("expected different builds")
    for (name, mode), group in groups.items():
        starts, repeats = zip(*(b["rows"] for b in group))
        yield dict(model=name, mode=mode, launches=len(group), bytes=builds[mode][1],
                   correct=sum(passed(r) for b in group for r in b["rows"]),
                   setup_us=median(b["setup_us"] for b in group),
                   context_us=median(r["context_us"] for r in starts),
                   first_us=median(r["first_us"] for r in starts),
                   worst_us=max(r["first_us"] for r in starts),
                   repeat_us=median(r["first_us"] for r in repeats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--libraries", type=Path, nargs=2, metavar=("SOURCE", "COMPILED"))
    mode.add_argument("--replay", type=Path)
    mode.add_argument("--child", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        print(json.dumps(measure(*args.child)))
    elif args.replay:
        for result in summarize(read(args.replay)):
            print(json.dumps(result))
    else:
        collect(*args.libraries)
