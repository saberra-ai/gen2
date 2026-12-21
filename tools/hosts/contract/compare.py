import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FFI = ROOT / "bindings/gen2-ffi"
sys.path.insert(0, str(ROOT / "bindings/gen2-python/src"))
from gen2 import Gen2, Gen2Error


def records(*cmd):
    text = subprocess.check_output(cmd, cwd=ROOT, text=True, timeout=600)
    return [json.loads(line) for line in text.splitlines() if line.startswith("{")]


async def python_records(model):
    api = Gen2(os.environ["GEN2_LIBRARY"])
    with api.open(model, budget_mb=1) as limited:
        try:
            limited.load()
        except Gen2Error as error:
            failure = dict(failure_kind=error.failure_kind, failure_code=error.failure_code)
        else:
            raise ValueError("1 MiB load succeeded")
    with api.open(model) as chat:
        plan = chat.explain()
        chat.load()
        async for _ in chat.stream("List the first ten prime numbers.", tokens=4, greedy=True):
            pass
        return failure, plan, chat.report()


def outcome(rows):
    failure, plan, report = rows
    return dict(kind=failure["failure_kind"], code=failure["failure_code"],
                selected=plan["selected"], outcome=report["outcome"],
                input=report["prompt_tokens"], output=report["completion_tokens"])


def main():
    model = Path(os.environ["PIO_TEST_MODEL"]).resolve(strict=True)
    os.environ["PIO_TEST_MODEL"] = str(model)
    lib = Path(os.environ["GEN2_LIBRARY"]).resolve(strict=True)
    os.environ["GEN2_LIBRARY"] = str(lib)
    result = {"rust": outcome(records("cargo", "test", "--quiet", "--locked", "--release",
                                      "--no-default-features", "--features", "backend-llamacpp",
                                      "--test", "api_contract", "--", "--ignored", "--nocapture"))}
    with tempfile.TemporaryDirectory() as work:
        binary = Path(work) / "consumer"
        subprocess.run([os.getenv("CC", "cc"), "-std=c11", "-Werror", "-Wall", "-Wextra",
                        "-I", FFI / "include", HERE / "consumer.c", lib,
                        f"-Wl,-rpath,{lib.parent}", "-o", binary], check=True)
        result["c"] = outcome(records(binary, model))
    result["node"] = outcome(records("node", HERE / "consumer.cjs"))
    result["python"] = outcome(asyncio.run(python_records(model)))
    print(json.dumps(result, indent=2))
    first = result["rust"]
    if (first["kind"] != "resource_limit" or first["code"] != "resource_limit"
            or first["selected"] != "installed" or first["outcome"] not in {"Length", "Stop"}
            or not 0 < first["output"] <= 4 or not first["input"]
            or any(row != first for row in result.values())):
        raise SystemExit("Unexpected or inconsistent contract results")


if __name__ == "__main__":
    main()
