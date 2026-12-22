"""Compile and run a historical Gen2 C and C++ consumer against the new library."""
import argparse
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def verify(revision, library):
    def previous(path):
        return subprocess.check_output(["git", "show", f"{revision}:bindings/gen2-ffi/{path}"], cwd=ROOT)

    with tempfile.TemporaryDirectory() as work:
        directory = Path(work)
        (directory / "gen2.h").write_bytes(previous("include/gen2.h"))
        source = directory / "consumer.c"
        source.write_bytes(previous("tests/consumer.c"))
        for compiler, lang, std in [("cc", "c", "c11"), ("c++", "c++", "c++17")]:
            app = directory / f"consumer-{lang}"
            subprocess.run([compiler, "-x", lang, f"-std={std}", "-pthread", "-I", directory,
                            source, "-L", library.parent, "-lgen2_ffi", f"-Wl,-rpath,{library.parent}",
                            "-o", app], check=True)
            subprocess.run([app], check=True, cwd=directory, timeout=60)


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("library", type=Path)
    options.add_argument("--revision", default="1a15f11a149e2926888c166383e84d46deb00bd8")
    args = options.parse_args()
    verify(args.revision, args.library.resolve(strict=True))
