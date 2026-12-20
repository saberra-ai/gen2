#!/bin/sh
set -eu
base=$(cd "$(dirname "$0")" && pwd)
out=${1:?Pass the macOS sys crate OUT_DIR containing build/gen2-repack.cpp and lib}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# Use the exact flags that CMake selected for the generated source.
python3 - "$base" "$out" "$tmp" <<'PY'
import json
import shlex
import subprocess
import sys
from pathlib import Path

base, out, tmp = (Path(arg).resolve() for arg in sys.argv[1:])
upstream = base.parents[1] / "vendor/llama-cpp-sys-2/llama.cpp/ggml/src/ggml-cpu/repack.cpp"
generated = out / "build/gen2-repack.cpp"
commands = json.loads((out / "build/compile_commands.json").read_text())
entry, = (c for c in commands if Path(c["file"]).resolve() == generated)
args = shlex.split(entry["command"])
output = args.index("-o")
del args[output:output + 2]
args.remove("-c")
args.remove(entry["file"])
for name, source in [("upstream", upstream), ("gen2", generated)]:
    subprocess.run([*args, source, base / "macos-repack.cpp", "-Wl,-dead_strip",
                    "-L", out / "lib", "-lggml-base",
                    "-framework", "Accelerate", "-framework", "Foundation",
                    "-o", tmp / name], cwd=entry["directory"], check=True)
PY

"$tmp/upstream" > "$tmp/upstream.bin"
"$tmp/gen2" > "$tmp/gen2.bin"
cmp "$tmp/upstream.bin" "$tmp/gen2.bin"
echo "Q4_K, Q5_K and Q6_K repacks match upstream byte for byte at interleave widths 4 and 8"
