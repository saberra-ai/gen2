"""Keep archived embedded measurements pinned when the runtime moves forward."""
from pathlib import Path

ARCHIVED = "8642541b255bfb5dc39cd351a178be09013a55d6"
CURRENT = (Path(__file__).resolve().parents[1] / "vendor/llama-cpp-sys-2/native-revision").read_text().strip()
