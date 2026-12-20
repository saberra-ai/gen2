"""Check that a model choice after a forced prefix survives enabling grammar lookahead."""
import argparse
import json
import os
import re
import subprocess
from pathlib import Path

from grammar_decode import MODELS, ROOT, digest, require

TEST = "strict_choice_after_a_long_forced_run_preserves_the_context"


def compare(before, after):
    choices = []
    for log in (before, after):
        matches = re.findall(r"branch output (?:1-){12}([0-9])(?:-2){6}$", log, re.MULTILINE)
        require(len(matches) == 1, "missing or ambiguous branch output")
        choices.append(matches[0])
    require(choices[0] == choices[1], "model choice changed")
    return choices[0]


def check(model, weights):
    pins = json.loads((ROOT / "fixtures/embedded/models.json").read_text())
    require(digest(weights) == pins[MODELS[model]]["sha256"], "model digest")
    logs = []
    for features in ("validation", "validation,llama-grammar-lookahead"):
        run = subprocess.run(
            ["cargo", "test", "--release", "--locked", "--offline", "--features", features,
             "--test", "request_schema", "--", "--ignored", "--exact", TEST, "--nocapture",
             "--test-threads=1"],
            cwd=ROOT.parent, env=dict(os.environ, PIO_TEST_MODEL=str(weights.resolve())),
            check=True, stdout=subprocess.PIPE, text=True)
        logs.append(run.stdout)
    digit = compare(*logs)
    return dict(model=MODELS[model], digit=digit, requested="7", correct=digit == "7")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.model, args.weights)))
