"""Replay frozen completion forecasts for the same checked ID on two release builds."""
import argparse
import json
from pathlib import Path
from statistics import median

from grammar_decode import IDENTIFIERS, ROOT, require


def observations(path, lookahead):
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    require(len(lines) == 66, "expected header, four warmups, 30 trials, forecast and 30 checks")
    header = lines.pop(0)
    pins = json.loads((ROOT / "fixtures/embedded/models.json").read_text())
    require(header["model"] == pins["qwen3-0.6b"]["sha256"]
            and header["lookahead"] is lookahead
            and header["direct"] is False and header["debug"] is False, "unexpected build")
    forecast = lines.pop(34)
    for i, row in enumerate(lines):
        expected = IDENTIFIERS[i % 2 if i < 34 else 2]
        require(row["i"] == i and row["id"] == expected, "wrong answer or order")
        require(row["prompt"] == 77 and row["tokens"] == 16
                and row["advances"] == (1 if lookahead else 15), "unexpected model work")
        require(0 < row["first_us"] <= row["turn_us"], "invalid clock")
    train = sorted(row["turn_us"] for row in lines[4:34])
    require(forecast == dict(forecast_us=train[14], p95_us=train[28]), "forecast changed")
    return header, forecast["forecast_us"], [row["turn_us"] for row in lines[34:]]


def replay(default, preview):
    left, a, baseline = observations(default, False)
    right, b, accelerated = observations(preview, True)
    require(dict(left, lookahead=True) == right, "different model, native revision or device")

    def score(times, own, foreign):
        def error(prediction):
            return round(median(100 * abs(t - prediction) / t for t in times), 3)

        return dict(checks=len(times), forecast_us=own, actual_us=median(times),
                    error_pct=error(own), other_build_error_pct=error(foreign))

    return dict(device=left["offload"], native=left["native"],
                default=score(baseline, a, b), lookahead=score(accelerated, b, a))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("default", type=Path)
    parser.add_argument("preview", type=Path)
    paths = parser.parse_args()
    print(json.dumps(replay(paths.default, paths.preview), indent=2))
