"""Check host delivery against the submitted turn and its preparation receipt."""
import json
from pathlib import Path
from statistics import median
import sys


def summarize(lines):
    rows = [json.loads(line) for line in lines]
    if len(rows) != 60:
        raise ValueError("expected six conversations of ten turns each")
    for i, row in enumerate(rows):
        batch, index = divmod(i, 10)
        if (row["batch"], row["index"]) != (batch, index):
            raise ValueError(f"missing turn at {i}")
        if (row["outcome"] not in ("Stop", "Length") or
                any(type(row[k]) is not int for k in
                    ("output", "prepare_us", "runtime_us", "first_us", "finish_us")) or
                not 0 < row["output"] <= 16 or
                not 0 < row["runtime_us"] <= row["first_us"] <= row["finish_us"]):
            raise ValueError(f"invalid delivery at {i}")
        receipt, reuse = row["receipt"], row["reuse"]
        if (batch + index) % 2 == 0:
            if (not receipt or receipt["status"] != "Prepared" or receipt["bytes"] != 0 or
                    type(receipt["tokens"]) is not int or receipt["tokens"] <= 0 or
                    reuse != {"PreparedMessage": receipt["tokens"]} or row["prepare_us"] <= 0):
                raise ValueError(f"missing prepared scores at {i}")
        elif (receipt is not None or row["prepare_us"] or not isinstance(reuse, dict) or
              set(reuse) != {"WarmAppend"} or type(reuse["WarmAppend"]) is not int or
              reuse["WarmAppend"] <= 0):
            raise ValueError(f"unexpected reuse at {i}")
    result = {}
    for name, prepared in (("ordinary", False), ("prepared", True)):
        group = [r for r in rows if (r["receipt"] is not None) == prepared]
        values = {k: sorted(r[k] for r in group)[28]
                  for k in ("prepare_us", "runtime_us", "first_us", "finish_us")}
        values["total_first_us"] = sorted(r["prepare_us"] + r["first_us"] for r in group)[28]
        values["median_gap_us"] = median(r["first_us"] - r["runtime_us"] for r in group)
        result[name] = values
    return result


if __name__ == "__main__":
    for file in sys.argv[1:]:
        with Path(file).open() as log:
            print(Path(file).name, json.dumps(summarize(log)))
