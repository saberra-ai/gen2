# Metal startup on CPU requests

An explicit CPU request now skips the main embedded Metal library on supported Apple builds. In a [fresh process](../../../../../../tests/metal_startup.rs), the runtime generated text with 0, 29, 0 and 29 offloaded layers. The cumulative embedded library initialization counts were 0, 1, 1 and 1. Device discovery still runs. The first GPU request pays for library initialization.

## What changed

In the [earlier run](../README.md), the first routed CPU load took 11.822 s. Weight loading accounted for 361 ms. On a separate 11.796 s launch, a process sample showed backend registration waiting for the Metal compiler. The pinned backend also creates a Metal context for auxiliary work even when no layers are offloaded.

Gen2 now passes an empty device list for explicit CPU placement on Apple platforms. On embedded Metal builds with CMake 3.19 or newer, the backend creates the library on first use and shares it across callers. The [native test](../../../../../../tools/package/metal-startup.m) exercises a failed first attempt, concurrent retry, reuse and shutdown. See the [build and test commands](../../../../../../tools/package/README.md#build-and-reuse-a-local-native-package).

## Fresh processes with a responsive driver cache

The [eight CPU samples](pairs.jsonl) used the installed Python client, debug native libraries and the same verified Qwen3 0.6B model on a shared M4 Pro. Each process opened one model with a 2,048-token window and an 8,192 MiB budget. Every answer matched `G V W D` and stopped naturally. A identifies the previous library (`7492a18e`) and B the deferred build (`32bd2997`). Order was A B B A B A A B. Each cell is the median of four measurements in milliseconds.

| Build | Load | First text from load start | Finish from load start | First text after load | First text from catalog open |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 487.572 | 647.773 | 659.854 | 160.202 | 865.658 |
| B | 480.324 | 646.199 | 665.236 | 165.875 | 868.830 |

The last column includes catalog verification and plan preview. Each median uses per-request intervals. These runs show similar typical performance. The driver cache stayed intact throughout, so the experiment cannot estimate how often avoiding compilation saves seconds. In separate one-process checks, both the [previous](full-original.jsonl) and [deferred](full-lazy.jsonl) builds answered correctly on CPU, Metal and CPU again.

## Extraction still falls short

The [new calibration](fit.jsonl) had 24 exact answers. One Llama CPU load took 6.566 s. Its cause is unknown. In the [new two-model run](route.jsonl) the planner selected Qwen on all 12 requests and the slowest routed load took 632.147 ms. The host was shared with other work. We retained both runs.

Each context and deadline combination produced two correct answers out of three, below the required 80%. Four correct replies met the deadline from load start and zero met it from catalog open. All four errors returned `LAX` for `L A H X`. A [separate repeat](codes.jsonl) used four processes in A B B A order with six fresh Qwen catalog opens each at 2,048 tokens. A returned `LAX` 6 times out of 12 and B returned it 9 times out of 12. Both builds exhibited the error. This sample cannot establish whether its frequency changed.

## Reproduce

Follow the [earlier setup](../README.md#replay) for the wheel and pinned models. Run the following from the repository root. The second replay should reject the quality score.

```sh
cd benches
dir=results/embedded/hosts/windows/startup
python3 -B -m hosts.window_costs "$dir/fit.jsonl" --replay "$dir/route.jsonl"
python3 -B -m hosts.window_costs "$dir/fit.jsonl" --replay "$dir/route.jsonl" --require-floor
```

For the single-model trials, run this snippet in a fresh process from `benches` for each library in the indicated order. Set `GEN2_LIBRARY` to the selected file. Set `TRIAL` to `cpu`, `switch` or `repeat`.

```python
import asyncio, json, os
from gen2 import Gen2
from hosts.window_costs import digest, entry, run

async def main():
    binary = os.environ["GEN2_LIBRARY"]
    ai = Gen2(binary)
    trial = os.environ["TRIAL"]
    layers = {"cpu": [0], "switch": [0, 29, 0], "repeat": [0] * 6}[trial]
    code = "L A H X" if trial == "repeat" else "G V W D"
    for index, n in enumerate(layers):
        catalog = dict(models=[entry("qwen3-0.6b")], gpu_layers=n)
        row, trace = await run(ai, catalog, 2048, code)
        if trial == "repeat":
            row.update(attempt=index)
        else:
            commit, = trace["commits"]
            row.update(layers=n, weight_us=commit["native"]["weight_load"]["total_us"])
        print(json.dumps(dict(row, binary=digest(binary))))

asyncio.run(main())
```
