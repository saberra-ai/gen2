"""Compare the Python v1 timer fallback with native event readiness."""
import argparse
import asyncio
import json
import os
from time import perf_counter_ns

from gen2 import Gen2


ANSWER = "The red bicycle is parked beside the wooden gate."
PROMPT = "Repeat exactly this sentence and nothing else: " + ANSWER


async def prepare(chat):
    async for _ in chat.stream("Name a red fruit.", tokens=8, greedy=True):
        pass
    start = perf_counter_ns()
    chat.prepare_message(PROMPT)
    while (receipt := chat.preparation()) is None:
        await asyncio.sleep(0.001)
        if perf_counter_ns() - start > 30_000_000_000:
            raise TimeoutError("preparation")
    if receipt["status"] != "Prepared":
        raise ValueError("preparation failed")
    return (perf_counter_ns() - start) // 1000, receipt["tokens"]


async def measure(root, arm, prepared):
    with root.new_session() as chat:
        if chat._wait is None:
            raise RuntimeError("requires gen2_v1_wait")
        if prepared:
            prepare_us, tokens = await prepare(chat)
        if arm == "timer":
            chat._wait = None
        poll = chat.poll
        polls = 0

        def counted_poll():
            nonlocal polls
            polls += 1
            return poll()

        chat.poll = counted_poll
        parts = []
        start = perf_counter_ns()
        async for text in chat.stream(PROMPT, tokens=32, greedy=True):
            if not parts:
                first = perf_counter_ns()
            parts.append(text)
        end = perf_counter_ns()
        report = chat.report()
        if ("".join(parts) != ANSWER or len(parts) != 10 or report["text_events"] != 10
                or report["completion_tokens"] != 10 or report["outcome"] != "Stop"
                or report != chat.explain_analyze()["report"]):
            raise ValueError("unexpected response or inconsistent report")
        row = dict(arm=arm, first_us=(first - start) // 1000, finish_us=(end - start) // 1000,
                   runtime_first_us=report["first_visible_us"], runtime_us=report["elapsed_us"],
                   polls=polls, events=len(parts), reuse=report["kv_reuse"])
        if prepared:
            if row["reuse"] != {"PreparedMessage": tokens}:
                raise ValueError("prepared input was not reused")
            row["prepare_us"] = prepare_us
        return row


async def main(first, prepared, pairs):
    order = ("timer", "wait") if first == "timer" else ("wait", "timer")
    with Gen2(os.environ["GEN2_LIBRARY"]).open(os.environ["PIO_TEST_MODEL"]) as root:
        root.load()
        for arm in order:
            await measure(root, arm, prepared)
        for pair in range(pairs):
            for arm in (order if pair % 2 == 0 else reversed(order)):
                row = await measure(root, arm, prepared)
                print(json.dumps(dict(pair=pair, **row)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", choices=["timer", "wait"])
    parser.add_argument("--prepared", action="store_true")
    parser.add_argument("--pairs", type=int, default=30)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    asyncio.run(main(args.first, args.prepared, args.pairs))
