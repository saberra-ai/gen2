"""Measure first delivered text in an installed Gen2 Python client."""
import asyncio
import json
import os
from time import perf_counter_ns

from gen2 import Gen2


def now():
    return perf_counter_ns() // 1000


async def turn(chat, prompt, prepare):
    queued = now()
    receipt = None
    if prepare:
        chat.prepare_message(prompt)
        while (receipt := chat.preparation()) is None:
            await asyncio.sleep(0.001)
            if now() - queued > 30_000_000:
                raise TimeoutError("preparation")
    submitted = now()
    first = None
    async for text in chat.stream(prompt, tokens=16):
        if text.strip() and first is None:
            first = now()
    finished = now()
    report = chat.report()
    if first is None or chat.explain_analyze()["report"] != report:
        raise ValueError("missing text or inconsistent report")
    return dict(receipt=receipt, prepare_us=submitted - queued if prepare else 0,
                first_us=first - submitted, finish_us=finished - submitted,
                runtime_us=report["first_visible_us"], reuse=report["kv_reuse"],
                output=report["completion_tokens"], outcome=report["outcome"])


async def main():
    ai = Gen2(os.environ["GEN2_LIBRARY"])
    for batch in range(6):
        with ai.open(os.environ["PIO_TEST_MODEL"]) as chat:
            chat.load()
            await turn(chat, "Name a red fruit.", False)
            for index in range(10):
                prompt = f"List three fruits for guest number {index + 1}."
                row = await turn(chat, prompt, (batch + index) % 2 == 0)
                print(json.dumps(dict(batch=batch, index=index, **row)), flush=True)


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(main(), 180))
