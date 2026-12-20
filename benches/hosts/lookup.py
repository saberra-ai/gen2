import asyncio
import json
import os
from time import perf_counter_ns

from gen2 import Gen2

PASSAGE = ("The old bridge crosses the river just north of the market. "
           "At noon the last boat leaves for the island.")
PROMPT = "Copy the passage below exactly. Return only the passage.\n" + PASSAGE


async def copy(ai, budget):
    with ai.open(os.environ["PIO_TEST_MODEL"], context=2048, budget_mb=4096) as chat:
        chat.load()
        seed = "".join([s async for s in chat.stream("Reply with just OK.", 16, greedy=True)])
        if not seed.strip():
            raise ValueError("empty seed")
        text, first = "", None
        start = perf_counter_ns()
        async for piece in chat.stream(PROMPT, 32, greedy=True, lookup_block_us=budget):
            if first is None and piece.strip():
                first = (perf_counter_ns() - start) // 1000
            text += piece
        finish = (perf_counter_ns() - start) // 1000

        async def released():
            while (analysis := chat.explain_analyze())["controller"]["slot_released_us"] is None:
                await asyncio.sleep(0.001)
            return analysis

        analysis = await asyncio.wait_for(released(), timeout=10)
        report = analysis["report"]
        plan = analysis["schedule"]
        if report != chat.report() or "WarmAppend" not in report["kv_reuse"]:
            raise ValueError("inconsistent or cold turn")
        if plan.get("prompt_lookup") != ("TryLookup" if budget else None):
            raise ValueError("unexpected lookup decision")
        if plan.get("lookup_block_budget_us") != budget:
            raise ValueError("unexpected block budget")
        if first is None or text != PASSAGE or report["outcome"] != "Stop":
            raise ValueError("incorrect copy")
        draft = analysis["decode"].get("draft", {})
        row = dict(budget_us=budget, first_us=first, finish_us=finish,
                   tokens=report["completion_tokens"], calls=analysis["native"]["decode"]["calls"],
                   accepted=draft.get("accepted", 0), blocks=draft.get("blocks", 0),
                   overruns=draft.get("lookup", {}).get("overruns", 0))
        return seed, row


async def main():
    ai = Gen2(os.environ["GEN2_LIBRARY"])
    for pair in range(8):
        left, right = (16_000, None) if pair % 2 else (None, 16_000)
        seed_a, a = await copy(ai, left)
        seed_b, b = await copy(ai, right)
        if seed_a != seed_b or a["tokens"] != b["tokens"]:
            raise ValueError("unmatched pair")
        print(json.dumps(dict(pair=pair, turns=[a, b])), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
