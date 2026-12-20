"""Time short, naturally stopped replies through the installed Python client."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns


CASES = (
    ("I need to reset my password.", "A"),
    ("I was charged twice for the same order.", "B"),
    ("Where is my parcel?", "C"),
    ("Can you send me a copy of the invoice?", "B"),
    ("My login code expired.", "A"),
    ("Can I change the delivery address?", "C"),
)
LABELS = {"A": "access", "B": "billing", "C": "shipping"}
BATCHES = 6
MODELS = json.loads((Path(__file__).resolve().parents[1] / "fixtures/embedded/models.json").read_text())


def now():
    return perf_counter_ns() // 1000


async def classify(chat, index, prepared, words, cases=CASES):
    text, _ = cases[index]
    prompt = ("Classify this support ticket. Reply with only one letter. "
              "A = account access, B = billing, C = shipping.\nTicket: " + text)
    if words:
        prompt = ("Classify this support ticket. Reply with only one word. "
                  "Choose from access, billing, shipping.\nTicket: " + text)
    return await timed_turn(chat, prompt, index, prepared, 8)


async def timed_turn(chat, prompt, index, prepared, limit):
    start = now()
    receipt = None
    if prepared:
        chat.prepare_message(prompt)
        while (receipt := chat.preparation()) is None:
            await asyncio.sleep(0.001)
    submitted = now()
    first, reply = None, ""
    async for piece in chat.stream(prompt, limit, greedy=True):
        if first is None and piece.strip():
            first = now() - submitted
        reply += piece
    finish = now() - submitted
    report = chat.report()
    if chat.explain_analyze()["report"] != report:
        raise ValueError("inconsistent report")
    return dict(index=index, receipt=receipt, prepare_us=submitted - start if prepared else 0,
                first_us=first, finish_us=finish, reply=reply,
                output=report["completion_tokens"], outcome=report["outcome"],
                reuse=report["kv_reuse"])


def digest(path):
    with open(path, "rb") as stream:
        result = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            result.update(chunk)
        return result.hexdigest()


async def measure(model, words):
    from gen2 import Gen2
    path, library = os.environ["PIO_TEST_MODEL"], os.environ["GEN2_LIBRARY"]
    model_sha256 = digest(path)
    if model_sha256 != MODELS[model]["sha256"]:
        raise ValueError("wrong model")
    binary = digest(library)
    ai = Gen2(library)
    for batch in range(BATCHES):
        for prepared in (bool(batch % 2), batch % 2 == 0):
            with ai.open(path, context=2048, budget_mb=4096) as chat:
                chat.load()
                seed = "".join([s async for s in chat.stream("Reply with only OK.", 16, greedy=True)])
                if not seed.strip():
                    raise ValueError("empty seed")
                rows = []
                for i in range(len(CASES)):
                    rows.append(await classify(chat, (batch + i) % len(CASES), prepared, words))
                print(json.dumps(dict(model=model, binary=binary, batch=batch, seed=seed, words=words,
                                      model_sha256=model_sha256, prepared=prepared, rows=rows)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--words", action="store_true")
    args = parser.parse_args()
    asyncio.run(asyncio.wait_for(measure(args.model, args.words), 180))
