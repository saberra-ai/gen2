"""Run in an isolated environment after installing the bundled wheel."""

import asyncio
import os
import sys
import unittest
from pathlib import Path

from gen2 import Gen2, Gen2Error


async def order(chat):
    prompt = 'Return only the order reference from this note. "Please ship order B-219 tomorrow."'
    return "".join([part async for part in chat.stream(prompt, 32, greedy=True)])


class BundledTests(unittest.TestCase):
    def test_installed(self):
        self.assertNotIn("GEN2_LIBRARY", os.environ)
        ai = Gen2()
        with ai.open("missing.gguf") as chat:
            self.assertIsNone(chat.explain()["selected"])
            with self.assertRaises(Gen2Error):
                chat.load()

        if model := os.environ.get("PIO_TEST_MODEL"):
            with ai.open(model, budget_mb=4096, context=2048) as chat:
                chat.load()
                reply = asyncio.run(order(chat))
                self.assertEqual(chat.report()["outcome"], "Stop")
                self.assertEqual(reply.strip(), "B-219")
                print("Python bundled inference:", reply.strip())

        missing = str(Path("absent.so").absolute())
        with self.assertRaises(FileNotFoundError):
            Gen2(missing)
        os.environ["GEN2_LIBRARY"] = missing
        with self.assertRaises(FileNotFoundError):
            Gen2()
        Gen2(sys.argv[1])
        os.environ["GEN2_LIBRARY"] = sys.argv[1]
        Gen2()


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
