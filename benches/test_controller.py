import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from embedded_check import ROOT, check


class ControllerTiming(unittest.TestCase):
    def test_cancelled_work_releases_its_slot(self):
        pilot = ROOT / "results/embedded/qwen-verified.jsonl"
        rows = list(map(json.loads, pilot.read_text().splitlines()))
        cancel = next(row for row in rows if row.get("case") == "decode_cancel")
        clock = dict(started_us=5, cooperative_prefill_us=10, cooperative_steps=2,
                     slot_released_us=50, cancel_to_release_us=7)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.jsonl"

            def replay(**changes):
                cancel["controller"] = {**clock, **changes}
                path.write_text("\n".join(map(json.dumps, rows)))
                check(path)

            replay()
            for changes in [dict(slot_released_us=None), dict(slot_released_us=4),
                            dict(cancel_to_release_us=None), dict(cooperative_prefill_us=49),
                            dict(cancel_to_release_us=-1)]:
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    replay(**changes)
