import json
import unittest

from resident_prefix import CASES, MODELS, RESULTS
from resident_series import TRIALS, replay_directory, series


def launches():
    path = RESULTS / "capped/qwen.jsonl"
    fixtures = {r["case"]: r for r in map(json.loads, path.read_text().splitlines()) if r["trial"] == 0}
    runs = []
    for launch in range(3):
        run = []
        for trial in range(TRIALS + 1):
            for i in range(len(CASES)):
                case = CASES[(i + trial) % len(CASES)]
                row = json.loads(json.dumps(fixtures[case]))
                row["trial"] = trial
                row["report"]["request_id"] = len(run) + 1
                delta = (launch * TRIALS + trial) * 100 if trial else 1_000_000
                for k in ("caller_visible_us", "caller_complete_us", "caller_release_us"):
                    row[k] += delta
                if case != "ordinary":
                    row["worker_us"] = 100_000 + launch * 1_000 + trial if trial else 1_000_000
                run.append(row)
        runs.append(run)
    return runs


class ResidentSeriesTests(unittest.TestCase):
    def test_captured_turns_match_control_and_meet_the_short_reply_deadline(self):
        for result in replay_directory(RESULTS / "series").values():
            completion = result["pooled"]["prepared"]["caller_complete_us"]
            self.assertEqual(completion["faster"], 102)
            self.assertEqual(completion["under_100_ms"], 102)

    def test_trial_zero_is_excluded_in_each_launch_and_pairs_stay_together(self):
        runs = launches()
        summary = series(runs, MODELS["qwen"])
        self.assertEqual(summary["trials"], 102)
        first = {r["case"]: r["caller_visible_us"] for r in runs[0][4:8]}
        for case in CASES:
            result = summary["pooled"][case]["caller_visible_us"]
            self.assertEqual(result["p95"], first[case] + 9_600)
            self.assertEqual(result["paired_delta_p95_us"], first[case] - first["ordinary"])
            self.assertEqual(result["paired_delta_vs_ordinary"], first[case] - first["ordinary"])

    def test_unseen_worker_times_do_not_change_the_lead(self):
        runs = launches()
        for row in runs[2]:
            if row["case"] == "edited":
                row["worker_us"] = 101_033
        summary = series(runs, MODELS["qwen"])
        self.assertEqual(summary["lead_us"], 101_033)
        self.assertEqual(summary["held_out"]["edited"]["ready"], 34)
        self.assertEqual(summary["held_out"]["prepared"],
                         dict(worker_p95_us=102_033, ready=0, attempts=34, worst_overrun_us=1_001))

    def test_missing_duplicate_and_mixed_inputs_are_rejected(self):
        first, second, third = launches()
        for bad in [[first, second], [first, second, third[:-4]], [first, first, third]]:
            with self.assertRaises(ValueError):
                series(bad, MODELS["qwen"])
        for row in third:
            row["answer"] = " APPLE" if first[0]["answer"] != " APPLE" else "apple."
        with self.assertRaisesRegex(ValueError, "answer"):
            series([first, second, third], MODELS["qwen"])
