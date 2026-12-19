import json
from pathlib import Path
import unittest

import responsiveness


def records(name):
    path = Path(__file__).parent / "results" / "embedded" / "latency" / name
    return [json.loads(line) for line in path.read_text().splitlines()]


class ResponsivenessTests(unittest.TestCase):
    def test_peer_progress_requires_two_advancing_peers_between_foreground_batches(self):
        rows = records("llama-fairness-1.jsonl")
        metrics = responsiveness.fairness(rows)
        self.assertEqual(metrics["peer_progress_p95_us"], [119120, 168744])
        self.assertEqual(metrics["loaded_p95_us"], 2328856)
        for i in (0, 1):
            busy = rows[1]["loaded"]
            peer = busy["peers"][i]
            with self.subTest(i=i):
                for key, value, message in (
                    ("observed_steps", peer["after_first_fg_steps"], "peer progress"),
                    ("observed_us", busy["caller_visible_us"] + 1, "overlap"),
                    ("fg_steps_at_observation", busy["foreground"]["prefill"]["steps"], "overlap"),
                ):
                    original = peer[key]
                    peer[key] = value
                    with self.assertRaisesRegex(ValueError, message):
                        responsiveness.fairness(rows)
                    peer[key] = original

    def test_caller_clock_includes_dispatch_and_one_pair_cannot_count_twice(self):
        rows = records("qwen-fairness-1.jsonl")
        for case in ("idle", "loaded"):
            for caller, inner in (("caller_visible_us", "first_visible_us"),
                                  ("caller_terminal_us", "elapsed_us")):
                sample = rows[1][case]
                original = sample[caller]
                sample[caller] = sample["foreground"][inner] - 1
                with self.assertRaisesRegex(ValueError, "caller clock"):
                    responsiveness.fairness(rows)
                sample[caller] = original
        rows[3] = dict(rows[1], trial=3)
        with self.assertRaisesRegex(ValueError, "reused request"):
            responsiveness.fairness(rows)

    def test_fairness_requires_matching_controls_and_released_peers(self):
        rows = records("qwen-fairness-1.jsonl")
        self.assertEqual(responsiveness.fairness(rows)["idle_p95_us"], 298372)
        rows[0]["loaded"]["peers"][0]["final"]["controller"]["cancel_to_release_us"] = None
        with self.assertRaisesRegex(ValueError, "cancellation"):
            responsiveness.fairness(rows)
        rows = records("qwen-fairness-1.jsonl")
        rows[2]["idle"]["foreground"]["prompt_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "foreground work"):
            responsiveness.fairness(rows)
        with self.assertRaisesRegex(ValueError, "order"):
            responsiveness.fairness(rows[::-1])

    def test_warmup_does_not_hide_or_inflate_native_waits(self):
        rows = records("qwen-cancel-2.jsonl")
        rows[0]["peak_us"]["prefill_wait"] = 100_000
        rows[0]["release_us"] = 100_000
        prefill = responsiveness.cancellation(rows, 30)["prefill"]
        self.assertEqual(prefill["release_p95_us"], 17717)
        self.assertEqual(prefill["native_peaks_us"]["prefill_wait"], 17422)

    def test_missing_or_reordered_cancellations(self):
        rows = records("llama-cancel-1.jsonl")
        for bad in [rows[:-1], rows[::-1]]:
            with self.assertRaises(ValueError):
                responsiveness.cancellation(bad, 30)
        rows[-1]["release_us"] = 0
        with self.assertRaisesRegex(ValueError, "clock"):
            responsiveness.cancellation(rows, 30)

    def test_require_two_explicit_matches(self):
        rows = records("qwen-history.jsonl")
        for matches in ([False, True], [True], [1, 1], None):
            rows[-1]["matches"] = matches
            with self.assertRaisesRegex(ValueError, "cold reference"):
                responsiveness.history(rows, 20)

    def test_same_text_is_insufficient_with_different_prompt_lengths(self):
        rows = records("qwen-history.jsonl")
        rows[0]["report"]["prompt_tokens"] += 2
        with self.assertRaisesRegex(ValueError, "different rendered"):
            responsiveness.history(rows, 20)

    def test_delivered_text_reuses_history(self):
        rows = records("qwen-history.jsonl")
        metrics = responsiveness.history(rows, 20)
        self.assertEqual(metrics["contended"]["p95_us"], 31383)
        rows[-2]["report"]["kv_reuse"] = "Cold"
        with self.assertRaisesRegex(ValueError, "missing retained"):
            responsiveness.history(rows, 20)

    def test_pressure_pairs_report_step_costs_and_separate_promotions(self):
        metrics = responsiveness.pressure(records("host-pressure.jsonl"))
        qwen = metrics["release"]["qwen"]
        self.assertEqual(qwen["limited"]["steps"], 162)
        self.assertEqual(qwen["limited"]["over_target_steps"], 0)
        self.assertEqual(qwen["normal"]["over_target_steps"], 9)
        self.assertEqual(qwen["promotion"]["paused_at"], 2)
        self.assertEqual(metrics["debug"]["llama"]["limited"]["over_target_steps"], 155)

    def test_pressure_rejects_incomplete_or_mixed_launches(self):
        rows = records("host-pressure.jsonl")
        for bad in [rows[:-1], rows[1:] + rows[:1], rows[:9] + rows[:9] + rows[18:]]:
            with self.assertRaises(ValueError):
                responsiveness.pressure(bad)

    def test_pressure_requires_observed_limits_and_consistent_clocks(self):
        for key, value in [("max_limited_tokens", 9), ("limited_steps", 0),
                           ("over_target_steps", 200), ("max_step_us", 1)]:
            rows = records("host-pressure.jsonl")
            rows[2]["stats"][key] = value
            with self.assertRaises(ValueError, msg=key):
                responsiveness.pressure(rows)
        rows = records("host-pressure.jsonl")
        rows[-1]["paused_at"] += 1
        with self.assertRaises(ValueError):
            responsiveness.pressure(rows)
