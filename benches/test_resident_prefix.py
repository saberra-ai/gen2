import json
import unittest

import resident_prefix as resident


def capture(name, directory=resident.RESULTS / "capped"):
    return [json.loads(line) for line in (directory / f"{name}.jsonl").read_text().splitlines()]


class ResidentPrefixTests(unittest.TestCase):
    def test_both_subjects_and_complete_rotation(self):
        for name, model in resident.MODELS.items():
            rows = capture(name)
            result = resident.replay(rows, model)
            self.assertEqual(result["trials"], 20)
            self.assertEqual(tuple(result["cases"]), resident.CASES)
            with self.assertRaisesRegex(ValueError, "trials"):
                resident.replay(rows[:-4], model)
            rows[4], rows[5] = rows[5], rows[4]
            with self.assertRaisesRegex(ValueError, "rotation"):
                resident.replay(rows, model)

    def test_warmup_checked_but_never_scored(self):
        rows = capture("qwen")[:8]
        model = resident.MODELS["qwen"]
        cases = resident.replay(rows, model, trials=1)["cases"]
        for row in rows[4:]:
            metrics = cases[row["case"]]
            for key in ("caller_visible_us", "caller_complete_us"):
                self.assertEqual(metrics[key]["median"], row[key])
                self.assertEqual(metrics[key]["p95"], row[key])
                self.assertEqual(metrics[key]["paired_delta_vs_ordinary"], row[key] - rows[7][key])
                serial = row[key] + row["worker_us"] + row["revoke_us"]
                self.assertEqual(metrics[key.replace("caller", "serial")]["median"], serial)
        rows[0]["correct"] = False
        with self.assertRaisesRegex(ValueError, "answer"):
            resident.replay(rows, model, trials=1)

    def test_strict_target_nearest_rank_and_within_trial_deltas(self):
        values = [99_999] * 9 + [100_000] * 10 + [200_000]
        baseline = [100_000] * 9 + [200_000] * 10 + [99_999]
        metrics = resident.metric(values, baseline)
        self.assertEqual(metrics["under_100_ms"], 9)
        self.assertEqual(metrics["p95"], 100_000)
        self.assertEqual(metrics["paired_delta_vs_ordinary"], -50000.5)
        self.assertEqual(metrics["faster"], 19)

    def test_work_clocks_and_subjects(self):
        rows = capture("llama")[:8]
        model = resident.MODELS["llama"]
        with self.assertRaisesRegex(ValueError, "pinned"):
            resident.replay(rows, resident.MODELS["qwen"], trials=1)
        for index, path, value in [
            (0, "profile.native", "0" * 40),
            (0, "profile.sha256", "0" * 64),
            (0, "profile.offload.backend", "CPU"),
            (0, "profile.debug", True),
            (0, "profile.history", 2016),
            (4, "report.plan.load.snapshot.memory.concurrent_sessions", 2),
            (4, "worker_timing.cooperative_steps", 99),
            (4, "worker_us", 1),
            (4, "answer", rows[4]["answer"] + "."),
            (4, "prepared_tokens", 0),
            (5, "restored_tokens", 0),
            (5, "report.kv_reuse.WarmAppend", rows[5]["prepared_tokens"]),
            (6, "report.kv_reuse.WarmAppend", rows[6]["restored_tokens"]),
            (6, "prefill.batch_tokens", [1]),
            (6, "completion_tokens", 2),
            (7, "caller_complete_us", 1),
            (7, "controller.slot_released_us", 1),
            (7, "decode.first_sample.sample_us", 10**9),
            (7, "report.request_id", rows[6]["report"]["request_id"]),
        ]:
            with self.subTest(index=index, path=path):
                record = rows[index]
                *keys, key = path.split(".")
                for part in keys:
                    record = record[part]
                before = record[key]
                record[key] = value
                with self.assertRaises(ValueError):
                    resident.replay(rows, model, trials=1)
                record[key] = before

    def test_distinct_worker_schedules(self):
        for name, model in resident.MODELS.items():
            old = capture(name, resident.RESULTS)
            current = capture(name)
            resident.replay(old, model, single_batch=True)
            with self.assertRaisesRegex(ValueError, "controller"):
                resident.replay(old, model)
            with self.assertRaisesRegex(ValueError, "controller"):
                resident.replay(current, model, single_batch=True)

    def test_repeated_preparation_after_interruption(self):
        for name, model in resident.MODELS.items():
            rows = capture(name + "-interrupt")
            summary = resident.interruptions(rows, model)
            measured = [r["timing"]["cancel_to_release_us"] for r in rows[2::2]]
            self.assertEqual(summary["under_20_ms"], sum(t < 20_000 for t in measured))
            self.assertEqual(summary["cancel_to_release_us"]["p95"], sorted(measured)[18])
            self.assertEqual(summary["worker_us"]["maximum"], max(r["worker_us"] for r in rows[3::2]))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                resident.interruptions(rows[:-2], model)

    def test_interruptions_reject_missing_or_excess_work(self):
        model = resident.MODELS["qwen"]
        for i, path, value in [
            (0, "interrupt", False),
            (1, "status", "Revoked"),
            (2, "stats.batch_tokens", [8, 9]),
            (3, "stats.batch_tokens", [8, 8, 8, 8, 2]),
            (2, "timing.cancel_to_release_us", None),
            (2, "timing.cancel_to_release_us", 10**9),
            (3, "timing.cooperative_steps", 1),
            (3, "tokens", 2043),
            (3, "restored", 2078),
            (3, "cancel_to_wait_us", 1),
        ]:
            with self.subTest(i=i, path=path):
                rows = capture("qwen-interrupt")[:4]
                item = rows[i]
                *keys, key = path.split(".")
                for part in keys:
                    item = item[part]
                item[key] = value
                with self.assertRaises(ValueError):
                    resident.interruptions(rows, model, trials=1)
