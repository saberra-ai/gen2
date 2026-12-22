import json
from pathlib import Path
import unittest

import responsiveness


def records(name):
    path = Path(__file__).parent / "results" / "embedded" / "latency" / name
    return [json.loads(line) for line in path.read_text().splitlines()]


class ResponsivenessTests(unittest.TestCase):
    def test_fresh_emergency_runs_have_distinct_coverage_and_correct_phase(self):
        rows = records("emergency.jsonl")
        self.assertEqual(responsiveness.emergency(rows)["interruptions"], 20)
        for first in [rows[1], dict(rows[0], text_events=1), dict(rows[0], binary_sha256="f"*64)]:
            with self.assertRaises(ValueError):
                responsiveness.emergency([first, *rows[1:]])

    def test_compare_periodic_replies_across_revisions(self):
        for model in ("qwen", "llama"):
            base = records(f"periodic/spacing/repeat/{model}-baseline.jsonl")
            trial = records(f"periodic/spacing/repeat/{model}-trial.jsonl")
            comparison = responsiveness.compare_periodic(base, trial)
            self.assertEqual(comparison["checked_replies"], 8)
            self.assertEqual(comparison["model"], base[0]["model"])
        base = records("periodic/spacing/repeat/llama-baseline.jsonl")
        for mutate in (
            lambda r: r[1]["runs"][0].pop("reply_sha256"),
            lambda r: r[1]["runs"][0].update(reply_sha256="x"),
            lambda r: r[1]["runs"][0].update(reply_sha256="a" * 64),
            lambda r: [x.update(reply_sha256="b" * 64) for x in r[1]["runs"]],
            lambda r: [x.update(model="another") for x in r],
        ):
            trial = records("periodic/spacing/repeat/llama-trial.jsonl")
            mutate(trial)
            with self.assertRaises(ValueError):
                responsiveness.compare_periodic(base, trial)
        old = records("periodic/spacing/llama-trial.jsonl")
        with self.assertRaises(ValueError):
            responsiveness.compare_periodic(old, old)

    def test_overdue_batches_and_total_overlap_are_measured_together(self):
        for model in ("llama", "qwen"):
            base = records(f"periodic/spacing/{model}-baseline.jsonl")
            after = records(f"periodic/spacing/{model}-trial.jsonl")
            before = responsiveness.periodic_deferrals(base)["advance"]
            now = responsiveness.periodic_deferrals(after)["advance"]
            self.assertEqual(before["spaced_steps"], 0)
            self.assertEqual(now["max_step_us"], max(run["prefill"]["max_step_us"]
                                                     for row in after for run in row["runs"]
                                                     if run["advance"]))
            if model == "llama":
                self.assertGreater(now["spaced_steps"], 0)
                for key in ("release_range_us", "overlap_range_us"):
                    self.assertLess(now[key][1], 0.8 * before[key][0])
            else:
                self.assertLess(before["release_range_us"][0], now["release_range_us"][1])
                self.assertLess(now["release_range_us"][0], before["release_range_us"][1])

    def test_reject_spaced_batches_outside_eligible_calls(self):
        for index, value in ((0, 1), (1, -1), (1, True), (1, 1000000)):
            rows = records("periodic/spacing/llama-trial.jsonl")
            rows[0]["runs"][index]["prefill"]["spaced_steps"] = value
            with self.assertRaises(ValueError):
                responsiveness.periodic_deferrals(rows)

    def test_prior_pauses_require_observed_notice_and_valid_step_counts(self):
        for model in ("llama", "qwen"):
            rows = records(f"periodic/spacing/{model}-writing.jsonl")
            data = responsiveness.writing_with_peer(rows)
            for arm in ("reactive", "advance"):
                self.assertGreater(data[arm]["shortest_notice_us"], 0)
                if model == "llama":
                    self.assertGreater(data[arm]["spaced_turns"], 0)
        for mutate in (
            lambda r: r.pop("notice_us"),
            lambda r: r["notice_us"].pop(),
            lambda r: r["notice_us"].__setitem__(0, 16001),
            lambda r: r.update(prior_periods=9),
            lambda r: r.update(spaced=r["limited"] + 1),
            lambda r: r.update(retries=-1),
        ):
            rows = records("periodic/spacing/llama-writing.jsonl")
            mutate(rows[-1]["runs"][1])
            with self.assertRaises(ValueError):
                responsiveness.writing_with_peer(rows)

    def test_advance_notice_tracks_publication_and_observation_separately(self):
        for name in ("qwen", "llama"):
            rows = records(f"periodic/advance/{name}.jsonl")
            data = responsiveness.periodic_deferrals(rows)
            self.assertEqual(data["reactive"]["early"], 0)
            self.assertGreater(data["advance"]["early"], 0)
            for arm in ("reactive", "advance"):
                self.assertEqual(data[arm]["requested_us"], data[arm]["accepted"] * 8000)
                self.assertGreater(data[arm]["overlap_us"], 0)
                self.assertLess(data[arm]["overlap_pct"], 100)
            self.assertLess(data["advance"]["overlap_pct"], data["reactive"]["overlap_pct"])
            self.assertGreater(data["advance"]["release_us"], data["reactive"]["release_us"])

    def test_advance_rejects_clock_skew_mixed_modes_and_lost_reservations(self):
        for mutate in (
            lambda r: r.pop("advance"),
            lambda r: r.update(defer=False),
            lambda r: r["windows"][0].pop(),
            lambda r: r["windows"][0].__setitem__(6, -1),
            lambda r: r["windows"][0].__setitem__(0, -17000),
            lambda r: r["windows"][0].__setitem__(1, 18000),
            lambda r: r.pop("terminal_reservation"),
            lambda r: r.update(terminal_reservation=[9000, 9001, True]),
            lambda r: r["prefill"].update(limited_steps=0),
            lambda r: r["decode"].update(deferral_overlap_us=10**9),
        ):
            rows = records("periodic/advance/qwen.jsonl")
            mutate(rows[0]["runs"][1])
            with self.assertRaises(ValueError):
                responsiveness.periodic_deferrals(rows)

    def test_prepared_writing_with_a_peer_measures_both_clocks(self):
        for name in ("qwen", "llama"):
            rows = records(f"periodic/advance/{name}-writing.jsonl")
            data = responsiveness.writing_with_peer(rows)
            for arm in ("reactive", "advance"):
                self.assertLess(data[arm]["visible_us"], data[arm]["complete_us"])
                self.assertLessEqual(data[arm]["under_100ms"], 20)
                self.assertGreater(data[arm]["worker_plus_completion_us"], data[arm]["complete_us"])
                self.assertEqual(data[arm]["combined_under_100ms"], 0)
            self.assertLess(data["advance"]["visible_us"], data["reactive"]["visible_us"])
        for mutate in (
            lambda r: r.update(advance=True),
            lambda r: r.update(visible_us=r["complete_us"] + 1),
            lambda r: r.update(reuse={"WarmAppend": 100}),
            lambda r: r.update(steps=1),
            lambda r: r.update(limited=2),
            lambda r: r.update(tokens=15),
            lambda r: r.update(lag_us=500000),
        ):
            rows = records("periodic/advance/qwen-writing.jsonl")
            mutate(rows[0]["runs"][0])
            with self.assertRaises(ValueError):
                responsiveness.writing_with_peer(rows)

    def test_periodic_holds_count_elapsed_calls_separately_from_waits(self):
        for name in ("qwen", "llama"):
            for policy in ("responsive", "interruptible"):
                rows = records(f"periodic/{name}-{policy}.jsonl")
                data = responsiveness.periodic_deferrals(rows)
                self.assertEqual(data["policy"], policy)
                self.assertEqual(data["requested_us"], 8000 * data["deferred"]["accepted"])
                self.assertEqual(data["ordinary"]["wait_us"], 0)
                self.assertGreater(data["deferred"]["wait_us"], 0)
                self.assertGreater(data["overlap_us"], 0)
                self.assertLess(data["overlap_pct"], 100)
                missed = data["deferred"]["scheduled"] - data["deferred"]["accepted"]
                self.assertEqual(missed, int((name, policy) == ("llama", "interruptible")))

    def test_periodic_replay_rejects_mixed_or_impossible_measurements(self):
        for mutate in (
            lambda a: a.pop(),
            lambda a: a[1].update(matched=False),
            lambda a: a[2]["runs"].reverse(),
            lambda a: a[0]["runs"][0]["prefill"].update(deferral_overlap_us=1),
            lambda a: a[0]["runs"][1]["decode"].update(deferral_overlap_us=10**9),
            lambda a: a[0]["runs"][1]["windows"].reverse(),
            lambda a: a[1]["runs"][0]["prefill"].update(limited_steps=1),
        ):
            rows = records("periodic/qwen-responsive.jsonl")
            mutate(rows)
            with self.assertRaises(ValueError):
                responsiveness.periodic_deferrals(rows)

    def test_deadlines_use_the_same_turn_and_a_strict_limit(self):
        result = responsiveness.reply_deadlines([(100_000, 100_001), (1, 100_001), (3, 99_999)])
        self.assertEqual(result["first_under_100_ms"], 2)
        self.assertEqual(result["complete_under_100_ms"], 1)
        self.assertEqual(result["after_first_at_least_100_ms"], 1)
        self.assertEqual(result["after_first_p95_us"], 100_000)

    def test_digit_replay_checks_both_after_first_percentiles(self):
        rows = records("qwen-digit-true-1.jsonl")
        after = sorted(r["report_elapsed_us"] - r["report_first_us"] for r in rows[2:62] if r["correct"])
        forecast = rows[62]["forecast"]
        forecast["after_first_p50"] = dict(secs=0, nanos=after[(len(after) - 1) // 2] * 1000)
        forecast["after_first_p95"] = dict(secs=0, nanos=responsiveness.p95(after) * 1000)
        responsiveness.digit_completion(rows)
        forecast["after_first_p95"]["nanos"] += 1
        with self.assertRaisesRegex(ValueError, "forecast"):
            responsiveness.digit_completion(rows)
        del forecast["after_first_p95"]
        with self.assertRaisesRegex(ValueError, "forecast"):
            responsiveness.digit_completion(rows)

    def test_graph_stops_use_one_prompt_batch_and_no_fallback(self):
        for model in ("qwen", "llama"):
            rows = records(f"stops/graph/{model}.jsonl")
            metrics = responsiveness.retained_stops(rows)
            self.assertEqual(set(metrics), {"Responsive", "GraphCheckpoints"})
            for group in metrics.values():
                self.assertEqual((group["completed"], group["cancelled"], group["races"]),
                                 (30, 30, 0))
                self.assertEqual(group["recovery_checks"], 3)
            row = next(r for r in rows if r["policy"] == "GraphCheckpoints")
            row["prefill"]["fallback"] = "Contention"
            with self.assertRaisesRegex(ValueError, "fell back"):
                responsiveness.retained_stops(rows)
            del row["prefill"]["fallback"]
            row["native"]["prefill"]["calls"] = 2
            with self.assertRaisesRegex(ValueError, "live batch limit"):
                responsiveness.retained_stops(rows)

    def test_retained_cancellations_keep_all_work_and_both_controls(self):
        for model in ("qwen", "llama"):
            for launch, seed in (("", 7462), ("-repeat", 4931)):
                with self.subTest(model=model, launch=launch):
                    rows = records(f"stops/{model}{launch}.jsonl")
                    self.assertEqual(rows[0]["seed"], seed)
                    self.assertTrue(rows[0]["profile"]["model"].startswith(model))
                    metrics = responsiveness.retained_stops(rows)
                    for group in metrics.values():
                        self.assertEqual((group["completed"], group["cancelled"], group["races"]),
                                         (30, 30, 0))
                        self.assertEqual(group["recovery_checks"], 3)
                        self.assertLess(group["before_submission"], group["cancelled"])
                        self.assertGreater(group["release_p95_us"], group["call_p95_us"])

    def test_retained_stop_replay_rejects_mixed_batches_and_unmatched_cancellation(self):
        rows = records("stops/llama.jsonl")
        done = rows[4]
        stop = rows[6]
        for obj, key, value, reason in (
            (done["boundary"]["input"], "retained_tokens", 2047, "retained boundary"),
            (done["prefill"], "max_limited_tokens", 8, "live batch limit"),
            (done["native"]["prefill"], "submitted_tokens", 38, "native prompt"),
            (done, "text", "Pear", "completed reply"),
            (stop["stop"], "delay_us", 100, "stop timing"),
            (stop["controller"], "cancel_to_release_us", None, "invalid cancellation"),
            (stop["controller"], "cancel_to_release_us", 1, "invalid cancellation"),
            (stop["native"]["prefill"], "max_us", 999999, "native timing"),
            (stop, "text", "Apple", "invalid cancellation"),
            (rows[42]["recovery"]["control"], "text", "Other", "cold recovery"),
        ):
            with self.subTest(key=key):
                old = obj[key]
                obj[key] = value
                with self.assertRaisesRegex(ValueError, reason):
                    responsiveness.retained_stops(rows)
                obj[key] = old
        with self.assertRaisesRegex(ValueError, "incomplete stop groups"):
            responsiveness.retained_stops(rows[:-1])

    def test_label_replay_checks_answers_independently_of_schema_acceptance(self):
        rows = records("qwen-labels-2.jsonl")
        self.assertEqual(responsiveness.checked_labels(rows)["correct"], 60)
        row = rows[3]
        row["selected"] = 2
        with self.assertRaisesRegex(ValueError, "verdict"):
            responsiveness.checked_labels(rows)
        row["verified"] = False
        self.assertEqual(responsiveness.checked_labels(rows)["correct"], 59)
        row["grammar_setup_us"] = row["task_us"] + 1
        with self.assertRaisesRegex(ValueError, "timing"):
            responsiveness.checked_labels(rows)
        rows = records("llama-labels-1.jsonl")
        rows[4]["validation"]["outcome"] = "Rejected"
        with self.assertRaisesRegex(ValueError, "checked stop"):
            responsiveness.checked_labels(rows)

    def test_independent_prefill_binds_trials_and_holdout_to_the_empty_spare(self):
        rows = records("independent/metal-qwen.jsonl")
        self.assertEqual(responsiveness.measured_prefill(rows)["generation_context"], "Reused")
        for record in (rows[2]["review"], rows[3]["first_text"], rows[61]["interactive"],
                       rows[62]["default"], rows[-1]["planned"]):
            record["generation_context"] = "Created"
            with self.assertRaisesRegex(ValueError, "context"):
                responsiveness.measured_prefill(rows)
            record["generation_context"] = "Reused"
        rows[-1]["default"]["id"] += 4
        with self.assertRaisesRegex(ValueError, "order"):
            responsiveness.measured_prefill(rows)

    def test_independent_copy_separates_first_delivery_from_completion(self):
        rows = records("independent/copy-qwen.jsonl")
        report = responsiveness.measured_prefill(rows)["holdout"]
        self.assertEqual(report["planned_faster_first"], 34)
        self.assertEqual(report["planned_faster_completion"], 27)
        self.assertEqual(report["paired_completion_median_us"], -4264.5)
        self.assertEqual(report["planned"]["completed_under_100ms"], 31)
        repeat = responsiveness.measured_prefill(records("independent/copy-qwen-repeat.jsonl"))
        self.assertEqual(repeat["first_text_recommendation"], "Candidate")
        self.assertEqual(repeat["recommendation"], "KeepControl")
        self.assertEqual(repeat["holdout"]["policy"], "Responsive")

    def test_planned_replay_separates_answer_quality_and_cancellation(self):
        rows = records("qwen-plan-1.jsonl")
        report = responsiveness.measured_prefill(rows)["holdout"]
        self.assertEqual(report["planned"]["one_word"], 34)
        llama = responsiveness.measured_prefill(records("llama-plan-1.jsonl"))["holdout"]
        self.assertEqual(llama["planned"]["one_word"], 0)
        self.assertEqual(llama["default"]["one_word"], 0)
        for obj, key, value, reason in (
            (rows[64]["planned"], "one_word", False, "quality"),
            (rows[65]["default"], "id", 12, "order"),
            (rows[66]["default"]["stats"], "measured_steps", 1, "responsive fallback"),
            (rows[67]["planned"], "dispatch_fallback", "StepBudget", "budget"),
            (rows[-1], "text_events", 1, "cancellation"),
            (rows[-2], "terminal_us", 0, "clock"),
        ):
            with self.subTest(key=key):
                old = obj[key]
                obj[key] = value
                try:
                    with self.assertRaisesRegex(ValueError, reason):
                        responsiveness.measured_prefill(rows)
                finally:
                    obj[key] = old

    def test_completion_prefill_replays_both_windows_and_exact_output(self):
        for model in ("qwen", "llama"):
            rows = records(f"{model}-completion-prefill.jsonl")
            report = responsiveness.measured_prefill(rows)
            self.assertEqual(report["objective"], "Completion")
            self.assertEqual(report["interactive"], report["holdout"]["policy"])
            self.assertEqual(report["recommendation"], rows[60]["review"]["recommendation"])
            windows = rows[60]["evidence"]["windows"]
            for obj, key, value, error in (
                (rows[8]["review"], "objective", "FirstText", "mixed objective"),
                (rows[31], "evidence", rows[60]["evidence"], "premature evidence"),
                (rows[7]["first_text"], "completion_us", 1, "completion time"),
                (windows[0]["control"], "first_visible_p95_us", 0, "window costs"),
                (windows[1]["challenger"], "completion_p95_us", 0, "window costs"),
                (windows[0]["control"], "total_energy_microjoules", "0", "window costs"),
                (rows[63]["planned"], "output_sha256", rows[3]["first_text"]["output_sha256"], "copy output"),
            ):
                with self.subTest(model=model, key=key):
                    old = obj[key]
                    obj[key] = value
                    try:
                        with self.assertRaisesRegex(ValueError, error):
                            responsiveness.measured_prefill(rows)
                    finally:
                        obj[key] = old

    def test_completion_can_decline_a_first_text_win_even_with_a_larger_budget(self):
        rows = records("llama-completion-relaxed.jsonl")
        report = responsiveness.measured_prefill(rows)
        self.assertEqual(report["interactive"], "Responsive")
        self.assertEqual(report["holdout"]["step_budget_us"], 100_000)
        self.assertEqual(report["first_text_recommendation"], "Candidate")
        self.assertEqual(report["recommendation"], "KeepControl")
        self.assertEqual(report["holdout"]["policy"], "Responsive")
        rows[70]["step_budget_us"] = 20_000
        with self.assertRaisesRegex(ValueError, "inconsistent holdout budget"):
            responsiveness.measured_prefill(rows)
        rows = records("llama-completion-prefill.jsonl")
        for row in rows[62:]:
            row["step_budget_us"] = 100_000
        with self.assertRaisesRegex(ValueError, "wrong budget decision"):
            responsiveness.measured_prefill(rows)

    def test_short_prefill_records_the_exact_batches_and_replays_both_budget_outcomes(self):
        for model in ("qwen", "llama"):
            for run in (1, 2):
                name = f"{model}-short-prefill-{run}.jsonl"
                rows = records(name)
                summary = responsiveness.summarize(Path(__file__).parent / "results/embedded/latency" / name)
                self.assertEqual(summary["planned_cancellations"], 0)
                report = summary["metrics"]
                self.assertEqual(report["interactive"], report["holdout"]["policy"])
                self.assertEqual(report["holdout"]["planned"]["one_word"], 34)
                self.assertEqual(report["first_text"]["steps_median"], 1)
                self.assertGreater(report["responsive"]["steps_median"], 1)
        with self.assertRaisesRegex(ValueError, "60 measured"):
            responsiveness.measured_prefill(rows[:62])
        sample = rows[3]["first_text"]["stats"]
        for sizes in ([], [0], [63], [32, 32], [True]):
            with self.assertRaisesRegex(ValueError, "batch token accounting"):
                sample["batch_tokens"] = sizes
                responsiveness.measured_prefill(rows)
        del sample["batch_tokens"]
        with self.assertRaisesRegex(ValueError, "missing batch sizes"):
            responsiveness.measured_prefill(rows)

    def test_cpu_prefill_replays_short_prompts_and_checks_measurement_provenance(self):
        for model in ("qwen", "llama"):
            rows = records(f"cpu-prefill/{model}.jsonl")
            report = responsiveness.measured_prefill(rows)
            self.assertEqual(report["holdout"]["step_budget_us"], 250_000)
            self.assertEqual(report["holdout"]["planned"]["one_word"], 34)
            planned = report["holdout"]["planned"]
            self.assertEqual(planned["completed_under_100ms"], 18 if model == "qwen" else 0)
            self.assertEqual(planned["completion_p95_us"], 145014 if model == "qwen" else 1079144)
            self.assertEqual(report["holdout"]["policy"], "FirstText" if model == "qwen" else "Responsive")
            self.assertEqual(report["first_text"]["steps_median"], 1)
            self.assertGreater(report["responsive"]["steps_median"], 1)
            for obj, key, value in (
                (rows[0], "offload", rows[0]["offload"].replace("29", "28")),
                (rows[0]["review"], "measured_on_cpu", True),
                (rows[1]["review"], "measured_on_cpu", False),
                (rows[3]["responsive"]["stats"], "measured_on_cpu", 1),
                (rows[61]["edited"]["stats"], "measured_on_cpu", False),
                (rows[62]["default"]["stats"], "measured_on_cpu", True),
                (rows[4]["first_text"], "output_sha256", rows[62]["planned"]["output_sha256"]),
                (rows[63]["default"], "output_sha256", rows[4]["responsive"]["output_sha256"]),
            ):
                with self.subTest(model=model, key=key):
                    original = obj.copy()
                    obj[key] = value
                    try:
                        with self.assertRaises(ValueError):
                            responsiveness.measured_prefill(rows)
                    finally:
                        obj.clear()
                        obj.update(original)
            for row in rows[62:]:
                row["step_budget_us"] = 20_000
            with self.assertRaisesRegex(ValueError, "holdout budget"):
                responsiveness.measured_prefill(rows)

    def test_cpu_prefill_rejects_metal_warm_batches(self):
        rows = records("cpu-prefill/qwen.jsonl")
        warm = rows[61]["warm_responsive"]["stats"]
        tokens = warm["measured_tokens"]
        warm.update(batch_tokens=[tokens], steps=1, adaptive_steps=1, measured_steps=1,
                    max_adaptive_tokens=tokens, over_target_steps=int(warm["max_step_us"] > 16_000))
        with self.assertRaisesRegex(ValueError, "CPU warm batches"):
            responsiveness.measured_prefill(rows)

    def test_short_warm_split_requires_the_recorded_version_and_exact_tail(self):
        rows = records("llama-short-prefill-1.jsonl")
        checks = rows[61]
        stats = checks["warm_first_text"]["stats"]
        stats.update(batch_tokens=[32, 7], steps=2, first_text_requests=2,
                     adaptive_steps=2, measured_steps=2, max_adaptive_tokens=32)
        with self.assertRaisesRegex(ValueError, "missing larger batches"):
            responsiveness.measured_prefill(rows)
        checks["warm_comparison_version"] = 2
        responsiveness.measured_prefill(rows)
        stats.update(batch_tokens=[31, 8], max_adaptive_tokens=31)
        with self.assertRaisesRegex(ValueError, "wrong warm batches"):
            responsiveness.measured_prefill(rows)

    def test_prefill_needs_two_measured_windows_and_exact_live_batch_counts(self):
        rows = records("qwen-prefill.jsonl")
        self.assertEqual(responsiveness.measured_prefill(rows)["recommendation"], "Candidate")
        with self.assertRaisesRegex(ValueError, "60 measured"):
            responsiveness.measured_prefill(rows[:-1])
        trial = rows[6]
        for obj, key, value, reason in (
            (trial, "equal", False, "mixed prefill"),
            (trial["responsive"], "id", 999, "ordering"),
            (trial["responsive"]["reading"], "energy_nj", 0, "energy"),
            (trial["first_text"]["stats"], "measured_tokens", 9, "synchronized"),
            (trial["review"], "recommendation", "Candidate", "early promotion"),
            (rows[-2]["review"], "recommendation", "KeepControl", "wrong prefill recommendation"),
            (rows[-2], "shadow", "Candidate", "wrong prefill recommendation"),
            (rows[-1]["edited"]["stats"], "fallback", None, "live veto"),
            (rows[-1]["zero_budget"], "dispatch_fallback", None, "budget veto"),
        ):
            with self.subTest(key=key):
                old = obj[key]
                obj[key] = value
                try:
                    with self.assertRaisesRegex(ValueError, reason):
                        responsiveness.measured_prefill(rows)
                finally:
                    obj[key] = old

    def test_prefill_budget_selects_different_policies_for_the_two_repeat_runs(self):
        for model, policy, quick in (("llama", "Responsive", 0), ("qwen", "FirstText", 60)):
            with self.subTest(model=model):
                rows = records(model + "-prefill-repeat.jsonl")
                report = responsiveness.measured_prefill(rows)
                self.assertEqual(report["interactive"], policy)
                self.assertEqual(report["first_text"]["under_100ms"], quick)
                rows[-1]["interactive"]["policy"] = "unknown"
                with self.assertRaisesRegex(ValueError, "wrong policy"):
                    responsiveness.measured_prefill(rows)

    def test_digit_completion_verifies_prompt_settings_accuracy_and_forecast(self):
        for model, enabled, prompt, successes, hits, coverage in (
            ("qwen", "true", 68, 30, 17, [15, 17]), ("qwen", "false", 27, 20, 0, [None, None]),
            ("llama", "true", 82, 60, 34, [14, 25]), ("llama", "false", 50, 60, 34, [34, 28]),
        ):
            for run in (1, 2):
                name = f"{model}-digit-{enabled}-{run}.jsonl"
                with self.subTest(name=name):
                    result = responsiveness.digit_completion(records(name))
                    self.assertEqual(result["device"], "Apple M4 Pro")
                    self.assertEqual(result["native"], "8642541b255bfb5dc39cd351a178be09013a55d6")
                    self.assertEqual(result["meta"], enabled == "true")
                    self.assertEqual(result["prompt"], prompt)
                    self.assertEqual((result["training"], result["correct"]), (successes, hits))
                    self.assertEqual("empirical_mdape" in result, hits > 0)
                    self.assertEqual(result.get("within_p95"), coverage[run - 1])

    def test_digit_replay_refuses_forged_accuracy_and_leaked_forecast(self):
        rows = records("qwen-digit-true-1.jsonl")
        for obj, key, value, reason in (
            (rows[63], "answer", "6", "verdict"),
            (rows[4], "measurement", rows[2]["measurement"], "incorrect reply"),
            (rows[2]["measurement"]["Success"], "remaining_decode_us", 0, "timing split"),
            (rows[62]["forecast"]["completion_p95"], "nanos", 1, "forecast"),
            (rows[62]["forecast"], "failures", 0, "forecast"),
            (rows[62], "linear_us", 1, "forecast"),
        ):
            with self.subTest(key=key):
                original = obj[key]
                obj[key] = value
                try:
                    with self.assertRaisesRegex(ValueError, reason):
                        responsiveness.digit_completion(rows)
                finally:
                    obj[key] = original

    def test_archived_deadline_runs_match_the_documented_device_and_revision(self):
        for name, model in (("qwen", "qwen3-0.6b"), ("llama", "llama-3.2-3b-instruct")):
            with self.subTest(model=model):
                metrics = responsiveness.prompt_deadlines(records(f"{name}-lead-1.jsonl"))
                self.assertEqual(metrics["model"], model)
                self.assertEqual(metrics["device"], "Apple M4 Pro")
                self.assertEqual(metrics["native"], "8642541b255bfb5dc39cd351a178be09013a55d6")

    def test_deadline_replay_recomputes_both_windows_and_checks_actual_work(self):
        rows = records("qwen-lead-1.jsonl")
        result = responsiveness.prompt_deadlines(rows)
        self.assertEqual(result["base"]["samples"], 30)
        self.assertEqual(result["update"]["frozen_us"], 96083)
        self.assertEqual(result["veto_us"], [36011, 37950])
        last = rows[-1]
        for obj, key, value, reason in (
            (rows[0]["offload"], "device", " ", "provenance"),
            (rows[0]["expired"]["timing"], "started_us", 1, "late admission"),
            (rows[0]["interrupted"]["timing"], "cooperative_steps", 0, "interrupted"),
            (rows[61]["update"]["plan"], "p95_us", [1, 1], "forecast"),
            (rows[60]["base"]["plan"], "median_us", 10, "forecast"),
            (last["after_clear"]["plan"], "observations", 1, "forecast"),
            (last["update"]["plan"], "available_bytes", rows[0]["budget"], "plan inputs"),
            (last["update"]["plan"], "status", "Eligible", "deadline decision"),
            (last["veto"]["timing"], "cooperative_steps", 1, "veto ran work"),
            (last["update"], "restored", 288, "unsuccessful"),
            (last, "matches_cold", False, "deadline fallback"),
        ):
            with self.subTest(key=key):
                old = obj[key]
                obj[key] = value
                try:
                    with self.assertRaisesRegex(ValueError, reason):
                        responsiveness.prompt_deadlines(rows)
                finally:
                    obj[key] = old

    def test_growing_prompt_validates_both_workers_and_foreground(self):
        rows = records("llama-growing-1.jsonl")
        summary = responsiveness.growth_routes([rows])
        self.assertEqual(summary["trials"], 34)
        self.assertEqual(summary["results"]["extend"]["first_p95_us"], 96588)
        self.assertEqual(summary["results"]["extend"]["checkpoint_bytes"], 36704705 + 66067905)
        self.assertEqual(summary["paired_update_saving_us"], 416740)
        self.assertEqual(summary["update_wins"], 34)
        with self.assertRaisesRegex(ValueError, "duplicate growing"):
            responsiveness.growth_routes([rows, rows])
        with self.assertRaisesRegex(ValueError, "mixed growing"):
            responsiveness.growth_routes([rows, records("qwen-growing-1.jsonl")])
        samples = {s["route"]: s for s in rows[1]["growth_routes"]}
        update = samples["extend"]["workers"][1]
        for obj, key, value, reason in (
            (samples["extend"], "extended_tokens", 0, "accounting"),
            (samples["replace"], "unused", 0, "accounting"),
            (samples["early"], "reuse", "Cold", "accounting"),
            (samples["cold"], "correct", False, "correct natural stop"),
            (update, "restored", 0, "worker restore"),
            (update["result"], "tokens", 575, "publication"),
            (update["result"], "bytes", rows[1]["budget"], "overlapping"),
            (update["timing"], "cooperative_steps", 18, "preparation clock"),
            (update, "us", 10, "preparation clock"),
        ):
            with self.subTest(key=key):
                old = obj[key]
                obj[key] = value
                try:
                    with self.assertRaisesRegex(ValueError, reason):
                        responsiveness.growth_routes([rows])
                finally:
                    obj[key] = old

    def test_prepared_prompt_compares_fresh_shared_ready_and_withdrawn(self):
        rows = records("qwen-prompt-routes.jsonl")
        result = responsiveness.prompt_routes(rows)
        self.assertEqual(result["ready"]["skipped"], 704 * 20)
        self.assertEqual(result["ready"]["first_under_100ms"], 20)
        self.assertEqual(result["completion_wins"], 20)
        self.assertEqual(result["ready"]["total_under_100ms"], 14)
        self.assertEqual(result["ready"]["serial_total_median_us"], 386463)
        self.assertGreater(result["ready"]["total_p95_us"], result["ready"]["first_p95_us"])
        self.assertGreater(result["ready"]["after_first_median_us"], 0)
        self.assertEqual(result["withdrawn"]["unused"], 704 * 20)
        self.assertEqual(result["withdrawn"]["skipped"], 0)
        self.assertGreater(result["ready"]["serial_first_median_us"], result["ready"]["first_median_us"])
        for arm in rows[2]["prompt_routes"]:
            arm["outcome"] = "Length"
        with self.assertRaisesRegex(ValueError, "correct natural stop"):
            responsiveness.prompt_routes(rows)
        for arm in rows[2]["prompt_routes"]:
            arm["outcome"] = "Stop"
        trial = rows[2]
        samples = {s["route"]: s for s in trial["prompt_routes"]}
        ready = samples["ready"]
        withdrawn = samples["withdrawn"]
        for obj, key, value, reason in (
            (trial, "match", False, "different prompt replies"),
            (trial, "sha256", "wrong", "mixed prompt runs"),
            (trial, "limit", 8, "mixed prompt runs"),
            (ready, "correct", False, "correct natural stop"),
            (samples["shared"], "prepare", ready["prepare"], "ordinary preparation"),
            (samples["ordinary"], "route", "shared", "route order"),
            (ready["prepare"]["result"], "bytes", trial["budget"] + 1, "publication"),
            (ready["prepare"]["timing"], "cooperative_steps", 0, "preparation clock"),
            (ready, "reuse", "Cold", "use or withdrawal"),
            (withdrawn, "discarded", 0, "use or withdrawal"),
            (withdrawn, "unused", 0, "use or withdrawal"),
            (withdrawn, "offered", 1, "use or withdrawal"),
        ):
            with self.subTest(key=key):
                old = obj[key]
                obj[key] = value
                try:
                    with self.assertRaisesRegex(ValueError, reason):
                        responsiveness.prompt_routes(rows)
                finally:
                    obj[key] = old

    def test_first_text_requires_a_verified_pair_and_actual_batches(self):
        rows = records("llama-first-text.jsonl")
        metrics = responsiveness.first_text(rows)
        self.assertEqual(metrics["cold"]["optimized"]["steps_median"], 10)
        self.assertGreater(metrics["essay"]["control"]["visible_tps_median"], 0)
        row = rows[4]
        for obj, key, new, reason in (
            (row, "match", False, "different replies"),
            (row, "fast_first", False, "mixed runs"),
            (row["control"], "tokens", None, "different replies"),
            (row["optimized"]["prefill"], "first_text_requests", 0, "live advice"),
            (row["optimized"]["prefill"], "max_adaptive_tokens", 65, "batch size"),
        ):
            with self.subTest(key=key):
                original = obj[key]
                obj[key] = new
                with self.assertRaisesRegex(ValueError, reason):
                    responsiveness.first_text(rows)
                obj[key] = original
        for arm in ("control", "optimized"):
            row[arm]["tokens"] = None
        with self.assertRaisesRegex(ValueError, "missing usage"):
            responsiveness.first_text(rows)

    def test_cpu_cancellations_use_matched_offsets_on_both_models(self):
        misses = {"base": 0, "abort": 0}
        schedule = None
        for model in ("llama", "qwen"):
            for n, arm in enumerate(("base", "abort", "abort", "base"), start=1):
                rows = records(f"cpu/{arm}-{model}-{n}.jsonl")
                result = responsiveness.cancellation(rows, 30)
                arrivals = [(r["after"], r["offset_us"]) for r in rows]
                if schedule is None:
                    schedule = arrivals
                self.assertEqual(arrivals, schedule)
                for row in rows:
                    self.assertIn("layers: 0,", row["offload"])
                    self.assertEqual(row["policy"], "Responsive")
                    if row["trial"] and row["release_us"] >= 20000:
                        misses[arm] += 1
                if arm == "abort":
                    for phase in ("prefill", "decode"):
                        self.assertLess(result[phase]["release_p95_us"], 20000)
        self.assertEqual(misses, {"base": 25, "abort": 0})

    def test_cpu_polling_compares_complete_pairs_and_matching_predictions(self):
        for model in ("llama", "qwen"):
            rows = records(f"cpu/cost-{model}.jsonl")
            result = responsiveness.cpu_polling(rows)
            self.assertGreater(result["decode_us"]["ordinary"], 0)
            with self.assertRaisesRegex(ValueError, "30 pairs"):
                responsiveness.cpu_polling(rows[:-2])
            rows[2]["poll"] = rows[3]["poll"]
            with self.assertRaisesRegex(ValueError, "reordered"):
                responsiveness.cpu_polling(rows)
            rows[2]["poll"] = not rows[3]["poll"]
            rows[-1]["output"][0] += 1
            with self.assertRaisesRegex(ValueError, "greedy output"):
                responsiveness.cpu_polling(rows)

    def test_cpu_first_text_stops_require_live_measurements(self):
        for model in ("qwen", "llama"):
            rows = records(f"cpu-prefill/stop-{model}.jsonl")
            responsiveness.cancellation(rows, 30)
            row = rows[1]
            for obj, key, value in (
                (row, "offload", rows[0]["offload"].replace("29", "28")),
                (row["prefill"], "measured_on_cpu", False),
                (row["prefill"], "measured_steps", 0),
                (row["prefill"], "max_adaptive_tokens", 8),
            ):
                with self.subTest(model=model, key=key):
                    saved = obj[key]
                    obj[key] = value
                    with self.assertRaises(ValueError):
                        responsiveness.cancellation(rows, 30)
                    obj[key] = saved

    def test_interruptible_cancel_requires_bounded_observed_batches(self):
        rows = records("qwen-cancel-first-text.jsonl")
        for row in rows:
            row["policy"] = "Interruptible"
            stats = row["prefill"]
            stats.update(limited_requests=row["steps"], first_text_requests=0,
                         limited_steps=stats["adaptive_steps"], max_adaptive_tokens=4, max_limited_tokens=4)
        summary = responsiveness.cancellation(rows, 30)
        for phase, metrics in summary.items():
            releases = [r["release_us"] for r in rows if r["phase"] == phase and r["trial"]]
            self.assertEqual(metrics["release_max_us"], max(releases))
        rows[-1]["prefill"]["max_adaptive_tokens"] = 5
        with self.assertRaisesRegex(ValueError, "unbounded"):
            responsiveness.cancellation(rows, 30)

    def test_cancel_requires_policy_and_observed_metal_work(self):
        rows = records("qwen-cancel-first-text.jsonl")
        responsiveness.cancellation(rows, 30)
        rows[1]["policy"] = "Responsive"
        with self.assertRaisesRegex(ValueError, "mixed cancellation"):
            responsiveness.cancellation(rows, 30)
        rows[1]["policy"] = "FirstText"
        rows[1]["prefill"]["max_adaptive_tokens"] = 8
        with self.assertRaisesRegex(ValueError, "Metal first text batch"):
            responsiveness.cancellation(rows, 30)

    def test_two_controllers_require_fresh_contention_and_different_models(self):
        rows = records("llama-device-2.jsonl")
        result = responsiveness.fairness(rows)
        self.assertEqual(result["gpu_permit_p95_us"], 292688)
        self.assertEqual(result["peer_cancel_p95_us"], 20769)
        self.assertEqual(result["peer_min_steps"], 17)
        first, second = rows[:2]
        for obj, key, value, message in (
            (first["peer_model"], "sha256", first["sha256"], "peer model provenance"),
            (first["peer_model"], "offload", "Some(GpuOffload { layers: 0 })", "peer model provenance"),
            (second, "peer_model", first, "mixed device profiles"),
            (second["permit"], "contended_grants", first["permit"]["contended_grants"], "permit contention"),
            (second["permit"], "wait_us", first["permit"]["wait_us"], "permit contention"),
            (second["loaded"]["foreground"]["yields"], "gpu_permit_us", 0, "contention"),
            (second["loaded"]["peers"][0]["final"]["yields"], "gpu_permit_us", 0, "peer cancellation"),
            (second["loaded"]["peers"][0], "fg_steps_at_observation", 0, "overlap"),
        ):
            with self.subTest(key=key):
                original = obj[key]
                obj[key] = value
                try:
                    with self.assertRaisesRegex(ValueError, message):
                        responsiveness.fairness(rows)
                finally:
                    obj[key] = original

    def test_peer_cancellation_keeps_submission_and_release_separate(self):
        rows = records("llama-device-2.jsonl")
        result = responsiveness.fairness(rows)
        self.assertEqual(result["peer_steps_after_terminal_sample"], 15)
        self.assertEqual(result["peer_cancel_at_least_20ms"], 4)
        self.assertNotIn("cancel_call_p95_us", result)
        for i, row in enumerate(rows):
            row["loaded"]["cancel_call_us"] = 1000 if not i else i
        self.assertEqual(responsiveness.fairness(rows)["cancel_call_p95_us"], 19)
        rows[1]["loaded"]["cancel_call_us"] = -1
        with self.assertRaisesRegex(ValueError, "cancel call"):
            responsiveness.fairness(rows)
        del rows[1]["loaded"]["cancel_call_us"]
        with self.assertRaisesRegex(ValueError, "cancel call"):
            responsiveness.fairness(rows)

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

    def test_cancel_call_ends_before_finish_and_excludes_both_warmups(self):
        rows = records("qwen-cancel-2.jsonl")
        for row in rows:
            row["cancel_call_us"] = 100 if not row["trial"] else row["trial"]
        result = responsiveness.cancellation(rows, 30)
        for phase in ("prefill", "decode"):
            self.assertEqual(result[phase]["cancel_call_p95_us"], 29)
        rows[-1]["cancel_call_us"] = rows[-1]["terminal_us"] + 1
        with self.assertRaisesRegex(ValueError, "cancel call"):
            responsiveness.cancellation(rows, 30)
        del rows[-1]["cancel_call_us"]
        with self.assertRaisesRegex(ValueError, "cancel call"):
            responsiveness.cancellation(rows, 30)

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

    def test_pinned_history_checks_layout_work_and_task_completion(self):
        rows = records("qwen-history-auto.jsonl")
        summary = responsiveness.history(rows, 20)
        self.assertEqual(summary["retained"]["correct"], 20)
        self.assertEqual(summary["retained"]["under_100ms"], 20)
        self.assertEqual(summary["rebuilt"]["under_100ms"], 0)
        for record, key, bad, expected in (
            (rows[3]["profile"], "attention", "unknown", "attention"),
            (rows[7]["profile"], "model", "different", "mixed"),
            (rows[5]["prefill"], "max_adaptive_tokens", 17, "retained work"),
            (rows[5], "caller_release_us", 1, "clock"),
            (rows[5]["decode"], "first_us", 0, "backend pull"),
            (rows[5]["decode"], "total_us", 10**12, "backend pull"),
            (rows[5], "correct", None, "answer"),
            (rows[5]["controller"], "slot_released_us", None, "clock"),
        ):
            with self.subTest(field=key):
                original = record[key]
                record[key] = bad
                try:
                    with self.assertRaisesRegex(ValueError, expected):
                        responsiveness.history(rows, 20)
                finally:
                    record[key] = original
        rows[5]["correct"] = False
        self.assertEqual(responsiveness.history(rows, 20)["retained"]["correct"], 19)

    def test_first_sample_replay_checks_complete_intervals_and_subtracts_per_turn(self):
        rows = records("llama-sample-1.jsonl")
        summary = responsiveness.history(rows, 34)["retained"]
        self.assertEqual(summary["p95_us"], 111339)
        self.assertEqual(summary["sample_p95_us"], 95955)
        self.assertEqual(summary["advance_p95_us"], 4208)
        self.assertEqual(summary["modeled_without_advance_p95_us"], 109469)
        self.assertEqual(summary["correct"], 34)
        first = rows[5]["decode"]["first_sample"]
        for record, key, bad in [
            (rows[5]["decode"], "first_sample", None),
            (first, "sample_us", -1),
            (first, "advance_us", True),
            (first, "advance_us", rows[5]["decode"]["first_us"]),
            (rows[5]["report"], "completion_tokens", 2),
            (rows[5]["decode"], "pulls", 3),
        ]:
            with self.subTest(field=key):
                original = record[key]
                record[key] = bad
                try:
                    with self.assertRaisesRegex(ValueError, "first sample"):
                        responsiveness.history(rows, 34)
                finally:
                    record[key] = original

    def test_first_sample_series_rejects_repeated_measurements_and_old_probes(self):
        directory = Path(__file__).parent / "results" / "embedded" / "latency"
        launch = directory / "llama-sample-1.jsonl"
        old = directory / "llama-history-auto.jsonl"
        with self.assertRaisesRegex(ValueError, "three warm probe launches"):
            responsiveness.history_series([launch])
        with self.assertRaisesRegex(ValueError, "duplicated measured group"):
            responsiveness.history_series([launch, launch, launch])
        with self.assertRaisesRegex(ValueError, "missing first sample"):
            responsiveness.history_series([old, launch, launch])
        with self.assertRaisesRegex(ValueError, "mixed profiles"):
            responsiveness.history_series([launch, directory / "qwen-sample-1.jsonl", launch])

    def test_series_pools_turns_and_excludes_every_warmup(self):
        directory = Path(__file__).parent / "results" / "embedded" / "latency"
        paths = [directory / f"llama-sample-{i}.jsonl" for i in (1, 2, 3)]
        report = responsiveness.history_series(paths)
        self.assertEqual(report["groups"], 102)
        pooled = report["pooled"]["retained"]
        self.assertEqual(pooled["correct"], 102)
        self.assertEqual(pooled["under_100ms"], 87)
        self.assertEqual(pooled["p95_us"], 104778)
        self.assertEqual(pooled["modeled_without_advance_p95_us"], 102443)
        self.assertEqual(pooled["modeled_without_advance_under_100ms"], 94)
        self.assertEqual([row["metrics"]["retained"]["p95_us"] for row in report["launches"]],
                         [111339, 110089, 97712])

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
