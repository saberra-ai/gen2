import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

import decode


class DecodeTests(unittest.TestCase):
    def test_archives_match_the_pinned_models(self):
        here = Path(__file__).parent
        pins = json.loads((here / "fixtures/embedded/models.json").read_text())
        for file, model in (("llama", "llama-3.2-3b-instruct"), ("qwen", "qwen3-0.6b")):
            source = here / f"results/embedded/decode/{file}-history.jsonl"
            rows = [json.loads(line) for line in source.read_text().splitlines()]
            self.assertEqual(rows[0]["target"], pins[model]["sha256"])
            self.assertIn('backend: Some("MTL")', rows[0]["control"]["offload"])
            for arms in decode.summarize(rows).values():
                self.assertEqual(arms["candidate"]["turns_with_waits"], 0)

    def test_history_requires_equivalent_real_work(self):
        source = Path(__file__).parent / "results/embedded/decode/qwen-history.jsonl"
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        metrics = decode.summarize(rows)
        self.assertEqual(metrics[64]["candidate"]["trials"], 18)
        self.assertNotIn("pulls", metrics[64]["control"])
        self.assertEqual(metrics[64]["candidate"]["pulls"]["median"], 65)
        # First text can beat 100 ms while delivery alone exceeds it.
        self.assertLess(metrics[64]["candidate"]["first_ms"]["high"], 100)
        self.assertGreater(metrics[64]["candidate"]["delivery_span_ms"]["low"], 100)
        self.assertAlmostEqual(metrics[64]["candidate"]["delivery_span_ms"]["median"],
                               259.54, places=2)
        arm = rows[1]["candidate"]
        sample = arm["trials"][-1]
        for obj, key, value, message in (
            (rows[0], "order", ["candidate", "control"], "launch order"),
            (rows[1], "target", "0" * 64, "weights"),
            (arm, "revision", "stale", "incompatible launch"),
            (arm, "observed", False, "incompatible launch"),
            (sample, "sha256", "0" * 64, "different greedy"),
            (sample, "events", 2, "invalid clock"),
            (sample, "decode_tps", 1, "throughput"),
            (sample, "kv_reuse", "Warm", "unexpected completion"),
            (sample["decode"], "total_us", 0, "pull clock"),
            (sample["timings"], "draft_n", 8, "unexpected speculation"),
        ):
            with self.subTest(key=key):
                old = obj[key]
                obj[key] = value
                try:
                    with self.assertRaisesRegex(ValueError, message):
                        decode.summarize(rows)
                finally:
                    obj[key] = old

    def test_native_archives_match_the_pins_and_delivery_clocks(self):
        here = Path(__file__).parent
        pins = json.loads((here / "fixtures/embedded/models.json").read_text())
        for file, name in (("qwen-native-repeat", "qwen3-0.6b"), ("llama-native", "llama-3.2-3b-instruct")):
            path = here / f"results/embedded/decode/{file}.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(rows[0]["target"], pins[name]["sha256"])
            for arms in decode.summarize(rows).values():
                observed = arms["candidate"]
                self.assertEqual(observed["trials"], 18)
                self.assertLessEqual(observed["sampling_percent_of_wall"]["median"],
                                     observed["sampling_percent_of_pulls"]["median"])
                self.assertNotIn("native_ms", arms["control"])

    def test_identical_prompt_can_reproduce_both_greedy_digests(self):
        root = Path(__file__).parent / "results/embedded/decode"
        rows = [json.loads(line) for line in (root / "qwen-partitions.jsonl").read_text().splitlines()]
        expected = {(8, 16, 24), (48,)}
        for a in range(8, 17):
            for b in range(8, 2*a + 1):
                if 0 < 40-a-b <= 2*b:
                    expected.add((8, a, b, 40-a-b))
        self.assertEqual(len(rows), 2 * len(expected))
        self.assertEqual(rows[:len(expected)], rows[len(expected):][::-1])
        self.assertEqual({tuple(row["batches"]) for row in rows}, expected)
        self.assertEqual(len({row["prompt"] for row in rows}), 1)
        self.assertTrue(all(row["tokens"] == 64 for row in rows))
        digests = {tuple(row["batches"]): row["sha256"] for row in rows}
        failed = (root / "qwen-native-mismatch.jsonl").read_text().splitlines()
        run = next(r for r in map(json.loads, failed) if r["pair"] == 4 and r["length"] == 64)
        self.assertEqual(digests[8, 16, 24], run["control"]["trials"][-1]["sha256"])
        self.assertEqual(digests[8, 16, 18, 6], run["candidate"]["trials"][-1]["sha256"])
        self.assertNotEqual(digests[8, 16, 24], digests[8, 16, 18, 6])

    def test_decode_checks_the_actual_prompt_split(self):
        path = Path(__file__).parent / "results/embedded/decode/qwen-native-repeat.jsonl"
        sample = json.loads(path.read_text().splitlines()[0])["candidate"]["trials"][-1]
        self.assertEqual(sample["prompt_tokens"], 48)
        native = sample["native"] | {"prefill": dict(calls=3, total_us=24, max_us=8)}
        def check(sizes):
            stats = dict(steps=3, adaptive_steps=3, max_adaptive_tokens=24, batch_tokens=sizes)
            decode.check_step(sample | dict(prefill=stats, native=native), 16, True, False)
        check([8, 16, 24])
        for sizes in ([8, 16], [8, 16, 25], [0, 24, 24], [8, 16, 23]):
            with self.assertRaisesRegex(ValueError, "prompt batch sizes"):
                check(sizes)

    def test_native_replay_rejects_the_mismatched_qwen_reply(self):
        root = Path(__file__).parent / "results/embedded/decode"
        rows = [json.loads(line) for line in (root / "qwen-native-mismatch.jsonl").read_text().splitlines()]
        with self.assertRaisesRegex(ValueError, "different greedy replies or prompts for pair 4, 64 tokens, trial 2"):
            decode.summarize(rows)

    def test_native_timing_requires_complete_consistent_coverage(self):
        source = Path(__file__).parent / "results/embedded/decode/qwen-history.jsonl"
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        for row in rows:
            for sample in row["candidate"]["trials"]:
                n = row["length"]
                sample["native"] = {
                    phase: dict(calls=n, total_us=n * 10, max_us=10)
                    for phase in ("tokenization", "prefill", "sampling", "decode")
                }
        result = decode.summarize(rows)
        self.assertEqual(result[64]["candidate"]["native_ms"]["sampling"]["median"], 0.64)
        self.assertNotIn("native_ms", result[64]["control"])
        sample = rows[0]["candidate"]["trials"][2]
        phases = sample.pop("native")
        with self.assertRaisesRegex(ValueError, "coverage"):
            decode.summarize(rows)
        sample["native"] = phases
        for change, message in (
            (dict(calls=20), "ordinary native activity"),
            (dict(max_us=0), "native clock"),
            (dict(calls=True), "native clock"),
            (dict(total_us=10**7, max_us=10**7), "exceed pull time"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                altered = phases | {"sampling": phases["sampling"] | change}
                decode.check_step(sample | {"native": altered}, 16, True, False)
        counted = phases | {"prefill": phases["prefill"] | {"submitted_tokens": sample["prompt_tokens"]},
                            "decode": phases["decode"] | {"submitted_tokens": 16}}
        decode.check_step(sample | {"native": counted}, 16, True, False)
        for phase, value in (("sampling", 16), ("decode", 15), ("prefill", True),
                             ("prefill", sample["prompt_tokens"] - 1)):
            altered = counted | {phase: counted[phase] | {"submitted_tokens": value}}
            with self.assertRaisesRegex(ValueError, "submitted token"):
                decode.check_step(sample | {"native": altered}, 16, True, False)
        skipped = phases | {"decode": dict(calls=15, total_us=150, max_us=10)}
        decode.check_step(sample | {"one_shot": True, "native": skipped}, 16, True, False)
        for changes in ({"one_shot": True}, {"native": skipped}, {"one_shot": 1}):
            with self.assertRaisesRegex(ValueError, "ordinary native activity|one-shot"):
                decode.check_step(sample | changes, 16, True, False)
        del phases["prefill"]
        with self.assertRaisesRegex(ValueError, "missing native phase"):
            decode.check_step(sample, 16, True, False)
        control = rows[0]["control"]["trials"][2]
        with self.assertRaisesRegex(ValueError, "unexpected history"):
            decode.check_step(control | {"native": phases}, 16, False, False)

    def test_binary_comparison_runs_both_unobserved_and_pins_each_executable(self):
        source = Path(__file__).parent / "results/embedded/decode/qwen-history.jsonl"
        archive = [json.loads(line) for line in source.read_text().splitlines()]
        with TemporaryDirectory() as directory:
            output, control, candidate = [Path(directory) / name for name in ("rows", "a", "b")]
            control.write_bytes(b"control")
            candidate.write_bytes(b"candidate")
            with self.assertRaisesRegex(ValueError, "identical binaries"):
                decode.run(output, candidate, source, None, candidate)
            with self.assertRaisesRegex(ValueError, "cannot combine"):
                decode.run(output, candidate, source, source, control)
            replies = [row["control"] for row in archive for _ in row["order"]]
            with patch.object(decode, "launch", side_effect=replies) as launch, patch("builtins.print"):
                decode.run(output, candidate, source, None, control)
            executables = {"control": control, "candidate": candidate}
            self.assertEqual(launch.call_args_list, [
                call(executables[side], source, None, row["length"], False)
                for row in archive for side in row["order"]
            ])
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            for row in rows:
                self.assertEqual(row["binary"], decode.digest(candidate))
                self.assertEqual(row["control_binary"], decode.digest(control))
                self.assertEqual(row["target"], decode.digest(source))
        self.assertNotIn("pulls", decode.summarize(rows)[64]["candidate"])
        for index, changes in (
            (0, {"control_binary": None}),
            (0, {"control_binary": "x" * 64}),
            (0, {"control_binary": rows[0]["binary"]}),
            (0, {"draft": "a" * 64}),
            (1, {"control_binary": "b" * 64}),
            (1, {"binary": "c" * 64}),
            (1, {"candidate": archive[1]["candidate"]}),
        ):
            with self.subTest(index=index, keys=list(changes)), self.assertRaises(ValueError):
                edited = rows.copy()
                edited[index] = rows[index] | changes
                decode.summarize(edited)
        del rows[1]["control_binary"]
        with self.assertRaisesRegex(ValueError, "metadata"):
            decode.summarize(rows)
        for row in rows:
            row.pop("control_binary", None)
        with self.assertRaisesRegex(ValueError, "incompatible launch"):
            decode.summarize(rows)

    def test_tail_run_and_replay_require_the_full_64_token_schedule(self):
        source = Path(__file__).parent / "results/embedded/decode/qwen-history.jsonl"
        archive = [json.loads(line) for line in source.read_text().splitlines()]
        with self.assertRaisesRegex(ValueError, "incomplete matrix"):
            decode.summarize(archive, tail=True)
        replies = []
        for row in archive:
            if row["length"] == 64:
                for side in row["order"]:
                    arm = row[side]
                    trials = arm["trials"]
                    trials.extend(dict(trials[2], trial=i) for i in range(3, 10))
                    replies.append(arm)
        with TemporaryDirectory() as directory:
            output = Path(directory) / "tail.jsonl"
            with patch.object(decode, "launch", side_effect=replies) as launch, patch("builtins.print"):
                decode.run(output, source, source, None, tail=True)
            self.assertEqual(launch.call_args_list, [
                call(source, source, None, 64, observed, scored_trials=10)
                for observed in [False, True, True, False] * 3
            ])
            rows = [json.loads(line) for line in output.read_text().splitlines()]
        metrics = decode.summarize(rows, tail=True)
        self.assertEqual(set(metrics), {64})
        for side in ("control", "candidate"):
            self.assertEqual(metrics[64][side]["trials"], 60)
        with self.assertRaisesRegex(ValueError, "incomplete matrix"):
            decode.summarize(rows)
        with self.assertRaisesRegex(ValueError, "launch order"):
            decode.summarize([rows[0] | {"length": 16}, *rows[1:]], tail=True)
        rows[-1]["candidate"]["trials"].pop()
        with self.assertRaisesRegex(ValueError, "missing trial"):
            decode.summarize(rows, tail=True)

    def test_draft_checks_capped_work_and_nested_time(self):
        source = Path(__file__).parent / "results/embedded/decode/qwen-history.jsonl"
        step = json.loads(source.read_text().splitlines()[0])["candidate"]["trials"][2]
        step["timings"] = dict(draft_n=15, draft_n_accepted=9)
        draft = dict(blocks=3, proposed=15, verified=12, accepted=9,
                     proposal_us=400, verification_us=600, max_block_us=450)
        step["decode"]["draft"] = draft
        decode.check_step(step, 16, True, True)
        draft["verified"] = 8
        with self.assertRaisesRegex(ValueError, "draft activity"):
            decode.check_step(step, 16, True, True)
        draft["verified"] = 12
        draft["verification_us"] = step["decode"]["total_us"]
        with self.assertRaisesRegex(ValueError, "block clock"):
            decode.check_step(step, 16, True, True)
