import asyncio
import hashlib
import json
import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, aclosing
from pathlib import Path
from unittest.mock import Mock, patch

from gen2 import Conversation, Gen2, Gen2Error
from gen2.qualification import reviewed_catalog


MODEL = os.environ.get("PIO_TEST_MODEL")
SECOND = os.environ.get("PIO_TEST_SECOND_MODEL")


class TurnOptionsTests(unittest.TestCase):
    def test_wait_runs_off_loop_and_only_poll_consumes(self):
        native = Mock()
        native.gen2_v1_close.return_value.code = 0
        caller = threading.get_ident()
        statuses = iter([1, 0, -2])

        def wait(handle, timeout):
            self.assertNotEqual(threading.get_ident(), caller)
            self.assertEqual(handle, 7)
            self.assertGreater(timeout, 0)
            return Mock(code=next(statuses))

        native.gen2_v1_wait.side_effect = wait

        async def run(chat):
            chat.poll = Mock(side_effect=[None, None, {"text": "Hi"}, {"text": "!"}, None])
            chat._start = Mock(return_value=1)
            chat.cancel = Mock(return_value=False)
            stream = chat.stream("hello")
            self.assertEqual(await anext(stream), "Hi")
            self.assertEqual(await anext(stream), "!")
            with self.assertRaises(Gen2Error) as error:
                await anext(stream)
            self.assertEqual(error.exception.code, -2)

        with Conversation(native, 7) as chat:
            asyncio.run(run(chat))

    def test_occupied_executor_does_not_block_stream_or_cancellation(self):
        async def run(chat):
            loop = asyncio.get_running_loop()
            loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
            release = threading.Event()
            busy = loop.run_in_executor(None, release.wait, 5)
            try:
                chat._start = Mock(return_value=0)
                chat.cancel = Mock(return_value=True)
                for handed, interval in ((0, 0.005), (1, 0.001)):
                    chat._start.return_value = handed
                    chat.poll = Mock(side_effect=[None, {"text": "Hi"}, None, {"finish": "stop"}])
                    stream = chat.stream("hello")
                    with patch("asyncio.wait", wraps=asyncio.wait) as readiness:
                        self.assertEqual(await asyncio.wait_for(anext(stream), 1), "Hi")
                        self.assertEqual(readiness.await_args.kwargs["timeout"], interval)
                    await asyncio.wait_for(stream.aclose(), 1)
                self.assertFalse(busy.done())
                chat.poll = Mock(side_effect=[None, None, {"finish": "cancelled"}])
                task = asyncio.create_task(anext(chat.stream("hello")))
                await asyncio.sleep(0)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 1)
                self.assertEqual(chat.cancel.call_count, 3)
                self.assertFalse(busy.done())
            finally:
                release.set()
                await busy

        native = Mock()
        native.gen2_v1_close.return_value.code = 0
        with Conversation(native, 7) as chat:
            asyncio.run(run(chat))
            native.gen2_v1_wait.assert_not_called()

    def test_negotiated_flags_override_exported_symbols(self):
        native = Mock()
        native.gen2_abi_version.return_value = 1
        native.gen2_v1_features.return_value = 1 << 60
        native.gen2_v1_schema_version.return_value = 2
        with patch("gen2.c.CDLL", return_value=native):
            with self.assertRaisesRegex(RuntimeError, "schema"):
                Gen2(__file__)
            native.gen2_v1_schema_version.return_value = 1
            native.gen2_v1_open.return_value = Mock(code=0, value=42)
            native.gen2_v1_close.return_value.code = 0
            with Gen2(__file__).open("test") as chat:
                with self.assertRaises(NotImplementedError):
                    chat.start("test", greedy=True)
                with self.assertRaises(NotImplementedError):
                    chat.invocation()
                with self.assertRaises(NotImplementedError):
                    chat.cancel(42)
                native.gen2_v1_cancel.assert_not_called()

    def test_schema_and_terminal_status_checks(self):
        native = Mock()
        native.gen2_v1_close.return_value.code = 0

        def output(code, record):
            raw = json.dumps(record).encode()

            def read(handle, buf, size):
                if not size:
                    return Mock(code=4, value=len(raw) + 1)
                buf.value = raw
                return Mock(code=code, value=len(raw) + 1)

            return read

        with Conversation(native, 7) as chat:
            for version in (None, True, 2):
                native.gen2_v1_explain.side_effect = output(0, {"version": version})
                with self.assertRaises(Gen2Error):
                    chat.load()
                native.gen2_v1_load.assert_not_called()
            native.gen2_v1_explain.side_effect = output(0, {"version": 1, "future": 42})
            self.assertEqual(chat.explain()["future"], 42)
            for code, event in ((2, {"finish": "stop"}), (3, {"text": "unexpected"}),
                                (3, {"finish": "new"}), (7, {"finish": "stop"})):
                native.gen2_v1_poll.side_effect = output(code, event)
                with self.assertRaises(Gen2Error):
                    chat.poll()

    def test_invalid_options(self):
        native = Mock()
        native.gen2_v1_close.return_value.code = 0
        with Conversation(native, 7) as chat:
            with self.assertRaises(ValueError):
                chat.start("draft", greedy=1)
            with self.assertRaises(ValueError):
                chat.start("draft", lookup_block_us=1)
            for bad in (0, -1, 1.5, True, "1", 2**32):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    chat.start("draft", greedy=True, lookup_block_us=bad)
            native.gen2_v1_start.assert_not_called()
            native.gen2_v1_start_greedy.assert_not_called()

    def test_older_library_only_accepts_default_turns(self):
        native = Mock(spec=["gen2_v1_start", "gen2_v1_close"])
        native.gen2_v1_start.return_value.code = 0
        native.gen2_v1_close.return_value.code = 0
        with Conversation(native, 7) as chat:
            chat.start("draft")
            with self.assertRaises(NotImplementedError):
                chat.new_session()
            for budget in (None, 16_000):
                with self.assertRaises(NotImplementedError):
                    chat.start("draft", greedy=True, lookup_block_us=budget)
            native.gen2_v1_start.assert_called_once_with(7, b"draft", 128)

    def test_lookup_rejection_does_not_retry(self):
        native = Mock()
        native.gen2_v1_close.return_value.code = 0
        with Conversation(native, 7) as chat:
            native.gen2_v1_start_greedy.return_value.code = -1
            with self.assertRaises(Gen2Error) as exc:
                chat.start("edit", 32, greedy=True, lookup_block_us=2**32 - 1)
            self.assertEqual(exc.exception.code, -1)
            native.gen2_v1_start_greedy.assert_called_once_with(7, b"edit", 32, 2**32 - 1)
            native.gen2_v1_start.assert_not_called()
            native.gen2_v1_start_greedy.return_value.code = 0
            chat.start("reply", greedy=True)
            native.gen2_v1_start_greedy.assert_called_with(7, b"reply", 128, 0)


class CatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ai = Gen2(os.environ["GEN2_LIBRARY"])

    def test_early_checks_end_after_the_first_event(self):
        with self.ai.open("missing") as chat:
            async def collect():
                return [text async for text in chat.stream("draft")]

            for handed, expected in ((0, [5] * 5), (1, [1, 1, 1, 5, 5])):
                events = [None] * 4 + [{"text": "OK"}, None, {"finish": "stop"}]
                with (patch.object(chat, "_wait", None),
                      patch.object(chat, "_start", return_value=handed),
                      patch.object(chat, "poll", side_effect=events),
                      patch("asyncio.sleep") as sleep):
                    self.assertEqual(asyncio.run(collect()), ["OK"])
                    self.assertEqual([call.args[0] * 1000 for call in sleep.await_args_list], expected)

    def test_invalid_input_never_wraps_or_truncates(self):
        for bad in ("x\0y", "", {"models": []}, {"models": [], "unknown": 1}):
            with self.assertRaises((Gen2Error, ValueError)):
                self.ai.open(bad)
        with self.ai.open("missing") as chat:
            for signals in ({"thermal": 2**32}, {"memory": -1}, {"paused": 2}):
                with self.assertRaises(ValueError):
                    chat.signals(**signals)
        for key, value in (("budget_mb", 2**64), ("context", 2**32), ("budget_mb", -1)):
            with self.assertRaises(ValueError):
                self.ai.open("x", **{key: value})

    def test_catalog_prefill_requires_a_known_string(self):
        for policy in (None, True, 1, [], {"first_text": None}, "FirstText", "fast"):
            with self.subTest(policy=policy), self.assertRaises(Gen2Error) as exc:
                self.ai.open({"models": [{"id": "a", "path": "missing"}], "prefill_policy": policy})
            self.assertEqual(exc.exception.code, -1)

    @unittest.skipUnless(MODEL, "requires a local GGUF")
    def test_cancel_during_wait_then_reuse(self):
        async def run(chat):
            wait = chat._wait
            if wait is None:
                self.skipTest("v1 library lacks event wait")
            loop = asyncio.get_running_loop()
            waiting = asyncio.Event()
            release = threading.Event()
            returned = threading.Event()

            def hold_result(handle, timeout):
                result = wait(handle, timeout)
                loop.call_soon_threadsafe(waiting.set)
                release.wait(5)
                returned.set()
                return result

            with patch.object(chat, "_wait", hold_result):
                work = asyncio.create_task(anext(chat.stream("Count to 1000", 512)))
                try:
                    await asyncio.wait_for(waiting.wait(), 5)
                    work.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await asyncio.wait_for(work, 5)
                    self.assertEqual(chat.report()["outcome"], "Cancelled")
                    self.assertFalse(returned.is_set())
                finally:
                    release.set()
            self.assertTrue([text async for text in chat.stream("Say hello", 16)])

        with self.ai.open(MODEL) as chat:
            chat.load()
            asyncio.run(run(chat))

    @unittest.skipUnless(MODEL, "requires a local GGUF")
    def test_planner_controls_prefill_across_independent_sessions(self):
        for fields, expected in (({}, "Responsive"), ({"prefill_policy": "first_text"}, "FirstText"),
                                 ({"prefill_policy": "interruptible"}, "Interruptible"),
                                 ({"prefill_policy": "graph_checkpoints"}, "GraphCheckpoints")):
            catalog = {"models": [{"id": "local", "path": MODEL}], **fields}
            with self.subTest(policy=expected), self.ai.open(catalog) as root:
                root.load()
                for saving in (False, True):
                    root.signals(power_saving=saving)
                    with root.new_session() as chat:
                        chat.start("Name a city near a mountain.", 4, greedy=True)
                        self.assertTrue(drain(chat))
                        plan = chat.explain_analyze()["schedule"]
                        active = expected
                        if saving and expected in ("FirstText", "GraphCheckpoints"):
                            active = "Responsive"
                        if expected == "GraphCheckpoints" and plan.get("prefill_fallback") == "Unsupported":
                            active = "Responsive"
                        self.assertEqual(plan["prefill_policy"], active)
                        if active == "Interruptible":
                            self.assertLessEqual(plan["adaptive_prefill_limit"], 4)

    def test_invalid_context_scores_reject_the_catalog(self):
        row = {"context": 2048, "score": 90}
        model = {"id": "a", "path": "/private/a.gguf"}
        for rows in (None, [], row, [[2048, 90]], [row, dict(row, score=70)],
                     [dict(row, context=n) for n in range(1, 18)],
                     [{"context": 2048}], [{"score": 90}], [dict(row, private=True)],
                     [dict(row, context=0)], [dict(row, context=2**32)],
                     [dict(row, score=101)], [dict(row, score=80.5)]):
            with self.subTest(rows=rows):
                with self.assertRaises(Gen2Error) as exc:
                    self.ai.open({"models": [dict(model, quality_by_context=rows)]})
                self.assertEqual(exc.exception.code, -1)
                self.assertNotIn("private", str(exc.exception))
        for score in (None, 90):
            with self.assertRaises(Gen2Error) as exc:
                self.ai.open({"models": [dict(model, quality=score, quality_by_context=[row])]})
            self.assertEqual(exc.exception.code, -1)

    def test_workloads_reject_ambiguous_or_malformed_approvals(self):
        key = "45d1d352-623c-46ab-a26d-adae50e5701c"
        model = dict(id="a", path="/private/a.gguf", quality=100)
        row = dict(workload_id=key, quality_by_context=[dict(context=2048, score=92)])

        def reject(**changes):
            with self.assertRaises(Gen2Error) as exc:
                self.ai.open(dict({"models": [model]}, **changes))
            self.assertEqual(exc.exception.code, -1)

        for bad in (None, 42, "", "0" * 32, key + " "):
            reject(workload_id=bad)
            reject(models=[dict(model, workloads=[dict(row, workload_id=bad)])])
        for bad in (None, [], [row, dict(row, workload_id=key.upper())], [dict(row, extra=True)],
                    [dict(row, quality_by_context=[])], [dict(row, cold_costs=None)],
                    [list(row.values())], [dict(row, workload_id=f"{i:032x}") for i in range(1, 34)]):
            reject(models=[dict(model, workloads=bad)])

    @unittest.skipUnless(MODEL, "requires a local model")
    def test_workload_is_preserved_through_execution(self):
        key = "45d1d352-623c-46ab-a26d-adae50e5701c"
        other = "87bf35dc-3988-44d6-ae90-e6bf4668fe4c"
        with open(MODEL, "rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        entry = dict(id="local", path=MODEL, sha256=digest, quality=100,
                     cold_costs=dict(first_visible_us=1, per_token_us=1),
                     workloads=[
                         dict(workload_id=key, quality_by_context=[dict(context=2048, score=92)],
                              cold_costs=dict(first_visible_us=12000, per_token_us=2000)),
                         dict(workload_id=other, quality_by_context=[dict(context=2048, score=40)])])
        catalog = dict(workload_id=key, models=[entry], completion_target_ms=100,
                       expected_output_tokens=2, min_quality=80, gpu_layers=0)
        with self.ai.open(catalog) as chat:
            plan = chat.explain()
            self.assertEqual(plan["selected"], "local")
            self.assertEqual(plan["requirements"]["task"], {"Workload": key})
            self.assertEqual(plan["candidates"][0]["quality"], 92)
            self.assertEqual(plan["completion"]["estimates"]["local"]["Linear"]["nanos"], 14_000_000)
            chat.load()
            chat.start("Say hello.", 16, greedy=True)
            self.assertTrue(drain(chat))
            trace = chat.explain_analyze()["load"]
            self.assertEqual(trace["attempts"], chat.load_report()["attempts"])
            self.assertEqual(trace["attempts"][0]["explanation"]["requirements"]["task"], {"Workload": key})
        with self.ai.open(dict(catalog, workload_id=other)) as chat:
            plan = chat.explain()
            self.assertIsNone(plan["selected"])
            self.assertIsNone(plan["candidates"][0]["costs"])
            self.assertEqual(plan["candidates"][0]["reasons"], ["BelowQualityFloor"])

    def test_costs_in_a_window_are_strict_and_exclude_whole_task_costs(self):
        key = "45d1d352-623c-46ab-a26d-adae50e5701c"
        model = dict(id="a", path="/missing")
        cost = dict(first_visible_us=12_000, per_token_us=500)
        row = dict(context=2048, score=95, cold_costs=cost)
        for bad in (None, [1, 2], dict(cost, per_token_us=True), dict(cost, extra=3), cost):
            fields = dict(quality_by_context=[dict(row, cold_costs=bad)])
            if bad == cost:
                fields["cold_costs"] = cost
            for entry in (dict(model, **fields), dict(model, workloads=[dict(workload_id=key, **fields)])):
                with self.subTest(entry=entry), self.assertRaises(Gen2Error) as exc:
                    self.ai.open(dict(models=[entry]))
                self.assertEqual(exc.exception.code, -1)

    @unittest.skipUnless(MODEL, "requires a local GGUF")
    def test_workload_window_cost_survives_load_and_is_unknown_for_other_windows(self):
        key = "45d1d352-623c-46ab-a26d-adae50e5701c"
        with open(MODEL, "rb") as weights:
            digest = hashlib.file_digest(weights, "sha256").hexdigest()
        costs = dict(first_visible_us=12_000, per_token_us=500, energy_microjoules=53)
        approval = dict(workload_id=key, quality_by_context=[
            dict(context=2048, score=95, cold_costs=costs), dict(context=4096, score=96)])
        model = dict(id="a", path=MODEL, sha256=digest, workloads=[approval],
                     cold_costs=dict(first_visible_us=1, per_token_us=1))
        catalog = dict(models=[model], workload_id=key, min_quality=90, gpu_layers=0,
                       expected_output_tokens=5, first_visible_target_ms=20, completion_target_ms=50)
        for window, estimate in ((2048, {"Linear": {"secs": 0, "nanos": 14_000_000}}),
                                 (4096, "Unknown")):
            with self.subTest(window=window), self.ai.open(catalog, context=window) as chat:
                plan = chat.explain()
                self.assertEqual(plan["completion"]["estimates"]["a"], estimate)
                cost = plan["candidates"][0]["costs"]
                if window == 2048:
                    self.assertEqual(cost["energy_microjoules"], 53)
                else:
                    self.assertIsNone(cost)
                chat.load()
                chat.start("Say hello", 8, greedy=True)
                self.assertTrue(drain(chat))
                trace = chat.explain_analyze()["load"]
                completion = plan.pop("completion")
                self.assertEqual(trace["attempts"][0]["explanation"], plan)
                self.assertEqual(trace["commits"][0]["completion"], completion)
                frozen = reviewed_catalog(key, MODEL, cases=["stream"],
                                          checks=[(trace, {"stream": True})])
                approved, = frozen["models"][0]["workloads"][0]["quality_by_context"]
                self.assertEqual(approved, next(r for r in approval["quality_by_context"]
                                                if r["context"] == window))
            with self.ai.open(frozen, context=window) as reopened:
                fresh = reopened.explain()
                self.assertEqual(fresh["requirements"], plan["requirements"])
                self.assertEqual(fresh["completion"], completion)
                self.assertEqual(fresh["candidates"][0]["costs"], cost)

    def test_invalid_duration_inputs_reject_the_catalog(self):
        model = {"id": "a", "path": "/private/a.gguf"}
        costs = {"first_visible_us": 20_000, "per_token_us": 5_000}

        def reject(catalog):
            with self.subTest(catalog=catalog):
                with self.assertRaises(Gen2Error) as exc:
                    self.ai.open(catalog)
                self.assertEqual(exc.exception.code, -1)
                self.assertNotIn("private", str(exc.exception))

        for field in ("expected_output_tokens", "first_visible_target_ms", "completion_target_ms"):
            bits = 32 if field == "expected_output_tokens" else 64
            for bad in (None, -1, 1.5, True, "10", 2**bits):
                reject({"models": [model], field: bad})
        for bad in (None, [20_000, 5_000], {"first_visible_us": 1}, {"per_token_us": 1},
                    dict(costs, unknown=1)):
            reject({"models": [dict(model, cold_costs=bad)]})
        for field in ("first_visible_us", "per_token_us", "energy_microjoules"):
            for bad in (None, -1, 1.5, True, "10", 2**64):
                reject({"models": [dict(model, cold_costs={**costs, field: bad})]})

    def test_exact_context_score(self):
        catalog = {"models": [{"id": "a", "path": "/missing/a.gguf", "quality_by_context": [
            {"context": 2048, "score": 90}, {"context": 1024, "score": 70}]}], "min_quality": 80}
        for context, score in ((2048, 90), (1024, 70)):
            with self.ai.open(catalog, context=context) as chat:
                candidate = chat.explain()["candidates"][0]
                self.assertEqual(candidate["quality"], score)
                self.assertEqual("BelowQualityFloor" in candidate["reasons"], score == 70)

    def test_versioned_failures_preserve_status_and_omit_paths(self):
        models = [{"id": "local", "path": "/private/model.gguf"}]
        with self.assertRaises(Gen2Error) as invalid:
            self.ai.open({"version": 2, "models": models})
        self.assertEqual(invalid.exception.failure_kind, "invalid_request")
        with self.ai.open({"version": 1, "models": models}) as chat:
            with self.assertRaises(Gen2Error) as error:
                chat.load()
            self.assertEqual(error.exception.code, -3)
            self.assertEqual(error.exception.failure_kind, "load_failed")
            self.assertEqual(error.exception.failure_code, "load_failed")
            self.assertEqual(error.exception.details["version"], 1)
            self.assertIn("MissingArtifact", error.exception.details["reasons"])
            self.assertNotIn("private", repr(error.exception.details))
            self.assertEqual(chat.load_report()["attempts"][0]["status"], "Denied")

    @unittest.skipUnless(MODEL, "requires a local GGUF")
    def test_token_only_cancels_its_own_invocation(self):
        with self.ai.open(MODEL, budget_mb=1) as chat:
            with self.assertRaises(Gen2Error) as error:
                chat.load()
            self.assertEqual(error.exception.failure_kind, "resource_limit")
            self.assertEqual(error.exception.failure_code, "resource_limit")
            self.assertIn("MemoryLimit", error.exception.details["reasons"])
        with self.ai.open(MODEL) as chat:
            self.assertIsNone(chat.invocation())
            chat.load()
            chat.start("Count to one thousand.", 512)
            token = chat.invocation()
            self.assertGreater(token, 0)
            self.assertTrue(chat.cancel(token))
            self.assertTrue(chat.cancel(token))
            drain(chat)
            self.assertEqual(chat.report()["outcome"], "Cancelled")
            self.assertFalse(chat.cancel(token))
            chat.start("Name a city.", 8, greedy=True)
            self.assertNotEqual(chat.invocation(), token)
            self.assertFalse(chat.cancel(token))
            self.assertTrue(drain(chat))
            self.assertIn(chat.report()["outcome"], ("Stop", "Length"))

    def test_refusal_is_readable_without_a_turn(self):
        with self.ai.open({"models": [
            {"id": "b", "path": "/missing/private.gguf", "quality": 50},
            {"id": "a", "path": "/missing/other.gguf"}],
            "min_quality": 75, "fallback": ["smaller_model", "cpu"]}) as chat:
            self.assertIsNone(chat.load_report())
            self.assertIsNone(chat.report())
            self.assertFalse(chat.cancel())
            plan = chat.explain()
            self.assertNotIn("completion", plan)
            self.assertIsNone(plan["selected"])
            self.assertIn("MissingEvidence", plan["candidates"][0]["reasons"])
            self.assertIn("BelowQualityFloor", plan["candidates"][1]["reasons"])
            with self.assertRaises(Gen2Error):
                chat.load()
            report = chat.load_report()
            self.assertEqual(len(report["attempts"]), 1)
            self.assertEqual(report["attempts"][0]["explanation"], plan)
            self.assertNotIn(".gguf", repr(report))
        chat.close()
        with self.assertRaises(Gen2Error):
            chat.explain()

    def test_verification_is_bound_to_the_approved_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            path.write_bytes(b"bad")
            entry = {"id": "test", "path": str(path), "sha256": "0" * 64}
            with self.assertRaises(Gen2Error):
                self.ai.open({"models": [entry]})
            entry["sha256"] = hashlib.sha256(b"bad").hexdigest()
            with self.ai.open({"models": [entry]}) as chat:
                self.assertIsNone(chat.explain()["selected"])

    @unittest.skipUnless(MODEL and SECOND, "requires two local GGUFs")
    def test_live_cold_load_targets(self):
        catalog = {
            "models": [
                {"id": "fast", "path": MODEL, "quality": 85,
                 "cold_costs": {"first_visible_us": 20_000, "per_token_us": 5_000,
                                "energy_microjoules": 500}},
                {"id": "quality", "path": SECOND, "quality": 95,
                 "cold_costs": {"first_visible_us": 10_000, "per_token_us": 20_000}},
            ],
            "gpu_layers": 0,
            "completion_target_ms": 100,
        }
        for options in ({}, {"expected_output_tokens": 0}, {"expected_output_tokens": 1},
                        {"expected_output_tokens": 10, "first_visible_target_ms": 15},
                        {"expected_output_tokens": 10, "min_quality": 90}):
            with self.subTest(options=options), self.ai.open(
                {**catalog, **options}, budget_mb=8192, context=2048
            ) as chat:
                plan = chat.explain()
                self.assertEqual(plan["selected"], "quality")
                estimates = plan["completion"]["estimates"]
                if not options.get("expected_output_tokens"):
                    self.assertEqual(estimates, {"fast": "Unknown", "quality": "Unknown"})
                if options.get("expected_output_tokens") == 1:
                    self.assertEqual(estimates["quality"], {"Linear": {"secs": 0, "nanos": 10_000_000}})
                if "min_quality" in options:
                    self.assertNotIn("fast", estimates)

        with self.ai.open(dict(catalog, expected_output_tokens=10), budget_mb=8192, context=2048) as chat:
            plan = chat.explain()
            self.assertEqual(plan["selected"], "fast")
            self.assertEqual(plan["completion"], {
                "target": {"secs": 0, "nanos": 100_000_000},
                "estimates": {
                    "fast": {"Linear": {"secs": 0, "nanos": 65_000_000}},
                    "quality": {"Linear": {"secs": 0, "nanos": 190_000_000}},
                },
            })
            chat.load()
            load = chat.load_report()
            self.assertEqual(load["commits"][0]["completion"], plan["completion"])
            chat.start("Count from one to one hundred in words.", 32)
            self.assertTrue(drain(chat))
            analysis = chat.explain_analyze()
            for field in ("id", "attempts", "commits"):
                self.assertEqual(analysis["load"][field], load[field])
            self.assertEqual(analysis["load"]["attempts"][0]["explanation"]["selected"], "fast")
            self.assertEqual(analysis["report"]["plan"]["max_tokens"], 32)

    @unittest.skipUnless(MODEL and SECOND, "requires two local GGUFs")
    def test_live_quality_budget_and_context_recovery(self):
        config = {"models": [
            {"id": "small", "path": MODEL, "quality": 80},
            {"id": "large", "path": SECOND, "quality": 90}
        ], "gpu_layers": 0, "min_quality": 80}
        with self.ai.open(config, budget_mb=8192) as chat:
            plan = chat.explain()
            self.assertEqual(plan["selected"], "large")
            small = next(a for a in plan["candidates"] if a["id"] == "small")
            budget = small["admission"]["snapshot"]["memory"]["total_mb"]
        with self.ai.open(config, budget_mb=budget) as chat:
            self.assertEqual(chat.explain()["selected"], "small")
        with self.ai.open(dict(config, min_quality=85), budget_mb=budget) as chat:
            self.assertIsNone(chat.explain()["selected"])
        with self.ai.open(config, budget_mb=budget, context=16384) as chat:
            with self.assertRaises(Gen2Error):
                chat.load()
            self.assertEqual(len(chat.load_report()["attempts"]), 1)
        config["fallback"] = [{"reduce_context": {"prompt_tokens": 1536, "output_tokens": 512}}]
        scores = [{"context": 16384, "score": 95}]
        config["models"][0] = {"id": "small", "path": MODEL, "quality_by_context": scores}
        with self.ai.open(config, budget_mb=budget, context=16384) as chat:
            with self.assertRaises(Gen2Error):
                chat.load()
            self.assertEqual(len(chat.load_report()["attempts"]), 1)
        scores.append({"context": 2048, "score": 80})
        config.update(expected_output_tokens=10, completion_target_ms=100)
        config["models"][0]["cold_costs"] = {"first_visible_us": 20_000, "per_token_us": 5_000}
        with self.ai.open(config, budget_mb=budget, context=16384) as chat:
            plan = chat.explain()
            self.assertIsNone(plan["selected"])
            self.assertEqual(plan["completion"]["estimates"], {})
            chat.load()
            load = chat.load_report()
            first, retry = load["attempts"]
            self.assertEqual(first["status"], "Denied")
            self.assertEqual(retry["action"], "ReduceContext")
            commit, = load["commits"]
            self.assertEqual(commit["attempt"], retry["attempt"])
            self.assertEqual(commit["completion"]["estimates"], {
                "small": {"Linear": {"secs": 0, "nanos": 65_000_000}},
            })
            self.assertEqual(retry["explanation"]["selected"], "small")
            for attempt, score in ((first, 95), (retry, 80)):
                candidates = attempt["explanation"]["candidates"]
                self.assertEqual(next(c for c in candidates if c["id"] == "small")["quality"], score)
            self.assertEqual(retry["explanation"]["requirements"]["context"], 2048)
            with self.assertRaises(Gen2Error):
                chat.start("Over budget", 513)
            chat.start("Say hello", 24)
            self.assertTrue(drain(chat))
            self.assertEqual(chat.explain_analyze()["load"]["id"], load["id"])
            self.assertNotIn(MODEL, repr(load))

        small_costs = config["models"][0].pop("cold_costs")
        scores[0]["cold_costs"] = dict(first_visible_us=500_000, per_token_us=10_000)
        scores[1]["cold_costs"] = small_costs
        with self.ai.open(config, budget_mb=budget, context=16384) as chat:
            chat.load()
            load = chat.load_report()
            first, retry = load["attempts"]
            self.assertEqual(retry["action"], "ReduceContext")
            for attempt, nanos in ((first, 500_000_000), (retry, 20_000_000)):
                choices = attempt["explanation"]["candidates"]
                small = next(c for c in choices if c["id"] == "small")
                self.assertEqual(small["costs"]["first_visible"], {"secs": 0, "nanos": nanos})
            self.assertEqual(load["commits"][0]["completion"]["estimates"]["small"],
                             {"Linear": {"secs": 0, "nanos": 65_000_000}})

    @unittest.skipUnless(MODEL and os.environ.get("GEN2_TEST_LOOKUP") == "1",
                         "requires a local GGUF and prompt lookup support")
    def test_live_prompt_lookup(self):
        prompt = ("Copy this, changing north to south. Return only the sentence.\n"
                  "The old bridge crosses the river just north of the market.")

        async def copy(chat):
            async for _ in chat.stream(prompt, 32, greedy=True, lookup_block_us=16_000):
                pass

        with self.ai.open(MODEL) as chat:
            chat.load()
            asyncio.run(asyncio.wait_for(copy(chat), 120))
            plan = chat.explain_analyze()["schedule"]
            self.assertEqual(plan["prompt_lookup"], "TryLookup")
            self.assertEqual(plan["lookup_block_budget_us"], 16_000)
            chat.start(prompt, 2, greedy=True, lookup_block_us=8_000)
            drain(chat)
            plan = chat.explain_analyze()["schedule"]
            self.assertEqual(plan["prompt_lookup"], "OutputLimit")
            self.assertEqual(plan["lookup_block_budget_us"], 8_000)
            chat.start(prompt, 8, greedy=True)
            drain(chat)
            plan = chat.explain_analyze()["schedule"]
            self.assertIsNone(plan.get("prompt_lookup"))
            self.assertIsNone(plan.get("lookup_block_budget_us"))

    @unittest.skipUnless(MODEL, "requires a local GGUF")
    def test_prepare_only_the_next_message(self):
        async def run(chat):
            async def send(text):
                chunks = [chunk async for chunk in chat.stream(text, tokens=8)]
                self.assertTrue("".join(chunks))
                self.assertIsNone(chat.preparation())
                return chat.report()

            async def prepare(text=None):
                if text is None:
                    chat.prepare_opening()
                else:
                    chat.prepare_message(text)
                with self.assertRaises(Gen2Error) as busy:
                    chat.prepare_message("other")
                self.assertEqual(busy.exception.code, 6)
                with self.assertRaises(Gen2Error) as busy:
                    chat.prepare_opening()
                self.assertEqual(busy.exception.code, 6)
                while (receipt := chat.preparation()) is None:
                    await asyncio.sleep(0.002)
                self.assertEqual(receipt["status"], "Prepared")
                self.assertEqual(chat.preparation(), receipt)
                if text is not None:
                    self.assertNotIn(text, repr(receipt))
                return receipt["tokens"]

            self.assertFalse(chat.withdraw())
            self.assertIsNone(chat.preparation())
            for bad in ("", "x\0y"):
                with self.assertRaises(ValueError):
                    chat.prepare_message(bad)
            seed = await send("Name a red fruit.")
            text = "A private question. Name a blue fruit."
            tokens = await prepare(text)
            self.assertEqual(chat.report(), seed)
            self.assertFalse(chat.cancel())
            result = await send(text)
            self.assertEqual(result["kv_reuse"], {"PreparedMessage": tokens})
            self.assertEqual(chat.explain_analyze()["report"], result)
            opening = await prepare()
            self.assertEqual(chat.report(), result)
            followup = await send("Name a yellow fruit.")
            self.assertEqual(followup["kv_reuse"], {"WarmAppend": opening})
            await prepare(text)
            self.assertTrue(chat.withdraw())
            self.assertFalse(chat.withdraw())
            self.assertNotIn("PreparedMessage", (await send(text))["kv_reuse"])
            chat.prepare_message(text)
            await send("Name a white fruit.")
            chat.prepare_message(text)

        with self.ai.open(MODEL) as chat:
            chat.load()
            asyncio.run(asyncio.wait_for(run(chat), 90))

    @unittest.skipUnless(MODEL, "requires a local GGUF")
    def test_sessions_share_load_and_keep_separate_turns(self):
        with self.ai.open({"models": [{"id": "shared", "path": MODEL}], "gpu_layers": 0}) as root:
            with self.assertRaises(Gen2Error) as idle:
                root.new_session()
            self.assertEqual(idle.exception.code, 5)
            root.load()
            load = root.load_report()
            prompt = "Reply with one color."
            root.start(prompt, 4, greedy=True)
            self.assertTrue(drain(root))
            previous = root.report()

            def check_empty_turn(session):
                session.start(prompt, 4, greedy=True)
                self.assertTrue(drain(session))
                report = session.report()
                self.assertEqual(report["plan"]["session_revision"], 0)
                self.assertEqual(report["plan"]["active_messages"], 0)
                self.assertEqual(report["prompt_tokens"], previous["prompt_tokens"])
                self.assertEqual(report["kv_reuse"], "Cold")
                self.assertNotEqual(report["request_id"], previous["request_id"])
                return report

            root.prepare_message("private draft")
            with root.new_session() as second:
                self.assertIsNone(second.preparation())
                self.assertIsNone(second.report())
                self.assertIsNone(second.explain_analyze())
                self.assertFalse(second.withdraw())
                self.assertTrue(root.withdraw())
                self.assertEqual(second.load_report(), load)
                other = check_empty_turn(second)
                self.assertEqual(root.report(), previous)
                self.assertEqual(root.explain_analyze()["report"], previous)
                root.start("Count to one hundred.", 128)
                with root.new_session() as third:
                    self.assertFalse(third.cancel())
                    root.close()
                    with self.assertRaises(Gen2Error) as stale:
                        root.new_session()
                    self.assertEqual(stale.exception.code, -2)
                    self.assertNotEqual(check_empty_turn(third)["request_id"], other["request_id"])
                    self.assertEqual(third.explain_analyze()["load"]["id"], load["id"])
                self.assertEqual(second.explain_analyze()["report"], other)
                second.start("Another color?", 4, greedy=True)
                self.assertTrue(drain(second))
                self.assertGreater(second.report()["prompt_tokens"], other["prompt_tokens"])

    @unittest.skipUnless(MODEL, "requires a local GGUF")
    def test_two_active_sessions_among_500_share_host_pressure(self):
        with self.ai.open(MODEL) as root, ExitStack() as stack:
            root.load()
            sessions = [stack.enter_context(root.new_session()) for _ in range(500)]
            first, last = sessions[0], sessions[-1]
            first.start("Name a river.", 4, greedy=True)
            last.start("Name a tree.", 8, greedy=True)
            self.assertTrue(drain(last))
            self.assertTrue(drain(first))
            self.assertEqual(first.explain_analyze()["report"]["plan"]["max_tokens"], 4)
            self.assertEqual(last.explain_analyze()["report"]["plan"]["max_tokens"], 8)
            self.assertIsNone(sessions[1].report())
            sessions[1].signals(memory=4)
            first.start("Another river?", 4)
            with self.assertRaises(Gen2Error):
                drain(first)
            self.assertEqual(first.report()["outcome"], "Refused")
            self.assertEqual(last.report()["plan"]["max_tokens"], 8)

    @unittest.skipUnless(MODEL, "requires a local GGUF")
    def test_live_interrupt_and_reuse(self):
        async def run():
            with self.ai.open(Path(MODEL)) as chat:
                chat.signals(foreground=True)
                chat.load()
                with self.assertRaises(ValueError):
                    chat.start("bad\0prompt", 1)
                async with aclosing(chat.stream("Count to 1000", 512)) as stream:
                    async for text in stream:
                        self.assertTrue(text)
                        break
                self.assertEqual(chat.report()["outcome"], "Cancelled")
                pending = asyncio.Event()

                async def interrupted_turn():
                    async with aclosing(chat.stream("Count to 500", 512)) as stream:
                        async for _ in stream:
                            pending.set()
                            await asyncio.Event().wait()

                work = asyncio.create_task(interrupted_turn())
                await pending.wait()
                with self.assertRaises(Gen2Error) as busy:
                    chat.start("Overlapping turn", 1)
                self.assertEqual(busy.exception.code, 6)
                work.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await work
                self.assertEqual(chat.report()["outcome"], "Cancelled")
                answer = "".join([s async for s in chat.stream("Say hello", 32)])
                self.assertTrue(answer)
                self.assertEqual(chat.explain_analyze()["report"], chat.report())
        asyncio.run(asyncio.wait_for(run(), 120))


def drain(chat):
    end = time.monotonic() + 120
    text = ""
    while time.monotonic() < end:
        event = chat.poll()
        if event is None:
            time.sleep(0.005)
        elif "finish" in event:
            return text
        else:
            text += event["text"]
    raise TimeoutError("native stream did not finish")
