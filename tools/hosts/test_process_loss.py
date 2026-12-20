import asyncio
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

import process_loss


def endpoint(role, events, words="private comparison"):
    stream = asyncio.StreamReader()
    records = [("role", role), ("engine", "local.gen2"), ("flock", "pin"), ("node", role)]
    if role == "compute":
        records.append(("invitation", "private invitation"))
    records.append(("words", words))
    for pair in records + [(event, "ok") if isinstance(event, str) else event for event in events]:
        stream.feed_data(json.dumps(pair).encode() + b"\n")
    stream.feed_eof()
    return Mock(stdout=stream, stdin=Mock(drain=AsyncMock()), returncode=None,
                wait=AsyncMock(return_value=0))


class ProcessLossTests(unittest.IsolatedAsyncioTestCase):
    origin = ["paired", "denied", "bound", "pending"]
    compute = ["paired", "granted", "armed", "partial"]

    async def test_connected_control_requires_delivery_and_two_clean_exits(self):
        for terminal in ("settled_without_cancellation", "native_cancelled"):
            origin = endpoint("origin", self.origin + ["delivered", "shutdown"])
            compute = endpoint("compute", self.compute + [("terminal", terminal), "shutdown"])
            control = process_loss.exchange(origin, compute, "gen2", "pin", "neither")
            if terminal == "native_cancelled":
                with self.assertRaisesRegex(RuntimeError, "invalid process receipt"):
                    await control
            else:
                self.assertEqual((await control)["outcome"], "delivered")
                origin.wait.assert_awaited_once()
                compute.wait.assert_awaited_once()
            origin.kill.assert_not_called()
            compute.kill.assert_not_called()

    async def test_only_the_confirmed_child_is_signalled_and_survivor_must_settle(self):
        for victim in ["origin", "compute"]:
            with self.subTest(victim=victim):
                origin = endpoint("origin", self.origin + ["interrupted", "shutdown"])
                compute = endpoint("compute", self.compute + [("terminal", "native_cancelled"), "shutdown"])
                lost, survivor = (origin, compute) if victim == "origin" else (compute, origin)
                lost.wait.return_value = -signal.SIGKILL
                result = await process_loss.exchange(origin, compute, "gen2", "pin", victim)
                self.assertEqual(result["outcome"], "native_cancelled" if victim == "origin" else "interrupted")
                self.assertNotIn("private", json.dumps(result))
                lost.kill.assert_called_once_with()
                survivor.kill.assert_not_called()
                self.assertIn(b"observe", survivor.stdin.write.call_args.args[0])
                self.assertNotIn(b"observe", lost.stdin.write.call_args.args[0])

    async def test_no_termination_before_partial_and_pending_receipts(self):
        for a, b in [(self.origin[:-1], self.compute), (self.origin, self.compute[:-1]),
                     (self.origin, self.compute[:1] + self.compute[2:])]:
            origin = endpoint("origin", a)
            compute = endpoint("compute", b)
            with self.assertRaises(RuntimeError):
                await process_loss.exchange(origin, compute, "gen2", "pin", "origin")
            origin.kill.assert_not_called()
            compute.kill.assert_not_called()

    async def test_a_clean_exit_or_a_missing_cancellation_is_not_evidence(self):
        for status in (0, -signal.SIGKILL):
            origin = endpoint("origin", self.origin)
            compute = endpoint("compute", self.compute + ["shutdown"])
            origin.wait.return_value = status
            with self.assertRaisesRegex(RuntimeError, "termination" if status == 0 else "terminal"):
                await process_loss.exchange(origin, compute, "gen2", "pin", "origin")

    async def test_settlement_alone_does_not_prove_native_cancellation(self):
        origin = endpoint("origin", self.origin)
        origin.wait.return_value = -signal.SIGKILL
        compute = endpoint("compute", self.compute + [("terminal", "settled_without_cancellation"), "shutdown"])
        with self.assertRaisesRegex(RuntimeError, "without native cancellation"):
            await process_loss.exchange(origin, compute, "gen2", "pin", "origin")
        compute.wait.assert_awaited_once()

    async def test_strict_mixed_pair_requires_verified_decline_and_idle_compute(self):
        for reply, state in (("declined", "idle"), ("denied", "idle"), ("declined", "armed")):
            origin = endpoint("origin", ["paired", "denied", reply, "shutdown"])
            compute = endpoint("compute", ["paired", "granted", state, "shutdown"])
            check = process_loss.exchange(origin, compute, "gen2", "pin", "neither", expect_decline=True)
            if reply == "declined" and state == "idle":
                result = await check
                self.assertEqual(result["generations_started"], 0)
                self.assertEqual(result["outcome"], "lease_required")
                for proc in (origin, compute):
                    proc.kill.assert_not_called()
                    proc.wait.assert_awaited_once()
                    self.assertIn(b"expect_decline", proc.stdin.write.call_args.args[0])
            else:
                with self.assertRaisesRegex(RuntimeError, "invalid process receipt"):
                    await check

    async def test_explicit_policy_overrides_process_environment(self):
        for required in (True, False):
            children = [endpoint("origin", []), endpoint("compute", [])]
            with patch.dict("os.environ", PIO_MODEL="/unused", GEN2_REQUIRE_PEER_LEASE="1"), patch(
                "asyncio.create_subprocess_exec", side_effect=children
            ) as spawn, patch.object(process_loss, "exchange", new_callable=AsyncMock) as exchange:
                await process_loss.launch("old", ".", "gen2", "pin", "neither",
                                          compute_binary="new", require_lease=required)
                self.assertEqual(exchange.await_args.kwargs["expect_decline"], required)
                for call in spawn.call_args_list:
                    self.assertEqual(call.kwargs["env"].get("GEN2_REQUIRE_PEER_LEASE"),
                                     "1" if required else None)
        with self.assertRaisesRegex(ValueError, "declined generation"):
            await process_loss.launch("old", ".", "gen2", "pin", "origin",
                                      compute_binary="new", require_lease=True)

    async def test_pairing_failure_cleans_up_both_children_without_disclosing_inputs(self):
        origin = endpoint("origin", self.origin)
        compute = endpoint("compute", self.compute, words="different private comparison")
        with patch.dict("os.environ", PIO_MODEL="/unused"), patch(
            "asyncio.create_subprocess_exec", side_effect=[origin, compute]
        ) as spawn:
            with self.assertRaisesRegex(RuntimeError, "comparison differs") as exc:
                await process_loss.launch("origin-bin", ".", "gen2", "pin", "compute",
                                          compute_binary="compute-bin")
            self.assertNotIn("private", str(exc.exception))
            self.assertEqual([call.args[3] for call in spawn.call_args_list],
                             ["origin-bin", "compute-bin"])
            for call in spawn.call_args_list:
                self.assertIn(process_loss.paired.SANDBOX, call.args)
            for proc in (origin, compute):
                proc.kill.assert_called_once_with()
                proc.wait.assert_awaited_once()
                self.assertFalse(any(b"confirm" in c.args[0] for c in proc.stdin.write.call_args_list))


class NegotiationTests(unittest.TestCase):
    def test_only_upgraded_pairs_use_the_disconnect_deadline(self):
        with tempfile.TemporaryDirectory() as root:
            old, new = Path(root) / "old", Path(root) / "new"
            old.write_bytes(b"standard")
            new.write_bytes(b"negotiated")
            runs = []

            async def simulate(binary, native, engine, flock, victim, *, compute_binary=None, require_lease=False):
                self.assertFalse(require_lease)
                runs.append((binary, compute_binary or binary, victim))
                return dict(lost=victim, observation_us=6_000_000 if victim == "neither" else 950_000)

            log = io.StringIO()
            with patch.object(process_loss.paired, "build", return_value=new), \
                    patch.object(process_loss, "launch", simulate), redirect_stdout(log):
                process_loss.replay(root, "gen2", "pin", old)
                old.write_bytes(new.read_bytes())
                with self.assertRaisesRegex(RuntimeError, "distinct binaries"):
                    process_loss.replay(root, "gen2", "pin", old)
            self.assertEqual(runs, [
                (old, new, "neither"), (new, old, "neither"), (new, new, "neither"),
                (new, new, "compute"), (new, new, "origin"),
            ])
            rows = [json.loads(s) for s in log.getvalue().splitlines() if s.startswith("{")]
            self.assertEqual([row.get("standard_endpoint") for row in rows],
                             ["origin", "compute", None, None, None])

    def test_mixed_loss_collects_both_misses_then_fails(self):
        with tempfile.TemporaryDirectory() as root:
            old, new = Path(root) / "old", Path(root) / "new"
            old.write_bytes(b"standard")
            new.write_bytes(b"negotiated")

            async def simulate(origin, native, engine, flock, victim, *, compute_binary, require_lease):
                self.assertFalse(require_lease)
                mixed = origin != compute_binary
                if mixed and victim == "origin":
                    raise process_loss.MissedCancellation(dict(
                        lost=victim, outcome="settled_without_cancellation", observation_us=7_000_000))
                return dict(lost=victim, observation_us=30_000_000 if mixed or victim == "neither" else 900_000)

            log = io.StringIO()
            with patch.object(process_loss.paired, "build", return_value=new), \
                    patch.object(process_loss, "launch", simulate), redirect_stdout(log):
                with self.assertRaisesRegex(RuntimeError, "standard origin.*standard compute"):
                    process_loss.replay(root, "gen2", "pin", old, mixed_loss=True)
            rows = [json.loads(line) for line in log.getvalue().splitlines() if line.startswith("{")]
            self.assertEqual(len(rows), 9)
            self.assertEqual([(r["standard_endpoint"], r["lost"]) for r in rows[5:]],
                             [("origin", "compute"), ("origin", "origin"),
                              ("compute", "compute"), ("compute", "origin")])
            for row in (rows[6], rows[8]):
                self.assertEqual(row["outcome"], "settled_without_cancellation")

    def test_brief_controls_and_slow_disconnects_cannot_qualify(self):
        for lost, elapsed in (("neither", 1_000_000), ("compute", 2_000_001), ("origin", 2_000_001)):
            with self.subTest(lost=lost), self.assertRaises(RuntimeError):
                process_loss.check_lease_timing(dict(lost=lost, observation_us=elapsed))


class ArchivedLossTests(unittest.TestCase):
    def test_rolling_upgrade_records_failures_and_strict_denials_separately(self):
        record = json.loads((process_loss.HERE / "mixed-loss-record.json").read_text())
        self.assertFalse(record["gen2_dirty"])
        mixed, strict = record["mixed_loss"], record["require_lease"]
        self.assertEqual(mixed["result"], "failed_native_cancellation")
        self.assertEqual(strict["result"], "passed")
        process_loss.paired.check_receipts("\n".join(mixed["paired"]),
                                          record["gen2_inventory"], record["flock"])
        for policy in (mixed, strict):
            self.assertNotEqual(policy["standard_fixture_sha256"], policy["process_fixture_sha256"])
            expected = {(None, "neither"): "delivered", (None, "compute"): "interrupted",
                        (None, "origin"): "native_cancelled"}
            for role in ("origin", "compute"):
                if policy is strict:
                    expected[role, "neither"] = "lease_required"
                else:
                    expected[role, "neither"] = "delivered"
                    expected[role, "compute"] = "interrupted"
                    expected[role, "origin"] = "settled_without_cancellation"
            for row in policy["attempts"]:
                role = row.get("standard_endpoint")
                self.assertEqual(row["outcome"], expected.pop((role, row["lost"])))
                self.assertEqual((row["before_grant"], row["shutdown"]), ("denied", "ok"))
                if row["outcome"] == "lease_required":
                    self.assertEqual(row["control"], "model_verified")
                    self.assertEqual(row["generations_started"], 0)
                    self.assertNotIn("observation_us", row)
                else:
                    self.assertEqual(row["control"], "bound")
                    self.assertTrue(row["partial"] and row["pending"])
                    self.assertGreater(row["observation_us"], 0)
                    if role is None or row["lost"] == "neither":
                        process_loss.check_lease_timing(row)
            self.assertFalse(expected)

    def test_negotiated_v1_in_both_upgrade_orders_and_both_loss_directions(self):
        record = json.loads((process_loss.HERE / "negotiated-loss-record.json").read_text())
        self.assertFalse(record["gen2_dirty"])
        self.assertNotEqual(record["standard_fixture_sha256"], record["process_fixture_sha256"])
        process_loss.paired.check_receipts("\n".join(record["paired"]),
                                          record["gen2_inventory"], record["flock"])
        outcomes = [(row.get("standard_endpoint"), row["lost"], row["outcome"])
                    for row in record["attempts"]]
        self.assertCountEqual(outcomes, [
            ("origin", "neither", "delivered"), ("compute", "neither", "delivered"),
            (None, "neither", "delivered"), (None, "compute", "interrupted"),
            (None, "origin", "native_cancelled"),
        ])
        for row in record["attempts"]:
            self.assertEqual((row["before_grant"], row["control"], row["shutdown"]),
                             ("denied", "bound", "ok"))
            self.assertTrue(row["partial"] and row["pending"])
            self.assertGreater(row["observation_us"], 0)
            process_loss.check_lease_timing(row)

    def test_service_comparison_keeps_the_failed_control(self):
        record = json.loads((process_loss.HERE / "process-loss-record.json").read_text())
        self.assertFalse(record["gen2_dirty"])
        standard, lease = record["control"], record["lease"]
        self.assertNotEqual(standard["binary_sha256"], lease["binary_sha256"])
        self.assertEqual(standard["failure"]["lost"], "origin")
        self.assertEqual(standard["failure"]["outcome"], "settled_without_cancellation")
        expected = {"neither": "delivered", "compute": "interrupted"}
        for arm in (standard["attempts"], lease["attempts"], lease["repeat"]):
            outcomes = {row["lost"]: row["outcome"] for row in arm}
            self.assertEqual(len(arm), len(outcomes))
            self.assertEqual(outcomes, expected if arm is standard["attempts"]
                             else {**expected, "origin": "native_cancelled"})
            for row in arm:
                self.assertEqual((row["before_grant"], row["control"], row["shutdown"]),
                                 ("denied", "bound", "ok"))
                self.assertTrue(row["partial"] and row["pending"])
                self.assertGreater(row["observation_us"], 0)
        process_loss.paired.check_receipts("\n".join(lease["paired"]), record["gen2_inventory"], record["flock"])
