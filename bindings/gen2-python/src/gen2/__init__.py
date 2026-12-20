"""Offline Gen2 text conversations over the version 1 C ABI."""

import asyncio
import ctypes as c
import json
import os
from pathlib import Path
from threading import Event
from weakref import finalize

_OK, _PENDING, _EVENT, _DONE, _SHORT, _IDLE = range(6)


class _Reply(c.Structure):
    _fields_ = [("code", c.c_int32), ("value", c.c_uint64)]


class _Signals(c.Structure):
    _fields_ = [(key, c.c_uint32) for key in
                ("memory", "thermal", "power_saving", "foreground", "paused")]


class Gen2Error(RuntimeError):
    """A native operation failed or the conversation was in the wrong state."""

    def __init__(self, operation, code):
        self.code = code
        super().__init__(f"{operation} returned Gen2 status {code}")


def _check(reply, operation):
    if reply.code != _OK:
        raise Gen2Error(operation, reply.code)
    return reply.value


def _positive(value, bits):
    if type(value) is not int or not 0 < value < 1 << bits:
        raise ValueError(f"expected a positive {bits}-bit integer")
    return value


def _encode(text):
    if not isinstance(text, str) or not text or "\0" in text:
        raise ValueError("expected nonempty text without NUL")
    return text.encode("utf-8")


class Gen2:
    """Load an explicit local gen2-ffi library. Each open owns one native runtime."""

    def __init__(self, library):
        native = c.CDLL(str(Path(library).resolve(strict=True)))
        native.gen2_abi_version.argtypes = []
        native.gen2_abi_version.restype = c.c_uint32
        if native.gen2_abi_version() != 1:
            raise RuntimeError("expected Gen2 ABI v1")
        handle = c.c_uint64
        for name in ("open", "open_catalog"):
            self._bind(native, name, c.c_char_p, c.c_uint64, c.c_uint32)
        for name in ("load", "close", "cancel"):
            self._bind(native, name, handle)
        for name in ("explain", "load_report", "poll", "report", "explain_analyze"):
            self._bind(native, name, handle, c.POINTER(c.c_char), c.c_size_t)
        if hasattr(native, "gen2_v1_wait"):
            self._bind(native, "wait", handle, c.c_uint32)
        self._bind(native, "start", handle, c.c_char_p, c.c_uint32)
        if hasattr(native, "gen2_v1_start_greedy"):
            self._bind(native, "start_greedy", handle, c.c_char_p, c.c_uint32, c.c_uint32)
        self._bind(native, "signals", handle, _Signals)
        if hasattr(native, "gen2_v1_new_session"):
            self._bind(native, "new_session", handle)
        if hasattr(native, "gen2_v1_prepare_message"):
            self._bind(native, "prepare_message", handle, c.c_char_p)
            self._bind(native, "preparation", handle, c.POINTER(c.c_char), c.c_size_t)
            self._bind(native, "withdraw", handle)
        if hasattr(native, "gen2_v1_prepare_opening"):
            self._bind(native, "prepare_opening", handle)
        self._native = native

    @staticmethod
    def _bind(native, name, *args):
        function = getattr(native, "gen2_v1_" + name)
        function.argtypes = args
        function.restype = _Reply

    def open(self, source, *, budget_mb=4096, context=2048):
        """Open a trusted GGUF path or a local catalog dictionary."""
        if isinstance(source, dict):
            data = json.dumps(source, allow_nan=False)
            operation = self._native.gen2_v1_open_catalog
        else:
            data = os.fspath(source)
            operation = self._native.gen2_v1_open
        result = operation(_encode(data), _positive(budget_mb, 64), _positive(context, 32))
        return Conversation(self._native, _check(result, "open"))


class Conversation:
    """Use one consumer per conversation. Close it to join any pending work."""

    def __init__(self, native, handle):
        self._native = native
        self._handle = handle
        self._wait = getattr(native, "gen2_v1_wait", None)
        self._release = finalize(self, native.gen2_v1_close, handle)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        result = self._release()
        if result is not None:
            _check(result, "close")

    def _read(self, operation):
        read = getattr(self._native, "gen2_v1_" + operation)
        result = read(self._handle, None, 0)
        if result.code == _PENDING or (result.code == _IDLE and operation != "poll"):
            return None
        if result.code != _SHORT:
            raise Gen2Error(operation, result.code)
        buf = c.create_string_buffer(result.value)
        result = read(self._handle, buf, len(buf))
        if result.code not in (_OK, _EVENT, _DONE):
            raise Gen2Error(operation, result.code)
        return json.loads(buf.value)

    def explain(self):
        return self._read("explain")

    def load(self):
        _check(self._native.gen2_v1_load(self._handle), "load")

    def new_session(self):
        """Start with empty history on the same loaded model and shared host budget."""
        if not hasattr(self._native, "gen2_v1_new_session"):
            raise NotImplementedError("This library lacks gen2_v1_new_session")
        result = self._native.gen2_v1_new_session(self._handle)
        return Conversation(self._native, _check(result, "new_session"))

    def load_report(self):
        return self._read("load_report")

    def report(self):
        return self._read("report")

    def explain_analyze(self):
        return self._read("explain_analyze")

    def signals(self, *, memory=0, thermal=0, power_saving=False, foreground=True, paused=False):
        if (type(memory) is not int or memory not in range(5) or
                type(thermal) is not int or thermal not in range(5) or
                not all(type(v) is bool for v in (power_saving, foreground, paused))):
            raise ValueError("invalid host signals")
        sample = _Signals(memory, thermal, power_saving, foreground, paused)
        _check(self._native.gen2_v1_signals(self._handle, sample), "signals")

    def _require_preparation(self):
        if not hasattr(self._native, "gen2_v1_prepare_message"):
            raise NotImplementedError("This Gen2 library lacks message preparation")

    def prepare_message(self, prompt):
        """Queue authorized input on an idle session without submitting it."""
        self._require_preparation()
        _check(self._native.gen2_v1_prepare_message(self._handle, _encode(prompt)), "prepare_message")

    def prepare_opening(self):
        """Prepare the next user turn's template before any text is known."""
        if not hasattr(self._native, "gen2_v1_prepare_opening"):
            raise NotImplementedError("This Gen2 library lacks opening preparation")
        _check(self._native.gen2_v1_prepare_opening(self._handle), "prepare_opening")

    def preparation(self):
        """Read the receipt, or None while pending or without a hint."""
        self._require_preparation()
        return self._read("preparation")

    def withdraw(self):
        """Discard the unused preparation. Return False when none exists."""
        self._require_preparation()
        return self._stop("withdraw")

    def start(self, prompt, tokens=128, *, greedy=False, lookup_block_us=None):
        """Start one turn. Greedy turns can request a soft lookup budget in microseconds."""
        self._start(prompt, tokens, greedy, lookup_block_us)

    def _start(self, prompt, tokens, greedy, lookup_block_us):
        if type(greedy) is not bool:
            raise ValueError("expected a boolean for greedy")
        if lookup_block_us is not None and not greedy:
            raise ValueError("lookup_block_us requires greedy=True")
        args = self._handle, _encode(prompt), _positive(tokens, 32)
        if not greedy:
            return _check(self._native.gen2_v1_start(*args), "start")
        budget = 0 if lookup_block_us is None else _positive(lookup_block_us, 32)
        if not hasattr(self._native, "gen2_v1_start_greedy"):
            raise NotImplementedError("This Gen2 library lacks greedy turns")
        return _check(self._native.gen2_v1_start_greedy(*args, budget), "start_greedy")

    def poll(self):
        """Return a text or finish event, or None while inference is pending."""
        return self._read("poll")

    def cancel(self):
        return self._stop("cancel")

    def _stop(self, operation):
        result = getattr(self._native, "gen2_v1_" + operation)(self._handle)
        if result.code == _IDLE:
            return False
        _check(result, operation)
        return True

    async def _wait_ready(self, interval):
        started = Event()

        def wait():
            started.set()
            return self._wait(self._handle, 25)

        # A cancelled await can leave a native wait running. Only poll consumes events.
        pending = asyncio.get_running_loop().run_in_executor(None, wait)
        try:
            done, _ = await asyncio.wait([pending], timeout=interval)
            if not done and not started.is_set():
                return False
            result = await pending
            if result.code != _PENDING:
                _check(result, "wait")
            return True
        finally:
            pending.cancel()

    async def stream(self, prompt, tokens=128, *, greedy=False, lookup_block_us=None):
        """Yield text deltas. Use contextlib.aclosing when exiting early."""
        early_checks = 3 if self._start(prompt, tokens, greedy, lookup_block_us) == 1 else 0
        native_wait = self._wait is not None
        finished = False
        try:
            while True:
                while (event := self.poll()) is None:
                    interval = 0.001 if early_checks else 0.005
                    if early_checks:
                        early_checks -= 1
                    if native_wait:
                        native_wait = await self._wait_ready(interval)
                    else:
                        await asyncio.sleep(interval)
                early_checks = 0
                if "finish" in event:
                    finished = True
                    return
                yield event["text"]
        finally:
            if not finished and self._release.alive and self.cancel():
                # Cleanup must also work when the application occupies every executor thread.
                while (event := self.poll()) is None or "finish" not in event:
                    if event is None:
                        await asyncio.sleep(0.001)
