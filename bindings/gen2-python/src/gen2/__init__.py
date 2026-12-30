"""Local and hosted Gen2 text conversations over the version 1 C ABI."""

import asyncio
import ctypes as c
import json
import os
import sys
import time
from contextlib import aclosing
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from weakref import finalize

_OK, _PENDING, _EVENT, _DONE, _SHORT, _IDLE, _BUSY = range(7)
_WAIT, _SESSION, _GREEDY, _MESSAGE, _OPENING, _INVOCATION, _DETAILS = (1 << i for i in range(7))
_MEDIA = 1 << 8
_CLOUD = 1 << 9
_CURRENT = object()
_FINISH = ("stop", "length", "tool_call", "cancelled", "content_filter")
_FAILURE_KINDS = (
    "invalid_request", "unsupported", "resource_limit", "busy", "deadline_exceeded",
    "load_cancelled", "load_failed", "backend_capacity", "generation_failed",
    "validation_rejected", "conflict", "storage_failed", "other",
)


class _Reply(c.Structure):
    _fields_ = [("code", c.c_int32), ("value", c.c_uint64)]


class _Signals(c.Structure):
    _fields_ = [(key, c.c_uint32) for key in
                ("memory", "thermal", "power_saving", "foreground", "paused")]


class Gen2Error(RuntimeError):
    """A native operation failed or the conversation was in the wrong state."""

    def __init__(self, operation, code, details=None):
        self.code = code
        self.details = details
        self.failure_code = details.get("failure_code") if details else None
        kind = details.get("failure_kind") if details else None
        if code == _BUSY:
            kind = "busy"
        self.failure_kind = kind if kind in _FAILURE_KINDS else "other"
        super().__init__(f"{operation} returned Gen2 status {code}")


def _v1(record):
    return isinstance(record, dict) and type(record.get("version")) is int and record["version"] == 1


def _thread_error(native, operation, code):
    read = vars(native).get("gen2_v1_error_details")
    if code < 0 and read:
        size = read(None, 0)
        if size.code == _SHORT:
            buf = c.create_string_buffer(size.value)
            if read(buf, len(buf)).code == _OK:
                try:
                    details = json.loads(buf.value)
                except ValueError:
                    return Gen2Error(operation, code)
                if _v1(details) and details.get("status") == code:
                    return Gen2Error(operation, code, details)
    return Gen2Error(operation, code)


def _check(native, reply, operation):
    if reply.code != _OK:
        raise _thread_error(native, operation, reply.code)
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
    """Load gen2-ffi from an argument, GEN2_LIBRARY or the installed package."""

    def __init__(self, library=None):
        if library is None:
            library = os.environ.get("GEN2_LIBRARY")
        if library is None:
            name = "libgen2_ffi.dylib" if sys.platform == "darwin" else "libgen2_ffi.so"
            library = Path(__file__).with_name(name)
            if not library.is_file():
                raise FileNotFoundError("Pass a library path to Gen2 or set GEN2_LIBRARY")
        native = c.CDLL(str(Path(library).resolve(strict=True)))
        native.gen2_abi_version.argtypes = []
        native.gen2_abi_version.restype = c.c_uint32
        if native.gen2_abi_version() != 1:
            raise RuntimeError("expected Gen2 ABI v1")
        features = None
        if hasattr(native, "gen2_v1_features"):
            native.gen2_v1_features.argtypes = []
            native.gen2_v1_features.restype = c.c_uint64
            features = native.gen2_v1_features()
            native.gen2_v1_schema_version.argtypes = []
            native.gen2_v1_schema_version.restype = c.c_uint32
            if native.gen2_v1_schema_version() != 1:
                raise RuntimeError("expected Gen2 schema v1")

        self._native = SimpleNamespace()

        def bind(name, *args, feature=None):
            name = "gen2_v1_" + name
            if feature is not None:
                if features is None:
                    if feature in (_INVOCATION, _DETAILS, _MEDIA, _CLOUD) or not hasattr(native, name):
                        return
                elif not features & feature:
                    return
            function = getattr(native, name)
            function.argtypes = args
            function.restype = _Reply
            setattr(self._native, name, function)

        handle = c.c_uint64
        output = c.POINTER(c.c_char), c.c_size_t
        for name in ("open", "open_catalog"):
            bind(name, c.c_char_p, c.c_uint64, c.c_uint32)
        for name in ("load", "close", "cancel"):
            bind(name, handle)
        for name in ("explain", "load_report", "poll", "report", "explain_analyze"):
            bind(name, handle, *output)
        bind("connect", c.c_char_p, feature=_CLOUD)
        bind("start_cloud", handle, c.c_char_p, c.c_uint32, feature=_CLOUD)
        bind("start", handle, c.c_char_p, c.c_uint32)
        bind("signals", handle, _Signals)
        bind("wait", handle, c.c_uint32, feature=_WAIT)
        bind("start_greedy", handle, c.c_char_p, c.c_uint32, c.c_uint32, feature=_GREEDY)
        bind("new_session", handle, feature=_SESSION)
        bind("prepare_message", handle, c.c_char_p, feature=_MESSAGE)
        bind("preparation", handle, *output, feature=_MESSAGE)
        bind("withdraw", handle, feature=_MESSAGE)
        bind("prepare_opening", handle, feature=_OPENING)
        bind("invocation", handle, feature=_INVOCATION)
        bind("cancel_invocation", handle, c.c_uint64, feature=_INVOCATION)
        bind("error_details", *output, feature=_DETAILS)
        bind("open_projector", c.c_char_p, c.c_char_p, c.c_uint64, c.c_uint32, feature=_MEDIA)
        bind("start_media", handle, c.c_char_p, c.c_char_p, c.POINTER(c.c_float), c.c_size_t,
             c.c_uint32, c.c_uint32, feature=_MEDIA)

    def connect(self, *, provider, base_url, model, api_key="", options=None):
        """Connect explicitly to a hosted model. Returns a loaded conversation."""
        if not hasattr(self._native, "gen2_v1_connect"):
            raise NotImplementedError("Gen2 was built without external-api")
        config = dict(provider=provider, base_url=base_url, model=model,
                      api_key=api_key, options={} if options is None else options)
        result = self._native.gen2_v1_connect(_encode(json.dumps(config, allow_nan=False)))
        return Conversation(self._native, _check(self._native, result, "connect"))

    def open_projector(self, model, projector, *, budget_mb=4096, context=4096):
        """Plan one trusted local model and projector together."""
        if not hasattr(self._native, "gen2_v1_open_projector"):
            raise NotImplementedError("This library lacks media support")
        result = self._native.gen2_v1_open_projector(
            _encode(os.fspath(model)), _encode(os.fspath(projector)),
            _positive(budget_mb, 64), _positive(context, 32))
        return Conversation(self._native, _check(self._native, result, "open_projector"))

    def open(self, source, *, budget_mb=4096, context=2048):
        """Open a trusted GGUF path or a local catalog dictionary."""
        if isinstance(source, dict):
            data = json.dumps(source, allow_nan=False)
            operation = self._native.gen2_v1_open_catalog
        else:
            data = os.fspath(source)
            operation = self._native.gen2_v1_open
        result = operation(_encode(data), _positive(budget_mb, 64), _positive(context, 32))
        return Conversation(self._native, _check(self._native, result, "open"))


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
            _check(self._native, result, "close")

    def _read(self, operation):
        read = getattr(self._native, "gen2_v1_" + operation)
        result = read(self._handle, None, 0)
        if result.code == _PENDING or (result.code == _IDLE and operation != "poll"):
            return None
        if result.code != _SHORT:
            raise _thread_error(self._native, operation, result.code)
        buf = c.create_string_buffer(result.value)
        result = read(self._handle, buf, len(buf))
        expected = (_EVENT, _DONE) if operation == "poll" else (_OK,)
        if result.code not in expected:
            raise _thread_error(self._native, operation, result.code)
        record = json.loads(buf.value)
        if not isinstance(record, dict):
            raise Gen2Error("invalid record", -3)
        if operation == "poll":
            if result.code == _DONE and record.get("finish") in _FINISH and "text" not in record:
                return record
            if result.code == _EVENT and isinstance(record.get("text"), str) and "finish" not in record:
                return record
            if (result.code == _EVENT and len(record) == 1
                    and any(isinstance(record.get(k), dict) for k in ("tool_start", "tool_delta", "tool_call"))):
                return record
            if (result.code == _EVENT and "finish" not in record and "text" not in record
                    and isinstance(record.get("speech"), list) and 0 < len(record["speech"]) <= 4096
                    and type(record.get("sample_rate")) is int and record["sample_rate"] > 0
                    and all(type(x) in (float, int) for x in record["speech"])):
                return record
            raise Gen2Error("invalid stream event", -3)
        if operation == "preparation" and "version" not in record:
            return record
        if not _v1(record):
            raise Gen2Error("unsupported report version", -3)
        return record

    def explain(self):
        return self._read("explain")

    def load(self):
        if self.explain() is None:
            raise Gen2Error("missing plan", -3)
        _check(self._native, self._native.gen2_v1_load(self._handle), "load")

    def new_session(self):
        """Start with empty history on the same loaded model and shared host budget."""
        if not hasattr(self._native, "gen2_v1_new_session"):
            raise NotImplementedError("This library lacks gen2_v1_new_session")
        result = self._native.gen2_v1_new_session(self._handle)
        return Conversation(self._native, _check(self._native, result, "new_session"))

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
        _check(self._native, self._native.gen2_v1_signals(self._handle, sample), "signals")

    def _require_preparation(self):
        if not hasattr(self._native, "gen2_v1_prepare_message"):
            raise NotImplementedError("This Gen2 library lacks message preparation")

    def prepare_message(self, prompt):
        """Queue authorized input on an idle session without submitting it."""
        self._require_preparation()
        _check(self._native, self._native.gen2_v1_prepare_message(self._handle, _encode(prompt)), "prepare_message")

    def prepare_opening(self):
        """Prepare the next user turn's template before any text is known."""
        if not hasattr(self._native, "gen2_v1_prepare_opening"):
            raise NotImplementedError("This Gen2 library lacks opening preparation")
        _check(self._native, self._native.gen2_v1_prepare_opening(self._handle), "prepare_opening")

    def preparation(self):
        """Read the receipt, or None while pending or without a hint."""
        self._require_preparation()
        return self._read("preparation")

    def withdraw(self):
        """Discard the unused preparation. Return False when none exists."""
        self._require_preparation()
        return self._stop("withdraw")

    def start_cloud(self, request, tokens=128):
        """Submit a cloud request. Poll through the terminal event before using calls."""
        if not hasattr(self._native, "gen2_v1_start_cloud"):
            raise NotImplementedError("Gen2 was built without external-api")
        result = self._native.gen2_v1_start_cloud(
            self._handle, _encode(json.dumps(request, allow_nan=False)), _positive(tokens, 32))
        _check(self._native, result, "start_cloud")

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
            return _check(self._native, self._native.gen2_v1_start(*args), "start")
        budget = 0 if lookup_block_us is None else _positive(lookup_block_us, 32)
        if not hasattr(self._native, "gen2_v1_start_greedy"):
            raise NotImplementedError("This Gen2 library lacks greedy turns")
        return _check(self._native, self._native.gen2_v1_start_greedy(*args, budget), "start_greedy")

    def start_media(self, prompt=None, tokens=128, *, image=None, pcm=None, mode="answer"):
        """Start a greedy media turn. Poll for text or speech events and a terminal record."""
        if not hasattr(self._native, "gen2_v1_start_media"):
            raise NotImplementedError("This library lacks media support")
        if mode not in ("answer", "transcribe", "speak"):
            raise ValueError("Expected answer, transcribe or speak")
        count = 0 if pcm is None else len(pcm)
        if pcm is not None and not 320 <= count <= 192 * 16000:
            raise ValueError("Expected 20 ms to 192 s of mono 16 kHz PCM")
        buf = None
        if pcm is not None:
            # A single snapshot keeps caller mutations out of the native call.
            try:
                view = memoryview(pcm)
            except TypeError:
                view = None
            floats = c.c_float * count
            if (view is not None and view.ndim == 1 and view.c_contiguous
                    and view.itemsize == 4 and view.format in ("f", "=f", "@f")):
                buf = floats.from_buffer_copy(view)
            else:
                buf = floats(*pcm)
        result = self._native.gen2_v1_start_media(
            self._handle, None if prompt is None else _encode(prompt),
            None if image is None else _encode(os.path.abspath(image)), buf, count,
            ("answer", "transcribe", "speak").index(mode), _positive(tokens, 32))
        _check(self._native, result, "start_media")

    def prepare_speech(self):
        """Run one synthetic speech step in a disposable session on an idle worker.

        Call once after loading a speech model, before any request is waiting.
        Returns whether audio was emitted. Each call performs real inference.
        """
        with self.new_session() as probe:
            probe.start_media("Hello.", mode="speak", tokens=1)
            emitted = False
            while True:
                event = probe.poll()
                if event is None:
                    if probe._wait is None:
                        time.sleep(.001)
                    else:
                        result = probe._wait(probe._handle, 25)
                        if result.code != _PENDING:
                            _check(probe._native, result, "wait")
                elif "finish" in event:
                    return emitted and event["finish"] in ("length", "stop")
                elif event.get("speech"):
                    emitted = True

    def poll(self):
        """Return a text, speech or finish event, or None while inference is pending."""
        return self._read("poll")

    def invocation(self):
        """Capture the active turn's token, or None when idle."""
        if not hasattr(self._native, "gen2_v1_invocation"):
            raise NotImplementedError("This library lacks invocation tokens")
        result = self._native.gen2_v1_invocation(self._handle)
        if result.code == _IDLE:
            return None
        return _check(self._native, result, "invocation")

    def cancel(self, token=_CURRENT):
        """Cancel the current turn or only the turn identified by token."""
        if token is _CURRENT:
            return self._stop("cancel")
        if token is None:
            return False
        if not hasattr(self._native, "gen2_v1_cancel_invocation"):
            raise NotImplementedError("This library lacks invocation tokens")
        return self._stop("cancel_invocation", _positive(token, 64))

    def _stop(self, operation, *args):
        result = getattr(self._native, "gen2_v1_" + operation)(self._handle, *args)
        if result.code == _IDLE:
            return False
        _check(self._native, result, operation)
        return True

    async def _wait_ready(self, interval):
        started = Event()

        def wait():
            started.set()
            result = self._wait(self._handle, 25)
            if result.code != _PENDING:
                _check(self._native, result, "wait")

        # A cancelled await can leave a native wait running. Only poll consumes events.
        pending = asyncio.get_running_loop().run_in_executor(None, wait)
        try:
            done, _ = await asyncio.wait([pending], timeout=interval)
            if not done and not started.is_set():
                return False
            await pending
            return True
        finally:
            pending.cancel()

    async def cloud_events(self, request, tokens=128):
        """Yield JSON records, including the final status and provider usage."""
        self.start_cloud(request, tokens)
        async with aclosing(self._events(0)) as events:
            async for event in events:
                yield event

    async def stream(self, prompt, tokens=128, *, greedy=False, lookup_block_us=None):
        """Yield text deltas. Use contextlib.aclosing when exiting early."""
        early_checks = 3 if self._start(prompt, tokens, greedy, lookup_block_us) == 1 else 0
        async with aclosing(self._events(early_checks)) as events:
            async for event in events:
                if "text" in event:
                    yield event["text"]

    async def _events(self, early_checks):
        token = self.invocation() if "gen2_v1_invocation" in vars(self._native) else _CURRENT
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
                    yield event
                    return
                yield event
        finally:
            if not finished and self._release.alive and self.cancel(token):
                # Cleanup must also work when the application occupies every executor thread.
                while (event := self.poll()) is None or "finish" not in event:
                    if event is None:
                        await asyncio.sleep(0.001)
