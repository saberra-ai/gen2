# Gen2 C ABI v1

Build in this directory. The default library uses llama.cpp. Set
`PIO_TEST_MODEL` to a local chat GGUF to exercise inference in both consumers.

```sh
cargo build --locked
PIO_TEST_MODEL=/path/to/chat.gguf tests/run.sh
```

To exercise rejection and handle ownership without a native model, run
`cargo build --locked --no-default-features --features external-api`
and then `tests/run.sh` without `PIO_TEST_MODEL`. The ABI only accepts
local paths and exposes no remote operations.

See [gen2.h](include/gen2.h) for status codes and thread rules.
Check `gen2_abi_version()` before opening a handle. Call
`gen2_v1_explain` before `gen2_v1_load` to inspect the frozen plan.
Close and reopen to refresh it. Use one handle per conversation. The
Rust session retains conversation history, including partial output
after cooperative cancellation. A bounded queue holds up to 16
events plus one pending read. Poll until completion or close to discard
the queue and join the worker. Shutdown can wait for the backend.

After `gen2_v1_load` returns `GEN2_OK` or `GEN2_ERROR`, use
`gen2_v1_load_report` to inspect the [load report](../../docs/embedded-runtime.md#inspect-a-load-that-never-reached-generation).
Query its size with a null buffer and zero capacity, then read the JSON
into a buffer of that size. A failed load still records the refusal.
The report excludes the path and raw error. Treat `gen2_v1_error` as
private because it may include either.

Before load this call returns `GEN2_IDLE`. A new attempt replaces the
report. Repeated loads on a loaded handle and starting a turn leave it
unchanged. The load ID matches `load.id` in execution analysis. There
is one approved model per handle and no automatic degradation.

Call `gen2_v1_signals` with a complete host observation when lifecycle,
memory pressure, thermal state or power mode changes. Refresh it within
30 seconds while it remains current. Submit the latest state on resume.
Use `gen2_v1_cancel` to interrupt an active foreground turn. A pause signal
alone controls background admission.

After draining the last event, read `gen2_v1_report` for that turn's
execution report. It follows the same size query convention as
`gen2_v1_explain` and remains available until another turn starts or the
handle closes. The report excludes prompt and response text.

Use `gen2_v1_explain_analyze` after draining to inspect the same turn with
its planned load, final admission check, scheduling decisions and available
controller timings. The version 1 JSON embeds the original report under
`report`. A short read pins the serialized bytes until a successful copy,
a new turn or close. A fresh query after a complete read may include later
slot-release timings. Use a matching library and header. Older v1
libraries may lack `gen2_v1_load_report` or `gen2_v1_explain_analyze`.

The caller owns all output buffers. If allocation fails after a size
query, retry the read later or close. Fallible registry reservation and
worker creation report `GEN2_RESOURCE`. Rust allocator exhaustion and
native aborts remain process fatal.

| ABI | Host | Backend | Coverage |
| --- | --- | --- | --- |
| 1 | macOS 26.3 arm64, C11 and C++17 | llama.cpp, Qwen3 0.6B Q4_K_M | Local text, planner JSON, load reports, severe pressure admission, cancellation, execution reports, analysis JSON, shutdown races |

The consumers use POSIX threads. Other platforms remain unverified.
Version 1 accepts one installed model per handle. It omits catalog
fallback across multiple models, persistent sessions, callbacks,
multimodal inputs, and tools. It disables reasoning for text turns.
