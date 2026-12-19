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
slot-release timings. Applications using this additional symbol must link
a build that exports it. Earlier v1 libraries only expose the report.

The caller owns all output buffers. If allocation fails after a size
query, retry the read later or close. Fallible registry reservation and
worker creation report `GEN2_RESOURCE`. Rust allocator exhaustion and
native aborts remain process fatal.

| ABI | Host | Backend | Coverage |
| --- | --- | --- | --- |
| 1 | macOS 26.3 arm64, C11 and C++17 | llama.cpp, Qwen3 0.6B Q4_K_M | Local text, planner JSON, severe pressure admission, cancellation, execution reports, analysis JSON, shutdown races |

The consumers use POSIX threads. Other platforms remain unverified.
Version 1 accepts one installed model per handle. It omits catalog
fallback across multiple models, persistent sessions, callbacks,
multimodal inputs, and tools. It disables reasoning for text turns.
