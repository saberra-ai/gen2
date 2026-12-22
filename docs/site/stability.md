# API stability and compatibility

Gen2 is in the 0.x series. The [1.0 API contract](../plans/gen2-1.0-api.md#migration-and-release-gates) describes planned changes. Pin the Gen2 revision and feature set when you qualify an application.

## Compatibility by interface

| Interface | Upgrade rule |
| --- | --- |
| Rust application API | Preserve existing public paths and signatures during 0.x. Introduce replacements and migrate first-party users before deprecation. Keep the legacy engine path while its consumers migrate. |
| Experimental backends and advanced settings | Review feature combinations separately. A successful build alone gives no device qualification. |
| C ABI v1 | Check `gen2_abi_version()` before opening a handle. Pair the library with its header. Check availability before using newer optional symbols on an older v1 library. |
| Errors and reports | Branch on documented error codes. Keep a fallback for unknown variants. Treat human-readable messages as diagnostics. Check report schema versions before parsing. |
| History and caches | Test saved session fixtures on upgrade. Keep the history authoritative. Treat incompatible KV snapshots as cache misses and rebuild from the transcript. |

## Defaults that need a migration decision

Gen2 0.x includes the Pio metadata prompt by default. The 1.0 contract makes it opt-in. Set `include_meta` explicitly after `settings`.

A 0.x conversation can shed older context. Check `Session::shed()` or reserve the full window with `full_context()` and a positive output cap. The 1.0 contract calls for an overflow error on oversized ordinary llama.cpp text input.

Follow the [migration checklist](migration.md) and the [C ABI reference](../../bindings/gen2-ffi/README.md) before changing versions.
