# Pio and Flock candidate smoke

Two offline runs on an Apple M4 Pro with macOS 26.3, Rust 1.95.0 and
`aarch64-apple-darwin` passed the two Flock inference wire tests and the
model-backed `inference::candidate::candidate_host` test. The isolated
consumer used the Pio and Flock revisions in [the replay guide](README.md).
Cargo resolved the local Gen2 checkout at
`eddff569028967fd9ea69c483751c99feb3b592c` with uncommitted changes.
The test used a frozen copy with the identical inventory after the active
checkout changed during the first build. The executable reported the
inventory digest below. Cargo enabled `backend-llamacpp`, `asr-dynamic`,
`backend-asr-onnx` and `onnx-dynamic`. The native package targeted macOS
14.0 and pinned llama.cpp `8642541b255bfb5dc39cd351a178be09013a55d6`.

| Check | Observed result |
|---|---|
| Rebuilt and retained sessions | All 20 greedy reply texts and finish reasons matched. Each path reported 7,686 prompt tokens on the first run and 7,735 on the second. The fixture creates fresh task and tool IDs each run. |
| Host session reuse | 16 appends. Initial history, a tool result, catalog change and history edit rebuilt the projection. A revision gap also rebuilt, and a different profile was denied. |
| Peer stream | Text and named, schema-checked proposals returned without tool execution. A second request while occupied received `Busy`. |
| Cancellation | A partial reply ended `Cancelled` with no calls. Dropping the Flock guard returned `Interrupted`. A dropped receiver released the worker for local chat. |
| Limits | Prompt overflow returned `ContextLimit` before deltas. The output byte limit returned `Invalid` after deltas. Constrained pressure refused peer work with `Busy` and still admitted local chat. |
| Speech | Bark returned a nonempty transcript from a synthetic 16 kHz voice fixture while the host exercised the chat worker. |

The scope is in-process post-admission verification. It does not qualify peer
pairing, network transport, physical mobile devices, latency or KV savings.
The original Pio and Flock checkouts were untouched.

| Input | SHA-256 |
|---|---|
| Gen2 inventory | `f7192936e39e5ef7bb6f0610d2c603bed81b30bdac5dc56059afdf3b058d3f03` |
| Host patch | `e4ad7357c85e926c8b4cee7c7621a72cf4108868963e61b39e2a611461f93920` |
| Host lockfile, first run | `dd594fb57bcce383d3190a6a9a38fa2443d3319df23d7243f17ef3ec65bf033f` |
| Freshly resolved host lockfile, second run | `18296a1c2bec3b0eedf7838014b020c09f44ce463c5558c6aaee578662993633` |
| Native package manifest | `18d98d65d5a6bd4aba73d7c21000bd5e81bfa2e2925312e5f70fb091b9f658eb` |
| LFM2.5-1.2B-Instruct Q4_K_M | `856aeee6d85ac684b1db8dee48795b44fc06731ecda03aee36ece682413a9b9a` |
| Bark ONNX manifest | `8cd94f24f677b74f9e92306039491f23e3e22863205e59a5bdda322026f98f8c` |
| ONNX Runtime 1.24.4 | `f958c8c8f50a787f64cd13aa5f07710b97075d9869c6983dc0001d2452100eaa` |

## Replay with the packaged fork names

The isolated consumer resolved a clean Gen2 checkout at
`3ae6ff9936ca8731e07d72f84a99ddeb6937c82d`. The peer probe and runtime
shared one native provider. The two host unit tests and the explicit
post-admission smoke test passed. All 20 rebuilt replies matched the
retained path, with 16 appends and 7,691 prompt tokens on each side.
The test validated a tool proposal, reconstructed a revision gap and
rejected a profile mismatch. Dictation, context overflow, partial
cancellation, interruption, receiver drop, pressure and byte limits
passed. This replay used the same model and speech fixture as above.

| Input | SHA-256 |
| --- | --- |
| Engine source inventory | `a2dc61478aee2a6f479dc33030c9d65430b33f796cabb16a422cc5f884c2c46e` |
| Host patch | `a51a5c72d965b3c1f610dfd0ebdb3f1f234d5cd0dd038566e7f80e17dceabaeb` |
| Host lockfile | `d502faca02036d0a280bf3edde49884b663e5c955f90862bd8a1f02e63e7652d` |
| Native package manifest | `0e3bb7f2073ef63b394aa572ade06f7cc8db156632d2a191a7a64ce7c177d8fe` |

## Paired local sockets at 0deebbd6

Two launches of the same debug executable produced all 14 [recorded
receipts](paired-record.json) in order. The first used the [paired verifier](README.md#exercise-paired-inference-over-local-sockets)
and a clean detached Gen2 checkout. The second ran the resulting binary
again under the same network policy with new profiles. The record identifies
the executable, patches, Cargo graph, GGUF, audio and native package. The
host was a shared Apple M4 Pro with 64 GB and macOS 26.3.

Both wire tests, the in-process smoke and the paired executable used the
[rebuilt native package](../package/local-smoke.json). Its wrapper digest
and manifest digest match the standalone consumer records. The Pio fixture
used Rust 1.95.0. The standalone Gen2 checks used Rust 1.98.0.

| Probe | Observed outcome |
| --- | --- |
| Mutual pairing | Temporary encrypted profiles compared pairing words and confirmed both sides over local IP. |
| Target selection before grants | Model lookup and dictation returned `Denied`. Granting chat alone still left dictation denied. |
| Remote generation | The approved peer returned the prompt identifier with the correct attempt and step IDs, a stop finish and no tool calls. |
| Bounds and concurrency | The oversized prompt returned `ContextLimit`. A second chat on the occupied worker returned `Busy`. |
| Concurrent tasks | Local chat on a separate Pio worker matched the identifier. Paired dictation returned a nonempty transcript while peer chat was still pending. |
| Explicit cancellation and receiver drop | Two independent requests reached partial native output and settled as cancelled without tool calls. |
| Chat permission revoked during a request | The caller received `Interrupted`. Native work cancelled. Subsequent chat and dictation calls after their respective revocations returned `Denied`. |
| Origin transport stopped during generation | With the receiver still alive, the caller received `Interrupted` and the remote worker cancelled after partial output. Both hosts closed. |

An early attempt selected a target before granting access and failed with
`Denied` after the grant. The host caches settled model lookups for five
seconds. The final test requires the initial denial, allows that one cache
interval for metadata refresh and requires the approved model before
submitting chat. It never retries a submitted generation.

A separate in-process smoke at the same engine revision matched 20 of 20
replies, including 16 retained appends, with 9,086 prompt tokens per path.
The [fixture](candidate.rs) inserts a tool group with a fresh invocation ID
at turn five. Replaying the call and its ID uses more context than omitting
them. The fixture requires equal totals across both paths in the same run.
The exact token total can vary between launches.
The test validated a tool proposal and checked profile and revision changes.
Its earlier receiver-drop check alone could not establish a transport stop.

These results cover two profiles in one process on one Mac. Partial text
was observed inside the computing worker. The originating peer receives a
terminal result. This exercise leaves physical peers, cross-process failure,
OS key custody, public relays, speech accuracy and shared-scheduler latency
unqualified.

## Abrupt process loss on loopback

The [two-process test](README.md#interrupt-paired-inference-by-terminating-one-process)
exposed a missed cancellation with the standard Pio service. After the
origin died, the compute worker settled without a confirmed native
cancellation. The [experimental heartbeat](peer_lease.rs) passed both
directions twice. Keep this isolated to the test build. The standard
service still has the failure.

The [record](process-loss-record.json) pins the two debug executables,
fixtures and approved inputs. Both used Gen2 `31c4a0aa`, Pio `adfabed1`,
Flock `4c086272` and LFM2.5 1.2B Q4_K_M on an M4 Pro, macOS 26.3.
This engine predates the resident timing forecast at `6c20bb21`.

| Observation in seconds | Standard | Heartbeat | Heartbeat repeat |
| --- | ---: | ---: | ---: |
| Connected pair, pending to delivered | 6.525 | 6.408 | 6.613 |
| Lost compute, kill request to interrupted origin | 30.036 | 0.943 | 0.949 |
| Lost origin, kill request to compute result | 7.013, failed | 0.991, cancelled | 0.954, cancelled |

Each cell used a fresh pair. The repeat ran the rows in reverse order.
Before signalling a child the supervisor observed a service-side text
delta, an unsettled compute job and a pending origin request. These
observations occur at different instants. The supervisor times include
transport detection and reporting. They cannot establish the exact
instant or cause of a terminal event. The 7.013 s failure time ends at
a settlement receipt without proof of cancellation. It gives no evidence
of delivery to the lost origin. All surviving endpoints closed normally.

One additional run of the heartbeat executable passed the 14 paired
receipts, including chat and dictation alongside a pending peer,
explicit cancellation, receiver drop, permission revocation and stopping
the transport. This last run used two profiles in one process. The
two-process runs used text only. These checks leave real devices, packet
loss, suspended apps, false interruptions, energy costs and a compatible
protocol rollout open. Neither the 250 ms pulse interval nor the one-second
timeout is a release setting.

## Negotiated generation on v1

The [negotiation test](README.md#negotiate-heartbeats-on-the-standard-service)
used Gen2 `c688cf3e` with the same Pio, Flock, Mac and model as the earlier
experiment. Both executables used the same rebuilt native package. The
[record](negotiated-loss-record.json) identifies each executable, the host
patches, inputs and observed outcomes. The standard executable included
the test instrumentation. Only the upgraded executable supported
heartbeats on `pio.inference.v1`.

| Origin | Compute | Observation | Seconds |
| --- | --- | --- | ---: |
| Standard | Upgraded | Pending to delivered | 6.896 |
| Upgraded | Standard | Pending to delivered | 6.823 |
| Upgraded | Upgraded | Pending to delivered | 6.869 |
| Upgraded | Upgraded | Killed compute to interrupted origin | 0.949 |
| Upgraded | Upgraded | Killed origin to native cancellation receipt | 0.974 |

Each row is one observation with fresh profiles. Every pair denied access
before the grant and returned the control reply afterward. Each second
request was pending with partial output before the timed interval began.
Both healthy mixed pairs delivered after the one-second expiry window.
Only the upgraded pair was tested for abrupt loss. The two-second check
includes transport detection and reporting. The supervisor cannot measure
the exact moment the native slot became available.

The upgraded host also passed all 14 paired checks with chat and dictation
in one process. This is a disposable host patch. Deployed Pio, mixed-pair
loss detection, network stalls, suspended apps and cross-device behavior
remain unqualified.

## Abrupt loss during a rolling upgrade

A healthy mixed pair can deliver a reply and still miss native
cancellation when the caller disappears. Both upgrade orders failed
that check. The [strict opt-in](README.md#check-loss-during-a-rolling-upgrade)
declined both mixed calls after verifying the approved model. Neither
worker returned a generation handle. Both endpoints shut down normally.
Requiring heartbeats therefore removes mixed-version generation until
the second endpoint upgrades.

The [record](mixed-loss-record.json) covers one observation per case on
a shared M4 Pro with Gen2 `4f7591ae`, Pio `adfabed1`, Flock `4c086272`
and the approved LFM2.5 1.2B Q4_K_M. Times in seconds run from a pending
request to delivery for healthy pairs and from the supervisor's kill
request to the survivor's receipt for the other two columns.

| Policy and peers | Healthy | Compute lost, caller interrupted | Caller lost, compute settled |
| --- | ---: | ---: | ---: |
| Compatible, standard caller | 10.008 | 30.038 | 8.275, no cancellation confirmed |
| Compatible, standard compute | 9.431 | 30.048 | 7.519, no cancellation confirmed |
| Compatible, both upgraded | 8.594 | 0.918 | 0.969, cancelled |
| Required, both upgraded | 10.443 | 0.916 | 0.942, cancelled |

Each loss case used a fresh pair. The supervisor waited for partial
native output and a pending caller before terminating its own child.
An unconfirmed cancellation counts as a failure even when the surviving
worker closes cleanly. The compatibility check exits with an error
after collecting both misses. Only fully upgraded pairs use the two-second
loss threshold. The observations include transport detection and reporting.
They do not measure native slot release latency.

The strict test used the command-line verifier. The compatibility test
called the same verifier from Python in a detached test checkout with a
warmed Cargo build directory. The source inventory and lockfile matched
across builds. The record keeps separate executable digests. The
compatibility build also passed 14 checks in a separate two-profile
process, including foreground chat, dictation and revocation. This remains
a host experiment on loopback. Deployed Pio, physical peers, stalls,
sleep and energy costs remain open.
