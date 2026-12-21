# Verify a local Gen2 candidate in Pio and Flock

Run from the Gen2 repository with a local Pio clone, its pinned Rust toolchain
and a populated Cargo cache. The first command checks resolution without
compiling or opening a model.

```sh
python3 tools/hosts/verify.py /path/to/pio
```

The script creates a temporary detached worktree at Pio
`adfabed13c6106df5240f2e90e729bac8c173308` from a local bare clone.
Pio uses its own vendored Flock
`4c086272fe40ff6de7afc34cbbe3c8ebbd1d4946`. Sibling edits stay out
of the test. Use `--engine /path/to/gen2` to select another local checkout.
The report includes the resolved engine path, Git revision, dirty flag,
source inventory digest, target, activated features and host lockfile digest.
Keep the report local if paths are private.

Cargo resolves offline in the disposable worktree before locked tests run.
The check follows the dependency edges from Pio's Flock adapter through its
app host and worker to Gen2, and verifies both llama wrappers. A debug-only
build check compares the engine sources and vendored llama trees with a
fresh inventory. The executable reports `local.<sha256>` to distinguish this
experiment from a reviewed Pio release. The original Flock source check runs
unchanged. This inventory identifies the candidate. It grants no trust.

## Run the stream and dictation smoke

Use a local, approved, tool-capable single-file GGUF, a matching Bark ONNX
bundle containing the pinned `manifest.json` and regular files, a compatible
ONNX Runtime library, and a short spoken mono 16 kHz PCM16 WAV. The Gen2
offline bundle example includes a sample LFM2.5-1.2B pin. Take the expected
digest from an independent approval. Use trusted fixtures only.

```sh
export PIO_MODEL=/path/to/LFM2.5-1.2B-Instruct-Q4_K_M.gguf
export PIO_MODEL_SHA256=856aeee6d85ac684b1db8dee48795b44fc06731ecda03aee36ece682413a9b9a
export PIO_BARK=/path/to/bark/onnx
export PIO_ORT=/path/to/libonnxruntime.dylib
export PIO_WAV=/path/to/fixture.wav
nice -n 10 python3 tools/hosts/verify.py /path/to/pio --smoke
```

Builds use one job and default to `target/hosts`. You can set
`CARGO_TARGET_DIR` to an absolute directory. On Apple silicon a compatible
`GEN2_LLAMA_PREBUILT` package needs the matching `MACOSX_DEPLOYMENT_TARGET`.
With local OpenSSL 3, set `OPENSSL_NO_VENDOR=1` and `OPENSSL_DIR` to its prefix.

The patch is for this isolated consumer only. It updates the CUDA feature
name, directs the optional peer probe to the same Gen2 wrapper as the runtime,
shares the missing native request
projection between local and remote paths, maps transcription to
`fulltext` and ports preserved context to `Turn::full_context()`. The Pio
fallback grammar uses strict native decoding with native tools suppressed.
The host accepts complete frames only after `Stop` and checks names,
duplicate keys and schemas against the frozen catalog. Model import hashes a private temporary copy
before load, leaving Pio's platform-specific production pinning alone.

The standalone `--smoke` test drives the Pio worker and Flock request codec, cancellation guard
and settlement loop in one process. It exercises the post-admission path.
It opens no peer sockets and measures no pairing or transport behavior.
Authentication, the two Flock service slots and tool authority remain with
the host. Pio still admits a single active generation per worker. Another
request gets `Busy` while that worker is occupied. The profile opts into a
memory-only namespace, pressure updates and retained text sessions. Only
the next revision with the same profile, conversation, history and tool
policy can append. Edits, tool results, catalog changes and revision gaps
rebuild from Pio's projection. The 20-turn replay checks greedy output and
prompt accounting. Strict context rebuilds native state, so retaining a
host session does not demonstrate KV reuse or a speedup.

## Exercise paired inference over local sockets

On macOS, use the same environment and approved inputs as the smoke test.
The audio file must be 20 ms to 60 seconds long. Use a synthetic or approved
speech fixture. The executable sends it to the other local test profile.
Run this from the repository root.

```sh
nice -n 14 python3 -B tools/hosts/verify.py /path/to/pio --paired
```

The verifier builds Pio in a disposable worktree and applies
[`paired.patch`](paired.patch) after the base candidate patch. It runs
the two-profile example under [a macOS network policy](loopback.sb)
that restricts IP traffic to localhost. The fixture uses direct pairing
hints, a loopback relay address and no Bluetooth or nearby fallback. It
compares both sets of pairing words and confirms both sides automatically
inside the test. It never prints the invitation, chat text or transcript.
Only the paired executable runs under this policy. The build and optional
`--smoke` step run outside it.

Use the fixture only for disposable profiles. It replaces the macOS
Keychain provider in the temporary debug host with random, process-local
wrapping keys. The databases are encrypted and cannot be reopened in a
later process. The upstream Flock sources, identity checks, permission
grants and service limits stay intact. A private snapshot of the approved
GGUF is checked against `PIO_MODEL_SHA256` before loading.

The test selects both remote targets before granting either permission.
It requires denials for model lookup and dictation. Chat authorization
alone must still leave dictation denied. After both grants, the verifier
polls metadata through the router's five-second cached denial. It submits
each generation once. A second concurrent chat must return `Busy` and an
oversized context must return `ContextLimit`.

A local Pio worker exercises foreground chat while the other profile runs
chat and dictation. The service observes partial text at the compute
worker. Pio's paired protocol returns a single bound response to the origin.
The test distinguishes explicit cancellation, receiver drop, permission
revocation and stopping the origin's transport with its receiver still
alive. Each requires a cancelled native completion without tool calls.
A successful run ends with `paired_shutdown=ok`.

## Interrupt paired inference by terminating one process

On macOS, set `PIO_MODEL` and its independently approved `PIO_MODEL_SHA256`.
Use the offline build environment above. This check needs only the text model.

```sh
nice -n 14 python3 -B tools/hosts/verify.py /path/to/pio --process-loss
```

The [supervisor](process_loss.py) starts two disposable copies of the
[patched host](process_loss.rs), each under the loopback policy above
with its own temporary directory. It relays the invitation and compares
the pairing words over private pipes. Neither endpoint reuses a real
profile. Each direction starts with a fresh pair, a denied lookup before
permission, and a completed control reply that includes a random identifier.

For a second, longer request the supervisor requires both progress at the
compute worker and a pending job at the origin. It then sends `SIGKILL`
to **one of its own children** and verifies the exit signal. Losing the
compute process must give the origin `Interrupted`. Losing the origin
must advance the compute worker's native cancellation counter. The
survivor must close normally. Cleanup stops remaining test children
even on failure. The default check stops on a missed cancellation.

`observation_us` spans the supervisor's kill request, process exit and
receipt from the survivor. It includes transport detection and pipe
delays. Use the native cancellation benchmark for slot release latency.

The unchanged service can take longer to detect a dead peer than the
model takes to finish. The command above is a negative control on the
[measured host](qualification.md). To test the experimental service in
the same isolated build, use the following command.

```sh
nice -n 14 python3 -B tools/hosts/verify.py /path/to/pio --process-loss --peer-lease
```

The [optional patch](peer_lease.patch) registers a separate service
`pio.inference.lease.v1` in both test endpoints. During generation each
side sends a one-byte heartbeat every 250 ms while waiting. A frame that
fails to arrive within one second, a failed send or a send stalled for
one second ends the exchange. The [lease implementation](peer_lease.rs)
keeps each heartbeat on the authorized request's own stream. The existing
host still controls cancellation, permission revocation and slot release.
Model lookup and dictation exchange no heartbeats. Use `--paired --peer-lease`
with the approved speech inputs to exercise those paths too.

Both process-loss runs begin with a healthy control using a separate pair.
After the first partial output, the second request must remain in progress
for longer than one lease period and deliver a nonempty reply with matching
attempt and step IDs and no tool calls. Both hosts must close cleanly.
The two loss scenarios then run independently. A normal finish while the
origin is gone fails the cancellation check. These timings are observations
on one Mac. A stalled device or link could interrupt valid work under this
policy. It requires compatible peers and stays confined to the test build.

### Negotiate heartbeats on the standard service

Use the same approved text model to check both upgrade orders. Add
`--paired` with the speech inputs to run the chat and dictation checks
on the upgraded executable too.

```sh
nice -n 14 python3 -B tools/hosts/verify.py /path/to/pio --process-loss --negotiate-lease
```

The [negotiation patch](negotiate_lease.patch) keeps `pio.inference.v1`
and its existing two slots. The compute endpoint advertises
`pio.inference.lease.v1` in Flock service metadata. Only an exact match
makes a new origin send `leased_generate`. The compute endpoint starts
heartbeats only for that request type. Both request types use the same
permission and generation checks. A missing or unfamiliar advertisement
selects ordinary generation before submission. A stale advertisement
can fail the call. The origin never retries a submitted generation.

The verifier builds a standard executable first and saves a separate copy
before applying the heartbeat patches. It requires different executable
hashes. Each mixed pair must complete a healthy long request, with
`standard_endpoint` identifying the older side. The upgraded pair then
runs the healthy control and both process terminations. Each healthy
observation must exceed one second. The test allows up to two seconds
from the kill request through the survivor's receipt, including the
one-second expiry and time to report the result. An overrun prints the
observation and fails the command. This limit applies only to this
loopback experiment. Mixed pairs retain the original disconnect behavior.

### Check loss during a rolling upgrade

The following two commands test different host policies. Each uses the
same granted model, fresh profiles and two instrumented builds of Pio.
Keep the macOS setup and approved model from the process loss check.

```sh
nice -n 14 python3 -B tools/hosts/verify.py /path/to/pio --process-loss --mixed-loss
nice -n 14 python3 -B tools/hosts/verify.py /path/to/pio --process-loss --require-lease
```

Use `--mixed-loss` to find failures while supporting ordinary v1 generation.
It runs the five negotiation checks, then terminates each endpoint in
each upgrade order. A mixed pair still has to interrupt the caller or
cancel the native generation. Only the upgraded pair uses the two-second
deadline. A missed mixed-pair cancellation emits a
`settled_without_cancellation` receipt after clean shutdown. The verifier
collects the other direction and exits with an error. Missing receipts,
pairing failures and other protocol errors still stop the check immediately.

Use `--require-lease` when accepting an unmonitored job would be worse than
declining the request. This sets `GEN2_REQUIRE_PEER_LEASE=1` in the disposable
[negotiated host](negotiate_lease.patch). An upgraded origin declines before
sending to a standard compute peer. An upgraded compute peer checks the
grant before declining a standard origin. The request returns `Denied`
with an explicit heartbeat requirement. Neither side retries generation.
The check requires verified model lookup, that exact denial and zero
started, settled, partial or cancelled generations at the worker. Both
upgraded endpoints must still deliver a healthy reply and pass both loss
tests. Model lookup and dictation keep their original protocol.

This switch belongs to the isolated Pio fixture. It does not change the
Gen2 library, deployed hosts or Flock's service permissions. Run
`python3 -B -m unittest discover -s tools/hosts` for the supervisor tests
and archived results on any platform.

The detached Pio adapter sets `include_meta(true)` after applying its settings,
uses `failure_kind()` for capacity decisions and aligns its exact `url` pin
with Gen2's 2.5.9 dependency. The fixture lockfile pairs `bindgen` 0.73.2
with `prettyplease` 0.3.0 so both use `syn` 3. The old formatter expected
`syn` 2 syntax trees and failed during compilation.
Run the resolution check separately from the
worker smoke test. Resolution alone cannot verify prompt rendering or audio.

## Compare the text contract across languages

Run the same local GGUF through Rust, C11, packaged Node code and Python.
Use a chat model that fits in 4,096 MiB with a 2,048-token context. The
fixture uses Qwen3 0.6B Q4_K_M and a four-token greedy response. Use the
same feature set for the runtime and shared library. On macOS run

```sh
export PIO_TEST_MODEL=/absolute/path/Qwen3-0.6B-Q4_K_M.gguf
cargo build --locked --release --manifest-path bindings/gen2-ffi/Cargo.toml
export GEN2_LIBRARY="$PWD/bindings/gen2-ffi/target/release/libgen2_ffi.dylib"
(cd bindings/gen2-node && npm run prepack && node build.cjs)
python3 -B tools/hosts/contract/compare.py
```

On Linux use `libgen2_ffi.so`. The comparator builds the C consumer in a
temporary directory. It checks a 1 MiB refusal and compares the selected ID,
finish reason and input and output token counts at the larger budget.
The fixture prints those fields only. Run each binding's own tests for
buffer sizing, optional symbols, cancellation races and old-client coverage.
