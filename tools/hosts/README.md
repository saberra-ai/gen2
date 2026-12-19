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
