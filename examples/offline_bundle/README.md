# Install a GGUF bundle offline

This example uses a private store on one local filesystem. The host supplies approved files, a trusted executable and a manifest digest. The example has no acquisition command.

## Prepare the release

1. Build once on the target platform. Use a checkout with the native source and Cargo dependencies already available.

   ```sh
   cargo build --locked --offline --no-default-features --features backend-llamacpp --example offline_bundle
   host="$PWD/target/debug/examples/offline_bundle"
   work="$(mktemp -d)"
   ```

2. Set `MODEL` to your local `LFM2.5-1.2B-Instruct-Q4_K_M.gguf`. The supplied approval file identifies one specific quantization. For another GGUF, supply its approved byte length, lowercase SHA-256 and license metadata in the same JSON format. The sample license fields come from the GGUF header. They do not grant redistribution rights. No model files are included.

3. Prepare the bundle and retain the printed digest in a trusted host configuration. For this local walkthrough, keep it in a shell variable.

   ```sh
   pin="$("$host" prepare examples/offline_bundle/lfm2.5-1.2b.json "$MODEL" "$work/package")"
   printf '%s\n' "$pin"
   ```

   Preparation checks the weights before opening the vocabulary. It records the embedded tokenizer, vocabulary size and chat template hash. The weights digest covers all GGUF metadata, including tokenizer tables. The package also includes the host executable with Gen2 and llama.cpp linked in. OS libraries remain platform prerequisites. Use the same executable for all steps. Rebuilding it changes the runtime pin.

   To add a projector or a DFlash2 draft, set `companion.kind` to `projector` or `draft`, `companion.pin` to an object with `bytes` and `sha256`, and `companion.license` to the approved license metadata. Pass its local GGUF path after the package path. Drafts require the `llama-dflash2` feature and a compatible target.

## Install and run

Keep the host executable and trusted digest separate from the package during transfer. The hash checks integrity against that digest. Obtain the digest through the host's authenticated distribution channel. Do not execute an unverified binary from the package.

```sh
"$host" install "$work/package" "$work/store" "$pin"
"$host" run "$work/store" "$pin" "Reply with just the word hello."
```

An optional fourth argument to `install` sets the available byte budget for the release. File writes can still fail if the filesystem runs out of space. The installer writes a new version under a temporary directory, checks its files and renames it into place. Only a complete verified release can replace the `current` pointer. The launcher verifies the active pin, every installed artifact and its own executable before loading the canonical local path.

## Restore a previous release

Save the current digest as `old_pin` before installing the next version. Restore it using the matching trusted host executable.

```sh
"$host" rollback "$work/store" "$old_pin"
"$host" run "$work/store" "$old_pin" "Reply with just the word hello."
```

The store retains previous releases. Keep it writable only by the host and serialize updates. If the installer was killed, retry the install. An abandoned `.incoming-*` directory is never selected. Reclaim it only while the installer is stopped.

Run `cargo test --locked --offline --test offline_bundle` for the local failure and recovery tests.
