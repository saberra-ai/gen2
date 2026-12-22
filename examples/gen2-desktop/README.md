# Brook

Brook is an offline SwiftUI chat app for macOS 14 or newer. It runs a
local GGUF model through the [Gen2 Swift package](../../bindings/gen2-swift).
The app keeps your messages in memory. It has no account, server or model
download step.

![Brook after the eight-token smoke test](preview.png)

## Build and open the app

Install Xcode, Rust and CMake. Have a chat model ready on disk. A small
model such as Qwen3 0.6B Q4_K_M fits the demo's 4 GiB runtime budget.
The first build can fetch Rust dependencies.

From the repository root, run

```sh
cd examples/gen2-desktop
./build.sh
open .build/Brook.app
```

The script builds the release library if missing, embeds it in the app and
signs the bundle locally. To use a different matching library, set
GEN2_FFI_LIB_DIR to its directory before building. Copy Brook.app as a
unit to move it. The model stays outside the bundle. This local build has
no notarization or distribution signature.

1. Click **Choose a GGUF file** and select your model. Loading can take
   longer on the first turn while Metal prepares the GPU.
2. Type a prompt or pick a suggestion. Press **⌘ Return** to send.
3. Click **Stop** or press Escape to end a reply. The text already shown
   remains in the conversation. The footer shows elapsed time during
   generation and average tokens per second after completion.
4. Use **New chat** or **⌘ N** for a fresh history on the same model.
   Use **⌘ O** to replace the model. Opening another file clears the chat,
   even when the file fails to load.

Each reply can use up to 256 tokens. The model has 2,048 tokens of context.
Start a new chat if a long conversation no longer fits.

## Test a standalone copy

```sh
PIO_TEST_MODEL=/absolute/path/to/chat.gguf ./test.sh
```

This opens a temporary copy outside the repository with loader overrides
unset. It checks rejection of a missing file, loads the supplied model,
cancels after streamed text arrives, starts a fresh chat and requests
an eight-token answer. It quits through the same shutdown handler as the
interactive app. The check expects a model that answers the counting
prompt for long enough to cancel it. It supplies file URLs directly and
does not automate the system file picker.
