# Brookbell

Meet 100 neighbors, trade goods and collect ten rumors. Each resident has
a separate conversation on one local Gen2 model. The [MIT license](../../LICENSE)
covers the game and its procedurally drawn artwork. Bring your own chat GGUF.

![Brookbell with the final resident selected after the 100-turn test](preview.png)

## Play

Use Godot **4.4.1 .NET**, the .NET 8 SDK and a release build of the
[Gen2 C ABI](../../bindings/gen2-ffi/README.md). The first build can fetch
dependencies. For offline builds, cache them first or configure a NuGet
source for the packages in GodotSharp/Tools/nupkgs.

From the repository root on macOS or Linux, run

```sh
cargo build --release --locked --manifest-path bindings/gen2-ffi/Cargo.toml
export PIO_TEST_MODEL=/absolute/path/to/Qwen3-0.6B-Q4_K_M.gguf
export GODOT=/absolute/path/to/godot
cd examples/gen2-village
./run.sh
```

On macOS the Godot executable is inside Godot_mono.app/Contents/MacOS.
Set GEN2_FFI_LIB_DIR if the release library lives elsewhere. After a build,
you can launch the project directly with Godot and the same loader paths
as [run.sh](run.sh). Gameplay uses no network.

- Click a resident or use the arrow keys. A dot marks a previous chat.
- Press Enter to type. Press Enter again or click Ask. A blank question
  asks for a local secret. A reply can use up to 48 generated tokens.
- Buy for two coins and sell for three. Each trade has its own demand.
  For example, the baker makes bread and the weaver buys it.
- Exchange gossip with G or the button. You take the local rumor and
  leave the one you carried. Look for different stories in each row.

The game saves after each transaction, rumor exchange and completed chat.
Godot stores the town in **user://town.json** as plain text, including
the last question and reply per resident. Avoid sensitive prompts.
Residents retain stock, trade counts, rumors and chat counts across launches.
Each native history starts fresh on launch and after three turns.
The next prompt includes the saved reply. Model output never controls coins,
inventory or file access.

## Verify the village

Run the short test or visit every resident with the renderer active.

```sh
./run.sh --headless -- --smoke
./run.sh -- --smoke --all
```

Both use a separate, temporary save. They check unique identities,
a refused sale, a successful round trip through the market, gossip
transfer, and a disk reload after every reply. The short test talks to
residents 1 and 100. The full run submits one turn per resident in order.
Every turn must return text and a positive completion count. The tests
limit each reply to 12 tokens, so a reply can end mid-sentence.

For a screenshot, set BROOKBELL_CAPTURE to an absolute PNG path before a
rendered test. The test overwrites that file. The headless run exercises
the process loop and cannot measure rendered frame rate.

## Read the display

The chart shows about 20 seconds of frame samples. The other readouts show
the Godot process resident set in MiB and the last completed turn's tokens
per second. The test prints one line per turn and a BROOKBELL_SUMMARY.
It divides total completion tokens and process frames by elapsed turn
time, from dispatch through the streamed finish event. This includes prompt
processing and frame delivery. It excludes initial model load, disk saves
and gaps between turns. The memory figure samples RSS after each turn.
It does not measure peak device memory.

One rendered run on an Apple M4 Pro with concurrent builds, Godot 4.4.1
.NET at 1280 × 800, a 60 FPS cap and Qwen3 0.6B Q4_K_M completed all
100 turns. It produced 1,200 tokens in 13.380 active seconds, or 89.68
tokens/s, at 59.9 FPS. The largest observed process RSS was 1,485.1 MiB.
These observations describe sequential turns on that machine. The game
admits one active reply at a time.
