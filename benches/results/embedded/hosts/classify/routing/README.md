# Can the selected model handle unseen tickets?

**The letter workload failed the independent 80-point check.** The planner selected Llama 3.2 3B Instruct for both response formats. It returned the correct letter for four of six new tickets and the correct word for all six. Both formats had scored 91 during qualification. Preparation preserved every answer.

## Evidence used to select the model

The installed Python client and the same development build of the native library ran [qualification](qualification.jsonl) and the [independent requests](held.jsonl). The [original comparison](../README.md) used a different executable. We collected a fresh scorecard before testing the new cases.

The [client](../../../../../hosts/classify.py) rotated six qualification tickets through six positions. Each task used the 36 ordinary replies for ranking. Scores are the integer percentage of correct naturally stopped answers. The 36 matched prepared replies per task and model were excluded from ranking. We kept the workload IDs, 80-point floor, approved context of 2,048 tokens and 4,096 MiB budget fixed.

| Format | Workload ID | Qwen3 0.6B | Llama 3.2 3B |
| --- | --- | ---: | ---: |
| Letter | `45d1d352-623c-46ab-a26d-adae50e5701c` | 33 | 91 |
| Category name | `87bf35dc-3988-44d6-ae90-e6bf4668fe4c` | 36 | 91 |

The archived qualification client checked each file digest at launch and recorded the model name. The [frozen manifest](models.json) was copied after collection from the unchanged fixture. Replay checks both digests against the actual catalog traces. New measurements record each digest directly and require a match before routing. The old qualification log supports replay only.

The [routing probe](../../../../../hosts/route_tickets.py) builds the [catalog](../../../../../../bindings/gen2-ffi/README.md#scope-approvals-to-an-application-workload) from those results. Every preview excluded Qwen with `BelowQualityFloor`. Every executed load matched its preview. The host supplied no cost estimates. This run exercises quality selection and carries no evidence about choosing between two qualified models by speed.

## Held-out results

Each arm opened a fresh handle, loaded the selected model, seeded one conversation and submitted [six new tickets](../../../../../fixtures/embedded/ticket-holdout.json) in the same order. The letter task ran ordinary first. The word task ran prepared first. The first letter error classified a replacement delivery as billing. The second classified a credit card change as account access. Neither error changed the qualification scores.

Times in milliseconds cover the slowest of six requests per arm. The clock starts at submission and ends after draining the stream. Serial includes the preparation time of each ticket. It excludes the initial file verification, model load, seed and final report reads. Hits require a correct answer and completion strictly below 100 ms from submission.

| Format | Input | Correct | First text | Finish | Serial | Hits |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Letter | Ordinary | 4/6 | 83.2 | 96.1 | 96.1 | 4/6 |
| Letter | Prepared | 4/6 | 6.0 | 21.2 | 141.6 | 4/6 |
| Word | Ordinary | 6/6 | 103.0 | 120.4 | 120.4 | 3/6 |
| Word | Prepared | 6/6 | 31.4 | 53.9 | 196.3 | 6/6 |

Counting preparation, zero correct prepared replies met the deadline. The four load commits alone took 436 to 674 ms each, excluding the earlier catalog digest checks. These six tickets share history. They cannot establish production accuracy or tail latency. The Apple M4 Pro was shared with four resource probes. The client used automatic placement and did not record actual GPU layers. No promotion follows from this experiment.

## Repeat with recorded model digests

The [second qualification run](repeat/qualification.jsonl) recorded every artifact digest against the [same manifest](repeat/models.json). The [repeat](repeat/held.jsonl) reproduced all four model choices, both qualification scores per model and every held-out answer. The same six tickets were reused. This adds a timing repeat and no new accuracy cases.

| Format | Ordinary finish max | Prepared finish max | Prepared plus preparation max | Ordinary hits | Prepared hits | Serial hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Letter | 86.6 ms | 15.4 ms | 118.7 ms | 4/6 | 4/6 | 0/6 |
| Word | 87.6 ms | 15.3 ms | 109.6 ms | 6/6 | 6/6 | 3/6 |

The two launches show how much timings can vary on this shared machine. Both failed the letter accuracy requirement.

## Replay and repeat

From the repository root, replay without a model. The final command should exit unsuccessfully on this archive because four correct letters out of six score 66.

```sh
cd benches
archive=results/embedded/hosts/classify/routing
python3 -B -m hosts.route_tickets "$archive"
python3 -B -m hosts.route_tickets "$archive/repeat"
python3 -B -m hosts.route_tickets "$archive" --require-floor
```

To collect fresh results, start in the repository root. Use the Python interpreter with the local wheel installed. Set `QWEN` and `LLAMA` to the [pinned files](../../../../../fixtures/embedded/models.json). This run used wheel SHA-256 `efbfe529147e2ac7f3b1ebd4da1eebd069a36bb6c6c7e66afd7ef8fafd795394` and library SHA-256 `afb0f85cedf91d69403e260f2f2ea42907374fb299aebafcd6baa8a0d533a16f`. Keep the same library for both phases. The example uses the macOS filename.

```sh
set -eu
cargo build --offline --locked --manifest-path bindings/gen2-ffi/Cargo.toml
export GEN2_LIBRARY="$PWD/bindings/gen2-ffi/target/debug/libgen2_ffi.dylib"
export PIO_TEST_MODEL="$QWEN" PIO_TEST_SECOND_MODEL="$LLAMA"
out=$(mktemp -d)
cp benches/fixtures/embedded/models.json "$out/"
cd benches
{
  python3 -B hosts/classify.py qwen3-0.6b
  PIO_TEST_MODEL="$LLAMA" python3 -B hosts/classify.py llama-3.2-3b-instruct
  PIO_TEST_MODEL="$LLAMA" python3 -B hosts/classify.py llama-3.2-3b-instruct --words
  python3 -B hosts/classify.py qwen3-0.6b --words
} > "$out/qualification.jsonl"
python3 -B -m hosts.route_tickets "$out" --measure --require-floor
```

## Consumer check

**Neither format qualifies for distribution.** The word catalog passed its six held-out cases. When asked to route a request for a receipt, Llama answered `access`. The expected answer was `billing`. The two other new requests received the correct labels. Two correct answers out of three miss the required 80 points. These small synthetic sets expose a failure and cannot establish a population accuracy estimate.

The [review helper](../../../../../../bindings/gen2-python/README.md#review-a-selected-workload) checked each condition separately and exported only the selected Llama file, its digest, the word workload and its original score of 91 at 2,048 tokens. That file was a test candidate. Its local path stays outside the archive. The letter trial failed before export. A different native library, a changed model file, missing measured digests and an existing output file also prevented export.

The [consumer](../../../../../hosts/deployed_tickets.py) opened the full and reduced catalogs in both orders. All four runs matched on model, seed, replies, token counts and stop reasons. The [earlier binary](repeat/consumer.jsonl) and [updated development build](optimized/consumer.jsonl) each failed all four accuracy checks. The installed Node package also returned `access` for the receipt. Separate C11 and C++17 callers checked the workload, selection, score and successful load.

The updated binary ran a fresh [qualification](optimized/qualification.jsonl) using the [pinned models](optimized/models.json) before [selection](optimized/held.jsonl). On the shared M4 Pro, the slowest of the six held-out category names took 91.352 ms from submission through natural stop on an ordinary warm turn. Preparing the exact message in advance brought the maximum first text to 2.694 ms and completion to 15.344 ms. Counting preparation gave a maximum of 113.105 ms. Three of those six serial requests finished under 100 ms. The separate consumer probes took up to 25.776 ms after preparation and 158.079 ms including preparation. Fast wrong answers still count as failures.

To replay from the repository root, run the following. The last command should fail.

```sh
cd benches
archive=results/embedded/hosts/classify/routing
for run in repeat optimized
do
  python3 -B -m hosts.route_tickets "$archive/$run"
  python3 -B -m hosts.deployed_tickets "$archive/$run" --replay "$archive/$run/consumer.jsonl"
done
python3 -B -m hosts.deployed_tickets "$archive/optimized" \
  --replay "$archive/optimized/consumer.jsonl" --require-floor
```

For a new measurement, follow the collection instructions above through the qualification step. Run these commands in `benches` with the same Python installation, native library, model files and fresh output directory. The first review checks the word workload alone so that a failed letter test cannot mask the word result. Treat a failed final command as a veto on distribution.

```sh
python3 -B -m hosts.route_tickets "$out" --measure
python3 -B -m hosts.route_tickets "$out" --export words \
  --model-path "$LLAMA" --output "$out/words.json"
python3 -B -m hosts.deployed_tickets "$out" --catalog "$out/words.json" > "$out/consumer.jsonl"
python3 -B -m hosts.deployed_tickets "$out" --replay "$out/consumer.jsonl" --require-floor
```

## Opening a verified catalog

A [paired comparison](optimized/open.jsonl) timed only `ai.open(catalog)` for the same single-model Llama catalog, in a fresh Python process per sample. Both builds used the default FFI features, `CARGO_INCREMENTAL=0` and a development build. Each read and verified the same GGUF. Only the development optimization level of the existing `sha2` dependency changed. The control used level 0. The new default uses level 3. Run order was control, optimized, optimized, control.

| Build | First open | Second open |
| --- | ---: | ---: |
| Control | 10,264.1 ms | 10,250.6 ms |
| Optimized verification | 903.2 ms | 871.1 ms |

Mean open time fell by 91.4% in these two pairs. The configured binary rejected a deliberately wrong digest and returned the original selection and score for the correct file. Reproduce the control with `cargo build --manifest-path bindings/gen2-ffi/Cargo.toml --offline --locked --config 'profile.dev.package.sha2.opt-level=0'`. Save that library separately before rebuilding without the override. Time each open with the host monotonic clock and check the selected model after stopping the clock. These observations include no guarantee about cold storage or release performance.

The separate consumer runs include both catalog sizes. Times below are milliseconds. Opening includes verification. Load includes the preview and load call. The first full-catalog load on the earlier binary was unusually slow. Its cause is unknown.

| Native library | Catalog | Open, in run order | Load, in run order |
| --- | --- | ---: | ---: |
| Earlier | Both models | 12,398 / 12,417 | 10,906 / 437 |
| Earlier | Llama | 10,297 / 10,438 | 382 / 402 |
| Updated | Both models | 1,072 / 1,088 | 543 / 417 |
| Updated | Llama | 927 / 929 | 421 / 399 |

The updated native library SHA-256 is `385f8326faf5a392a7b3b05d653a54f79d1b6c2228071d56092ade889abd700a`. Collection used wheel `fec3ca9df1e92eaf2200093a28b3cd14988807fbc32a8cdcb0ed63c86e72f60c`. After tightening report checks, wheel `195be768ede1dffabf1cf3e2b459936f4a717ae4f963ff165af861f238b18960` produced byte-identical candidate JSON and repeated the 2/3 consumer result.
