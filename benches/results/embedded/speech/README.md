# Speech admission under emergency pressure

Gen2 refused new and queued Bark recordings after the host reported emergency pressure. The active recording finished. On the same loaded worker a short recording succeeded after the recovery hold. In [eight mixed launches](mixed.jsonl) speech shutdown released exactly 4,096 MiB of managed memory each time. The ledger returned to zero after final eviction. Metal retained 640 KiB above the initial reading after the runtime dropped.

## Admission and lifetime

The [Bark test](../../../../tests/bark_native.rs) ran a 60-second silent recording on a loaded worker at its 4,096 MiB budget. Before the fix a second request hit its 250 ms deadline. It now returns `SpeechError::ResourceLimit` during emergency pressure and during the five-second recovery hold. The original job completed encoder work and reported 60 seconds. After recovery the worker transcribed 20 ms of silence. Peak RSS was 1,687.36 MiB in this launch. Shutdown allowed a new reservation for the full budget.

The [worker test](../../../../src/speech/worker.rs) held the activation lock while placing a job in the queue, published the emergency signal, then released the lock. Before the fix that job produced a transcript. It now fails before native execution. The [audio test](../../../../src/speech/audio.rs) gave a 320-sample clip storage for 2,000,000 samples. The clip now retains space for 320. At the 60-second limit the maximum queued and active PCM payload is 65 × 960,000 × 4 bytes. This fits the existing [speech allowance](../../../../tools/bark/README.md). These checks cover normalized inputs inside Gen2. They exclude copies held by the caller and preprocessing before submission.

A separate [finalization test](../../../../src/api/runtime.rs) paused the worker after it dropped native sessions and before it dropped the actual speech reservation. While the worker was stopping, the runtime refused another 1 MiB even before the emergency signal. An emergency trim preserved the full 4,096 MiB charge. Releasing the gate and waiting for shutdown returned the ledger to zero. Emergency pressure continued to block new reservations. This test exercises Bark teardown.

## Shared runtime

The [mixed test](../../../../tests/diarization_mixed_native.rs) loads chat and diarization in both orders, runs chat, then loads decisions and speech. These loads fill the budget and evict the idle chat model. The test verifies refusal to restore chat, runs each of the three remaining models and signals emergency pressure. After speech shutdown the other two reservations stay charged. A 1 MiB reservation still fails while the emergency is active. Once normal pressure and the recovery hold allow admission, chat reloads and returns the original text. The test shuts down the other models, reloads the diarizer, releases it and evicts chat. It restores chat alone, checks the text again, evicts it and drops the handles and runtime.

Each row covers four fresh release processes, two per load order. Managed amounts and maximum resident set size are in MiB. RSS shows the median and range of the four process maxima from `/usr/bin/time -l`.

| Decision model | Full budget | After speech shutdown | Chat restored | Final ledger | RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Laya English | 9,216 | 5,120 | 7,348 | 0 | 2,813.23 (2,812.31–2,817.12) |
| Synthetic fixture | 5,121 | 1,025 | 3,253 | 0 | 1,350.14 (1,347.59–1,352.09) |

The [Metal probe](../../../../tests/support/metal.rs) first verified a 4 MiB allocation and released it. Across all runs the default device reported 80 KiB before model loads, 873.58 MiB with chat resident and 720 KiB after either eviction and after dropping the runtime. These are checkpoints. They can miss peaks, and the device allocation can overlap process RSS. The repeated eviction showed no further increase at these checkpoints. The direct backend control below reproduces the same remaining allocation. Its owner and long-run behavior remain open. The test establishes neither 72-hour stability nor model accuracy.

## Decision and diarization workers

The [extended mixed test](../../../../tests/diarization_mixed_native.rs) opened a NeMo stream before emergency pressure. It pushed half a second of silence on each side of the signal. The one-second stream finished with the same frame count and turns as the initial recording. Before the fix, a new decision, a new recording and a new stream all started during the emergency. The updated workers refused all three requests during pressure and again during the recovery hold.

In [eight fresh processes](activation.jsonl) the workers recovered without reloading Laya or NeMo. The new recording and stream matched the initial native frame count. The decision returned the original answer including probabilities. Each run restored the chat reply, released all charges, and left Metal 640 KiB above the initial reading. The median peak process RSS across four runs per decision model was 2,817.21 MiB (2,814.30–2,819.62) for English and 1,349.92 MiB (1,349.09–1,351.88) for the smoke fixture. The [same commands and fixtures](#reproduce) apply. These rows label the first pass `fixed` and the reverse pass `show`. The one-second silent clip tests lifetime and transport, without establishing speaker accuracy.

The [decision tests](../../../../src/decision/worker.rs) held one active call while a batch and a long scan waited. Only the active call reached the backend. Separate shutdown checks observed a queued job's cancellation token at the instant the reservation dropped. Previously the token survived release. Both shutdown paths now drop the queued job first. The [native diarization test](../../../../src/diarization/worker.rs) held the worker's activation lock for a recording and a stream in turn. Both returned a typed refusal, freed the slot and retained the 1,024 MiB model reservation until shutdown.

```sh
cargo test --locked --offline --no-default-features --lib decision::worker::tests
cargo test --locked --offline --no-default-features --features backend-diar-nemo \
  --lib emergency_after_slot_claim_rejects_recordings_and_streams -- --ignored
```

## Reproduce

Run from the repository root. Set `GEN2_CHAT_GGUF`, `GEN2_NEMOTRON_ASSETS`, `GEN2_NEMO_LIBRARY`, `GEN2_BARK_BUNDLE`, `GEN2_ORT_LIBRARY` and `GEN2_LAYA_BUNDLE` to local paths. Use the [pinned CPU SDK](../../../../tools/nemotron-diarization/runtime.lock.json). An initial trial with a separate local pooled CPU build failed the native frame-count check. The recorded runs used the CPU library found in the build directory of checkout `083861c241061562b8ec29eb06d7f6cdc3af8775`. The library digest below identifies the binary. Its source provenance has not been independently verified.

```bash
set -euo pipefail
base=(--release --locked --offline --no-default-features)
cargo test "${base[@]}" --features asr-dynamic --lib -- --include-ignored --test-threads=1 \
    short_recording_releases_unused_input_capacity queued_recording_rechecks_pressure_before_native_execution \
    emergency_during_speech_finalization_keeps_the_charge_until_release
cargo test "${base[@]}" --features asr-dynamic --test bark_native -- --ignored --test-threads=1 \
    emergency_preserves_active_speech_and_refuses_new_audio_until_recovery \
    real_worker_bounds_queue_cancellation_shutdown_and_admission
features=backend-llamacpp,backend-diar-nemo,laya-dynamic,asr-dynamic
stage=$(mktemp -d)
cargo test "${base[@]}" --features "$features" --test diarization_mixed_native \
    --no-run --message-format=json >"$stage/build.jsonl"
exe=$(python3 -c 'import json,sys
print(next(x["executable"] for x in map(json.loads,sys.stdin)
           if x.get("executable") and x["target"]["name"]=="diarization_mixed_native"))' <"$stage/build.jsonl")
cp "$exe" "$stage/mixed"
for output in --nocapture --show-output
do
    names=(mixed_real_laya_chat_first mixed_chat_first mixed_real_laya_diarization_first mixed_diarization_first)
    if [[ $output == --show-output ]]
    then
        names=(mixed_diarization_first mixed_real_laya_diarization_first mixed_chat_first mixed_real_laya_chat_first)
    fi
    for name in "${names[@]}"
    do
        /usr/bin/time -l "$stage/mixed" --ignored --test-threads=1 "$output" --exact "$name"
    done
done
```

The shared host was a 64 GiB Apple M4 Pro on macOS 26.3 with three CPU soak pilots running. The second pass reversed the case order. Each JSON line records the test name, executable digest, RSS maximum, eight checkpoints and the allocation after drop. The `repeat` rows used `--nocapture` and the `show` rows used `--show-output`, which preserves the test result lines used by the integration evidence collector.

| Input | SHA-256 |
| --- | --- |
| Qwen3 0.6B Q4_K_M | `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a` |
| Bark manifest | `8cd94f24f677b74f9e92306039491f23e3e22863205e59a5bdda322026f98f8c` |
| Laya English manifest | `afa03f193640ee599cc9b656fd1b708fd32077864d932c8c0a5c04b62b0c5772` |
| Nemotron Q8 | `08456d9e22cd9a323c0364d98375f3746d6e68507ebb705cd46438c534c7a3a1` |
| NeMo C library | `acf2f41e39826f643ebb409c28ba7c831532a172ed344b60c96de8e931167ef2` |
| ONNX Runtime 1.24.4 | `f958c8c8f50a787f64cd13aa5f07710b97075d9869c6983dc0001d2452100eaa` |

## Metal allocation after unloading

The [control](../../../../tests/metal_lifetime.rs) ran three cycles in each of [18 fresh processes](metal.jsonl). Each row below covers three processes. Every process started at 80 KiB after the 4 MiB probe. Direct llama.cpp initialization brought the reading to 464 KiB before loading weights. Every cycle within a row gave the same post-release reading.

| Path | KV | After release | Increase over initial |
| --- | --- | ---: | ---: |
| Direct, 8 prompt tokens | F16 | 464 KiB | 384 KiB |
| Direct, 32 prompt tokens | F16 | 720 KiB | 640 KiB |
| Direct, 8 prompt tokens | Q8 | 720 KiB | 640 KiB |
| Direct, 32 prompt tokens | Q8 | 720 KiB | 640 KiB |
| Gen2, chat only | F16 | 720 KiB | 640 KiB |
| Gen2, chat only | Q8 | 720 KiB | 640 KiB |

The direct path requested a 512-token context and batch size 64, evaluated repeated “hello” tokens, then fed back seven greedy tokens. The extra 256 KiB appeared by the first single-token step with the longer F16 prompt. It was already present after the first prompt with Q8. Dropping the model and backend retained that allocation. Gen2 used a 512-token context and its own chat template, generated a nonempty answer, evicted the model and dropped the runtime. No speech or decision models ran in these controls. They compare lifetime boundaries only. The samples cannot identify a specific allocator, establish numerical equivalence or rule out later growth.

Set `PIO_TEST_MODEL` to the same Qwen GGUF. Run each mode in a separate process on macOS. Use the Bash variables from the previous block.

```bash
export PIO_TEST_MODEL="$GEN2_CHAT_GGUF"
for i in 1 2 3
do
    modes=(short runtime long)
    if (( i == 2 ))
    then
        modes=(long runtime short)
    fi
    for kv in f16 q8
    do
        for mode in "${modes[@]}"
        do
            GEN2_METAL_PATH=$mode GEN2_METAL_KV=$kv cargo test "${base[@]}" --features "$features" \
                --test metal_lifetime -- --ignored --test-threads=1 --nocapture
        done
    done
done
```

## Whisper and local generation

The [native pressure test](../../../../tests/whisper_pressure.rs) ran Qwen3 0.6B Q4_K_M on Metal with multilingual Tiny or Base Q5_1 on four CPU threads. Each profile ran in both load orders in separate release processes on the M4 Pro. Before the change the loaded Tiny handle failed to refuse an 11-second recording after emergency pressure. All four runs now refused native inference during pressure and the five-second recovery hold. Cancellation and deadline errors retained their precedence. Exact digital silence still returned immediately without a native call.

Each run checked that the transcript contained “country”, then matched both the full transcript and chat reply after recovery. The four runs had the same managed charges and Metal readings. The runtime held 2,228 MiB for chat and 384 MiB for speech. Emergency trimming removed chat alone. After recovery the test evicted chat, closed the Whisper context and reserved the other 3,712 MiB for host work. The finalization guard still blocked one more MiB and a new speech load. Dropping the guard on a different thread allowed a fresh load. Releasing everything brought the ledger to zero. Metal showed 737,280 bytes at that point, up from 81,920 with an empty runtime.

| First load | Second load | Peak process RSS in bytes |
| --- | --- | ---: |
| Qwen | Tiny | 1,147,092,992 |
| Tiny | Qwen | 1,142,800,384 |
| Qwen | Base | 1,218,985,984 |
| Base | Qwen | 1,219,870,720 |

RSS comes from `/usr/bin/time -l` on each test executable. It includes the whole process. This experiment cannot establish a smaller speech budget, isolate ownership of Metal allocations, qualify phone memory or estimate speech accuracy.

Build the [pinned shim](../../../../native/whisper/README.md) twice using the same clean upstream checkout. Use the current sources and the archived `native/whisper` directory from commit `6c55187b`. On macOS, `nm -gUj` matched all eight current exports and seven legacy exports to their respective headers. The only added symbol was `_gen2_whisper_open_tiny_v1`. Both linked only system libraries. The [compatibility test](../../../../src/whisper/mod.rs) verified the old shim rejected Tiny and released the reservation.

Set `GEN2_WHISPER_NATIVE_LIBRARY` and `GEN2_WHISPER_LEGACY_LIBRARY` to those dylibs. Set `GEN2_WHISPER_TINY_MODEL` and `GEN2_WHISPER_BASE_MODEL` to the pinned weights. Use the upstream `samples/jfk.wav` from that same checkout. Convert each mono 16 kHz signed little-endian 16-bit sample to a little-endian float divided by 32,768. Point `GEN2_WHISPER_TEST_PCM` at the 176,000 raw floats. The PCM SHA-256 was `ebd52851100536db02d12c49fddd010372dcdc70243562e057553d476b706ae0`. Set `PIO_TEST_MODEL` to the Qwen GGUF with SHA-256 `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`.

```sh
cargo test --locked --offline --no-default-features --features backend-asr-whisper \
  --lib whisper::tests -- --include-ignored --test-threads=1
for test in chat_then_tiny base_then_chat chat_then_base tiny_then_chat
do
  cargo test --locked --offline --release --no-default-features \
    --features backend-llamacpp,backend-asr-whisper --test whisper_pressure \
    -- --ignored --exact "$test" --nocapture --test-threads=1
done
```
