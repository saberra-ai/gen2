#![cfg(all(feature = "backend-asr-whisper", feature = "backend-llamacpp"))]

use gen2::{
    Runtime,
    planning::{HostSignals, Pressure},
    speech::SpeechError,
    whisper::{
        Language, LoadOptions, MINIMUM_RESERVATION_MIB, ModelProfile, ResultKind, TranscribeOptions,
    },
};
use std::{
    env, fs,
    time::{Duration, Instant},
};

#[path = "support/metal.rs"]
mod metal;

#[test]
#[ignore = "requires the native Whisper fixtures and PIO_TEST_MODEL in a fresh process"]
fn chat_then_tiny() {
    mixed(ModelProfile::TinyQ5_1, true);
}

#[test]
#[ignore = "requires the native Whisper fixtures and PIO_TEST_MODEL in a fresh process"]
fn base_then_chat() {
    mixed(ModelProfile::BaseQ5_1, false);
}

#[test]
#[ignore = "requires the native Whisper fixtures and PIO_TEST_MODEL in a fresh process"]
fn chat_then_base() {
    mixed(ModelProfile::BaseQ5_1, true);
}

#[test]
#[ignore = "requires the native Whisper fixtures and PIO_TEST_MODEL in a fresh process"]
fn tiny_then_chat() {
    mixed(ModelProfile::TinyQ5_1, false);
}

fn mixed(profile: ModelProfile, chat_first: bool) {
    let allocated = metal::allocation_probe();
    let bytes = fs::read(env::var_os("GEN2_WHISPER_TEST_PCM").unwrap()).unwrap();
    let (frames, tail) = bytes.as_chunks::<4>();
    assert!(tail.is_empty());
    assert_eq!(frames.len(), 176_000);
    let samples: Vec<_> = frames.iter().copied().map(f32::from_le_bytes).collect();
    let budget = 4096;
    let runtime = Runtime::builder()
        .resident_memory_budget_mb(budget)
        .build()
        .unwrap();
    let observe = |phase: &str| {
        let ledger = runtime.admission_ledger().unwrap();
        assert!(ledger.total_mb.unwrap() <= budget);
        println!(
            "{phase} chat={} speech={} total={:?} metal={:?}",
            ledger.resident_models_mb,
            ledger.speech_reserved_mb,
            ledger.total_mb,
            allocated()
        );
    };
    let load = || {
        runtime
            .load(env::var_os("PIO_TEST_MODEL").unwrap())
            .unwrap()
    };
    let open = || {
        let key = match profile {
            ModelProfile::TinyQ5_1 => "GEN2_WHISPER_TINY_MODEL",
            ModelProfile::BaseQ5_1 => "GEN2_WHISPER_BASE_MODEL",
        };
        runtime.load_whisper_profile(
            env::var_os(key).unwrap(),
            profile,
            LoadOptions::cpu(env::var_os("GEN2_WHISPER_NATIVE_LIBRARY").unwrap()),
        )
    };
    observe("empty");
    let (chat, mut speech) = if chat_first {
        (load(), open().unwrap())
    } else {
        let speech = open().unwrap();
        (load(), speech)
    };
    let generate = || {
        chat.generate("Reply with the single word hello.")
            .max_tokens(8)
            .greedy()
            .run()
            .unwrap()
            .text()
    };
    let reply = generate();
    assert!(!reply.is_empty());
    let options = || TranscribeOptions {
        language: Language::English,
        cancellation: Default::default(),
        deadline: Instant::now() + Duration::from_secs(30),
    };
    let transcript = speech.transcribe(&samples, options()).unwrap();
    assert_eq!(transcript.kind, ResultKind::Inferred);
    assert!(transcript.text.to_ascii_lowercase().contains("country"));
    assert_eq!(runtime.speech_reserved_mb(), MINIMUM_RESERVATION_MIB);
    observe("inferred");

    let publish = |pressure| {
        let mut signals = HostSignals::at(Instant::now());
        signals.pressure = Some(pressure);
        assert!(runtime.update_host_signals(signals));
    };
    publish(Pressure::Emergency);
    runtime.trim_idle().unwrap();
    assert_eq!(
        runtime.admission_ledger().unwrap().total_mb,
        Some(MINIMUM_RESERVATION_MIB)
    );
    observe("emergency");
    let cancelled = options();
    cancelled.cancellation.cancel();
    assert!(matches!(
        speech.transcribe(&samples, cancelled),
        Err(SpeechError::Cancelled)
    ));
    let expired = TranscribeOptions {
        deadline: Instant::now(),
        ..options()
    };
    assert!(matches!(
        speech.transcribe(&samples, expired),
        Err(SpeechError::DeadlineExceeded)
    ));
    assert_eq!(
        speech.transcribe(&[0.; 1800], options()).unwrap().kind,
        ResultKind::DigitalSilence
    );
    assert!(matches!(
        speech.transcribe(&samples, options()),
        Err(SpeechError::ResourceLimit(_))
    ));
    assert!(matches!(
        open(),
        Err(gen2::Error::Speech(SpeechError::ResourceLimit(_)))
    ));
    publish(Pressure::Normal);
    assert!(matches!(
        speech.transcribe(&samples, options()),
        Err(SpeechError::ResourceLimit(_))
    ));
    let limit = Instant::now() + Duration::from_secs(7);
    while runtime.host_state().cooling_down {
        assert!(Instant::now() < limit);
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(
        speech.transcribe(&samples, options()).unwrap().text,
        transcript.text
    );
    assert_eq!(generate(), reply);
    observe("recovered");
    runtime.evict(&chat).unwrap();
    let guard = speech.close_native();
    let filler = runtime
        .reserve_working_memory(budget - MINIMUM_RESERVATION_MIB)
        .unwrap();
    assert_eq!(runtime.admission_ledger().unwrap().total_mb, Some(budget));
    assert!(runtime.reserve_working_memory(1).is_err());
    assert!(matches!(
        open(),
        Err(gen2::Error::Speech(SpeechError::ResourceLimit(_)))
    ));
    observe("finalizing");
    std::thread::spawn(move || drop(guard)).join().unwrap();
    assert_eq!(runtime.speech_reserved_mb(), 0);
    drop(open().unwrap());
    drop(filler);
    assert_eq!(runtime.admission_ledger().unwrap().total_mb, Some(0));
    observe("released");
}
