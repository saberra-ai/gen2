//! Public runtime admission across chat and all local inference operations.
#![cfg(all(
    feature = "backend-diar-nemo",
    feature = "asr-dynamic",
    feature = "laya-dynamic",
    feature = "backend-llamacpp"
))]
use gen2::{
    Runtime,
    diarization::{Audio, DiarizationError, LoadOptions},
    planning::{HostSignals, Pressure},
    speech::SpeechError,
};
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[path = "support/metal.rs"]
mod metal;

#[test]
#[ignore = "requires GEN2_NEMOTRON_ASSETS, GEN2_NEMO_LIBRARY, GEN2_BARK_BUNDLE, GEN2_ORT_LIBRARY, GEN2_CHAT_GGUF; fresh process"]
fn mixed_chat_first() {
    mixed(true, false);
}

#[test]
#[ignore = "requires GEN2_NEMOTRON_ASSETS, GEN2_NEMO_LIBRARY, GEN2_BARK_BUNDLE, GEN2_ORT_LIBRARY, GEN2_CHAT_GGUF; fresh process"]
fn mixed_diarization_first() {
    mixed(false, false);
}

#[test]
#[ignore = "same native variables plus GEN2_LAYA_BUNDLE for actual Laya weights; fresh process"]
fn mixed_real_laya_chat_first() {
    mixed(true, true);
}

#[test]
#[ignore = "same native variables plus GEN2_LAYA_BUNDLE for actual Laya weights; fresh process"]
fn mixed_real_laya_diarization_first() {
    mixed(false, true);
}

fn mixed(chat_first: bool, real_laya: bool) {
    let allocated = metal::allocation_probe();
    let assets = std::env::var("GEN2_NEMOTRON_ASSETS").unwrap();
    let library = std::env::var("GEN2_NEMO_LIBRARY").unwrap();
    let bark = std::env::var("GEN2_BARK_BUNDLE").unwrap();
    let ort = PathBuf::from(std::env::var("GEN2_ORT_LIBRARY").unwrap());
    let chat_path = std::env::var("GEN2_CHAT_GGUF").unwrap();
    let laya_bundle = if real_laya {
        PathBuf::from(std::env::var("GEN2_LAYA_BUNDLE").expect("actual Laya bundle required"))
    } else {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/laya/smoke")
    };
    let laya_mb = gen2::decision::LayaBundle::open(&laya_bundle)
        .unwrap()
        .manifest()
        .envelope
        .reservation_mb;
    // Fill the exact aggregate budget so chat restoration must be refused.
    let budget = 4096 + 1024 + laya_mb;
    let runtime = Runtime::builder()
        .resident_memory_budget_mb(budget)
        .build()
        .unwrap();
    let observe = |phase| {
        let ledger = runtime.admission_ledger().unwrap();
        assert!(ledger.total_mb.unwrap() <= budget);
        println!(
            "usage {}",
            serde_json::json!({
                "phase": phase, "metal_bytes": allocated(), "budget_mb": budget,
                "total_mb": ledger.total_mb, "speech_mb": ledger.speech_reserved_mb,
                "chat_mb": ledger.resident_models_mb, "laya_mb": ledger.decision_reserved_mb,
                "diarization_mb": ledger.diarization_reserved_mb
            })
        );
    };
    observe("empty");
    let (chat, diarizer) = if chat_first {
        let chat = runtime.load(&chat_path).unwrap();
        (
            chat,
            runtime
                .load_diarizer(&assets, LoadOptions::cpu(&library))
                .unwrap(),
        )
    } else {
        let diarizer = runtime
            .load_diarizer(&assets, LoadOptions::cpu(&library))
            .unwrap();
        (runtime.load(&chat_path).unwrap(), diarizer)
    };
    let generate = || {
        chat.generate("Reply with the single word hello.")
            .max_tokens(8)
            .temperature(0.)
            .run()
    };
    let first = generate().unwrap();
    assert!(!first.text().is_empty());
    observe("initial");
    let laya = runtime
        .load_decider(
            &laya_bundle,
            gen2::decision::LoadOptions {
                native_library: Some(ort.clone()),
                ..Default::default()
            },
        )
        .unwrap();
    let speech = runtime
        .load_transcriber(
            &bark,
            gen2::speech::LoadOptions {
                native_library: Some(ort),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(runtime.stats().estimated_resident_mb, budget);
    assert!(!runtime.residency().is_resident(chat.id()));
    assert!(matches!(
        generate(),
        Err(gen2::Error::Diarization(DiarizationError::ResourceLimit(_)))
    ));
    assert!(matches!(
        runtime.load_diarizer(&assets, LoadOptions::cpu(&library)),
        Err(gen2::Error::Diarization(DiarizationError::ResourceLimit(_)))
    ));
    assert_eq!(runtime.diarization_reserved_mb(), 1024);
    let recording = || {
        diarizer.diarize(
            Audio::mono_16khz(vec![0.; 16000]).unwrap(),
            Default::default(),
        )
    };
    let baseline = recording().unwrap();
    assert!(baseline.turns.is_empty());
    let decide = || {
        laya.decide(
            gen2::decision::DecisionRequest::text("a b")
                .question("q", gen2::decision::Question::yes_no("a?")),
            Default::default(),
        )
    };
    let answers = decide().unwrap().answers;
    assert_eq!(answers.len(), 1);
    let refused = || {
        let errors = (
            decide().err().map(|e| e.code()),
            recording().err().map(|e| e.code()),
            diarizer
                .start_stream(Default::default())
                .err()
                .map(|e| e.code()),
        );
        assert_eq!(
            errors,
            (
                Some("decision_resource_limit"),
                Some("diarization_resource_limit"),
                Some("diarization_resource_limit"),
            )
        );
    };
    let transcribe = || {
        speech.transcribe(
            gen2::speech::Audio::mono_16khz(vec![0.; 320]).unwrap(),
            Default::default(),
        )
    };
    transcribe().unwrap();
    let mut active = diarizer.start_stream(Default::default()).unwrap();
    active.try_push(vec![0.; 8000], 16000).unwrap();
    let mut emergency = HostSignals::at(Instant::now());
    emergency.pressure = Some(Pressure::Emergency);
    assert!(runtime.update_host_signals(emergency));
    assert_eq!(runtime.trim_idle().unwrap(), 0);
    active.try_push(vec![0.; 8000], 16000).unwrap();
    let completed = active.finish().unwrap();
    assert_eq!(completed.audio_duration_seconds, 1.);
    assert_eq!(completed.native_frame_count, baseline.native_frame_count);
    assert_eq!(completed.turns, baseline.turns);
    drop(active);
    refused();
    assert!(matches!(transcribe(), Err(SpeechError::ResourceLimit(_))));
    assert_eq!(runtime.admission_ledger().unwrap().total_mb, Some(budget));
    observe("emergency");
    speech.shutdown();
    let after = runtime.admission_ledger().unwrap();
    assert_eq!(after.speech_reserved_mb, 0);
    assert_eq!(after.decision_reserved_mb, laya_mb);
    assert_eq!(after.diarization_reserved_mb, 1024);
    assert_eq!(after.total_mb, Some(budget - 4096));
    observe("speech_released");
    assert!(runtime.reserve_working_memory(1).is_err());
    let mut normal = HostSignals::at(Instant::now());
    normal.pressure = Some(Pressure::Normal);
    assert!(runtime.update_host_signals(normal));
    refused();
    let limit = Instant::now() + Duration::from_secs(7);
    while runtime.host_state().cooling_down {
        assert!(Instant::now() < limit);
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(generate().unwrap().text(), first.text());
    assert_eq!(
        recording().unwrap().native_frame_count,
        baseline.native_frame_count
    );
    let mut restored = diarizer.start_stream(Default::default()).unwrap();
    restored.try_push(vec![0.; 16000], 16000).unwrap();
    assert_eq!(
        restored.finish().unwrap().native_frame_count,
        baseline.native_frame_count
    );
    drop(restored);
    assert_eq!(
        serde_json::to_value(decide().unwrap().answers).unwrap(),
        serde_json::to_value(answers).unwrap()
    );
    observe("restored");
    diarizer.shutdown();
    laya.shutdown();
    assert_eq!(runtime.diarization_reserved_mb(), 0);
    assert_eq!(runtime.decision_reserved_mb(), 0);
    let reloaded = runtime
        .load_diarizer(&assets, LoadOptions::cpu(&library))
        .unwrap();
    reloaded
        .diarize(
            Audio::mono_16khz(vec![0.; 320]).unwrap(),
            Default::default(),
        )
        .unwrap();
    reloaded.shutdown();
    assert_eq!(runtime.diarization_reserved_mb(), 0);
    runtime.evict(&chat).unwrap();
    assert_eq!(runtime.admission_ledger().unwrap().total_mb, Some(0));
    observe("released");
    assert_eq!(generate().unwrap().text(), first.text());
    observe("chat_only");
    runtime.evict(&chat).unwrap();
    assert_eq!(runtime.admission_ledger().unwrap().total_mb, Some(0));
    observe("released_again");
    drop((first, chat, speech, diarizer, reloaded, laya, runtime));
    println!("after_drop_metal_bytes={:?}", allocated());
}
