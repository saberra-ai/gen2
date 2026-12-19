#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Event, Model, Runtime, Session,
    advanced::runtime::{KvCachePolicy, KvReuse},
    model::ThinkingMode,
    planning::{HostSignals, Pressure, PromptStatus},
};
use std::time::{Duration, Instant};

const LIMIT: u64 = 128 * 1024 * 1024;

fn load(memory: u64) -> Model {
    let rt = Runtime::builder()
        .max_active_sessions(1)
        .execution_history(8)
        .kv_cache(KvCachePolicy::memory("test-scope", memory).with_shared_prompts())
        .build()
        .unwrap();
    let builder = rt
        .load_with(std::env::var_os("PIO_TEST_MODEL").unwrap())
        .context(4096);
    let model = if std::env::var_os("GEN2_PREFIX_CPU").is_some() {
        builder.gpu_layers(0).load().unwrap()
    } else {
        builder.load().unwrap()
    };
    println!("offload={:?}", model.info().offload);
    model
}

fn seed(n: usize) -> Session {
    let mut session = Session::new().with_system("Answer concisely.");
    session.push_user(format!(
        "The code word is river. Ignore the repeated word.{}",
        " apple".repeat(n)
    ));
    session
}

fn reply(model: &Model, session: &mut Session) -> (String, KvReuse, u64) {
    let start = Instant::now();
    let mut stream = model
        .turn(session)
        .user("What is the code word?")
        .reasoning(ThinkingMode::Off)
        .greedy()
        .max_tokens(8)
        .stream()
        .unwrap();
    let mut first = None;
    for event in &mut stream {
        if matches!(event.unwrap(),Event::TextDelta(t) if !t.is_empty()) {
            first.get_or_insert(start.elapsed().as_micros() as u64);
        }
    }
    let response = stream.finish().unwrap();
    assert!(!response.text().trim().is_empty());
    (
        response.text(),
        response.execution_report().unwrap().kv_reuse.unwrap(),
        first.unwrap(),
    )
}

#[test]
#[ignore = "requires a local llama.cpp GGUF in PIO_TEST_MODEL"]
fn prepare_before_user_input() {
    let model = load(LIMIT);
    let rt = model.runtime();
    let mut chat = seed(704);
    let mut control = chat.fork();
    let before = serde_json::to_vec(&chat).unwrap();
    let hint = model.prompt_hint().reasoning(ThinkingMode::Off);
    assert_eq!(hint.explain(&chat), PromptStatus::Eligible);
    assert_eq!(rt.kv_cache_stats().memory_bytes, 0);
    assert_eq!(hint.timing().started_us, None);
    let result = hint.prepare(&chat);
    println!("prepared={result:?} timing={:?}", hint.timing());
    assert_eq!(result.status, PromptStatus::Prepared);
    assert!(result.tokens >= 704 && result.bytes > 0 && result.bytes <= LIMIT);
    assert_eq!(hint.prepare(&chat), result);
    assert!(hint.timing().slot_released_us.is_some());
    assert_eq!(rt.kv_cache_stats().memory_bytes, result.bytes);
    assert_eq!(serde_json::to_vec(&chat).unwrap(), before);
    assert!(rt.execution_reports().is_empty());
    let (actual, reuse, fast) = reply(&model, &mut chat);
    assert_eq!(reuse, KvReuse::SharedPrompt(result.tokens));
    let stats = rt.kv_cache_stats().prompt;
    assert_eq!(stats.prepared, 1);
    assert_eq!(stats.offered, 1);
    assert_eq!(stats.skipped_tokens, result.tokens as u64);
    drop(hint);
    assert_eq!(rt.kv_cache_stats().prompt.unused_tokens, 0);
    rt.clear_kv_cache().unwrap();
    let (expected, reuse, cold) = reply(&model, &mut control);
    println!("cold_us={cold} prepared_us={fast} reuse={reuse:?}");
    assert!(!matches!(reuse, KvReuse::SharedPrompt(_)));
    assert_eq!(actual, expected);
}

#[test]
#[ignore = "requires a local llama.cpp GGUF in PIO_TEST_MODEL"]
fn hint_respects_revoke_edits_and_pressure() {
    let model = load(LIMIT);
    let rt = model.runtime();
    let chat = seed(512);
    let hint = model.prompt_hint().reasoning(ThinkingMode::Off);
    let prepared = hint.prepare(&chat);
    assert_eq!(prepared.status, PromptStatus::Prepared);
    let mut changed = chat.fork();
    changed.set_system("Say only a single word.");
    let (_, reuse, _) = reply(&model, &mut changed);
    assert!(!matches!(reuse, KvReuse::SharedPrompt(_)));
    assert_eq!(rt.kv_cache_stats().prompt.offered, 0);
    hint.revoke();
    let stats = rt.kv_cache_stats().prompt;
    assert_eq!(stats.discarded, 1);
    assert_eq!(stats.unused_tokens, prepared.tokens as u64);
    rt.clear_kv_cache().unwrap();
    let stale = model.prompt_hint();
    rt.clear_kv_cache().unwrap();
    assert_eq!(stale.prepare(&chat).status, PromptStatus::Revoked);
    let mut sample = HostSignals::at(Instant::now());
    sample.pressure = Some(Pressure::Severe);
    assert!(rt.update_host_signals(sample));
    assert_eq!(
        model.prompt_hint().prepare(&chat).status,
        PromptStatus::HostBusy
    );
    assert_eq!(rt.kv_cache_stats().memory_bytes, 0);
}

#[test]
#[ignore = "requires a local llama.cpp GGUF in PIO_TEST_MODEL"]
fn foreground_displaces_hint_before_single_slot_admission() {
    let model = load(LIMIT);
    let rt = model.runtime();
    let hint = model.prompt_hint().reasoning(ThinkingMode::Off);
    let large = seed(2500);
    std::thread::scope(|scope| {
        let work = scope.spawn(|| hint.prepare(&large));
        let start = Instant::now();
        while hint.timing().cooperative_steps == 0 {
            assert!(!work.is_finished() && start.elapsed() < Duration::from_secs(10));
            std::thread::sleep(Duration::from_micros(250));
        }
        let (_, reuse, _) = reply(&model, &mut Session::new());
        assert!(!matches!(reuse, KvReuse::SharedPrompt(_)));
        assert_eq!(work.join().unwrap().status, PromptStatus::Busy);
    });
    assert_eq!(rt.kv_cache_stats().prompt.prepared, 0);
    assert_eq!(rt.execution_reports().len(), 1);
    assert!(hint.timing().slot_released_us.is_some());
}

#[test]
#[ignore = "requires a local llama.cpp GGUF in PIO_TEST_MODEL"]
fn running_hint_is_revocable_and_never_wakes_evicted_weights() {
    let model = load(LIMIT);
    let rt = model.runtime();
    let large = seed(2500);
    for pressure in [false, true] {
        let hint = model.prompt_hint().reasoning(ThinkingMode::Off);
        std::thread::scope(|scope| {
            let work = scope.spawn(|| hint.prepare(&large));
            let start = Instant::now();
            while hint.timing().cooperative_steps == 0 {
                assert!(!work.is_finished() && start.elapsed() < Duration::from_secs(10));
                std::thread::sleep(Duration::from_micros(250));
            }
            assert_eq!(hint.prepare(&large).status, PromptStatus::Busy);
            if pressure {
                let mut sample = HostSignals::at(Instant::now());
                sample.thermal = Some(gen2::planning::Thermal::Fair);
                assert!(rt.update_host_signals(sample));
            } else {
                hint.revoke();
            }
            let status = work.join().unwrap().status;
            assert!(
                status == PromptStatus::Revoked || (pressure && status == PromptStatus::HostBusy),
                "{status:?}"
            );
        });
        assert!(hint.timing().slot_released_us.is_some());
        assert_eq!(rt.kv_cache_stats().memory_bytes, 0);
        assert_eq!(rt.kv_cache_stats().prompt.prepared, 0);
        assert!(rt.execution_reports().is_empty());
    }
    assert!(rt.update_host_signals(HostSignals::at(Instant::now())));
    rt.evict(&model).unwrap();
    assert_eq!(
        model.prompt_hint().prepare(&large).status,
        PromptStatus::Ineligible
    );
    assert!(!rt.residency().is_resident(model.id()));
}
