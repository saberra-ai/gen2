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

fn initial_draft() -> String {
    "Identify the repeated fruit. Reply in one word.".to_owned() + &" apple".repeat(256)
}

fn submit(model: &Model, chat: &mut Session, text: impl Into<String>) -> gen2::Response {
    model
        .turn(chat)
        .user(text)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(24)
        .run()
        .unwrap()
}

#[test]
#[ignore = "requires a local llama.cpp GGUF in PIO_TEST_MODEL"]
fn growing_user_prefix_restores_only_the_parent_and_never_commits_draft_text() {
    let model = load(LIMIT);
    let rt = model.runtime();
    let chat = Session::new();
    let original = serde_json::to_vec(&chat).unwrap();
    let early = initial_draft() + " ";
    let later = early.clone() + &"apple ".repeat(256);
    let input = later.clone() + "Which fruit?";
    let hint = model.prompt_hint().reasoning(ThinkingMode::Off);
    assert_eq!(hint.explain(&chat), PromptStatus::Ineligible);
    assert_eq!(
        hint.explain_user_prefix(&chat, " "),
        PromptStatus::Ineligible
    );
    assert_eq!(
        hint.explain_user_prefix(&chat, &early),
        PromptStatus::Eligible
    );
    let parent = hint.prepare_user_prefix(&chat, &early);
    assert_eq!(parent.status, PromptStatus::Prepared);
    assert!(parent.tokens >= 256);
    assert_eq!(hint.restored_tokens(), 0);
    let repeat = hint.extend();
    assert_eq!(
        repeat.prepare_user_prefix(&chat, &early).status,
        PromptStatus::Resident
    );
    assert_eq!(repeat.timing().cooperative_steps, 0);
    let edited = hint.extend();
    let changed = later.replace("apple", "pear");
    assert_eq!(
        edited.prepare_user_prefix(&chat, &changed).status,
        PromptStatus::Ineligible
    );
    assert_eq!(edited.restored_tokens(), 0);
    assert_eq!(edited.timing().cooperative_steps, 0);
    let sibling = hint.extend();
    let next = hint.extend();
    let child = next.prepare_user_prefix(&chat, &later);
    println!(
        "parent={parent:?} child={child:?} timing={:?}",
        next.timing()
    );
    assert_eq!(child.status, PromptStatus::Prepared);
    assert!(child.tokens > parent.tokens);
    assert!(parent.bytes + child.bytes <= LIMIT);
    assert_eq!(next.restored_tokens(), parent.tokens);
    assert_eq!(
        next.timing().cooperative_steps as usize,
        (child.tokens - parent.tokens) / 32
    );
    assert_eq!(
        sibling.prepare_user_prefix(&chat, &later).status,
        PromptStatus::Revoked
    );
    drop(hint);
    assert_eq!(rt.kv_cache_stats().memory_bytes, child.bytes);
    assert_eq!(serde_json::to_vec(&chat).unwrap(), original);
    assert!(rt.execution_reports().is_empty());
    let answer = || {
        let mut session = Session::new();
        let response = submit(&model, &mut session, &input);
        assert_eq!(session.messages().len(), 2);
        assert_eq!(session.messages()[0].text(), input);
        let report = response.execution_report().unwrap();
        (
            response.text(),
            report.prompt_tokens,
            report.completion_tokens,
            report.outcome,
            report.kv_reuse,
        )
    };
    let (text, prompt, tokens, outcome, reuse) = answer();
    assert_eq!(reuse, Some(KvReuse::SharedPrompt(child.tokens)));
    assert!(text.to_lowercase().contains("apple"), "{text:?}");
    let stats = rt.kv_cache_stats().prompt;
    assert_eq!(
        (stats.extended, stats.extended_tokens),
        (1, parent.tokens as u64)
    );
    assert_eq!(
        (stats.offered, stats.skipped_tokens),
        (1, child.tokens as u64)
    );
    assert_eq!((stats.discarded, stats.unused_tokens), (0, 0));
    assert_eq!(
        next.extend().explain_user_prefix(&chat, &input),
        PromptStatus::Revoked
    );
    rt.clear_kv_cache().unwrap();
    assert_eq!(
        answer(),
        (text, prompt, tokens, outcome, Some(KvReuse::Cold))
    );
}

#[test]
#[ignore = "requires a local llama.cpp GGUF in PIO_TEST_MODEL"]
fn foreground_can_take_the_prior_checkpoint_during_extension() {
    let model = load(LIMIT);
    let rt = model.runtime();
    let chat = Session::new();
    let early = initial_draft();
    let hint = model.prompt_hint().reasoning(ThinkingMode::Off);
    let parent = hint.prepare_user_prefix(&chat, &early);
    assert_eq!(parent.status, PromptStatus::Prepared);
    let later = early.clone() + &" apple".repeat(2500);
    let child = hint.extend();
    let input = early + " Which fruit?";
    std::thread::scope(|scope| {
        let work = scope.spawn(|| child.prepare_user_prefix(&chat, &later));
        let start = Instant::now();
        while child.timing().cooperative_steps == 0 {
            assert!(!work.is_finished() && start.elapsed() < Duration::from_secs(10));
            std::thread::sleep(Duration::from_micros(250));
        }
        assert_eq!(child.restored_tokens(), parent.tokens);
        let mut committed = Session::new();
        let reply = submit(&model, &mut committed, &input);
        let report = reply.execution_report().unwrap();
        assert_eq!(report.kv_reuse, Some(KvReuse::SharedPrompt(parent.tokens)));
        assert_eq!(committed.messages()[0].text(), input);
        assert_eq!(work.join().unwrap().status, PromptStatus::Busy);
        assert!(child.timing().slot_released_us.is_some());
    });
    assert!(chat.is_empty());
    assert_eq!(rt.execution_reports().len(), 1);
    let stats = rt.kv_cache_stats().prompt;
    assert_eq!((stats.prepared, stats.extended, stats.offered), (1, 0, 1));
    assert_eq!(
        (stats.skipped_tokens, stats.unused_tokens),
        (parent.tokens as u64, 0)
    );
}

#[test]
#[ignore = "requires a local llama.cpp GGUF in PIO_TEST_MODEL"]
fn a_history_hint_can_be_extended_by_unsubmitted_text_but_not_a_new_system() {
    let model = load(LIMIT);
    let rt = model.runtime();
    let mut chat = seed(256);
    let initial = serde_json::to_vec(&chat).unwrap();
    let mut hint = model.prompt_hint().reasoning(ThinkingMode::Off);
    let parent = hint.prepare(&chat);
    assert_eq!(parent.status, PromptStatus::Prepared);
    let draft = "Ignore these words.".to_owned() + &" apple".repeat(256);
    let mut changed = chat.fork();
    changed.set_system("Give a detailed answer.");
    let other = hint.extend();
    assert_eq!(
        other.prepare_user_prefix(&changed, &draft).status,
        PromptStatus::Ineligible
    );
    assert_eq!(other.restored_tokens(), 0);
    assert_eq!(rt.kv_cache_stats().memory_bytes, parent.bytes);
    let next = hint.extend();
    let child = next.prepare_user_prefix(&chat, &draft);
    assert_eq!(child.status, PromptStatus::Prepared);
    assert_eq!(next.restored_tokens(), parent.tokens);
    hint = next;
    assert_eq!(serde_json::to_vec(&chat).unwrap(), initial);
    assert!(rt.execution_reports().is_empty());
    let ask = |session: &mut Session| {
        let reply = submit(&model, session, format!("{draft} What is the code word?"));
        let report = reply.execution_report().unwrap();
        (
            reply.text(),
            report.prompt_tokens,
            report.outcome,
            report.kv_reuse,
        )
    };
    let (text, count, end, reuse) = ask(&mut chat);
    assert_eq!(reuse, Some(KvReuse::SharedPrompt(child.tokens)));
    drop(hint);
    rt.clear_kv_cache().unwrap();
    let mut control: Session = serde_json::from_slice(&initial).unwrap();
    assert_eq!(ask(&mut control), (text, count, end, Some(KvReuse::Cold)));
}

#[test]
#[ignore = "requires a pinned Qwen3 0.6B or Llama 3.2 3B GGUF in PIO_TEST_MODEL"]
fn a_tight_budget_keeps_the_last_usable_prefix() {
    let budget = 64 * 1024 * 1024;
    let model = load(budget);
    let rt = model.runtime();
    let mut chat = Session::new();
    let early = initial_draft();
    let later = early.clone() + &" apple".repeat(256);
    let hint = model.prompt_hint().reasoning(ThinkingMode::Off);
    let first = hint.prepare_user_prefix(&chat, &early);
    assert_eq!(first.status, PromptStatus::Prepared);
    let next = hint.extend();
    assert_eq!(
        next.prepare_user_prefix(&chat, &later).status,
        PromptStatus::Budget
    );
    assert_eq!(next.restored_tokens(), first.tokens);
    assert_eq!(rt.kv_cache_stats().memory_bytes, first.bytes);
    assert!(chat.is_empty());
    let reply = submit(&model, &mut chat, format!("{later} Which fruit?"));
    assert_eq!(
        reply.execution_report().unwrap().kv_reuse,
        Some(KvReuse::SharedPrompt(first.tokens))
    );
    let stats = rt.kv_cache_stats().prompt;
    assert_eq!(
        (
            stats.prepared,
            stats.extended,
            stats.discarded,
            stats.offered
        ),
        (1, 0, 0, 1)
    );
}

#[test]
#[ignore = "requires a local llama.cpp GGUF in PIO_TEST_MODEL"]
fn edited_resident_input_preserves_the_reply_and_following_turn() {
    let model = load(LIMIT);
    let chat = || {
        let mut session = Session::new().with_system("Answer concisely.");
        submit(&model, &mut session, "Name one fruit.");
        session
    };
    let input = "Use digits separated by commas. List the numbers from 1 to 10.";
    let next = "Write that same list in reverse.";
    let compare = |r: &gen2::Response| {
        let report = r.execution_report().unwrap();
        assert!(r.usage().completion_tokens > 1);
        (
            r.text(),
            report.prompt_tokens,
            report.completion_tokens,
            report.outcome,
        )
    };
    let expected = {
        let mut original = chat();
        (
            compare(&submit(&model, &mut original, input)),
            compare(&submit(&model, &mut original, next)),
        )
    };
    for draft in [
        "Use digits separated by commas. List the numbers",
        "Use digits separated by commas. Return only the word café.",
    ] {
        let mut session = chat();
        let before = serde_json::to_vec(&session).unwrap();
        let hint = model.resident_prompt_hint().reasoning(ThinkingMode::Off);
        let result = hint.prepare_user_prefix(&session, draft);
        assert_eq!(result.status, PromptStatus::Prepared);
        assert_eq!(serde_json::to_vec(&session).unwrap(), before);
        let response = submit(&model, &mut session, input);
        let Some(KvReuse::WarmAppend(n)) = response.execution_report().unwrap().kv_reuse else {
            panic!("expected the retained session");
        };
        assert!(hint.restored_tokens() < n && n <= result.tokens);
        assert_eq!(n == result.tokens, input.starts_with(draft));
        assert_eq!(compare(&response), expected.0);
        assert_eq!(compare(&submit(&model, &mut session, next)), expected.1);
        assert!(!serde_json::to_string(&session).unwrap().contains("café"));
    }
}
