#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Event, Model, Runtime, Session,
    advanced::runtime::{KvCachePolicy, KvReuse},
    model::ThinkingMode,
    planning::{Candidate, PrefillPolicy, PromptStatus, Task},
};
use serde_json::{Value, json};
use std::{env, fs::File, io::Write, time::Instant};

const BUDGET: u64 = 128 * 1024 * 1024;
const LIMIT: usize = 64;

fn correct(text: &str) -> bool {
    let words = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
        .collect::<Vec<_>>();
    words == ["the", "code", "word", "is", "river"] || words == ["river"]
}

#[test]
fn checks_the_answer_instead_of_just_finding_the_word() {
    assert!(correct("The code word is **river**."));
    assert!(correct("The code word is \"river\"."));
    assert!(correct("River"));
    assert!(!correct("The code word is not river."));
    assert!(!correct("The code word is"));
}

fn sample(model: &Model, history: &[u8], route: &str) -> (String, Value) {
    let rt = model.runtime();
    rt.clear_kv_cache().unwrap();
    let mut chat: Session = serde_json::from_slice(history).unwrap();
    let before = rt.kv_cache_stats().prompt;
    let hint = model.prompt_hint().reasoning(ThinkingMode::Off);
    let mut preparation = Value::Null;
    let mut prepared = 0;
    if matches!(route, "ready" | "withdrawn") {
        let start = Instant::now();
        let result = hint.prepare(&chat);
        let us = start.elapsed().as_micros();
        assert_eq!(result.status, PromptStatus::Prepared, "{result:?}");
        assert_eq!(rt.kv_cache_stats().memory_bytes, result.bytes);
        assert_eq!(serde_json::to_vec(&chat).unwrap(), history);
        prepared = result.tokens;
        preparation = json!({"us":us,"result":result,"timing":hint.timing()});
        if route == "withdrawn" {
            hint.revoke();
            assert_eq!(rt.kv_cache_stats().memory_bytes, 0);
        }
    }
    let start = Instant::now();
    let mut stream = model
        .turn(&mut chat)
        .user("What is the code word?")
        .reasoning(ThinkingMode::Off)
        .max_tokens(LIMIT)
        .greedy()
        .stream()
        .unwrap();
    let mut first = None;
    for e in &mut stream {
        if matches!(e.unwrap(),Event::TextDelta(t) if !t.is_empty()) {
            first.get_or_insert(start.elapsed().as_micros());
        }
    }
    let response = stream.finish().unwrap();
    let total = start.elapsed().as_micros();
    let r = response.execution_report().unwrap();
    assert!(r.first_reasoning_us.is_none());
    let text = response.text();
    assert!(correct(&text), "incorrect answer");
    let stats = rt.kv_cache_stats().prompt;
    let wanted = if route == "ready" {
        KvReuse::SharedPrompt(prepared)
    } else {
        KvReuse::Cold
    };
    assert_eq!(r.kv_reuse, Some(wanted));
    let row = json!({"route":route,"correct":true,"prepare":preparation,"first_us":first.unwrap(),"total_us":total,
        "prompt":r.prompt_tokens,"tokens":r.completion_tokens,"outcome":r.outcome,"reuse":r.kv_reuse,
        "offered":stats.offered-before.offered,"discarded":stats.discarded-before.discarded,
        "skipped":stats.skipped_tokens-before.skipped_tokens,"unused":stats.unused_tokens-before.unused_tokens});
    assert_eq!(row["outcome"], "Stop", "reply did not finish naturally");
    (text, row)
}

#[test]
#[ignore = "requires pinned PIO_TEST_MODEL, GEN2_FIRST_TEXT_MODEL and fresh GEN2_PROMPT_OUTPUT"]
fn prompt_lead_time() {
    let mut output = File::create_new(env::var_os("GEN2_PROMPT_OUTPUT").unwrap()).unwrap();
    let pins: Value =
        serde_json::from_str(include_str!("../benches/fixtures/embedded/models.json")).unwrap();
    let name = env::var("GEN2_FIRST_TEXT_MODEL").unwrap();
    let hash = pins[&name]["sha256"].as_str().unwrap();
    let digest = hex::decode(hash).unwrap().try_into().unwrap();
    let candidate =
        Candidate::verified_local(&name, env::var_os("PIO_TEST_MODEL").unwrap(), digest).unwrap();
    let [ordinary, shared] = [false, true].map(|cache| {
        let builder = Runtime::builder()
            .catalog([candidate.clone()])
            .execution_history(8)
            .max_active_sessions(2)
            .prefill_policy(PrefillPolicy::FirstText);
        let policy = if cache {
            KvCachePolicy::memory("trial", BUDGET).with_shared_prompts()
        } else {
            KvCachePolicy::disabled()
        };
        builder
            .kv_cache(policy)
            .build()
            .unwrap()
            .auto()
            .task(Task::Assistant)
            .context(4096)
            .load()
            .unwrap()
    });
    let device = ordinary.info().offload.unwrap();
    assert!(device.layers > 0 && device.backend.as_deref() == Some("MTL"));
    assert_eq!(device, shared.info().offload.unwrap());
    let mut chat = Session::new().with_system("Answer concisely.");
    chat.push_user(format!(
        "The code word is river. Ignore the repeated word.{}",
        " apple".repeat(704)
    ));
    let history = serde_json::to_vec(&chat).unwrap();
    let trials: usize = env::var("PIO_SCHEDULER_TRIALS").map_or(20, |s| s.parse().unwrap());
    assert!((1..=100).contains(&trials));
    for trial in 0..=trials {
        let mut order = ["ordinary", "shared", "ready", "withdrawn"];
        order.rotate_left(trial % 4);
        if (trial / 4) % 2 == 1 {
            order.reverse();
        }
        let mut samples = vec![];
        let mut replies = vec![];
        for route in order {
            let model = if route == "ordinary" {
                &ordinary
            } else {
                &shared
            };
            let (text, row) = sample(model, &history, route);
            replies.push(text);
            samples.push(row);
        }
        assert!(
            replies.windows(2).all(|w| w[0] == w[1]),
            "different greedy replies"
        );
        let row = json!({"trial":trial,"model":name,"sha256":hash,"native":env!("GEN2_LLAMA_REVISION"),
            "offload":format!("{device:?}"),"debug":cfg!(debug_assertions),"match":replies.windows(2).all(|w|w[0]==w[1]),
            "budget":BUDGET,"limit":LIMIT,"prompt_routes":samples});
        writeln!(output, "{row}").unwrap();
    }
}

fn draft_route(
    model: &Model,
    empty: &[u8],
    route: &str,
    early: &str,
    later: &str,
    input: &str,
) -> (String, Value) {
    let rt = model.runtime();
    rt.clear_kv_cache().unwrap();
    let before = rt.kv_cache_stats().prompt;
    let mut chat: Session = serde_json::from_slice(empty).unwrap();
    let mut hint = model.prompt_hint().reasoning(ThinkingMode::Off);
    let mut preparations = Vec::new();
    let mut expected = KvReuse::Cold;
    for (i, text) in [early, later].into_iter().enumerate() {
        if route == "cold" || (route == "early" && i == 1) {
            break;
        }
        let start = Instant::now();
        let next = match (i, route) {
            (1, "extend") => Some(hint.extend()),
            (1, "replace") => {
                hint.revoke();
                Some(model.prompt_hint().reasoning(ThinkingMode::Off))
            }
            _ => None,
        };
        let worker = next.as_ref().unwrap_or(&hint);
        let result = worker.prepare_user_prefix(&chat, text);
        let us = start.elapsed().as_micros();
        let restored = worker.restored_tokens();
        let timing = worker.timing();
        assert_eq!(
            result.status,
            PromptStatus::Prepared,
            "{route} {i} {result:?}"
        );
        assert_eq!(
            timing.cooperative_steps as usize * 32 + restored,
            result.tokens
        );
        assert_eq!(rt.kv_cache_stats().memory_bytes, result.bytes);
        assert!(chat.is_empty());
        preparations.push(json!({"us":us,"restored":restored,"result":result,"timing":timing}));
        expected = KvReuse::SharedPrompt(result.tokens);
        if let Some(next) = next {
            hint = next;
        }
    }
    let start = Instant::now();
    let mut stream = model
        .turn(&mut chat)
        .user(input)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(LIMIT)
        .stream()
        .unwrap();
    assert!(stream.any(|event| matches!(event.unwrap(), Event::TextDelta(t) if !t.is_empty())));
    let first = start.elapsed().as_micros();
    let reply = stream.finish().unwrap();
    let total = start.elapsed().as_micros();
    let text = reply.text();
    let r = reply.execution_report().unwrap();
    assert_eq!(r.kv_reuse, Some(expected));
    assert_eq!(r.outcome, gen2::planning::Outcome::Stop);
    let correct = text
        .trim()
        .trim_end_matches('.')
        .eq_ignore_ascii_case("apple");
    assert!(correct, "unexpected answer: {text:?}");
    let stats = rt.kv_cache_stats().prompt;
    let row = json!({"route":route,"correct":correct,"first_us":first,"total_us":total,
        "prompt":r.prompt_tokens,"tokens":r.completion_tokens,"outcome":r.outcome,"reuse":r.kv_reuse,
        "workers":preparations,"extended":stats.extended-before.extended,
        "extended_tokens":stats.extended_tokens-before.extended_tokens,
        "offered":stats.offered-before.offered,"discarded":stats.discarded-before.discarded,
        "skipped":stats.skipped_tokens-before.skipped_tokens,"unused":stats.unused_tokens-before.unused_tokens});
    (text, row)
}

#[test]
#[ignore = "requires PIO_TEST_MODEL, GEN2_FIRST_TEXT_MODEL and fresh GEN2_GROWTH_OUTPUT"]
fn growing_prompt_latency() {
    let mut output = File::create_new(env::var_os("GEN2_GROWTH_OUTPUT").unwrap()).unwrap();
    let pins: Value =
        serde_json::from_str(include_str!("../benches/fixtures/embedded/models.json")).unwrap();
    let name = env::var("GEN2_FIRST_TEXT_MODEL").unwrap();
    let hash = pins[&name]["sha256"].as_str().unwrap();
    let candidate = Candidate::verified_local(
        &name,
        env::var_os("PIO_TEST_MODEL").unwrap(),
        hex::decode(hash).unwrap().try_into().unwrap(),
    )
    .unwrap();
    let model = Runtime::builder()
        .catalog([candidate])
        .execution_history(8)
        .max_active_sessions(2)
        .kv_cache(KvCachePolicy::memory("growing", BUDGET).with_shared_prompts())
        .build()
        .unwrap()
        .auto()
        .task(Task::Assistant)
        .context(4096)
        .load()
        .unwrap();
    let device = model.info().offload.unwrap();
    assert!(device.layers > 0 && device.backend.as_deref() == Some("MTL"));
    let early =
        "Identify the repeated fruit. Reply in one word.".to_owned() + &" apple".repeat(256) + " ";
    let later = early.clone() + &"apple ".repeat(256);
    let empty = serde_json::to_vec(&Session::new()).unwrap();
    let input = later.clone() + "Which fruit?";
    let trials: usize = env::var("PIO_SCHEDULER_TRIALS").map_or(20, |s| s.parse().unwrap());
    assert!((1..=100).contains(&trials));
    for trial in 0..=trials {
        let mut order = ["cold", "early", "extend", "replace"];
        order.rotate_left(trial % 4);
        if (trial / 4) % 2 == 1 {
            order.reverse();
        }
        let (texts, samples): (Vec<_>, Vec<_>) = order
            .into_iter()
            .map(|route| draft_route(&model, &empty, route, &early, &later, &input))
            .unzip();
        assert!(texts.windows(2).all(|t| t[0] == t[1]));
        let row = json!({"trial":trial,"model":name,"sha256":hash,"native":env!("GEN2_LLAMA_REVISION"),
            "offload":format!("{device:?}"),"debug":cfg!(debug_assertions),"match":true,
            "budget":BUDGET,"limit":LIMIT,"growth_routes":samples});
        writeln!(output, "{row}").unwrap();
    }
}
