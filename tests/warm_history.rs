#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Event, Model, Priority, Runtime, Session,
    advanced::generation::Settings,
    advanced::runtime::{KvCachePolicy, KvReuse},
    model::ThinkingMode,
    planning::{Candidate, Outcome, PromptStatus, Task},
};
use serde_json::{Value, json};
use std::{
    env,
    fs::File,
    io::Write,
    time::{Duration, Instant},
};

const HISTORY: usize = 2048;
const ADDITION: usize = 32;

fn history(model: &Model, repeats: usize) -> (Session, usize) {
    let mut session = Session::new();
    let seed = "Identify the repeated fruit in one word.".to_owned() + &" apple".repeat(repeats);
    let reply = model
        .turn(&mut session)
        .user(seed)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(1)
        .run()
        .unwrap();
    assert_eq!(reply.usage().completion_tokens, 1);
    assert!(!reply.text().is_empty());
    (session, reply.usage().total_tokens() as usize)
}

struct Measurement {
    text: String,
    prompt: u32,
    completion: u32,
    visible: u64,
    reuse: Option<KvReuse>,
    sample: Value,
}

fn foreground(model: &Model, session: &mut Session, trial: usize, case: &str) -> Measurement {
    let input = " apple".repeat(ADDITION);
    let start = Instant::now();
    let mut stream = model
        .turn(session)
        .user(input)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(4)
        .stream()
        .unwrap();
    assert!(stream.any(|e| matches!(e.unwrap(), Event::TextDelta(t) if !t.is_empty())));
    let visible = start.elapsed().as_micros() as u64;
    let response = stream.finish().unwrap();
    let complete = start.elapsed().as_micros();
    let report = response.execution_report().unwrap();
    let runtime = model.runtime();
    let wait = Instant::now();
    let controller = loop {
        let clock = runtime.controller_timing(report.request_id).unwrap();
        if clock.slot_released_us.is_some() {
            break clock;
        }
        assert!(wait.elapsed() < Duration::from_secs(10));
        std::thread::yield_now();
    };
    let released = start.elapsed().as_micros();
    let text = response.text();
    assert!(matches!(report.outcome, Outcome::Length | Outcome::Stop));
    assert!(report.first_reasoning_us.is_none());
    let decode = runtime
        .explain_analyze(report.request_id)
        .unwrap()
        .decode
        .unwrap();
    let first = decode.first_sample.unwrap();
    assert!(first.sample_us + first.advance_us.unwrap() <= decode.total_us);
    let sample = json!({
        "trial":trial, "case":case, "caller_visible_us":visible,
        "controller":controller, "report":report,
        "caller_complete_us":complete,"caller_release_us":released,
        "prefill":runtime.prefill_stats(report.request_id),
        "decode":decode,
        "correct":text.trim().trim_end_matches('.').eq_ignore_ascii_case("apple"),
    });
    Measurement {
        text,
        prompt: response.usage().prompt_tokens,
        completion: response.usage().completion_tokens,
        visible,
        reuse: report.kv_reuse,
        sample,
    }
}

fn measure(
    model: &Model,
    session: &mut Session,
    trial: usize,
    case: &str,
    output: &mut File,
) -> ((String, u32), u64) {
    let result = foreground(model, session, trial, case);
    writeln!(output, "{}", result.sample).unwrap();
    if case == "rebuilt" {
        assert_eq!(result.reuse, Some(KvReuse::Cold));
    } else {
        assert!(
            matches!(result.reuse,
                    Some(KvReuse::WarmAppend(n)) if (HISTORY - ADDITION..=HISTORY).contains(&n)
            ),
            "{:?}",
            result.reuse
        );
    }
    ((result.text, result.prompt), result.visible)
}

fn warm_model(slots: usize) -> (Model, Option<Value>, usize) {
    let path = env::var_os("PIO_TEST_MODEL").unwrap();
    let builder = Runtime::builder()
        .execution_history(8)
        .max_active_sessions(slots);
    let builder = if slots == 1 {
        builder.kv_cache(KvCachePolicy::disabled())
    } else {
        builder
    };
    let (model, profile) = if let Ok(attention) = env::var("GEN2_WARM_ATTENTION") {
        let mut settings = Settings::default();
        settings.system.flash_attn = match attention.as_str() {
            "auto" => Some(true),
            "disabled" => Some(false),
            _ => panic!("expected auto or disabled"),
        };
        let pins: serde_json::Value =
            serde_json::from_str(include_str!("../benches/fixtures/embedded/models.json")).unwrap();
        let name = env::var("GEN2_FIRST_TEXT_MODEL").unwrap();
        let hash = pins[&name]["sha256"].as_str().unwrap();
        let digest = hex::decode(hash).unwrap().try_into().unwrap();
        let candidate = Candidate::verified_local(&name, path, digest).unwrap();
        let model = builder
            .settings(settings)
            .catalog([candidate])
            .build()
            .unwrap()
            .auto()
            .task(Task::Assistant)
            .context(4096)
            .load()
            .unwrap();
        let offload = model.info().offload.unwrap();
        assert!(offload.layers > 0 && offload.backend.as_deref() == Some("MTL"));
        let profile = json!({"model":name,"sha256":hash,"offload":offload,
            "native":env!("GEN2_LLAMA_REVISION"),"debug":cfg!(debug_assertions),
            "attention":attention,"history":HISTORY,"addition":ADDITION});
        (model, Some(profile))
    } else {
        assert_ne!(slots, 1, "resident_prefix requires GEN2_WARM_ATTENTION");
        (
            builder
                .build()
                .unwrap()
                .load_with(path)
                .context(4096)
                .load()
                .unwrap(),
            None,
        )
    };
    let single = history(&model, 1).1;
    assert_eq!(history(&model, ADDITION).1 - single, ADDITION - 1);
    let repeats = HISTORY - (single - 1);
    (model, profile, repeats)
}

#[test]
#[ignore = "requires a local GGUF and a new GEN2_LATENCY_OUTPUT file"]
fn retained_history() {
    let mut output = File::create_new(env::var_os("GEN2_LATENCY_OUTPUT").unwrap()).unwrap();
    let trials: usize = env::var("PIO_SCHEDULER_TRIALS").map_or(20, |n| n.parse().unwrap());
    assert!((1..=1000).contains(&trials));
    let (model, profile, repeats) = warm_model(3);
    let mut samples = [vec![], vec![], vec![]];
    let mut matches = [0, 0];
    for trial in 0..=trials {
        let (mut chat, tokens) = history(&model, repeats);
        assert_eq!(tokens, HISTORY);
        let mut rebuilt = Session::from_messages(chat.messages().iter().cloned());
        assert_eq!(chat.messages(), rebuilt.messages());
        let mut order = [("retained", &mut chat), ("rebuilt", &mut rebuilt)];
        if trial % 2 == 1 {
            order.reverse();
        }
        let mut reference = None;
        let mut retained = None;
        for (case, session) in order {
            let result = measure(&model, session, trial, case, &mut output);
            if case == "retained" {
                retained = Some(result);
            } else {
                reference = Some(result);
            }
        }
        let (expected, cold) = reference.unwrap();
        let (actual, warm) = retained.unwrap();
        drop((chat, rebuilt));
        let (mut busy, tokens) = history(&model, repeats);
        assert_eq!(tokens, HISTORY);
        let mut peers = [Session::new(), Session::new()];
        let mut streams = peers.each_mut().map(|session| {
            model
                .turn(session)
                .user("Write a long essay about the ocean.")
                .priority(Priority::Background)
                .reasoning(ThinkingMode::Off)
                .greedy()
                .max_tokens(256)
                .stream()
                .unwrap()
        });
        for stream in &mut streams {
            assert!(stream.any(|e| matches!(e.unwrap(),Event::TextDelta(t) if !t.is_empty())));
        }
        let (contended, loaded) = measure(&model, &mut busy, trial, "contended", &mut output);
        for stream in &streams {
            stream.canceller().cancel();
        }
        for stream in streams {
            assert_eq!(
                stream.finish().unwrap().execution_report().unwrap().outcome,
                Outcome::Cancelled
            );
        }
        writeln!(
            output,
            "{}",
            json!({"trial":trial,"profile":profile,"matches":[actual==expected,contended==expected]})
        )
        .unwrap();
        if trial > 0 {
            matches[0] += usize::from(actual == expected);
            matches[1] += usize::from(contended == expected);
            for (group, value) in samples.iter_mut().zip([warm, cold, loaded]) {
                group.push(value);
            }
        }
    }
    for (case, mut times) in ["retained", "rebuilt", "contended"]
        .into_iter()
        .zip(samples)
    {
        times.sort_unstable();
        println!(
            "case={case} n={trials} median_us={} p95_us={}",
            times[(trials - 1) / 2],
            times[(95 * trials).div_ceil(100) - 1]
        );
    }
    assert_eq!(matches, [trials, trials]);
}

#[test]
#[ignore = "requires a pinned local Metal GGUF and a new GEN2_LATENCY_OUTPUT file"]
fn resident_prefix() {
    let mut output = File::create_new(env::var_os("GEN2_LATENCY_OUTPUT").unwrap()).unwrap();
    let trials: usize = env::var("PIO_SCHEDULER_TRIALS").map_or(20, |n| n.parse().unwrap());
    assert!(trials > 0);
    let (model, profile, repeats) = warm_model(1);
    let draft = " apple".repeat(30);
    let edit = " apple".repeat(12) + &" orange".repeat(18);
    let mut cases = ["ordinary", "prepared", "revoked", "edited"];
    for trial in 0..=trials {
        let mut reference = None;
        let mut original = None;
        for case in cases {
            let (mut chat, tokens) = history(&model, repeats);
            assert_eq!(tokens, HISTORY);
            let before = serde_json::to_vec(&chat).unwrap();
            let mut worker_us = 0;
            let mut revoke_us = 0;
            let mut prepared = 0;
            let mut restored = 0;
            let mut timing = Value::Null;
            let hint = (case != "ordinary").then(|| {
                let prefix = if case == "edited" { &edit } else { &draft };
                let start = Instant::now();
                let hint = model.resident_prompt_hint().reasoning(ThinkingMode::Off);
                assert_eq!(
                    hint.explain_user_prefix(&chat, prefix),
                    PromptStatus::Eligible
                );
                let result = hint.prepare_user_prefix(&chat, prefix);
                worker_us = start.elapsed().as_micros();
                assert_eq!(result.status, PromptStatus::Prepared, "{result:?}");
                assert_eq!(result.bytes, 0);
                prepared = result.tokens;
                restored = hint.restored_tokens();
                timing = json!(hint.timing());
                assert!((HISTORY - ADDITION..=HISTORY).contains(&restored));
                assert!(prepared > restored);
                if case == "revoked" {
                    let start = Instant::now();
                    hint.revoke();
                    revoke_us = start.elapsed().as_micros();
                }
                hint
            });
            assert_eq!(serde_json::to_vec(&chat).unwrap(), before);
            let mut result = foreground(&model, &mut chat, trial, case);
            drop(hint);
            let sample = &mut result.sample;
            sample["profile"] = json!(profile);
            sample["answer"] = json!(result.text);
            assert_eq!(sample["correct"], true);
            sample["worker_us"] = json!(worker_us);
            sample["worker_timing"] = timing;
            sample["revoke_us"] = json!(revoke_us);
            sample["prepared_tokens"] = json!(prepared);
            sample["restored_tokens"] = json!(restored);
            sample["prompt_tokens"] = json!(result.prompt);
            sample["completion_tokens"] = json!(result.completion);
            writeln!(output, "{sample}").unwrap();
            let Some(KvReuse::WarmAppend(n)) = result.reuse else {
                panic!("{case} expected warm append, got {:?}", result.reuse);
            };
            assert!(n < result.prompt as usize);
            let baseline = if case == "ordinary" { n } else { restored };
            assert_eq!(*original.get_or_insert(baseline), baseline, "{case}");
            match case {
                "ordinary" => assert!((HISTORY - ADDITION..=HISTORY).contains(&n)),
                "prepared" => assert_eq!(n, prepared),
                "revoked" => assert_eq!(n, restored),
                "edited" => assert!(restored < n && n < prepared),
                _ => unreachable!(),
            }
            let answer = (result.text, result.prompt, result.completion);
            if let Some(expected) = &reference {
                assert_eq!(expected, &answer, "trial {trial} case {case}");
            } else {
                reference = Some(answer);
            }
        }
        cases.rotate_left(1);
    }
}
