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

#[path = "warm_history/cache.rs"]
mod cache;
#[path = "warm_history/forecast.rs"]
mod forecast;
#[path = "warm_history/growing.rs"]
mod growing;
#[path = "warm_history/message.rs"]
mod message;
#[path = "warm_history/opening.rs"]
mod opening;
#[path = "warm_history/stops.rs"]
mod stops;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[path = "warm_history/tiles.rs"]
mod tiles;

fn history(model: &Model, repeats: usize) -> (Session, usize) {
    seed_history(model, repeats, gen2::planning::PrefillPolicy::Responsive)
}

fn seed_history(
    model: &Model,
    repeats: usize,
    policy: gen2::planning::PrefillPolicy,
) -> (Session, usize) {
    let (session, reply) = seed_reply(model, repeats, policy);
    (session, reply.usage().total_tokens() as usize)
}

fn seed_reply(
    model: &Model,
    repeats: usize,
    policy: gen2::planning::PrefillPolicy,
) -> (Session, gen2::Response) {
    let mut session = Session::new();
    let seed = "Identify the repeated fruit in one word.".to_owned() + &" apple".repeat(repeats);
    let reply = model
        .turn(&mut session)
        .user(seed)
        .prefill_policy(policy)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(1)
        .run()
        .unwrap();
    assert_eq!(reply.usage().completion_tokens, 1);
    assert!(!reply.text().is_empty());
    (session, reply)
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
    let mut result = measure_response(model, session, trial, case, input, 4);
    result.sample["correct"] = json!(
        result
            .text
            .trim()
            .trim_end_matches('.')
            .eq_ignore_ascii_case("apple")
    );
    result
}

fn measure_response(
    model: &Model,
    session: &mut Session,
    trial: usize,
    case: &str,
    input: String,
    limit: usize,
) -> Measurement {
    let start = Instant::now();
    let mut stream = model
        .turn(session)
        .user(input)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(limit)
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
    warm_model_with_policy(slots, gen2::planning::PrefillPolicy::Responsive)
}

fn warm_model_with_policy(
    slots: usize,
    policy: gen2::planning::PrefillPolicy,
) -> (Model, Option<Value>, usize) {
    let path = env::var_os("PIO_TEST_MODEL").unwrap();
    let builder = Runtime::builder()
        .prefill_policy(policy)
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

#[test]
#[ignore = "requires a pinned local Metal GGUF"]
fn resident_prefix_lifecycle() {
    use gen2::planning::{HostSignals, PromptStatus::*};
    let (model, _, _) = warm_model(1);
    let runtime = model.runtime();
    let fresh = || history(&model, 96).0;
    let hint = || model.resident_prompt_hint().reasoning(ThinkingMode::Off);
    let draft = " apple".repeat(30);
    let mut chat = fresh();
    assert_eq!(hint().explain(&chat), Ineligible);
    assert_eq!(hint().explain_user_prefix(&chat.fork(), &draft), Ineligible);
    assert_eq!(hint().explain_user_prefix(&chat, ""), Ineligible);
    assert_eq!(
        hint()
            .ready_by(Instant::now())
            .explain_user_prefix(&chat, &draft),
        DeadlineExceeded
    );
    assert_eq!(
        hint()
            .reasoning(ThinkingMode::Auto)
            .explain_user_prefix(&chat, &draft),
        Ineligible
    );
    let before = serde_json::to_vec(&chat).unwrap();
    let initial = hint();
    let mut pending = initial.start_user_prefix(&chat, &draft);
    let deadline = Instant::now() + Duration::from_secs(15);
    let ready = loop {
        if let Some(report) = pending.try_finish() {
            break report;
        }
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    };
    assert_eq!(ready.status, Prepared);
    assert_eq!(pending.try_finish(), Some(ready));
    assert_eq!(pending.wait(), ready);
    assert_eq!(
        initial.extend().explain_user_prefix(&chat, &draft),
        Ineligible
    );
    assert_eq!(hint().prepare_user_prefix(&chat, &draft).status, Ineligible);
    initial.revoke();
    let next = hint();
    assert_eq!(next.prepare_user_prefix(&chat, &draft), ready);
    drop(next);
    let accepted = hint();
    assert_eq!(accepted.prepare_user_prefix(&chat, &draft), ready);
    assert_eq!(serde_json::to_vec(&chat).unwrap(), before);
    let baseline = accepted.restored_tokens();
    let response = foreground(&model, &mut chat, 0, "prepared");
    assert_eq!(response.reuse, Some(KvReuse::WarmAppend(ready.tokens)));
    let expected = response.text;
    let continue_reply = |session: &mut Session| {
        let response = model
            .turn(session)
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(4)
            .run()
            .unwrap();
        (
            response.text(),
            response.usage().prompt_tokens,
            response.execution_report().unwrap().outcome,
        )
    };
    let control = continue_reply(&mut fresh());
    for revoke in [false, true] {
        let mut chat = fresh();
        let prepared = hint();
        assert_eq!(prepared.prepare_user_prefix(&chat, &draft), ready);
        if revoke {
            prepared.revoke();
        }
        assert_eq!(continue_reply(&mut chat), control);
    }
    let mut chat = fresh();
    let cleared = hint();
    assert_eq!(cleared.prepare_user_prefix(&chat, &draft), ready);
    runtime.clear_kv_cache().unwrap();
    let result = foreground(&model, &mut chat, 0, "cleared");
    assert_eq!(result.reuse, Some(KvReuse::WarmAppend(baseline)));
    assert_eq!(result.text, expected);
    for action in ["drop", "cancel", "submit"] {
        let mut chat = fresh();
        let work = hint();
        let task = work.start_user_prefix(&chat, &" apple".repeat(1024));
        let deadline = Instant::now() + Duration::from_secs(15);
        while work.timing().cooperative_steps == 0 {
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        let before = work.timing();
        assert!(before.slot_released_us.is_none());
        let remaining = match action {
            "drop" => {
                drop(task);
                None
            }
            "cancel" => {
                work.revoke();
                assert_eq!(task.wait().status, Revoked);
                None
            }
            _ => Some(task),
        };
        let result = foreground(&model, &mut chat, 0, action);
        if let Some(pending) = remaining {
            assert_eq!(pending.wait().status, Busy);
        }
        assert!(work.timing().slot_released_us.is_some());
        assert_eq!(
            result.reuse,
            Some(KvReuse::WarmAppend(baseline)),
            "{action}"
        );
        assert_eq!(result.text, expected);
        println!("{action} {:?} reuse {:?}", work.timing(), result.reuse);
    }
    let mut chat = fresh();
    let prepared = hint();
    assert_eq!(prepared.prepare_user_prefix(&chat, &draft), ready);
    let mut power = HostSignals::at(Instant::now());
    power.power_saving = Some(true);
    assert!(runtime.update_host_signals(power));
    assert_eq!(hint().explain_user_prefix(&chat, &draft), HostBusy);
    let response = foreground(&model, &mut chat, 0, "power");
    assert_eq!(response.reuse, Some(KvReuse::WarmAppend(baseline)));
    assert_eq!(response.text, expected);
    assert_eq!(runtime.kv_cache_stats().memory_bytes, 0);
}

#[test]
#[ignore = "requires a pinned local Metal GGUF and a new GEN2_LATENCY_OUTPUT file"]
fn resident_prefix_interruptions() {
    let mut output = File::create_new(env::var_os("GEN2_LATENCY_OUTPUT").unwrap()).unwrap();
    let trials: usize = env::var("PIO_SCHEDULER_TRIALS").map_or(20, |n| n.parse().unwrap());
    assert!(trials > 0);
    let (model, profile, repeats) = warm_model(1);
    let (mut chat, tokens) = history(&model, repeats);
    assert_eq!(tokens, HISTORY);
    let before = serde_json::to_vec(&chat).unwrap();
    let draft = " apple".repeat(30);
    for trial in 0..=trials {
        for interrupt in [true, false] {
            let hint = model.resident_prompt_hint().reasoning(ThinkingMode::Off);
            let start = Instant::now();
            let pending = hint.start_user_prefix(&chat, &draft);
            let cancel = interrupt.then(|| {
                while hint.timing().cooperative_steps == 0 {
                    assert!(start.elapsed() < Duration::from_secs(15));
                    std::thread::yield_now();
                }
                std::thread::sleep(Duration::from_micros(131 * trial as u64 % 2500));
                let t = Instant::now();
                hint.revoke();
                t
            });
            let result = pending.wait();
            let end = Instant::now();
            let stats = hint.prefill_stats().unwrap();
            let clock = hint.timing();
            let sample = json!({"trial":trial, "profile":profile, "interrupt":interrupt,
                "status":format!("{:?}",result.status),"tokens":result.tokens,
                "restored":hint.restored_tokens(), "worker_us":(end-start).as_micros(),
                "cancel_to_wait_us":cancel.map(|t| (end-t).as_micros()),
                "stats":stats,"timing":clock});
            writeln!(output, "{sample}").unwrap();
            assert!((1..=8).contains(&stats.max_limited_tokens), "{sample}");
            assert_eq!(serde_json::to_vec(&chat).unwrap(), before);
            if interrupt {
                assert_eq!(result.status, PromptStatus::Revoked, "{sample}");
                assert!(clock.cancel_to_release_us.is_some());
            } else {
                assert_eq!(result.status, PromptStatus::Prepared, "{sample}");
                if trial == trials {
                    let response = foreground(&model, &mut chat, trial, "prepared");
                    assert_eq!(response.reuse, Some(KvReuse::WarmAppend(result.tokens)));
                    assert_eq!(response.sample["correct"], true);
                }
            }
        }
    }
}

#[test]
#[ignore = "requires a pinned local Metal GGUF and a new GEN2_LATENCY_OUTPUT file"]
fn resident_prefix_deadline() {
    let mut output = File::create_new(env::var_os("GEN2_LATENCY_OUTPUT").unwrap()).unwrap();
    let (model, profile, repeats) = warm_model(1);
    let mut control = foreground(&model, &mut history(&model, repeats).0, 0, "ordinary");
    let Some(KvReuse::WarmAppend(retained)) = control.reuse else {
        panic!("expected a warm control");
    };
    let (mut chat, total) = history(&model, repeats);
    assert_eq!(total, HISTORY);
    let transcript = serde_json::to_vec(&chat).unwrap();
    let draft = " apple".repeat(30);
    let mut prepare = |case: &str, trial: usize, text: &str, lead: Duration| {
        let start = Instant::now();
        let hint = model
            .resident_prompt_hint()
            .reasoning(ThinkingMode::Off)
            .ready_by(start + lead);
        let report = hint.prepare_user_prefix(&chat, text);
        let elapsed_us = start.elapsed().as_micros();
        let plan = hint.plan();
        let sample = json!({"case":case,"trial":trial,"lead_us":lead.as_micros(),
            "elapsed_us":elapsed_us,"work_us":hint.measured_work_us(),"report":report,
            "plan":plan,"restored":hint.restored_tokens(),"timing":hint.timing(),
            "stats":hint.prefill_stats()});
        writeln!(output, "{sample}").unwrap();
        assert_eq!(serde_json::to_vec(&chat).unwrap(), transcript);
        let plan = plan.unwrap_or_else(|| panic!("{sample}"));
        assert_eq!(plan.parent_tokens, retained);
        assert_eq!(plan.available_bytes, 0);
        assert_eq!(plan.incomplete, 0);
        if case == "veto" {
            assert_eq!(report.status, PromptStatus::PredictedLate, "{sample}");
            assert_eq!(plan.status, report.status);
            assert_eq!(hint.restored_tokens(), 0);
            assert_eq!(hint.timing().cooperative_steps, 0);
            assert!(hint.measured_work_us().is_none());
        } else {
            assert_eq!(report.status, PromptStatus::Prepared, "{sample}");
            assert_eq!(report.tokens, plan.prefix_tokens);
            assert_eq!(hint.restored_tokens(), retained);
            assert!(hint.measured_work_us().is_some());
        }
        plan
    };
    let long = Duration::from_secs(10);
    let initial = prepare("initial", 0, &draft, long);
    assert_eq!(initial.rewind_tokens, Some(HISTORY - retained));
    let rewind = initial.prefix_tokens - retained;
    let prior = prepare("before_clear", 0, &draft, long);
    assert_eq!(prior.rewind_tokens, Some(rewind));
    assert_eq!(prior.observations, 0);
    model.runtime().clear_kv_cache().unwrap();
    for trial in 0_usize..90 {
        let mut text = draft.clone();
        if let Some(index) = trial.checked_sub(60_usize) {
            let start = index * " apple".len();
            text.replace_range(start..start + " apple".len(), " orange");
        }
        let plan = prepare("rolling", trial, &text, long);
        assert_eq!(plan.rewind_tokens, Some(rewind));
        assert_eq!(plan.observations, trial.min(60));
        assert_eq!(plan.p95_us.is_some(), trial >= 60);
    }
    for trial in 0..2 {
        let plan = prepare("veto", trial, &draft, Duration::from_millis(20));
        assert_eq!(plan.rewind_tokens, Some(rewind));
        assert_eq!(plan.observations, 60);
    }
    let mut response = foreground(&model, &mut chat, 0, "after_veto");
    assert_eq!(response.reuse, control.reuse);
    assert_eq!(response.text, control.text);
    assert_eq!(response.prompt, control.prompt);
    assert_eq!(response.completion, control.completion);
    assert_eq!(response.sample["correct"], true);
    for measurement in [&mut control, &mut response] {
        measurement.sample["answer"] = json!(measurement.text);
        measurement.sample["prompt_tokens"] = json!(measurement.prompt);
        measurement.sample["completion_tokens"] = json!(measurement.completion);
    }
    writeln!(
        output,
        "{}",
        json!({"profile":profile,"control":control.sample,
        "after":response.sample})
    )
    .unwrap();
}
