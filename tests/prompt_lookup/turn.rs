use super::*;
use gen2::{Session, planning::PromptStatus};
use serde_json::{Value, json};
use std::{io::Write, time::Duration};

pub(super) fn plain(model: &Model, chat: &mut Session, input: &str) -> Value {
    let response = model
        .turn(chat)
        .user(input)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(8)
        .run()
        .unwrap();
    let report = response.execution_report().unwrap();
    assert!(!response.text().is_empty());
    assert!(
        model
            .runtime()
            .explain_analyze(report.request_id)
            .unwrap()
            .schedule
            .unwrap()
            .prompt_lookup
            .is_none()
    );
    json!({"text":response.text(), "prompt":report.prompt_tokens, "tokens":report.completion_tokens,
        "reuse":report.kv_reuse, "outcome":report.outcome})
}

fn trial(
    model: &Model,
    prepared: bool,
    lookup: bool,
    cap: usize,
    budget: Option<Duration>,
) -> Value {
    let mut chat = Session::new();
    let seed = plain(model, &mut chat, "Reply with just OK.");
    let (input, _) = input(WORDS.len());
    let mut worker_us = 0;
    let hint = prepared.then(|| {
        let start = Instant::now();
        let hint = model.resident_prompt_hint().reasoning(ThinkingMode::Off);
        let report = hint.prepare_user_prefix(&chat, &input);
        worker_us = start.elapsed().as_micros();
        assert_eq!(report.status, PromptStatus::Prepared);
        (hint, report.tokens)
    });
    let start = Instant::now();
    let request = model
        .turn(&mut chat)
        .user(input)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(cap);
    let request = match (lookup, budget) {
        (false, _) => request,
        (true, None) => request.prompt_lookup(),
        (true, Some(limit)) => request.prompt_lookup_with_block_limit(limit),
    };
    let mut stream = request.stream().unwrap();
    let mut text = String::new();
    let mut first = None;
    let mut last = None;
    let mut gap = 0;
    for event in stream.by_ref() {
        if let Event::TextDelta(delta) = event.unwrap()
            && !delta.is_empty()
        {
            let now = start.elapsed().as_micros();
            first.get_or_insert(now);
            if let Some(previous) = last.replace(now) {
                gap = gap.max(now - previous)
            }
            text.push_str(&delta);
        }
    }
    let response = stream.finish().unwrap();
    let complete = start.elapsed().as_micros();
    let report = response.execution_report().unwrap();
    let rt = model.runtime();
    let wait = Instant::now();
    while rt
        .controller_timing(report.request_id)
        .unwrap()
        .slot_released_us
        .is_none()
    {
        assert!(wait.elapsed() < Duration::from_secs(10));
        std::thread::yield_now();
    }
    let released = start.elapsed().as_micros();
    assert_eq!(text, response.text());
    let analysis = rt.explain_analyze(report.request_id).unwrap();
    let plan = analysis.schedule.unwrap();
    assert!(!plan.one_shot && plan.context_policy.is_none());
    assert_eq!(
        plan.prompt_lookup,
        lookup.then_some(PromptLookupPolicy::TryLookup)
    );
    let Some(KvReuse::WarmAppend(reused)) = report.kv_reuse else {
        panic!("expected warm append: {report:?}")
    };
    if let Some((_, tokens)) = hint.as_ref() {
        assert_eq!(*tokens, reused)
    }
    let decode = analysis.decode.unwrap();
    let draft = decode.draft.unwrap_or_default();
    let calls = analysis.native[&NativePhase::Decode].calls;
    assert_eq!(
        analysis.native[&NativePhase::Decode].submitted_tokens,
        Some(calls + draft.verified)
    );
    assert_eq!(
        draft.accepted + calls,
        u64::from(report.completion_tokens.unwrap())
    );
    assert_eq!(draft.blocks > 0, lookup);
    if budget.is_some() && lookup {
        assert!(draft.lookup.is_some());
    }
    drop(hint);
    let next = plain(
        model,
        &mut chat,
        "Which direction is the bridge? Answer in one word.",
    );
    let row = json!({"seed":seed, "prepared":prepared,"lookup":lookup,"worker_us":worker_us,
        "text":text,"tokens":report.completion_tokens,"prompt":report.prompt_tokens,
        "outcome":report.outcome,"reused":reused,"first_us":first.unwrap(),"complete_us":complete,
        "released_us":released,"max_gap_us":gap,"calls":calls,"draft":draft,"next":next});
    assert!(next["reuse"]["WarmAppend"].as_u64().is_some(), "{row}");
    row
}

#[test]
#[ignore = "requires a pinned local Metal GGUF and fresh GEN2_LOOKUP_OUTPUT"]
fn conversational_copy() {
    let mut output = File::create_new(env::var_os("GEN2_LOOKUP_OUTPUT").unwrap()).unwrap();
    let (model, profile) = pinned(1);
    let n: usize = env::var("PIO_SCHEDULER_TRIALS").map_or(3, |n| n.parse().unwrap());
    assert!((1..=100).contains(&n));
    let mut arms = [(false, false), (true, false), (true, true), (false, true)];
    writeln!(output,"{}",json!({"model":profile.model,"sha256":profile.sha256,"native":profile.native,"device":profile.device})).unwrap();
    for i in 0..=n {
        let mut previous = None;
        for (prepared, lookup) in arms {
            let row = trial(&model, prepared, lookup, 32, None);
            writeln!(output, "{}", json!({"trial":i,"result":row})).unwrap();
            assert_eq!(row["text"], PASSAGE);
            assert_eq!(row["outcome"], "Stop");
            let answer = json!([row["seed"], row["prompt"], row["tokens"], row["next"]]);
            assert_eq!(previous.get_or_insert_with(|| answer.clone()), &answer);
        }
        arms.rotate_left(1);
    }
}

#[test]
#[ignore = "requires a pinned local Metal GGUF"]
fn capped_lookup_preserves_following_turn() {
    let (model, _) = pinned(1);
    for cap in [4, 9, 16] {
        let control = trial(&model, false, false, cap, None);
        assert_eq!(control["outcome"], "Length");
        for budget in [None, Some(Duration::from_micros(1))] {
            let row = trial(&model, false, true, cap, budget);
            for key in ["seed", "text", "prompt", "tokens", "outcome", "next"] {
                assert_eq!(control[key], row[key], "{key} cap {cap}")
            }
        }
    }
}

#[test]
#[ignore = "requires a pinned local Metal GGUF"]
fn cancelled_lookup_rebuilds_from_committed_history() {
    use gen2::output::FinishReason;
    let (model, _) = pinned(1);
    let rt = model.runtime();
    for (drop_reader, lookup) in [(false, true), (true, false), (true, true)] {
        let mut chat = Session::new();
        let turn = model
            .turn(&mut chat)
            .user(repeat("apple", 128))
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(128);
        let id = turn.request_id().unwrap();
        let mut stream = if lookup { turn.prompt_lookup() } else { turn }
            .stream()
            .unwrap();
        let mut seen = String::new();
        for event in stream.by_ref() {
            if let Event::TextDelta(t) = event.unwrap() {
                seen.push_str(&t);
                if seen.split_whitespace().count() >= 6 {
                    break;
                }
            }
        }
        assert!(seen.split_whitespace().count() >= 6);
        assert!(["apple"; 128].join(" ").starts_with(&seen));
        if drop_reader {
            drop(stream)
        } else {
            stream.canceller().cancel();
            let reply = stream.finish().unwrap();
            assert_eq!(reply.finish_reason(), &FinishReason::Cancelled);
            assert!(reply.text().starts_with(&seen));
            assert!(reply.stats().execution().spec_accepted > 0);
        }
        let start = Instant::now();
        while rt.controller_timing(id).unwrap().slot_released_us.is_none() {
            assert!(start.elapsed() < Duration::from_secs(5));
            std::thread::yield_now();
        }
        assert_eq!(rt.stats().active_sessions, 0);
        assert_eq!(chat.messages().len(), if drop_reader { 1 } else { 2 });
        let mut fresh = Session::from_messages(chat.messages().iter().cloned());
        let query = "What fruit was repeated? Answer with one word.";
        let after = plain(&model, &mut chat, query);

        let control = plain(&model, &mut fresh, query);
        assert_eq!(after["reuse"], "Cold");
        assert_eq!(
            after["text"]
                .as_str()
                .unwrap()
                .trim()
                .trim_end_matches('.')
                .to_ascii_lowercase(),
            "apple"
        );
        for k in ["text", "prompt", "tokens", "outcome"] {
            assert_eq!(after[k], control[k])
        }
    }
}
