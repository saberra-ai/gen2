#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Runtime, Session,
    advanced::runtime::{KvCachePolicy, KvReuse},
    model::ThinkingMode,
    planning::{Candidate, PromptHint, PromptStatus, Task},
};
use serde_json::{Value, json};
use std::{
    env,
    fs::File,
    io::Write,
    time::{Duration, Instant},
};

const CACHE: u64 = 128 * 1024 * 1024;
const SHORT: Duration = Duration::from_millis(50);
const LONG: Duration = Duration::from_secs(10);

fn prepare(
    hint: PromptHint,
    text: &str,
    lead: Duration,
    status: PromptStatus,
) -> (PromptHint, Value) {
    let start = Instant::now();
    let hint = hint.ready_by(start + lead);
    let report = hint.prepare_user_prefix(&Session::new(), text);
    let us = start.elapsed().as_micros();
    let plan = hint.plan();
    let timing = hint.timing();
    assert_eq!(report.status, status, "{report:?} {plan:?} {timing:?}");
    let row = json!({"lead_us":lead.as_micros(),"report":report,"plan":plan,"timing":timing,
        "elapsed_us":us,"restored":hint.restored_tokens(),"work_us":hint.measured_work_us()});
    (hint, row)
}

#[test]
#[ignore = "pinned Metal GGUF, GEN2_FIRST_TEXT_MODEL and fresh GEN2_LEAD_OUTPUT"]
fn timed_worker_predicts_from_earlier_publications() {
    let mut output = File::create_new(env::var_os("GEN2_LEAD_OUTPUT").unwrap()).unwrap();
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
    let rt = Runtime::builder()
        .catalog([candidate])
        .max_active_sessions(2)
        .execution_history(8)
        .kv_cache(KvCachePolicy::memory("lead", CACHE).with_shared_prompts())
        .build()
        .unwrap();
    let model = rt
        .auto()
        .task(Task::Assistant)
        .context(4096)
        .load()
        .unwrap();
    let device = model.info().offload.unwrap();
    assert_eq!(device.backend.as_deref(), Some("MTL"));
    assert_eq!(device.layers, device.total);
    let hint = || model.prompt_hint().reasoning(ThinkingMode::Off);
    let early =
        "Identify the repeated fruit. Reply in one word.".to_owned() + &" apple".repeat(256) + " ";
    let later = early.clone() + &"apple ".repeat(256);
    let (_, expired) = prepare(
        hint(),
        &early,
        Duration::ZERO,
        PromptStatus::DeadlineExceeded,
    );
    assert!(expired["plan"].is_null());
    assert!(expired["timing"]["started_us"].is_null());
    let (warm, _) = prepare(hint(), &early, LONG, PromptStatus::Prepared);
    drop(warm);
    rt.clear_kv_cache().unwrap();
    let (_, interrupted) = prepare(hint(), &later, SHORT, PromptStatus::DeadlineExceeded);
    assert_eq!(rt.kv_cache_stats().memory_bytes, 0);
    assert_eq!(interrupted["plan"]["status"], "Eligible");
    assert!(interrupted["timing"]["cooperative_steps"].as_u64().unwrap() > 0);
    writeln!(output,"{}",json!({"model":name,"sha256":hash,"offload":device,"debug":cfg!(debug_assertions),
        "native":env!("GEN2_LLAMA_REVISION"),"budget":CACHE,"expired":expired,"interrupted":interrupted})).unwrap();
    for i in 0..90 {
        let mut text = later.clone();
        if i >= 60 {
            // Move one different word through the suffix in the rolling forecast checks.
            let n = early.len() + (i - 60) * "apple ".len();
            text.replace_range(n..n + 5, "green");
        }
        let (parent, base) = prepare(hint(), &early, LONG, PromptStatus::Prepared);
        let (child, update) = prepare(parent.extend(), &text, LONG, PromptStatus::Prepared);
        for worker in [&parent, &child] {
            let plan = worker.plan().unwrap();
            assert_eq!(plan.observations, i.min(60));
            assert_eq!(plan.median_us.is_some(), i >= 60);
            assert!(worker.measured_work_us().is_some());
        }
        assert_eq!(
            child.restored_tokens(),
            parent.plan().unwrap().prefix_tokens
        );
        drop((parent, child));
        assert_eq!(rt.kv_cache_stats().memory_bytes, 0);
        writeln!(output, "{}", json!({"trial":i,"base":base,"update":update})).unwrap();
    }
    let (veto, first) = prepare(hint(), &early, SHORT, PromptStatus::PredictedLate);
    assert_eq!(veto.timing().cooperative_steps, 0);
    let (parent, base) = prepare(hint(), &early, LONG, PromptStatus::Prepared);
    let (child, update) = prepare(parent.extend(), &later, SHORT, PromptStatus::PredictedLate);
    for skipped in [&child, &veto] {
        let plan = skipped.plan().unwrap();
        assert_eq!(plan.status, PromptStatus::PredictedLate);
        assert!(
            plan.p95_us
                .unwrap()
                .iter()
                .all(|&t| t * 10 > plan.remaining_us * 11)
        );
    }
    assert_eq!(child.restored_tokens(), 0);
    assert_eq!(child.timing().cooperative_steps, 0);
    assert_eq!(rt.kv_cache_stats().memory_bytes, base["report"]["bytes"]);
    assert!(rt.execution_reports().is_empty());
    let submit = || {
        let mut chat = Session::new();
        let response = model
            .turn(&mut chat)
            .user(format!("{later}Which fruit?"))
            .reasoning(ThinkingMode::Off)
            .max_tokens(24)
            .greedy()
            .run()
            .unwrap();
        let report = response.execution_report().unwrap();
        assert_eq!(report.outcome, gen2::planning::Outcome::Stop);
        assert!(
            response
                .text()
                .trim()
                .trim_end_matches('.')
                .eq_ignore_ascii_case("apple")
        );
        (
            response.text(),
            report.prompt_tokens,
            report.completion_tokens,
            report.outcome,
            report.kv_reuse,
        )
    };
    let (text, prompt, tokens, outcome, reuse) = submit();
    assert_eq!(
        reuse,
        Some(KvReuse::SharedPrompt(parent.plan().unwrap().prefix_tokens))
    );
    rt.clear_kv_cache().unwrap();
    let (reset, after_clear) = prepare(hint(), &early, LONG, PromptStatus::Prepared);
    assert_eq!(reset.plan().unwrap().observations, 0);
    drop(reset);
    assert_eq!(
        submit(),
        (text, prompt, tokens, outcome, Some(KvReuse::Cold))
    );
    writeln!(
        output,
        "{}",
        json!({"veto":first,"base":base,"update":update,"reuse":reuse,"after_clear":after_clear,
        "correct":true,"matches_cold":true,"tokens":tokens,"prompt":prompt,"outcome":outcome})
    )
    .unwrap();
}
