#![cfg(all(feature = "validation", feature = "backend-llamacpp"))]

#[path = "support/native_calls.rs"]
mod native_calls;

use gen2::{
    RequestSchema, Runtime, Session,
    model::ThinkingMode,
    output::FinishReason,
    planning::{Candidate, Outcome, PrefillPolicy, Task, ValidationKind, ValidationOutcome},
};
use serde_json::{Value, json};
use std::{
    env,
    fs::File,
    io::Write,
    time::{Duration, Instant},
};

const LABELS: [&str; 3] = ["green", "blue", "red"];

#[test]
#[ignore = "requires pinned GEN2_FIRST_TEXT_MODEL at PIO_TEST_MODEL and new GEN2_LABEL_OUTPUT"]
fn checked_labels() {
    let calls = native_calls::NativeCalls::install();
    let name = env::var("GEN2_FIRST_TEXT_MODEL").unwrap();
    let pins: Value =
        serde_json::from_str(include_str!("../benches/fixtures/embedded/models.json")).unwrap();
    let hash = pins[&name]["sha256"].as_str().unwrap();
    let candidate = Candidate::verified_local(
        &name,
        env::var_os("PIO_TEST_MODEL").unwrap(),
        hex::decode(hash).unwrap().try_into().unwrap(),
    )
    .unwrap();
    let mut output = File::create_new(env::var_os("GEN2_LABEL_OUTPUT").unwrap()).unwrap();
    let runtime = Runtime::builder()
        .execution_history(8)
        .resident_memory_budget_mb(4096)
        .prefill_policy(PrefillPolicy::FirstText)
        .catalog([candidate])
        .build()
        .unwrap();
    let model = runtime
        .auto()
        .task(Task::Assistant)
        .context(4096)
        .load()
        .unwrap();
    let offload = model.info().offload.unwrap();
    assert!(offload.layers > 0 && offload.backend.as_deref() == Some("MTL"));
    let schema = RequestSchema::<String>::new()
        .unwrap()
        .string_enum_at("", LABELS)
        .unwrap();

    let mut errors = 0;
    for sample in 0..=20 {
        for (case, expected) in LABELS.into_iter().enumerate() {
            let input = "Identify the repeated color in one word.".to_owned()
                + &format!(" {expected}").repeat(128);
            let mut session = Session::new();
            calls.take();
            let start = Instant::now();
            let checked = model
                .turn(&mut session)
                .user(input)
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(32)
                .prepare_request(&schema)
                .unwrap()
                .run()
                .unwrap();
            let task_us = start.elapsed().as_micros();
            let (label, response) = checked.into_parts();
            let report = response.execution_report().unwrap();
            let id = report.request_id;
            let wait = Instant::now();
            while runtime
                .controller_timing(id)
                .unwrap()
                .slot_released_us
                .is_none()
            {
                assert!(wait.elapsed() < Duration::from_secs(10));
                std::thread::yield_now();
            }
            let release_us = start.elapsed().as_micros();
            let grammar_setup_us = calls.take()["grammar_setup"];
            let analysis = runtime.explain_analyze(id).unwrap();
            let validation = analysis.validation.unwrap();
            let policy = analysis.schedule.unwrap().prefill_policy;
            assert_eq!(&analysis.report, report);
            assert!(report.plan.grammar && report.plan.full_context);
            assert_eq!(policy, PrefillPolicy::Responsive);
            assert_eq!(validation.kind, ValidationKind::Json);
            assert_eq!(validation.outcome, ValidationOutcome::Accepted);
            assert_eq!(response.finish_reason, FinishReason::Stop);
            assert_eq!(report.outcome, Outcome::Stop);
            assert!(report.prompt_tokens.unwrap() > 0);
            assert_eq!(
                serde_json::from_str::<String>(&response.text()).unwrap(),
                label
            );
            let selected = LABELS.iter().position(|&s| s == label).unwrap();
            let verified = label == expected;
            let row = json!({
                "model": name, "sha256": hash, "offload": offload,
                "native": env!("GEN2_LLAMA_REVISION"), "debug": cfg!(debug_assertions),
                "case": case, "sample": sample, "warmup": sample == 0, "verified": verified,
                "grammar_setup_us": grammar_setup_us, "selected": selected, "release_us": release_us,
                "task_us": task_us, "controller": analysis.controller, "report": report,
                "validation": validation, "policy": policy, "prefill": analysis.prefill,
                "decode": analysis.decode,
            });
            writeln!(output, "{row}").unwrap();
            errors += usize::from(!verified);
        }
    }
    assert_eq!(errors, 0, "incorrect labels");
}
