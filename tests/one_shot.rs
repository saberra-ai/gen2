#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Model, Runtime, Session,
    advanced::runtime::KvReuse,
    model::ThinkingMode,
    planning::{Candidate, NativePhase, NativeTimings, Outcome, PrefillPolicy, Task},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{env, fs::File, io::Write, time::Instant};

fn prompt() -> String {
    format!(
        "Repeat this sequence. Respond with only the sequence.\n{}",
        ["apple"; 16].join(" ")
    )
}

fn context_us(native: &NativeTimings, expected_calls: Option<u64>) -> Option<u64> {
    // The control revision predates the ContextCreate variant.
    let timing = native
        .iter()
        .find(|(phase, _)| phase.as_str() == "context_create")
        .map(|(_, timing)| timing);
    if let Some(calls) = expected_calls {
        assert_eq!(timing.map_or(0, |t| t.calls), calls);
    }
    timing.map(|t| t.total_us)
}

fn retained(model: &Model, session: &mut Session, expected_creates: Option<u64>) -> Value {
    let response = model
        .turn(session)
        .user(prompt())
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(1)
        .run()
        .unwrap();
    let report = response.execution_report().unwrap();
    let count = model.runtime().stats().active_sessions;
    let analysis = model.runtime().explain_analyze(report.request_id).unwrap();
    assert_eq!(report.outcome, Outcome::Length);
    assert_eq!(analysis.native[&NativePhase::Decode].calls, 1);
    assert!(
        analysis
            .decode
            .unwrap()
            .first_sample
            .unwrap()
            .advance_us
            .is_some()
    );
    assert_eq!(response.text(), "apple");
    json!({
        "reuse":report.kv_reuse, "sessions":count, "prompt":report.prompt_tokens,
        "elapsed_us":report.elapsed_us, "context_us":context_us(&analysis.native, expected_creates)
    })
}

#[test]
#[ignore = "pinned Metal model and fresh GEN2_ONESHOT_OUTPUT file"]
fn capped_generation() {
    let mut output = File::create_new(env::var_os("GEN2_ONESHOT_OUTPUT").unwrap()).unwrap();
    let baseline = env::var_os("GEN2_ONESHOT_BASELINE").is_some();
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
    let runtime = Runtime::builder()
        .include_meta(false)
        .prefill_policy(PrefillPolicy::FirstText)
        .execution_history(4)
        .max_active_sessions(2)
        .resident_memory_budget_mb(4096)
        .catalog([candidate])
        .build()
        .unwrap();
    let model = runtime
        .auto()
        .task(Task::Assistant)
        .context(4096)
        .load()
        .unwrap();
    let device = model.info().offload.unwrap();
    assert!(device.layers > 0 && device.backend.as_deref() == Some("MTL"));
    let mut session = Session::new();
    let initial = retained(&model, &mut session, (!baseline).then_some(1));
    writeln!(output,"{}",json!({"model":name,"sha256":hash,"native":env!("GEN2_LLAMA_REVISION"),
        "debug":cfg!(debug_assertions),"offload":format!("{device:?}"),"baseline":baseline,"initial":initial})).unwrap();
    for trial in 0..7 {
        for cap in if trial % 2 == 0 {
            [1, 4, 16]
        } else {
            [16, 4, 1]
        } {
            let input = prompt();
            let start = Instant::now();
            let response = model
                .generate(input)
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(cap)
                .run()
                .unwrap();
            let caller_us = start.elapsed().as_micros() as u64;
            let count = runtime.stats().active_sessions;
            let barrier_us = start.elapsed().as_micros() as u64;
            let r = response.execution_report().unwrap();
            let a = runtime.explain_analyze(r.request_id).unwrap();
            assert!(a.controller.slot_released_us.is_some());
            assert_eq!(r.outcome, Outcome::Length);
            assert_eq!(r.kv_reuse, Some(KvReuse::Cold));
            assert_eq!(r.completion_tokens, Some(cap as u32));
            assert_eq!(response.text(), vec!["apple"; cap].join(" "));
            let schedule = json!(a.schedule.unwrap());
            assert_eq!(
                schedule
                    .get("one_shot")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                !baseline
            );
            assert_eq!(a.native[&NativePhase::Sampling].calls, cap as u64);
            let advances = a.native.get(&NativePhase::Decode).map_or(0, |d| d.calls);
            assert_eq!(advances, (cap - usize::from(!baseline)) as u64);
            assert_eq!(count, if baseline { 2 } else { 1 });
            let first = a.decode.unwrap().first_sample.unwrap();
            assert_eq!(first.advance_us.is_some(), baseline || cap > 1);
            let stats = a.prefill.unwrap();
            assert_eq!(stats.steps, 1);
            writeln!(output,"{}",json!({"trial":trial,"cap":cap,"id":r.request_id,"prompt":r.prompt_tokens,
                "batch":stats.batch_tokens(),"outcome":r.outcome,"one_shot":schedule.get("one_shot"),"tokens":r.completion_tokens,
                "output_sha256":hex::encode(Sha256::digest(response.text().as_bytes())),
                "context_us":context_us(&a.native, (!baseline).then_some(1)),
                "samples":a.native[&NativePhase::Sampling].calls,"advances":advances,"first":first,
                "sessions":count,"first_us":r.first_visible_us,"elapsed_us":r.elapsed_us,
                "caller_us":caller_us,"released_us":a.controller.slot_released_us,"barrier_us":barrier_us})).unwrap();
        }
    }
    let resumed = retained(&model, &mut session, (!baseline).then_some(0));
    if !baseline {
        assert!(resumed["reuse"]["WarmAppend"].as_u64().unwrap() > 0);
        assert_eq!(resumed["sessions"], 1);
    }
    writeln!(output, "{}", json!({"resumed":resumed})).unwrap();
}
