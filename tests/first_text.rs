#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Event, Model, Runtime, Session,
    advanced::runtime::KvReuse,
    model::ThinkingMode,
    planning::{Candidate, Outcome, PrefillPolicy, Task},
};
use serde_json::{Value, json};
use std::{env, fs::File, io::Write, time::Instant};

fn sample(model: &Model, session: &mut Session, case: &str) -> (String, Value) {
    let (input, limit) = match case {
        "cold" => (
            "Identify the repeated fruit in one word.".to_owned() + &" apple".repeat(512),
            4,
        ),
        "short" => (" apple".repeat(32), 4),
        "append" => (" apple".repeat(96), 4),
        "essay" => ("Write a long essay on the Amazon rainforest.".into(), 64),
        _ => unreachable!(),
    };
    let start = Instant::now();
    let mut stream = model
        .turn(session)
        .user(input)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(limit)
        .stream()
        .unwrap();
    let mut first = None;
    let mut last = 0;
    for event in &mut stream {
        if matches!(event.unwrap(), Event::TextDelta(t) if !t.is_empty()) {
            last = start.elapsed().as_micros();
            first.get_or_insert(last);
        }
    }
    let response = stream.finish().unwrap();
    let total = start.elapsed().as_micros();
    let r = response.execution_report().unwrap();
    assert!(matches!(r.outcome, Outcome::Stop | Outcome::Length));
    assert!(r.first_reasoning_us.is_none());
    assert!(!response.text().trim().is_empty());
    if matches!(case, "short" | "append") {
        assert!(matches!(r.kv_reuse, Some(KvReuse::WarmAppend(n)) if n>0));
    } else {
        assert_eq!(r.kv_reuse, Some(KvReuse::Cold));
    }
    let runtime = model.runtime();
    let plan = runtime.schedule_plan(r.request_id).unwrap();
    let wait = Instant::now();
    let prefill = loop {
        if let Some(stats) = runtime.prefill_stats(r.request_id) {
            break stats;
        }
        assert!(wait.elapsed() < std::time::Duration::from_secs(10));
        std::thread::yield_now();
    };
    let sample = json!({
        "case":case,"first_us":first.unwrap(),"last_us":last,"total_us":total,
        "id":r.request_id,"outcome":r.outcome,"prompt":r.prompt_tokens,"tokens":r.completion_tokens,
        "events":r.text_events,"reuse":r.kv_reuse,"policy":plan.prefill_policy,"prefill":prefill
    });
    (response.text(), sample)
}

fn run(model: &Model) -> Vec<(String, Value)> {
    let mut chat = Session::new();
    vec![
        sample(model, &mut chat, "cold"),
        sample(model, &mut chat, "short"),
        sample(model, &mut chat, "append"),
        sample(model, &mut Session::new(), "essay"),
    ]
}

#[test]
#[ignore = "requires a pinned Metal GGUF and a fresh output path"]
fn paired_first_text() {
    let mut output = File::create_new(env::var_os("GEN2_FIRST_TEXT_OUTPUT").unwrap()).unwrap();
    let trials: usize = env::var("PIO_SCHEDULER_TRIALS").map_or(20, |s| s.parse().unwrap());
    assert!((1..=100).contains(&trials));
    let pins: Value =
        serde_json::from_str(include_str!("../benches/fixtures/embedded/models.json")).unwrap();
    let name = env::var("GEN2_FIRST_TEXT_MODEL").unwrap();
    let hash = pins[&name]["sha256"].as_str().unwrap();
    let digest = hex::decode(hash).unwrap().try_into().unwrap();
    let candidate =
        Candidate::verified_local(&name, env::var_os("PIO_TEST_MODEL").unwrap(), digest).unwrap();
    let [standard, fast] = [PrefillPolicy::Responsive, PrefillPolicy::FirstText].map(|policy| {
        Runtime::builder()
            .execution_history(8)
            .max_active_sessions(3)
            .prefill_policy(policy)
            .catalog([candidate.clone()])
            .build()
            .unwrap()
            .auto()
            .task(Task::Assistant)
            .context(4096)
            .load()
            .unwrap()
    });
    let device = standard.info().offload.unwrap();
    assert!(device.layers > 0 && device.backend.as_deref() == Some("MTL"));
    assert_eq!(device, fast.info().offload.unwrap());
    for trial in 0..=trials {
        let fast_first = trial % 2 == 1;
        let (a, b) = if fast_first {
            let b = run(&fast);
            (run(&standard), b)
        } else {
            (run(&standard), run(&fast))
        };
        for ((reply, control), (other, optimized)) in a.into_iter().zip(b) {
            let row = json!({"trial":trial,"fast_first":fast_first,"model":name,"sha256":hash,
                "native":env!("GEN2_LLAMA_REVISION"),"debug":cfg!(debug_assertions),
                "offload":format!("{device:?}"),"control":control,"optimized":optimized,"match":reply==other});
            writeln!(output, "{row}").unwrap();
        }
    }
}
