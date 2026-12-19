#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Event, Runtime, Session,
    model::ThinkingMode,
    planning::{Calibration, CalibrationScope, Candidate, Measurement, Outcome, Task},
};
use serde_json::{Value, json};
use std::{env, fs::File, io::Write, time::Instant};

const TRAIN: usize = 60;
const CHECK: usize = 34;

fn digit(i: usize) -> usize {
    if i < TRAIN {
        i % 6
    } else {
        6 + (i - TRAIN) % 4
    }
}

#[test]
#[ignore = "pinned Metal model, GEN2_FIRST_TEXT_MODEL, GEN2_DIGIT_META and fresh GEN2_COMPLETION_OUTPUT"]
fn forecast_naturally_stopped_digits() {
    let mut file = File::create_new(env::var_os("GEN2_COMPLETION_OUTPUT").unwrap()).unwrap();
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
    assert_ne!(env::var("PIO_DISABLE_META_PROMPT").as_deref(), Ok("1"));
    let meta = env::var("GEN2_DIGIT_META")
        .unwrap()
        .parse::<bool>()
        .unwrap();
    let runtime = Runtime::builder()
        .include_meta(meta)
        .catalog([candidate])
        .execution_history(8)
        .build()
        .unwrap();
    let request = || {
        runtime
            .auto()
            .task(Task::Assistant)
            .context(2048)
            .expected_output_tokens(1)
    };
    let model = request().load().unwrap();
    let offload = model.info().offload.unwrap();
    assert_eq!(offload.backend.as_deref(), Some("MTL"));
    assert_eq!(offload.layers, offload.total);
    let key = request()
        .calibration_key(
            CalibrationScope {
                device: offload.device.as_deref().unwrap(),
                workload: "digit-v1, greedy, thinking off, fresh session, cap 8",
            },
            &name,
        )
        .unwrap();
    assert!(key.warm);
    let mut table = Calibration::new(1);
    writeln!(file,"{}",json!({"model":name,"sha256":hash,"native":env!("GEN2_LLAMA_REVISION"),"offload":offload,
        "meta":meta,"debug":cfg!(debug_assertions),"context":key.context_tokens,"expected":key.output_tokens,"warm":key.warm})).unwrap();
    for trial in 0..=TRAIN + CHECK {
        if trial == TRAIN + 1 {
            let forecast = table.reply_forecast(key);
            let linear = table
                .estimate(key)
                .and_then(|e| e.expected_duration(1))
                .map(|d| d.as_micros());
            writeln!(file, "{}", json!({"linear_us":linear,"forecast":forecast})).unwrap();
        }
        let want = digit(trial.saturating_sub(1)).to_string();
        let prompt = format!("The code is {want}. Reply with the single digit and nothing else.");
        let mut chat = Session::new();
        let start = Instant::now();
        let mut stream = model
            .turn(&mut chat)
            .user(prompt)
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(8)
            .stream()
            .unwrap();
        assert!(stream.any(|e| matches!(e.unwrap(),Event::TextDelta(s) if !s.is_empty())));
        let first = start.elapsed().as_micros();
        let reply = stream.finish().unwrap();
        let elapsed = start.elapsed().as_micros();
        let report = reply.execution_report().unwrap();
        let answer = reply.text();
        let correct = answer.trim() == want && report.outcome == Outcome::Stop;
        let sample = Measurement::visible_text(report, correct, 0, 0, None).unwrap();
        if correct {
            assert_eq!(report.completion_tokens, Some(1));
            assert!(matches!(sample, Measurement::Success(_)));
        } else {
            assert_eq!(sample, Measurement::Failed);
        }
        if (1..=TRAIN).contains(&trial) {
            table.record(key, sample).unwrap();
        }
        writeln!(file,"{}",json!({"trial":trial,"answer":answer,"correct":correct,"outcome":report.outcome,"tokens":report.completion_tokens,
            "events":report.text_events,"prompt":report.prompt_tokens,"first_us":first,"elapsed_us":elapsed,
            "report_first_us":report.first_visible_us,"report_elapsed_us":report.elapsed_us,"measurement":sample})).unwrap();
    }
}
