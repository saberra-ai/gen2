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

#[test]
#[ignore = "pinned Metal model, GEN2_FIRST_TEXT_MODEL and fresh GEN2_REPLIES"]
fn multilingual_writing() {
    use gen2::planning::{PrefillPolicy, PromptStatus, TrialOutcome};
    use sha2::{Digest, Sha256};
    use std::time::Duration;
    let mut file = File::create_new(env::var_os("GEN2_REPLIES").unwrap()).unwrap();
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
        .include_meta(false)
        .catalog([candidate])
        .execution_history(8)
        .max_active_sessions(1)
        .resident_memory_budget_mb(4096)
        .prefill_policy(PrefillPolicy::FirstText)
        .build()
        .unwrap();
    let request = || {
        rt.auto()
            .task(Task::Assistant)
            .context(2048)
            .expected_output_tokens(16)
    };
    let model = request().load().unwrap();
    let offload = model.info().offload.unwrap();
    assert_eq!(offload.backend.as_deref(), Some("MTL"));
    assert_eq!(offload.layers, offload.total);
    let korean = env::var_os("GEN2_KOREAN_INSTRUCTIONS").is_some();
    let scope = CalibrationScope {
        device: offload.device.as_deref().unwrap(),
        workload: if korean {
            "poem opening, KO to KO, greedy, thinking off, one prior exchange, v1"
        } else {
            "poem opening, EN to KO, greedy, thinking off, one prior exchange, v1"
        },
    };
    let base = request()
        .calibration_key(scope, &name)
        .unwrap()
        .for_reply(16);
    assert!(base.warm);
    let mut table = Calibration::new(12);
    writeln!(file,"{}",json!({"model":name,"sha256":hash,"native":env!("GEN2_LLAMA_REVISION"),"offload":offload,
        "korean":korean, "debug":cfg!(debug_assertions),"context":base.context_tokens,"expected":base.output_tokens,"warm":base.warm})).unwrap();
    let mut ordinary = None;
    let topics = [
        "moon", "sun", "sea", "sky", "rain", "snow", "wind", "stars", "cloud", "river", "lake",
        "tree",
    ];
    for index in 0..=TRAIN + 30 {
        if index == TRAIN + 1 {
            table = Calibration::import(&table.export().unwrap(), 12).unwrap();
        }
        let member = index.saturating_sub(1);
        let topic = if member < TRAIN {
            member % 6
        } else {
            6 + member % 6
        };
        let subject = topics[topic];
        let prompt = if korean {
            format!("다음 주제로 한국어로 짧은 시를 써 주세요. 시만 출력하세요.\n주제: {subject}")
        } else {
            format!("Write a short poem about the {subject} in Korean. Only output the poem.")
        };
        for prepared in [index % 2 == 0, index % 2 != 0] {
            let mut chat = Session::new();
            let seed = model
                .turn(&mut chat)
                .user("Reply with just OK.")
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(8)
                .run()
                .unwrap();
            assert!(!seed.text().is_empty());
            let mut trial = request().calibration_trial(scope).unwrap();
            assert_eq!(trial.key().for_reply(16), base);
            let start = Instant::now();
            let hint = prepared.then(|| {
                let hint = model.resident_prompt_hint().reasoning(ThinkingMode::Off);
                assert_eq!(
                    hint.prepare_user_message(&chat, &prompt).status,
                    PromptStatus::Prepared
                );
                hint
            });
            let prep_us = hint.as_ref().map_or(0, |_| start.elapsed().as_micros());
            let turn = trial
                .reply_turn(&mut chat)
                .unwrap()
                .user(prompt.clone())
                .reasoning(ThinkingMode::Off)
                .greedy()
                .max_tokens(16);
            let forecast = match &hint {
                Some(hint) => turn.prepared_message_forecast(&table, base, hint),
                None => ordinary.and_then(|input| turn.retained_forecast(&table, base, input)),
            };
            let issued = Instant::now();
            let mut stream = turn.stream().unwrap();
            assert!(stream.any(|e| matches!(e.unwrap(),Event::TextDelta(t) if !t.is_empty())));
            let visible_us = issued.elapsed().as_micros();
            let answer = stream.finish().unwrap();
            let wall_us = issued.elapsed().as_micros();
            let all_us = start.elapsed().as_micros();
            let r = answer.execution_report().unwrap();
            let accepted = answer.text().chars().any(|c| ('가'..='힣').contains(&c))
                && !answer.text().contains('�');
            let deadline = Instant::now() + Duration::from_secs(2);
            let mut discard = Calibration::new(1);
            let training = (1..=TRAIN).contains(&index);
            let target = if training { &mut table } else { &mut discard };
            let sample = loop {
                match trial
                    .record(target, accepted, None, Default::default())
                    .unwrap()
                {
                    TrialOutcome::Pending => {
                        assert!(Instant::now() < deadline);
                        std::thread::yield_now();
                    }
                    TrialOutcome::Recorded(m) => break m,
                    other => panic!("missing observation {other:?}"),
                }
            };
            let analysis = rt.explain_analyze(r.request_id).unwrap();
            let input = analysis.retained_input().unwrap();
            let decode = analysis.decode.unwrap();
            assert!(decode.draft.is_none());
            assert_eq!(prepared, input.prompt_tokens == input.retained_tokens);
            if !prepared && training {
                ordinary = Some(input);
            }
            let key = trial.recorded_key().unwrap();
            assert!(
                target.estimate(key).is_none() && target.expected_visible_tokens(key).is_none()
            );
            writeln!(file,"{}",json!({"index":index,"topic":topic,"prepared":prepared,"prep_us":prep_us,"first_us":visible_us,"wall_us":wall_us,"all_us":all_us,
                "prompt":input.prompt_tokens,"retained":input.retained_tokens,"tokens":r.completion_tokens,"events":r.text_events,"stop":r.outcome,
                "decode":decode,"first_report_us":r.first_visible_us,"elapsed_us":r.elapsed_us,"accepted":accepted,"text_hash":hex::encode(Sha256::digest(answer.text().as_bytes())),
                "measurement":sample,"forecast":forecast})).unwrap();
        }
    }
}
