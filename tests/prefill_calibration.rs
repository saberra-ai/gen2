#![cfg(all(
    feature = "backend-llamacpp",
    target_os = "macos",
    target_arch = "aarch64"
))]

#[path = "calibration_matrix/meter.rs"]
mod meter;

use gen2::{
    Event, Model, Runtime, Session,
    model::ThinkingMode,
    planning::{
        Candidate, ExecutionAnalysis, Outcome, PrefillCalibration, PrefillFallback, PrefillPolicy,
        PrefillRecommendation, Task,
    },
};
use meter::{Meter, Reading};
use serde_json::{Value, json};
use std::{
    env,
    fs::File,
    io::Write,
    time::{Duration, Instant},
};

struct Sample {
    analysis: ExecutionAnalysis,
    text: String,
    reading: Reading,
    visible_us: u64,
    managed_mb: u64,
}

impl Sample {
    fn summary(&self) -> Value {
        let a = &self.analysis;
        json!({"id":a.report.request_id,"prompt":a.report.prompt_tokens,"reuse":a.report.kv_reuse,
            "first_us": a.report.first_visible_us, "caller_us":self.visible_us, "reading":self.reading,
            "policy":a.schedule.unwrap().prefill_policy, "stats":a.prefill, "tokens":a.report.completion_tokens,
            "managed_mb": self.managed_mb,"dispatch_fallback":a.schedule.unwrap().prefill_fallback,
            "outcome":a.report.outcome})
    }
}

enum Arm<'a> {
    Trial(PrefillPolicy),
    Measured(&'a PrefillCalibration, Duration),
}

fn sample(
    model: &Model,
    meter: &Meter,
    session: &mut Session,
    words: usize,
    arm: Arm<'_>,
) -> Sample {
    let input = "Identify the repeated fruit in one word.".to_owned() + &" apple".repeat(words);
    let window = meter.start();
    let start = Instant::now();
    let turn = model
        .turn(session)
        .user(input)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(4);
    let turn = match arm {
        Arm::Trial(p) => turn.prefill_trial(p),
        Arm::Measured(profile, budget) => turn.calibrated_prefill(profile, budget),
    };
    let mut stream = turn.stream().unwrap();
    assert!(stream.any(|e| matches!(e.unwrap(),Event::TextDelta(t) if !t.is_empty())));
    let visible_us = start.elapsed().as_micros() as u64;
    let response = stream.finish().unwrap();
    let id = response.execution_report().unwrap().request_id;
    let runtime = model.runtime();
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
    let reading = window.finish();
    let analysis = runtime.explain_analyze(id).unwrap();
    assert_eq!(analysis.report.outcome, Outcome::Stop);
    let text = response.text();
    assert!(
        text.trim()
            .trim_end_matches('.')
            .eq_ignore_ascii_case("apple"),
        "{text:?}"
    );
    let managed_mb = runtime.admission_ledger().unwrap().total_mb.unwrap();
    assert!(managed_mb <= 4096 && reading.lifetime_peak_bytes < 4096 << 20);
    Sample {
        analysis,
        text,
        reading,
        visible_us,
        managed_mb,
    }
}

#[test]
#[ignore = "pinned GGUF on Apple silicon and new GEN2_PREFILL_OUTPUT path"]
fn measured_metal_batches() {
    use PrefillPolicy::*;
    let mut output = File::create_new(env::var_os("GEN2_PREFILL_OUTPUT").unwrap()).unwrap();
    let pairs: usize = env::var("GEN2_PREFILL_PAIRS").map_or(60, |s| s.parse().unwrap());
    assert!((1..=60).contains(&pairs));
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
    let meter = Meter::open();
    let model = Runtime::builder()
        .execution_history(8)
        .resident_memory_budget_mb(4096)
        .catalog([candidate])
        .build()
        .unwrap()
        .auto()
        .task(Task::Assistant)
        .context(4096)
        .load()
        .unwrap();
    let device = model.info().offload.unwrap();
    assert!(device.layers > 0 && device.backend.as_deref() == Some("MTL"));
    let mut profile = PrefillCalibration::new(&model).unwrap();
    let mut shadow = PrefillCalibration::new(&model).unwrap();
    let trial = |p| sample(&model, &meter, &mut Session::new(), 128, Arm::Trial(p));
    for i in 0..=pairs {
        let (a, b) = if i % 2 == 0 {
            (trial(Responsive), trial(FirstText))
        } else {
            let b = trial(FirstText);
            (trial(Responsive), b)
        };
        assert_eq!(a.text, b.text);
        let ids = (a.analysis.report.request_id, b.analysis.report.request_id);
        if i > 0 {
            let energy = [
                a.reading.microjoules().unwrap(),
                b.reading.microjoules().unwrap(),
            ];
            profile
                .record_pair(ids.0, ids.1, true, Some(energy))
                .unwrap_or_else(|e| panic!("{e} {:?} {:?}", a.analysis, b.analysis));
            shadow.record_pair(ids.0, ids.1, true, None).unwrap();
        }
        writeln!(output,"{}",json!({"trial":i,"model":name,"sha256":hash,"native":env!("GEN2_LLAMA_REVISION"),
            "offload":format!("{device:?}"),"debug":cfg!(debug_assertions),"equal":a.text==b.text,"responsive":a.summary(),
            "first_text":b.summary(),"review":profile.review(),"shadow":shadow.review().recommendation})).unwrap();
    }
    let review = profile.review();
    assert_eq!(review.pairs, pairs);
    assert_eq!(
        shadow.review().recommendation,
        if pairs == 60 {
            PrefillRecommendation::UnmeasuredEnergy
        } else {
            PrefillRecommendation::InsufficientEvidence
        }
    );
    let measured = |words, budget| {
        sample(
            &model,
            &meter,
            &mut Session::new(),
            words,
            Arm::Measured(&profile, budget),
        )
    };
    let budget = Duration::from_millis(250);
    let check = measured(128, budget);
    let changed = measured(129, budget);
    let denied = measured(128, Duration::ZERO);
    assert_eq!(check.text, changed.text);
    assert_eq!(check.text, denied.text);
    assert_eq!(denied.analysis.schedule.unwrap().prefill_policy, Responsive);
    if review.recommendation == PrefillRecommendation::Candidate && review.max_step_us <= 250_000 {
        let stats = check.analysis.prefill.unwrap();
        assert_eq!(stats.first_text_requests, stats.steps);
        assert_eq!(stats.measured_tokens, review.prompt_tokens as usize);
        assert_eq!(
            changed.analysis.prefill.unwrap().fallback,
            Some(PrefillFallback::PromptShape)
        );
        assert_eq!(
            denied.analysis.schedule.unwrap().prefill_fallback,
            Some(PrefillFallback::StepBudget)
        );
    } else {
        assert_eq!(check.analysis.schedule.unwrap().prefill_policy, Responsive);
    }
    let interactive = measured(128, Duration::from_millis(20));
    assert_eq!(interactive.text, check.text);
    let interactive_plan = interactive.analysis.schedule.unwrap();
    if review.recommendation == PrefillRecommendation::Candidate && review.max_step_us <= 20_000 {
        assert_eq!(interactive_plan.prefill_policy, FirstText);
        assert!(interactive.analysis.prefill.unwrap().first_text_requests > 0);
    } else {
        assert_eq!(interactive_plan.prefill_policy, Responsive);
        assert_eq!(interactive.analysis.prefill.unwrap().first_text_requests, 0);
    }
    let warm = |p| {
        let mut session = Session::new();
        sample(&model, &meter, &mut session, 128, Arm::Trial(Responsive));
        sample(&model, &meter, &mut session, 96, Arm::Trial(p))
    };
    let a = warm(Responsive);
    let b = warm(FirstText);
    assert_eq!(a.text, b.text);
    let mut append = PrefillCalibration::new(&model).unwrap();
    append
        .record_pair(
            a.analysis.report.request_id,
            b.analysis.report.request_id,
            true,
            None,
        )
        .unwrap();
    assert!(append.review().retained_tokens > 0);
    writeln!(
        output,
        "{}",
        json!({"matched":check.summary(),"edited":changed.summary(),"zero_budget":denied.summary(),
            "interactive":interactive.summary(),"warm_responsive":a.summary(),"warm_first_text":b.summary()})
    )
    .unwrap();
}
