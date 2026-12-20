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
        Candidate, ExecutionAnalysis, Outcome, PrefillCalibration, PrefillFallback,
        PrefillObjective, PrefillPolicy, PrefillRecommendation, Task,
    },
};
use meter::{Meter, Reading};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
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
    one_word: bool,
}

impl Sample {
    fn summary(&self) -> Value {
        let a = &self.analysis;
        json!({"id":a.report.request_id,"generation_context":a.generation_context(),"prompt":a.report.prompt_tokens,"reuse":a.report.kv_reuse,
            "first_us": a.report.first_visible_us, "completion_us":a.report.elapsed_us, "caller_us":self.visible_us, "reading":self.reading,
            "policy":a.schedule.unwrap().prefill_policy, "stats":a.prefill, "tokens":a.report.completion_tokens,
            "one_word":self.one_word,"managed_mb": self.managed_mb,"dispatch_fallback":a.schedule.unwrap().prefill_fallback,
            "output_sha256":hex::encode(Sha256::digest(self.text.as_bytes())), "outcome":a.report.outcome})
    }
}

fn copy_sequence() -> bool {
    env::var_os("GEN2_PREFILL_COPY").is_some()
}

fn independent() -> bool {
    env::var_os("GEN2_PREFILL_GENERATE").is_some()
}

fn short_prompt() -> bool {
    copy_sequence() || env::var_os("GEN2_PREFILL_SHORT").is_some()
}

fn repeated(word: &str, count: usize) -> String {
    if copy_sequence() {
        return format!(
            "Repeat this sequence. Respond with only the sequence.\n{}",
            vec![word; count].join(" ")
        );
    }
    let instruction = if short_prompt() {
        "Return only the repeated word, lowercase, without punctuation or formatting.\n"
    } else if word == "apple" {
        "Identify the repeated fruit in one word."
    } else {
        "Identify the repeated color in one word."
    };
    instruction.to_owned() + &format!(" {word}").repeat(count)
}

fn cap() -> usize {
    if copy_sequence() {
        16
    } else if !short_prompt() && env::var_os("GEN2_PREFILL_HOLDOUT").is_some() {
        32
    } else {
        4
    }
}

enum Arm<'a> {
    Default,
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
    let input = repeated("apple", words);
    checked(model, meter, session, input, "apple", arm)
}

fn checked(
    model: &Model,
    meter: &Meter,
    session: &mut Session,
    input: String,
    answer: &str,
    arm: Arm<'_>,
) -> Sample {
    let window = meter.start();
    let start = Instant::now();
    let mut stream = if independent() {
        let generation = model
            .generate(input)
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(cap());
        match arm {
            Arm::Default => generation,
            Arm::Trial(p) => generation.prefill_trial(p),
            Arm::Measured(profile, budget) => generation.calibrated_prefill(profile, budget),
        }
        .stream()
        .unwrap()
    } else {
        let turn = model
            .turn(session)
            .user(input)
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(cap());
        match arm {
            Arm::Default => turn,
            Arm::Trial(p) => turn.prefill_trial(p),
            Arm::Measured(profile, budget) => turn.calibrated_prefill(profile, budget),
        }
        .stream()
        .unwrap()
    };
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
    let text = response.text();
    assert_eq!(
        analysis.report.outcome,
        if copy_sequence() {
            Outcome::Length
        } else {
            Outcome::Stop
        },
        "{text:?} id={id:?} prompt={:?} reuse={:?}",
        analysis.report.prompt_tokens,
        analysis.report.kv_reuse
    );
    let one_word = text
        .trim()
        .trim_end_matches('.')
        .eq_ignore_ascii_case(answer);
    if copy_sequence() {
        assert_eq!(text, vec![answer; cap()].join(" "));
        assert_eq!(response.usage.completion_tokens, cap() as u32);
    } else if short_prompt() {
        assert_eq!(text, answer);
        assert_eq!(response.usage.completion_tokens, 1);
    } else if answer == "apple" {
        assert!(one_word, "{text:?}");
    }
    let managed_mb = runtime.admission_ledger().unwrap().total_mb.unwrap();
    assert!(managed_mb <= 4096 && reading.lifetime_peak_bytes < 4096 << 20);
    Sample {
        analysis,
        text,
        reading,
        visible_us,
        managed_mb,
        one_word,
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
    let short = short_prompt();
    let words = if short { 16 } else { 128 };
    let cpu = env::var("GEN2_PREFILL_CPU").as_deref() == Ok("1");
    let mut builder = Runtime::builder().reuse_one_shot_contexts(independent());
    if cpu {
        let mut settings = gen2::advanced::generation::Settings::default();
        settings.system.threads = Some(4);
        settings.system.threads_batch = Some(4);
        builder = builder.settings(settings);
    }
    if short {
        builder = builder.include_meta(false);
    }
    let request = builder
        .execution_history(8)
        .resident_memory_budget_mb(4096)
        .catalog([candidate])
        .build()
        .unwrap()
        .auto()
        .task(Task::Assistant)
        .context(4096);
    let model = if cpu { request.gpu_layers(0) } else { request }
        .load()
        .unwrap();
    let device = model.info().offload.unwrap();
    if cpu {
        assert_eq!(device.layers, 0);
    } else {
        assert!(device.layers > 0 && device.backend.as_deref() == Some("MTL"));
    }
    let mut profile = PrefillCalibration::new(&model).unwrap();
    let mut shadow = PrefillCalibration::new(&model).unwrap();
    if copy_sequence() {
        profile.set_objective(PrefillObjective::Completion);
        shadow.set_objective(PrefillObjective::Completion);
    }
    if independent() {
        assert!(short);
        model
            .generate("prepare")
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(cap())
            .prepare_context()
            .unwrap();
    }
    let trial = |p| sample(&model, &meter, &mut Session::new(), words, Arm::Trial(p));
    for i in 0..=pairs {
        let (a, b) = if i % 2 == 0 {
            (trial(Responsive), trial(FirstText))
        } else {
            let b = trial(FirstText);
            (trial(Responsive), b)
        };
        assert_eq!(a.text, b.text);
        if short {
            let n = a.analysis.report.prompt_tokens.unwrap();
            assert!((33..=64).contains(&n), "rendered {n} tokens");
            assert!(a.analysis.prefill.unwrap().steps > 1);
            assert_eq!(b.analysis.prefill.unwrap().steps, 1);
        }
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
            "first_text":b.summary(),"review":profile.review(),"shadow":shadow.review().recommendation,"evidence":profile.evidence().ok()})).unwrap();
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
    let check = measured(words, budget);
    let changed = measured(words + 1, budget);
    let denied = measured(words, Duration::ZERO);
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
    let interactive = measured(words, Duration::from_millis(20));
    assert_eq!(interactive.text, check.text);
    let interactive_plan = interactive.analysis.schedule.unwrap();
    if review.recommendation == PrefillRecommendation::Candidate && review.max_step_us <= 20_000 {
        assert_eq!(interactive_plan.prefill_policy, FirstText);
        assert!(interactive.analysis.prefill.unwrap().first_text_requests > 0);
    } else {
        assert_eq!(interactive_plan.prefill_policy, Responsive);
        assert_eq!(interactive.analysis.prefill.unwrap().first_text_requests, 0);
    }
    if independent() {
        assert_eq!(
            review.generation_context,
            Some(gen2::planning::GenerationContext::Reused)
        );
        writeln!(
            output,
            "{}",
            json!({"matched":check.summary(), "edited":changed.summary(),
            "zero_budget":denied.summary(),"interactive":interactive.summary()})
        )
        .unwrap();
        return held_out(&model, &meter, &profile, &mut output, words);
    }
    let warm = |p| {
        let mut session = Session::new();
        sample(&model, &meter, &mut session, words, Arm::Trial(Responsive));
        sample(
            &model,
            &meter,
            &mut session,
            if short { words } else { 96 },
            Arm::Trial(p),
        )
    };
    let a = warm(Responsive);
    let b = warm(FirstText);
    assert_eq!(a.text, b.text);
    let mut append = PrefillCalibration::new(&model).unwrap();
    let recorded = append.record_pair(
        a.analysis.report.request_id,
        b.analysis.report.request_id,
        true,
        None,
    );
    if short {
        let Some(gen2::advanced::runtime::KvReuse::WarmAppend(n)) = a.analysis.report.kv_reuse
        else {
            panic!("expected retained prefix")
        };
        assert!(n > 0);
        let remaining = a.analysis.report.prompt_tokens.unwrap() as usize - n;
        if cpu && remaining > 32 {
            assert!(a.analysis.prefill.unwrap().steps > 1);
            assert_eq!(b.analysis.prefill.unwrap().batch_tokens(), [remaining]);
            recorded.unwrap();
            assert_eq!(append.review().pairs, 1);
        } else {
            assert_eq!(a.analysis.prefill.unwrap().batch_tokens(), [remaining]);
            let batches = b.analysis.prefill.unwrap();
            if (33..=48).contains(&remaining) {
                assert_eq!(batches.batch_tokens(), [32, remaining - 32]);
                recorded.unwrap();
                assert_eq!(append.review().pairs, 1);
            } else {
                assert_eq!(batches.batch_tokens(), [remaining]);
                assert!(recorded.is_err());
                assert_eq!(append.review().pairs, 0);
            }
        }
    } else {
        recorded.unwrap();
        assert!(append.review().retained_tokens > 0);
    }
    writeln!(
        output,
        "{}",
        json!({"warm_comparison_version":2,"matched":check.summary(),"edited":changed.summary(),"zero_budget":denied.summary(),
            "interactive":interactive.summary(),"warm_responsive":a.summary(),"warm_first_text":b.summary()})
    )
    .unwrap();
    if short || env::var_os("GEN2_PREFILL_HOLDOUT").is_some() {
        held_out(&model, &meter, &profile, &mut output, words);
    }
}

const STEP_BUDGET: Duration = Duration::from_millis(20);

fn held_out(
    model: &Model,
    meter: &Meter,
    profile: &PrefillCalibration,
    output: &mut File,
    words: usize,
) {
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    let review = profile.review();
    let budget = if env::var("GEN2_PREFILL_CPU").as_deref() == Ok("1") && short_prompt() {
        Duration::from_millis(250)
    } else if copy_sequence() && env::var_os("GEN2_PREFILL_RELAXED").is_some() {
        Duration::from_millis(100)
    } else {
        STEP_BUDGET
    };
    let expected = if review.recommendation == PrefillRecommendation::Candidate
        && Duration::from_micros(review.max_step_us) <= budget
    {
        PrefillPolicy::FirstText
    } else {
        PrefillPolicy::Responsive
    };
    let input = || repeated("blue", words);
    let run = |arm| checked(model, meter, &mut Session::new(), input(), "blue", arm);
    for trial in 0..=34 {
        let measured = Arm::Measured(profile, budget);
        let (a, b) = if trial % 2 == 0 {
            (run(Arm::Default), run(measured))
        } else {
            let b = run(measured);
            (run(Arm::Default), b)
        };
        let plan = b.analysis.schedule.unwrap();
        assert_eq!(a.one_word, b.one_word);
        assert_eq!(plan.prefill_review, Some(review));
        assert_eq!(plan.prefill_budget_us, Some(budget.as_micros() as u64));
        assert_eq!(plan.prefill_policy, expected);
        assert_eq!(a.analysis.report.prompt_tokens, Some(review.prompt_tokens));
        assert_eq!(
            a.analysis.report.prompt_tokens,
            b.analysis.report.prompt_tokens
        );
        assert_eq!(
            a.analysis.report.completion_tokens,
            b.analysis.report.completion_tokens
        );
        assert_eq!(a.text, b.text);
        assert_eq!(a.analysis.prefill.unwrap().first_text_requests, 0);
        assert_eq!(
            b.analysis.prefill.unwrap().first_text_requests > 0,
            expected == PrefillPolicy::FirstText
        );
        writeln!(output,"{}",json!({"held_out":trial,"step_budget_us":plan.prefill_budget_us,"equal":a.text==b.text,"default":a.summary(),"planned":b.summary()})).unwrap();
    }

    if short_prompt() {
        return;
    }
    let mut rng = StdRng::seed_from_u64(7462);
    for trial in 0..=30 {
        let mut session = Session::new();
        let turn = model
            .turn(&mut session)
            .user(input())
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(cap())
            .calibrated_prefill(profile, STEP_BUDGET);
        let stop = turn.canceller();
        let stream = turn.stream().unwrap();
        let wait = Instant::now();
        while stop.controller_timing().unwrap().cooperative_steps == 0 {
            assert!(wait.elapsed() < Duration::from_secs(10));
            std::thread::sleep(Duration::from_micros(100));
        }
        let offset = rng.random_range(0..16_000u64);
        let boundary = Instant::now();
        std::thread::sleep(Duration::from_micros(offset));
        let start = Instant::now();
        stop.cancel();
        let response = stream.finish().unwrap();
        let terminal = start.elapsed().as_micros();
        let r = response.execution_report().unwrap();
        assert_eq!(r.outcome, Outcome::Cancelled);
        assert_eq!(r.text_events, 0);
        let release = loop {
            if let Some(us) = stop.controller_timing().unwrap().cancel_to_release_us {
                break us;
            }
            assert!(start.elapsed() < Duration::from_secs(10));
            std::thread::yield_now();
        };
        let runtime = model.runtime();
        let plan = runtime.schedule_plan(r.request_id).unwrap();
        assert_eq!(plan.prefill_policy, expected);
        let stats = runtime.prefill_stats(r.request_id).unwrap();
        assert_eq!(
            stats.first_text_requests > 0,
            expected == PrefillPolicy::FirstText
        );
        writeln!(output,"{}",json!({"cancel":trial,"policy":expected,"offset_us":offset,
            "waited_us":start.duration_since(boundary).as_micros(),"terminal_us":terminal,"release_us":release,
            "outcome":r.outcome,"text_events":r.text_events,"stats":stats})).unwrap();
    }
}
