#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Model, Runtime,
    advanced::generation::Settings,
    model::ThinkingMode,
    planning::{
        Calibration, CalibrationKey, CalibrationScope, Candidate, Measurement, MemoryPeaks,
        Outcome, Task,
    },
};
use serde::{Deserialize, Serialize};
use std::{env, fs::File, time::Instant};

const IDS: [&str; 2] = ["llama", "qwen"];
const FILES: [(&str, &str); 2] = [
    (
        "PIO_TEST_SECOND_MODEL",
        "6c99cc00ae910f6a532a80022cb4bc1939094527a089c29294b841c0bd87f74d",
    ),
    (
        "PIO_TEST_MODEL",
        "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a",
    ),
];

#[derive(Serialize, Deserialize, PartialEq, Eq, Debug)]
enum Verdict {
    Exact,
    Brackets,
    ExtraText,
    WrongText,
    NonStop,
    Error,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    verdict: Verdict,
    elapsed_us: u64,
    peaks: MemoryPeaks,
    measurement: Option<Measurement>,
}

fn trial(runtime: &Runtime, model: &Model, prompt: &str, expected: &str) -> Trial {
    let mut peaks = MemoryPeaks::default();
    peaks.sample(runtime).unwrap();
    let start = Instant::now();
    let response = model
        .generate(prompt)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(12)
        .run();
    let mut verdict = Verdict::Error;
    let measurement = match response {
        Ok(response) => {
            let report = response.execution_report().unwrap();
            let validation = Instant::now();
            let text = response.text();
            let value = text.trim();
            verdict = if report.outcome != Outcome::Stop {
                Verdict::NonStop
            } else if value == expected {
                Verdict::Exact
            } else if value == format!("[{expected}]") {
                Verdict::Brackets
            } else if value.contains(expected) {
                Verdict::ExtraText
            } else {
                Verdict::WrongText
            };
            let validation_us = validation.elapsed().as_micros() as u64;
            let mut result =
                Measurement::visible_text(report, verdict == Verdict::Exact, 0, 0, None);
            if let Some(Measurement::Success(cost)) = &mut result {
                cost.validation_us = validation_us;
            }
            result
        }
        Err(_) => Some(Measurement::Failed),
    };
    let elapsed_us = start.elapsed().as_micros() as u64;
    peaks.sample(runtime).unwrap();
    Trial {
        verdict,
        elapsed_us,
        peaks,
        measurement,
    }
}

fn collect(rows: &[[Trial; 2]], keys: [CalibrationKey; 2]) -> Calibration {
    let mut table = Calibration::new(2);
    for row in rows {
        for i in 0..2 {
            match row[i].measurement {
                Some(Measurement::Success(cost)) => table
                    .record_with_memory(keys[i], cost, row[i].peaks)
                    .unwrap(),
                Some(other) => table.record(keys[i], other).unwrap(),
                None => {}
            }
        }
    }
    table
}

fn summary(rows: &[[Trial; 2]], i: usize) -> serde_json::Value {
    let mut good: Vec<_> = rows
        .iter()
        .filter(|r| r[i].verdict == Verdict::Exact)
        .map(|r| r[i].elapsed_us)
        .collect();
    good.sort_unstable();
    serde_json::json!({
        "attempts":rows.len(), "successes":good.len(),
        "p95_success_us":(!good.is_empty()).then(||good[(good.len()*95).div_ceil(100)-1]),
        "managed_bytes":rows.iter().filter_map(|r|r[i].peaks.managed_bytes).max(),
        "process_bytes":rows.iter().filter_map(|r|r[i].peaks.process_bytes).max(),
    })
}

const UNSEEN: [&str; 10] = [
    "soft light",
    "cold rain",
    "fresh bread",
    "white sand",
    "tall grass",
    "clean water",
    "silver coin",
    "pink cloud",
    "open door",
    "deep sea",
];

fn fixtures() -> (Runtime, [Candidate; 2]) {
    pinned_fixtures(IDS, FILES)
}

fn pinned_fixtures(ids: [&str; 2], files: [(&str, &str); 2]) -> (Runtime, [Candidate; 2]) {
    runtime_for_matrix(ids, files, false)
}

fn runtime_for_matrix(
    ids: [&str; 2],
    files: [(&str, &str); 2],
    reuse: bool,
) -> (Runtime, [Candidate; 2]) {
    matrix_with_policy(ids, files, reuse, None)
}

fn matrix_with_policy(
    ids: [&str; 2],
    files: [(&str, &str); 2],
    reuse: bool,
    policy: Option<gen2::planning::PrefillPolicy>,
) -> (Runtime, [Candidate; 2]) {
    let candidates = [0, 1].map(|i| {
        let (var, digest) = files[i];
        Candidate::verified_local(
            ids[i],
            env::var_os(var).unwrap(),
            hex::decode(digest).unwrap().try_into().unwrap(),
        )
        .unwrap()
    });
    let mut settings = Settings::default();
    settings.system.threads = Some(4);
    settings.system.threads_batch = Some(4);
    settings.prompt.include_meta = Some(false);
    let mut builder = Runtime::builder();
    if let Some(policy) = policy {
        builder = builder.prefill_policy(policy);
    }
    let rt = builder
        .settings(settings)
        .reuse_one_shot_contexts(reuse)
        .execution_history(4)
        .resident_memory_budget_mb(8192)
        .max_active_sessions(1)
        .build()
        .unwrap();
    (rt, candidates)
}

#[test]
#[ignore = "requires both pinned local GGUFs and a fresh GEN2_MATRIX_OUTPUT path"]
fn paired_warm_policy_matrix() {
    let output = env::var_os("GEN2_MATRIX_OUTPUT").unwrap();
    let (rt, candidates) = fixtures();
    let request = || {
        rt.auto()
            .context(2048)
            .gpu_layers(0)
            .task(Task::Assistant)
            .expected_output_tokens(4)
    };
    let models = candidates
        .clone()
        .map(|c| request().candidates([c]).load().unwrap());
    let pair = |index: usize, prompt: &str, answer: &str| {
        let order = if index.is_multiple_of(2) {
            [0, 1]
        } else {
            [1, 0]
        };
        let mut rows = order.map(|i| trial(&rt, &models[i], prompt, answer));
        if order[0] == 1 {
            rows.reverse();
        }
        rows
    };
    let screen: Vec<_> = [
        "clear sky",
        "small bell",
        "new book",
        "blue car",
        "quiet room",
    ]
    .iter()
    .enumerate()
    .map(|(i, answer)| {
        pair(
            i,
            &format!("Repeat exactly these words and nothing else: {answer}"),
            answer,
        )
    })
    .collect();
    let scores = [0, 1].map(|i| {
        (20 * screen
            .iter()
            .filter(|r| r[i].verdict == Verdict::Exact)
            .count()) as u8
    });
    println!("screen scores {scores:?}");
    let catalog = [0, 1].map(|i| candidates[i].clone().quality(Task::Assistant, scores[i]));
    let plan = || request().candidates(catalog.clone()).min_quality(80);
    let scope = CalibrationScope {
        device: "local CPU trial, four threads, process-local history",
        workload: "two-word echo, greedy, no reasoning, max 12, exact after trim",
    };
    let baseline = plan();
    let keys = IDS.map(|id| baseline.calibration_key(scope, id).unwrap());
    assert!(keys.iter().all(|k| k.warm));
    let explain = baseline.explain().unwrap();
    let control = IDS
        .iter()
        .position(|id| Some(*id) == explain.selected())
        .expect("no model passed screening");
    let mut training = Vec::new();
    for adjective in ["red", "green", "old", "large", "bright", "dark"] {
        for noun in [
            "house", "tree", "key", "bridge", "moon", "stone", "river", "hill", "boat", "street",
        ] {
            let answer = format!("{adjective} {noun}");
            let row = pair(
                training.len(),
                &format!("Repeat exactly these words and nothing else: {answer}"),
                &answer,
            );
            training.push(row);
        }
    }
    println!("collected {} training pairs", training.len());
    let table = collect(&training, keys);
    let compare = || {
        plan()
            .calibrate_verified_pair(&table, scope, IDS[control], IDS[1 - control])
            .unwrap()
            .explain()
            .unwrap()
    };
    let decision = compare();
    let review = decision.calibration.as_ref().unwrap();
    assert!(!review.applied);
    assert_eq!(decision.selected(), explain.selected());
    let mut overhead = [vec![], vec![]];
    for i in 0usize..40 {
        for j in [i % 2, 1 - i % 2] {
            let start = Instant::now();
            let snapshot = if j == 0 {
                plan().explain().unwrap()
            } else {
                compare()
            };
            overhead[j].push(start.elapsed().as_micros() as u64);
            assert_eq!(snapshot.selected(), decision.selected());
        }
    }
    let mut matched = Vec::new();
    let mut held_out = Vec::new();
    for (i, answer) in UNSEEN.iter().enumerate() {
        let repeat = || {
            pair(
                i,
                &format!("Repeat exactly these words and nothing else: {answer}"),
                answer,
            )
        };
        let copy = || {
            pair(
                i,
                &format!("Copy only the text between brackets. [{answer}]"),
                answer,
            )
        };
        if i.is_multiple_of(2) {
            matched.push(repeat());
            held_out.push(copy());
        } else {
            held_out.push(copy());
            matched.push(repeat());
        }
    }
    let summaries = [0, 1].map(|i| summary(&held_out, i));
    let result = serde_json::json!({
        "version": 2,
        "artifacts": FILES.map(|(_,digest)| digest),
        "native": option_env!("GEN2_LLAMA_REVISION"),
        "ids": IDS,
        "keys": keys,
        "scores": scores,
        "fixed": IDS[0],
        "static": IDS[control],
        "calibrated": decision.selected(),
        "review": review,
        "planner_us": overhead,
        "screen": screen,
        "training": training,
        "matched": matched,
        "held_out": held_out,
        "summary": summaries,
    });
    println!(
        "summary={} review={:?}",
        result["summary"], review.recommendation
    );
    serde_json::to_writer(File::create_new(output).unwrap(), &result).unwrap();
}

#[test]
fn replay_verified_profiles_before_opening_the_holdout() {
    use gen2::planning::Recommendation;
    #[derive(Deserialize)]
    struct Matrix {
        version: u8,
        ids: [String; 2],
        artifacts: [String; 2],
        keys: [CalibrationKey; 2],
        scores: [u8; 2],
        screen: Vec<[Trial; 2]>,
        training: Vec<[Trial; 2]>,
        matched: Vec<[Trial; 2]>,
        held_out: Vec<[Trial; 2]>,
        review: serde_json::Value,
        summary: [serde_json::Value; 2],
        calibrated: String,
        #[serde(rename = "static")]
        baseline: String,
        planner_us: [Vec<u64>; 2],
    }
    let run: Matrix = serde_json::from_str(include_str!(
        "../benches/results/embedded/calibration-matrix.json"
    ))
    .unwrap();
    assert_eq!(run.version, 2);
    assert_eq!(run.ids, IDS);
    assert_eq!(run.artifacts, FILES.map(|(_, digest)| digest));
    assert_eq!((run.screen.len(), run.training.len()), (5, 60));
    assert_eq!(run.scores, [100, 100]);
    assert!(
        run.keys
            .iter()
            .all(|k| k.warm && k.context_tokens == 2048 && k.output_tokens == 4)
    );
    assert!(run.planner_us.iter().all(|times| times.len() == 40));
    for pair in run.screen.iter().chain(&run.training) {
        for row in pair {
            assert_eq!(row.verdict, Verdict::Exact);
        }
    }
    let table = collect(&run.training, run.keys);
    let [llama, qwen] = run.keys;
    let recommendation = table.compare(qwen, llama);
    assert_eq!(recommendation, Recommendation::UnmeasuredEnergy);
    assert_eq!(
        run.review["recommendation"],
        serde_json::to_value(recommendation).unwrap()
    );
    assert_eq!(run.review["applied"], false);
    assert_eq!(run.baseline, IDS[1]);
    assert_eq!(run.calibrated, run.baseline);
    for (name, key) in [("control", qwen), ("challenger", llama)] {
        assert_eq!(
            run.review[name],
            serde_json::to_value(table.estimate(key).unwrap()).unwrap()
        );
    }
    let moved = run.keys.map(|mut key| {
        key.environment[0] ^= 1;
        key
    });
    assert_eq!(
        table.compare(moved[1], moved[0]),
        Recommendation::InsufficientEvidence
    );

    assert_eq!((run.matched.len(), run.held_out.len()), (10, 10));
    for (i, expected) in [2, 0].into_iter().enumerate() {
        assert_eq!(summary(&run.matched, i)["successes"], 10);
        assert_eq!(summary(&run.held_out, i), run.summary[i]);
        assert_eq!(run.summary[i]["successes"], expected);
        for pair in &run.held_out {
            assert!(matches!(
                pair[i].verdict,
                Verdict::Exact | Verdict::Brackets
            ));
        }
    }
}

#[cfg(feature = "validation")]
#[path = "calibration_matrix/energy.rs"]
mod energy;

#[cfg(feature = "validation")]
#[path = "calibration_matrix/meter.rs"]
mod meter;

#[cfg(feature = "validation")]
#[derive(Deserialize, gen2::schemars::JsonSchema)]
struct Answer {
    value: String,
}

#[cfg(feature = "validation")]
fn choices(labels: &[&str]) -> gen2::RequestSchema<Answer> {
    gen2::RequestSchema::<Answer>::new()
        .unwrap()
        .string_enum_at("/properties/value", labels.iter().copied())
        .unwrap()
}

#[cfg(feature = "validation")]
fn copy_prompt(expected: &str) -> String {
    format!(
        "Copy only the text between brackets. [{expected}] Return a JSON object with the field value."
    )
}

#[cfg(feature = "validation")]
#[test]
#[ignore = "requires pinned Qwen and Llama models"]
fn validate_copy_against_the_same_ten_choices() {
    use gen2::{RequestSchema, Session, model::RequestCapabilities as Caps};

    let (rt, candidates) = fixtures();
    let free = RequestSchema::<Answer>::new().unwrap();
    let choices = choices(&UNSEEN);
    for (id, candidate) in IDS.into_iter().zip(candidates) {
        let model = rt
            .auto()
            .candidates([candidate])
            .context(2048)
            .gpu_layers(0)
            .task(Task::Extraction)
            .require(Caps::REQUEST_SCHEMA | Caps::EXACT_CONTEXT)
            .load()
            .unwrap();
        for (kind, schema) in [("string", &free), ("ten choices", &choices)] {
            let mut validated = 0;
            let mut accepted = 0;
            let mut sampled = 0;
            let mut failed = 0;
            for expected in UNSEEN {
                let mut session = Session::new();
                let turn = model
                    .turn(&mut session)
                    .user(copy_prompt(expected))
                    .reasoning(ThinkingMode::Off)
                    .greedy()
                    .max_tokens(64);
                let request = turn.request_id().unwrap();
                let result = turn.validated_request(schema);
                validated += usize::from(result.is_ok());
                let exact = result
                    .and_then(|answer| answer.check(|a| a.value == expected))
                    .is_ok();
                accepted += usize::from(exact);
                let analysis = rt.explain_analyze(request).unwrap();
                match Measurement::validated_json(&analysis, exact, 0, 0, None) {
                    Some(Measurement::Success(cost)) => {
                        assert!(exact);
                        let check = analysis.validation.unwrap();
                        assert_eq!(cost.setup_us, check.prepare_us);
                        assert_eq!(Some(cost.validation_us), check.check_us);
                        sampled += 1;
                    }
                    Some(Measurement::Failed) => {
                        assert!(!exact);
                        failed += 1;
                    }
                    None if exact => {}
                    other => panic!("unexpected measurement: {other:?}"),
                }
            }
            println!(
                "{id} {kind}: validated={validated}, accepted={accepted}, sampled={sampled}, failed={failed} / {}",
                UNSEEN.len()
            );
            assert_eq!(failed, UNSEEN.len() - accepted);
            assert!(sampled > 0);
            assert_eq!(validated, UNSEEN.len());
            if kind == "ten choices" {
                assert_eq!(accepted, UNSEEN.len());
            }
        }
    }
}

#[cfg(all(feature = "validation", target_os = "macos", target_arch = "aarch64"))]
#[path = "calibration_matrix/replies.rs"]
mod replies;
