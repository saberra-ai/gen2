use super::{IDS, Measurement, MemoryPeaks, meter::Reading};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
struct Pair {
    index: usize,
    idle: Reading,
    attempts: [Attempt; 2],
}

#[derive(Serialize, Deserialize)]
struct Attempt {
    model: String,
    reading: Reading,
    peaks: MemoryPeaks,
    tokens: Option<u32>,
    validated: bool,
    accepted: bool,
    outcome: CalibrationResult,
}

#[derive(Serialize, Deserialize)]
enum CalibrationResult {
    Recorded(Measurement),
    Skipped(String),
}

fn summarize(pairs: &[Pair], first: usize) -> serde_json::Value {
    for (index, pair) in pairs.iter().enumerate() {
        assert_eq!(pair.index, index);
        for (position, a) in pair.attempts.iter().enumerate() {
            assert_eq!(a.model, IDS[(first + index + position) % 2]);
            assert!(!a.accepted || a.validated);
            if let CalibrationResult::Recorded(Measurement::Success(cost)) = &a.outcome {
                assert!(a.accepted);
                assert_eq!(cost.energy_microjoules, a.reading.microjoules());
            }
        }
    }
    let models = IDS.map(|model| {
        let rows: Vec<_> = pairs.iter()
            .flat_map(|p| &p.attempts)
            .filter(|a| a.model == model)
            .collect();
        let mut times: Vec<_> = rows.iter()
            .filter(|a| a.accepted)
            .map(|a| a.reading.elapsed_us)
            .collect();
        times.sort_unstable();
        let total: Option<u64> = rows.iter()
            .map(|a| a.reading.energy_nj.filter(|&n| n > 0))
            .sum();
        let tokens: Option<u64> = rows.iter().map(|a| a.tokens.map(u64::from)).sum();
        let per = |count: u64| total.and_then(|n| n.checked_div(count));
        let trained = rows.iter().filter(|a| {
            matches!(a.outcome, CalibrationResult::Recorded(Measurement::Success(_)))
        }).count();
        serde_json::json!({
            "model": model,
            "attempts": rows.len(),
            "accepted": times.len(),
            "calibration_successes": trained,
            "skipped": rows.iter().filter(|a| matches!(a.outcome, CalibrationResult::Skipped(_))).count(),
            "total_nj": total,
            "nj_per_success": per(times.len() as u64),
            "generated_tokens": tokens,
            "nj_per_generated_token": tokens.and_then(per),
            "p95_success_us": (!times.is_empty()).then(|| times[(times.len() * 95).div_ceil(100) - 1]),
            "max_footprint_bytes": rows.iter().map(|a| a.reading.footprint_bytes).max(),
        })
    });
    serde_json::json!({
        "models": models,
        "idle_nj": pairs.iter().map(|p| p.idle.energy_nj).collect::<Vec<_>>(),
    })
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "requires both pinned GGUFs and a fresh GEN2_ENERGY_OUTPUT path"]
fn paired_process_energy() {
    use super::{
        Answer, Calibration, CalibrationScope, FILES, Task, ThinkingMode, UNSEEN, choices,
        copy_prompt, fixtures,
    };
    use gen2::{Session, model::RequestCapabilities as Caps, planning::TrialOutcome};
    use std::{
        env,
        fs::File,
        thread,
        time::{Duration, Instant},
    };

    let first_model = env::var("GEN2_ENERGY_FIRST").unwrap();
    let first = IDS.iter().position(|id| *id == first_model).unwrap();
    let meter = super::meter::Meter::open();
    let file = File::create_new(env::var_os("GEN2_ENERGY_OUTPUT").unwrap()).unwrap();
    let (rt, candidates) = fixtures();
    let request = || {
        rt.auto()
            .context(2048)
            .gpu_layers(0)
            .task(Task::Extraction)
            .expected_output_tokens(10)
            .require(Caps::REQUEST_SCHEMA | Caps::EXACT_CONTEXT)
    };
    let single = |i: usize| request().candidates([candidates[i].clone()]);
    let _resident = [0, 1].map(|i| single(i).load().unwrap());
    let scope = CalibrationScope {
        device: "macOS arm64, CPU four threads, process energy, isolated table",
        workload: "ten-choice two-word extraction, greedy, reasoning off, max 64, fresh session",
    };
    let keys = [0, 1].map(|i| single(i).calibration_key(scope, IDS[i]).unwrap());
    assert!(keys.iter().all(|k| k.warm));
    let attempt = |i,
                   expected: &str,
                   prompt: String,
                   schema: &gen2::RequestSchema<Answer>,
                   table: &mut Calibration| {
        let mut peaks = MemoryPeaks::default();
        peaks.sample(&rt).unwrap();
        let mut session = Session::new();
        let start = meter.start();
        let mut trial = single(i).calibration_trial(scope).unwrap();
        let turn = trial
            .turn(&mut session)
            .unwrap()
            .user(prompt)
            .reasoning(ThinkingMode::Off)
            .greedy()
            .max_tokens(64);
        let id = turn.request_id().unwrap();
        let result = turn.validated_request(schema);
        let validated = result.is_ok();
        let checked = result.and_then(|answer| answer.check(|a| a.value == expected));
        let accepted = checked.is_ok();
        let reading = start.finish();
        peaks.sample(&rt).unwrap();
        assert_eq!(trial.key(), keys[i]);
        let deadline = Instant::now() + Duration::from_secs(2);
        let outcome = loop {
            match trial
                .record(table, accepted, reading.microjoules(), peaks)
                .unwrap()
            {
                TrialOutcome::Recorded(m) => break CalibrationResult::Recorded(m),
                TrialOutcome::Skipped(why) => break CalibrationResult::Skipped(format!("{why:?}")),
                TrialOutcome::Pending => {
                    assert!(Instant::now() < deadline, "no final scheduling receipt");
                    thread::yield_now();
                }
            }
        };
        let tokens = rt
            .explain_analyze(id)
            .and_then(|a| a.report.completion_tokens);
        Attempt {
            model: IDS[i].into(),
            reading,
            peaks,
            tokens,
            validated,
            accepted,
            outcome,
        }
    };
    let schema = choices(&UNSEEN);
    for i in 0..2 {
        let last = UNSEEN.last().unwrap();
        attempt(
            i,
            last,
            copy_prompt(last),
            &schema,
            &mut Calibration::new(1),
        );
    }
    let batch = |labels: &[&str],
                 prompt_for: fn(&str) -> String,
                 pairs: &mut Vec<Pair>,
                 table: &mut Calibration| {
        let schema = choices(labels);
        for &expected in labels {
            let index = pairs.len();
            let prompt = prompt_for(expected);
            let start = meter.start();
            thread::sleep(Duration::from_millis(100));
            let idle = start.finish();
            let left = (first + index) % 2;
            let attempts =
                [left, 1 - left].map(|i| attempt(i, expected, prompt.clone(), &schema, table));
            pairs.push(Pair {
                index,
                idle,
                attempts,
            });
        }
    };

    let mut screen = Vec::new();
    batch(&UNSEEN, copy_prompt, &mut screen, &mut Calibration::new(2));
    let scores = IDS.map(|id| {
        10 * screen
            .iter()
            .flat_map(|p| &p.attempts)
            .filter(|a| a.model == id && a.accepted)
            .count() as u8
    });
    let catalog = [0, 1].map(|i| candidates[i].clone().quality(Task::Extraction, scores[i]));
    let plan = || request().candidates(catalog.clone()).min_quality(80);
    let baseline = plan().explain().unwrap();
    let control = IDS
        .iter()
        .position(|id| Some(*id) == baseline.selected())
        .unwrap();
    println!("screen scores {scores:?}");
    let mut training = Vec::new();
    let mut table = Calibration::new(2);
    for adjective in ["red", "green", "old", "large", "bright", "dark"] {
        let words = [
            "house", "tree", "key", "bridge", "moon", "stone", "river", "hill", "boat", "street",
        ]
        .map(|noun| format!("{adjective} {noun}"));
        batch(
            &words.each_ref().map(String::as_str),
            copy_prompt,
            &mut training,
            &mut table,
        );
    }

    println!("collected {} training pairs", training.len());
    let compare = || {
        plan()
            .calibrate_verified_pair(&table, scope, IDS[control], IDS[1 - control])
            .unwrap()
            .explain()
            .unwrap()
    };
    let decision = compare();
    let mut overhead_us = [Vec::new(), Vec::new()];
    for i in 0..40 {
        for j in [i % 2, 1 - i % 2] {
            let start = Instant::now();
            let explanation = if j == 0 {
                plan().explain().unwrap()
            } else {
                compare()
            };
            overhead_us[j].push(start.elapsed().as_micros() as u64);
            let expected = if j == 0 { &baseline } else { &decision };
            assert_eq!(explanation.selected(), expected.selected());
        }
    }
    let mut holdout = Vec::new();
    batch(
        &[
            "paper bag",
            "steel bowl",
            "glass jar",
            "cotton shirt",
            "leather belt",
            "wooden spoon",
            "wool scarf",
            "ceramic mug",
            "brass lamp",
            "silk tie",
        ],
        |name| {
            format!(
                "Receipt\nItem: {name}\nQuantity: 2\nReturn the item name as the JSON field value."
            )
        },
        &mut holdout,
        &mut Calibration::new(2),
    );
    assert_eq!(rt.stats().resident_models, 2);
    let archive = serde_json::json!({
        "version": 1,
        "first": IDS[first],
        "native": env!("GEN2_LLAMA_REVISION"),
        "debug_assertions": cfg!(debug_assertions),
        "ids": IDS,
        "artifacts": FILES.map(|(_, digest)| digest),
        "keys": keys,
        "scores": scores,
        "fixed": IDS[0],
        "static": baseline.selected(),
        "learned": decision.selected(),
        "review": decision.calibration,
        "overhead_us": overhead_us,
        "screen": screen,
        "training": training,
        "holdout": holdout,
        "summary": {
            "screen": summarize(&screen, first),
            "training": summarize(&training, first),
            "holdout": summarize(&holdout, first),
        },
    });
    println!("{} {}", archive["review"], archive["summary"]["holdout"]);
    serde_json::to_writer(file, &archive).unwrap();
}

#[test]
fn replay_process_energy() {
    use super::{Calibration, CalibrationKey, FILES};
    use gen2::planning::Recommendation;
    use serde_json::{Value, json};

    #[derive(Deserialize)]
    struct Run {
        version: u8,
        debug_assertions: bool,
        first: String,
        ids: [String; 2],
        artifacts: [String; 2],
        keys: [CalibrationKey; 2],
        scores: [u8; 2],
        screen: Vec<Pair>,
        training: Vec<Pair>,
        holdout: Vec<Pair>,
        summary: Value,
        review: Value,
        overhead_us: [Vec<u64>; 2],
        #[serde(rename = "static")]
        baseline: String,
        learned: String,
    }

    for (first, raw) in [
        include_str!("../../benches/results/embedded/energy/llama-first.json"),
        include_str!("../../benches/results/embedded/energy/qwen-first.json"),
    ]
    .into_iter()
    .enumerate()
    {
        let mut run: Run = serde_json::from_str(raw).unwrap();
        assert_eq!(run.version, 1);
        assert!(!run.debug_assertions);
        assert_eq!(run.ids, IDS);
        assert_eq!(run.first, IDS[first]);
        assert_eq!(run.artifacts, FILES.map(|(_, digest)| digest));
        for (index, score) in run.scores.iter().enumerate() {
            let correct = run.summary["screen"]["models"][index]["accepted"]
                .as_u64()
                .unwrap();
            assert_eq!(u64::from(*score), 10 * correct);
        }
        assert!(
            run.keys
                .iter()
                .all(|k| k.warm && k.output_tokens == 10 && k.context_tokens == 2048)
        );
        assert!(run.overhead_us.iter().all(|times| times.len() == 40));
        for (name, pairs, count) in [
            ("screen", &run.screen, 10),
            ("training", &run.training, 60),
            ("holdout", &run.holdout, 10),
        ] {
            assert_eq!(pairs.len(), count);
            assert_eq!(run.summary[name], summarize(pairs, first));
            for pair in pairs {
                assert!(pair.idle.elapsed_us >= 100_000);
                for a in &pair.attempts {
                    assert!(a.reading.elapsed_us > 0 && a.reading.microjoules().is_some());
                    assert!(a.reading.lifetime_peak_bytes >= a.reading.footprint_bytes);
                    assert!(a.tokens.unwrap() > 0);
                    assert!(
                        a.accepted
                            && matches!(
                                a.outcome,
                                CalibrationResult::Recorded(Measurement::Success(_))
                            )
                    );
                }
            }
        }

        let mut table = Calibration::new(2);
        for row in run.training.iter().flat_map(|p| &p.attempts) {
            let key = run.keys[IDS.iter().position(|id| *id == row.model).unwrap()];
            match row.outcome {
                CalibrationResult::Recorded(Measurement::Success(cost)) => {
                    table.record_with_memory(key, cost, row.peaks).unwrap()
                }
                CalibrationResult::Recorded(other) => table.record(key, other).unwrap(),
                CalibrationResult::Skipped(_) => {}
            }
        }
        let [llama, qwen] = run.keys;
        assert_eq!(run.baseline, IDS[1]);
        assert_eq!(run.learned, run.baseline);
        assert_eq!(run.review["applied"], false);
        assert_eq!(table.compare(qwen, llama), Recommendation::KeepControl);
        assert_eq!(
            run.review["recommendation"],
            json!(table.compare(qwen, llama))
        );
        for (role, key, id) in [("control", qwen, IDS[1]), ("challenger", llama, IDS[0])] {
            let estimate = table.estimate(key).unwrap();
            assert_eq!(run.review[role], json!(estimate));
            let forecast = estimate
                .expected_duration(key.output_tokens)
                .unwrap()
                .as_micros() as f64;
            let mut errors: Vec<_> = run
                .holdout
                .iter()
                .flat_map(|p| &p.attempts)
                .filter(|a| a.model == id && a.accepted)
                .map(|a| (forecast / a.reading.elapsed_us as f64 - 1.0).abs() * 100.0)
                .collect();
            assert_eq!(errors.len(), 10);
            errors.sort_by(f64::total_cmp);
            let median = (errors[4] + errors[5]) / 2.0;
            println!(
                "{} first, {id} receipt forecast {forecast} us, median absolute percentage error {median:.2}%",
                run.first
            );
        }

        let missing = &mut run.holdout[0].attempts[0];
        missing.outcome = CalibrationResult::Skipped("Consumer".into());
        missing.reading.energy_nj = None;
        let summary = summarize(&run.holdout, first);
        let model = &summary["models"][first];
        assert_eq!(
            model["accepted"],
            run.summary["holdout"]["models"][first]["accepted"]
        );
        assert!(model["nj_per_success"].is_null());
        assert!(model["nj_per_generated_token"].is_null());
        assert!(summary["models"][1 - first]["nj_per_success"].is_u64());

        let rejected = &mut run.holdout[0].attempts[1];
        rejected.accepted = false;
        rejected.outcome = CalibrationResult::Recorded(Measurement::Failed);
        rejected.tokens = None;
        let summary = summarize(&run.holdout, first);
        let model = &summary["models"][1 - first];
        let total = run.summary["holdout"]["models"][1 - first]["total_nj"]
            .as_u64()
            .unwrap();
        assert_eq!(model["accepted"], 9);
        assert_eq!(model["nj_per_success"], total / 9);
        assert!(model["nj_per_generated_token"].is_null());
    }
}
