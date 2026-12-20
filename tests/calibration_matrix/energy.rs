use super::{Calibration, CalibrationKey, IDS, Measurement, MemoryPeaks, meter::Reading};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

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

const PLACEMENTS: [&str; 2] = ["cpu", "metal"];

fn summarize(pairs: &[Pair], first: usize, ids: [&str; 2]) -> serde_json::Value {
    for (index, pair) in pairs.iter().enumerate() {
        assert_eq!(pair.index, index);
        for (position, a) in pair.attempts.iter().enumerate() {
            assert_eq!(a.model, ids[(first + index + position) % 2]);
            assert!(!a.accepted || a.validated);
            if let CalibrationResult::Recorded(Measurement::Success(cost)) = &a.outcome {
                assert!(a.accepted);
                assert_eq!(cost.energy_microjoules, a.reading.microjoules());
            }
        }
    }
    let models = ids.map(|model| {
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
enum Training {
    #[default]
    Copy,
    PackingList,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl Training {
    fn scope(self, placement: bool) -> super::CalibrationScope<'static> {
        let mut scope = energy_scope(placement);
        if self == Self::PackingList {
            scope.workload = "ten-choice two-word extraction, packing list v1, greedy, reasoning off, max 64, fresh session";
        }
        scope
    }

    fn prompt(self) -> fn(&str) -> String {
        match self {
            Self::Copy => super::copy_prompt,
            Self::PackingList => packing_prompt,
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn packing_prompt(item: &str) -> String {
    format!(
        "Packing list\nProduct: {item}\nCount: 3\nReturn the product name as the JSON field value."
    )
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn energy_scope(placement: bool) -> super::CalibrationScope<'static> {
    super::CalibrationScope {
        device: if placement {
            "macOS arm64, CPU four threads and Metal, process energy, isolated table"
        } else {
            "macOS arm64, CPU four threads, process energy, isolated table"
        },
        workload: "ten-choice two-word extraction, greedy, reasoning off, max 64, fresh session",
    }
}

#[path = "deadlines.rs"]
mod deadlines;
#[path = "residency.rs"]
mod residency;
#[path = "routed.rs"]
mod routed;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "requires both pinned GGUFs and a fresh GEN2_ENERGY_OUTPUT path"]
fn paired_process_energy() {
    collect_energy(false, Training::Copy);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "requires both pinned GGUFs and a fresh GEN2_ENERGY_OUTPUT path"]
fn paired_packing_energy() {
    collect_energy(false, Training::PackingList);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "requires pinned Qwen, Metal and a fresh GEN2_ENERGY_OUTPUT path"]
fn paired_placement_energy() {
    collect_energy(true, Training::Copy);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn collect_energy(placement: bool, template: Training) {
    use super::{Answer, FILES, Task, ThinkingMode, UNSEEN, choices, pinned_fixtures};
    use gen2::{
        Session,
        model::RequestCapabilities as Caps,
        planning::{KvType, Power, TrialOutcome},
    };
    use std::{
        env,
        fs::File,
        thread,
        time::{Duration, Instant},
    };

    let (ids, files) = if placement {
        (PLACEMENTS, [FILES[1]; 2])
    } else {
        (IDS, FILES)
    };
    let first_model = env::var("GEN2_ENERGY_FIRST").unwrap();
    let first = ids.iter().position(|id| *id == first_model).unwrap();
    let meter = super::meter::Meter::open();
    let file = File::create_new(env::var_os("GEN2_ENERGY_OUTPUT").unwrap()).unwrap();
    let (rt, mut candidates) = pinned_fixtures(ids, files);
    if placement {
        let [cpu, metal] = candidates;
        candidates = [cpu.gpu_layers(0), metal.gpu_layers(29)];
    }
    let request = || {
        let request = rt.auto().context(2048);
        let request = if placement {
            request.kv_type(KvType::F16).power(Power::Balanced)
        } else {
            request.gpu_layers(0)
        };
        request
            .task(Task::Extraction)
            .expected_output_tokens(10)
            .require(Caps::REQUEST_SCHEMA | Caps::EXACT_CONTEXT)
    };
    let single = |i: usize| request().candidates([candidates[i].clone()]);
    let resident = [0, 1].map(|i| single(i).load().unwrap());
    let offload = resident.each_ref().map(|m| m.info().offload.unwrap());
    if placement {
        println!("placement {offload:?}");
        assert_eq!(offload[0].layers, 0);
        assert_eq!(offload[1].layers, offload[1].total);
        assert_eq!(offload[1].backend.as_deref(), Some("MTL"));
    }
    let scope = template.scope(placement);
    let prompt = template.prompt();
    let keys = [0, 1].map(|i| single(i).calibration_key(scope, ids[i]).unwrap());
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
            model: ids[i].into(),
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
        attempt(i, last, prompt(last), &schema, &mut Calibration::new(1));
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
    batch(&UNSEEN, prompt, &mut screen, &mut Calibration::new(2));
    let scores = ids.map(|id| {
        10 * screen
            .iter()
            .flat_map(|p| &p.attempts)
            .filter(|a| a.model == id && a.accepted)
            .count() as u8
    });
    let catalog = [0, 1].map(|i| candidates[i].clone().quality(Task::Extraction, scores[i]));
    let plan = || request().candidates(catalog.clone()).min_quality(80);
    let baseline = plan().explain().unwrap();
    let control = ids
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
            prompt,
            &mut training,
            &mut table,
        );
    }

    println!("collected {} training pairs", training.len());
    let compare = || {
        plan()
            .calibrate_verified_pair(&table, scope, ids[control], ids[1 - control])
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
    let mut archive = serde_json::json!({
        "version": 1,
        "template": template,
        "first": ids[first],
        "native": env!("GEN2_LLAMA_REVISION"),
        "debug_assertions": cfg!(debug_assertions),
        "ids": ids,
        "artifacts": files.map(|(_, digest)| digest),
        "keys": keys,
        "scores": scores,
        "fixed": ids[0],
        "static": baseline.selected(),
        "learned": decision.selected(),
        "review": decision.calibration,
        "overhead_us": overhead_us,
        "screen": screen,
        "training": training,
        "holdout": holdout,
        "summary": {
            "screen": summarize(&screen, first, ids),
            "training": summarize(&training, first, ids),
            "holdout": summarize(&holdout, first, ids),
        },
    });
    if placement {
        archive["version"] = 2.into();
        archive["offload"] = serde_json::json!(offload);
        archive["kv_type"] = "F16".into();
        archive["power"] = "Balanced".into();
        archive["ranked_completion_p95_us"] = serde_json::json!(ids.map(|id| {
            decision
                .ranked_completion_p95(id)
                .map(|d| d.as_micros() as u64)
        }));
    }
    println!("{} {}", archive["review"], archive["summary"]["holdout"]);
    serde_json::to_writer(file, &archive).unwrap();
}

#[derive(Deserialize)]
struct Run {
    #[serde(default)]
    template: Training,
    native: String,
    version: u8,
    #[serde(default)]
    offload: Value,
    #[serde(default)]
    power: Value,
    #[serde(default)]
    kv_type: Value,
    ranked_completion_p95_us: Option<[Option<u64>; 2]>,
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

fn archive(series: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("benches/results/embedded/energy")
        .join(series)
}

impl Run {
    fn from_path(path: impl AsRef<std::path::Path>) -> Self {
        serde_json::from_reader(std::fs::File::open(path).unwrap()).unwrap()
    }

    fn training_table(&self) -> Calibration {
        let mut table = Calibration::new(2);
        for row in self.training.iter().flat_map(|p| &p.attempts) {
            let key = self.keys[self.ids.iter().position(|id| id == &row.model).unwrap()];
            match row.outcome {
                CalibrationResult::Recorded(Measurement::Success(cost)) => {
                    table.record_with_memory(key, cost, row.peaks).unwrap()
                }
                CalibrationResult::Recorded(other) => table.record(key, other).unwrap(),
                CalibrationResult::Skipped(_) => {}
            }
        }
        table
    }
}

#[test]
fn replay_process_energy() {
    use super::FILES;
    use gen2::planning::Recommendation;
    for (ids, first, series) in [
        (IDS, 0, ""),
        (IDS, 1, ""),
        (IDS, 0, "deadlines"),
        (IDS, 1, "deadlines"),
        (IDS, 0, "deadlines/packing"),
        (IDS, 1, "deadlines/packing"),
        (PLACEMENTS, 0, ""),
        (PLACEMENTS, 1, ""),
        (PLACEMENTS, 0, "repeat"),
        (PLACEMENTS, 1, "repeat"),
    ] {
        let placement = ids == PLACEMENTS;
        let mut run = Run::from_path(archive(series).join(format!("{}-first.json", ids[first])));
        assert_eq!(
            run.template == Training::PackingList,
            series.ends_with("packing")
        );
        assert_eq!(run.version, if placement { 2 } else { 1 });
        assert!(!run.debug_assertions);
        assert_eq!(run.ids, ids);
        assert_eq!(run.first, ids[first]);
        if placement {
            assert_eq!(run.artifacts, [FILES[1].1; 2]);
            assert_eq!(run.baseline, "cpu");
            assert_eq!(run.learned, "metal");
            assert_eq!(run.native, "8642541b255bfb5dc39cd351a178be09013a55d6");
            assert_eq!(run.offload[0]["layers"], 0);
            assert_eq!(run.offload[0]["total"], 29);
            assert!(run.offload[0]["backend"].is_null());
            assert_eq!(run.offload[1]["layers"], 29);
            assert_eq!(run.offload[1]["total"], 29);
            assert_eq!(run.offload[1]["backend"], "MTL");
            assert_eq!(run.power, "Balanced");
            assert_eq!(run.kv_type, "F16");
            let [cpu, metal] = run.keys;
            assert!(!cpu.power_saving);
            assert_ne!(cpu.variant, metal.variant);
            assert_eq!(
                cpu,
                CalibrationKey {
                    variant: cpu.variant,
                    ..metal
                }
            );
        } else {
            assert_eq!(run.artifacts, FILES.map(|(_, digest)| digest));
        }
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
            assert_eq!(run.summary[name], summarize(pairs, first, ids));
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

        let table = run.training_table();
        let control = ids.iter().position(|id| *id == run.baseline).unwrap();
        let challenger = 1 - control;
        let recommendation = table.compare(run.keys[control], run.keys[challenger]);
        let applied = recommendation == Recommendation::Candidate;
        assert_eq!(run.review["control_id"], ids[control]);
        assert_eq!(run.review["challenger_id"], ids[challenger]);
        assert_eq!(run.review["recommendation"], json!(recommendation));
        assert_eq!(run.review["applied"], applied);
        if placement {
            let ranks = run
                .keys
                .map(|key| applied.then(|| table.estimate(key).unwrap().p95_us));
            assert_eq!(run.ranked_completion_p95_us, Some(ranks));
            assert_eq!(run.scores, [100, 100]);
            let winner = if applied && ranks[challenger] < ranks[control] {
                challenger
            } else {
                control
            };
            assert_eq!(run.learned, ids[winner]);
        } else {
            assert_eq!(run.baseline, ids[1]);
            assert_eq!(run.learned, run.baseline);
            assert_eq!(recommendation, Recommendation::KeepControl);
        }
        for (role, index) in [("control", control), ("challenger", challenger)] {
            let key = run.keys[index];
            let id = ids[index];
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
        let summary = summarize(&run.holdout, first, ids);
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
        let summary = summarize(&run.holdout, first, ids);
        let model = &summary["models"][1 - first];
        let total = run.summary["holdout"]["models"][1 - first]["total_nj"]
            .as_u64()
            .unwrap();
        assert_eq!(model["accepted"], 9);
        assert_eq!(model["nj_per_success"], total / 9);
        assert!(model["nj_per_generated_token"].is_null());
    }
}
