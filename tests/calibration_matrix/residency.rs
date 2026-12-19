const RECEIPTS: [&str; 10] = [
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
];

fn training_groups() -> [[String; 10]; 6] {
    ["red", "green", "old", "large", "bright", "dark"].map(|adjective| {
        [
            "house", "tree", "key", "bridge", "moon", "stone", "river", "hill", "boat", "street",
        ]
        .map(|noun| format!("{adjective} {noun}"))
    })
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "release, pinned Qwen, Metal, GEN2_ENERGY_FIRST and a fresh GEN2_RESIDENCY_OUTPUT"]
fn paired_residency_energy() {
    collect(false);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "release, pinned Qwen, Metal, GEN2_ENERGY_FIRST and a fresh GEN2_RESIDENCY_OUTPUT"]
fn paired_resident_hints() {
    collect(true);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn collect(hints_only: bool) {
    use super::super::{
        Answer, FILES, Task, ThinkingMode, choices, copy_prompt, meter::Meter, pinned_fixtures,
    };
    use super::{
        Calibration, CalibrationResult, MemoryPeaks, PLACEMENTS, Run, archive, energy_scope,
    };
    use gen2::{
        Session,
        model::RequestCapabilities as Caps,
        planning::{KvType, Power, TrialOutcome},
    };
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::{
        env,
        fs::File,
        thread,
        time::{Duration, Instant},
    };

    let first = env::var("GEN2_ENERGY_FIRST").unwrap();
    let offset = PLACEMENTS.iter().position(|id| *id == first).unwrap();
    let source = Run::from_path(archive("").join(format!("{first}-first.json")));
    assert_eq!(source.first, first);
    assert_eq!(source.ids, PLACEMENTS);
    assert_eq!(source.native, env!("GEN2_LLAMA_REVISION"));
    assert_eq!(source.debug_assertions, cfg!(debug_assertions));
    assert!(!source.debug_assertions);
    assert_eq!(source.artifacts, [FILES[1].1; 2]);
    let warm = source.training_table();
    let costs = source.keys.map(|key| warm.estimate(key).unwrap().costs);
    let meter = Meter::open();
    let output = File::create_new(env::var_os("GEN2_RESIDENCY_OUTPUT").unwrap()).unwrap();
    let (rt, candidates) = pinned_fixtures(PLACEMENTS, [FILES[1]; 2]);
    let candidates = [0, 1].map(|i| {
        candidates[i]
            .clone()
            .gpu_layers([0, 29][i])
            .quality(Task::Extraction, source.scores[i])
    });
    let scoped = [0, 1].map(|i| candidates[i].clone().resident_costs(costs[i]));
    let candidates = [0, 1].map(|i| candidates[i].clone().costs(costs[i]));
    let request = || {
        rt.auto()
            .context(2048)
            .kv_type(KvType::F16)
            .power(Power::Balanced)
            .task(Task::Extraction)
            .expected_output_tokens(10)
            .require(Caps::REQUEST_SCHEMA | Caps::EXACT_CONTEXT)
            .min_quality(80)
    };
    let single = |i: usize| request().candidates([candidates[i].clone()]);
    let catalog = || request().candidates(candidates.clone());
    let models = [0, 1].map(|i| single(i).load().unwrap());
    let model_ids = models.each_ref().map(|m| m.id());
    let offload = models.each_ref().map(|m| m.info().offload.unwrap());
    assert_eq!(offload[0].layers, 0);
    assert_eq!(offload[1].layers, 29);
    assert_eq!(offload[1].backend.as_deref(), Some("MTL"));
    let screen = super::super::UNSEEN;
    let schema = choices(&screen);
    for model in &models {
        let value = model
            .turn(&mut Session::new())
            .user(copy_prompt(screen[0]))
            .reasoning(ThinkingMode::Off)
            .greedy()
            .max_tokens(64)
            .validated_request(&schema)
            .unwrap();
        assert_eq!(value.value().value, screen[0]);
    }
    let scope = energy_scope(true);
    let profile = || PLACEMENTS.map(|id| catalog().calibration_key(scope, id).unwrap());
    assert_eq!(profile(), source.keys);
    let reset = || {
        rt.evict(&models[1]).unwrap();
        assert_eq!(rt.residency().resident(), [model_ids[0]]);
    };
    reset();
    let keys = profile();
    assert_eq!(keys.map(|key| key.warm), [true, false]);
    let baseline = catalog().explain().unwrap();
    let control = baseline.selected().unwrap();
    let challenger = PLACEMENTS.into_iter().find(|id| *id != control).unwrap();
    let calibrated = |table: &Calibration| {
        catalog()
            .calibrate_verified_pair(table, scope, control, challenger)
            .unwrap()
    };

    #[derive(Clone, Copy)]
    enum Policy<'a> {
        Single(usize),
        Static,
        Calibrated(&'a Calibration),
        ResidentHints,
    }
    let capture = |expected: &str,
                   prompt: &str,
                   schema: &gen2::RequestSchema<Answer>,
                   policy: Policy<'_>,
                   observations: &mut Calibration| {
        reset();
        let mut peaks = MemoryPeaks::default();
        peaks.sample(&rt).unwrap();
        let mut session = Session::new();
        let start = meter.start();
        let req = match policy {
            Policy::Single(i) => single(i),
            Policy::Calibrated(table) => calibrated(table),
            Policy::Static => catalog(),
            Policy::ResidentHints => request().candidates(scoped.clone()),
        };
        let mut trial = req.calibration_trial(scope).unwrap();
        let turn = trial
            .turn(&mut session)
            .unwrap()
            .user(prompt)
            .reasoning(ThinkingMode::Off)
            .greedy()
            .max_tokens(64);
        let id = turn.request_id().unwrap();
        let result = turn.validated_request(schema);
        let answer = result.as_ref().ok().map(|a| a.value().value.clone());
        let accepted = result
            .and_then(|a| a.check(|v| v.value == expected))
            .is_ok();
        let reading = start.finish();
        peaks.sample(&rt).unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        let outcome = loop {
            match trial
                .record(observations, accepted, reading.microjoules(), peaks)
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
        let analysis = rt.explain_analyze(id).unwrap();
        let load = analysis.load.unwrap();
        let ([attempt], [commit]) = (load.attempts.as_slice(), load.commits.as_slice()) else {
            panic!("expected one planned load and one commit");
        };
        let preview = req.explain_detailed().unwrap();
        assert_eq!(preview.plan, attempt.explanation);
        assert_eq!(preview.calibration_evidence, commit.calibration_evidence);
        let selected = attempt.explanation.selected().unwrap();
        let i = PLACEMENTS.iter().position(|id| *id == selected).unwrap();
        assert_eq!(trial.key(), keys[i]);
        assert_eq!(json!(analysis.report.plan.model_id), json!(model_ids[i]));
        assert_eq!(commit.admission.snapshot.already_resident, keys[i].warm);
        if let Policy::Single(index) = policy {
            assert_eq!(index, i);
        }
        json!({
            "expected": expected, "answer": answer, "validated": answer.is_some(),
            "accepted": accepted, "calibrated": matches!(policy, Policy::Calibrated(_)),
            "resident_hints": matches!(policy, Policy::ResidentHints),
            "model": selected, "model_id": analysis.report.plan.model_id,
            "rank_us": attempt.explanation.ranked_completion_p95(selected).map(|t|t.as_micros() as u64),
            "outcome_kind": analysis.report.outcome,
            "already_resident": commit.admission.snapshot.already_resident,
            "setup_us": commit.elapsed_us, "tokens": analysis.report.completion_tokens,
            "reading": reading, "peaks": peaks, "outcome": outcome,
        })
    };

    let mut training = Vec::new();
    let mut table = Calibration::new(2);
    if !hints_only {
        for words in training_groups() {
            let schema = choices(&words.each_ref().map(String::as_str));
            for item in words {
                let left = (offset + training.len()) % 2;
                let prompt = copy_prompt(&item);
                training.push(
                    [left, 1 - left]
                        .map(|i| capture(&item, &prompt, &schema, Policy::Single(i), &mut table)),
                );
            }
        }
    }
    reset();
    let decision = if hints_only {
        request().candidates(scoped.clone())
    } else {
        calibrated(&table)
    }
    .explain_detailed()
    .unwrap();
    if let Some(evidence) = &decision.calibration_evidence {
        println!("{evidence}");
    }
    let decision = decision.plan;
    let learned = decision.selected().unwrap();
    println!(
        "{} training pairs, static {control}, candidate {learned}",
        training.len()
    );
    let mut holdout = Vec::new();
    let mut scratch = Calibration::new(2);
    let alternative = if hints_only {
        Policy::ResidentHints
    } else {
        Policy::Calibrated(&table)
    };
    let groups = if hints_only {
        &super::routed::ITEMS[..]
    } else {
        std::slice::from_ref(&RECEIPTS)
    };
    for group in groups {
        let schema = choices(group);
        for item in group {
            let prompt = format!(
                "Receipt\nItem: {item}\nQuantity: 2\nReturn the item name as the JSON field value."
            );
            let left = (offset + holdout.len()) % 2;
            holdout.push([left, 1 - left].map(|index| {
                let policy = [Policy::Static, alternative][index];
                let turn = capture(item, &prompt, &schema, policy, &mut scratch);
                assert_eq!(turn["model"], [control, learned][index]);
                turn
            }));
        }
    }
    let executable = hex::encode(Sha256::digest(
        std::fs::read(env::current_exe().unwrap()).unwrap(),
    ));
    serde_json::to_writer(
        output,
        &json!({
            "version": 1, "first": first, "native": source.native, "executable": executable,
            "artifacts": source.artifacts, "ids": PLACEMENTS, "model_ids": model_ids,
            "offload": offload, "keys": keys, "costs": costs, "scores": source.scores,
            "static": control, "learned": learned, "review": decision.calibration,
            "resident_hints": hints_only,
            "training": training, "holdout": holdout,
        }),
    )
    .unwrap();
}

#[test]
fn replay_mixed_residency() {
    use super::super::meter::Reading;
    use super::{Calibration, CalibrationResult, PLACEMENTS, Run, archive};
    use gen2::planning::{CostChange, Measurement, Recommendation};
    use serde_json::{Value, json};

    let dir = archive("mixed");
    for (offset, first) in PLACEMENTS.into_iter().enumerate() {
        let source = Run::from_path(archive("").join(format!("{first}-first.json")));
        let warm = source.training_table();
        let costs = source.keys.map(|k| warm.estimate(k).unwrap().costs);
        for scoped in [false, true] {
            let prefix = if scoped { "scoped-" } else { "" };
            let path = dir.join(format!("{prefix}{first}.json"));
            let data: Value = serde_json::from_reader(std::fs::File::open(path).unwrap()).unwrap();
            assert_eq!(data["version"], 1);
            assert_eq!(data["first"], first);
            assert_eq!(data["native"], source.native);
            assert_eq!(data["artifacts"], json!(source.artifacts));
            assert_eq!(data["ids"], json!(PLACEMENTS));
            assert_eq!(data["offload"], source.offload);
            assert_eq!(data["scores"], json!(source.scores));
            assert_eq!(data["costs"], json!(costs));
            assert_ne!(data["model_ids"][0], data["model_ids"][1]);
            let mut keys = source.keys;
            keys[1].warm = false;
            assert_eq!(data["keys"], json!(keys));
            assert_eq!(data["static"], "metal");
            assert_eq!(data["learned"], if scoped { "cpu" } else { "metal" });
            assert_eq!(data["resident_hints"].as_bool().unwrap_or(false), scoped);
            let mut table = Calibration::new(2);
            for training in [true, false] {
                let phase = if training { "training" } else { "holdout" };
                let pairs = data[phase].as_array().unwrap();
                let expected = match (training, scoped) {
                    (true, true) => Vec::new(),
                    (true, false) => training_groups().into_iter().flatten().collect(),
                    (false, true) => super::routed::ITEMS
                        .iter()
                        .flatten()
                        .map(|s| s.to_string())
                        .collect(),
                    (false, false) => RECEIPTS.map(str::to_string).into(),
                };
                assert_eq!(pairs.len(), expected.len());
                let mut times = [Vec::new(), Vec::new()];
                for (i, (pair, expected)) in pairs.iter().zip(expected).enumerate() {
                    assert_eq!(pair.as_array().unwrap().len(), 2);
                    for (j, row) in pair.as_array().unwrap().iter().enumerate() {
                        let arm = (offset + i + j) % 2;
                        let placement = if training {
                            arm
                        } else if scoped {
                            1 - arm
                        } else {
                            1
                        };
                        assert_eq!(row["model"], PLACEMENTS[placement]);
                        assert_eq!(row["model_id"], data["model_ids"][placement]);
                        assert_eq!(row["calibrated"], !training && !scoped && arm == 1);
                        assert_eq!(
                            row["resident_hints"].as_bool().unwrap_or(false),
                            scoped && arm == 1
                        );
                        assert_eq!(row["already_resident"], keys[placement].warm);
                        assert_eq!(row["outcome_kind"], "Stop");
                        assert_eq!(row["expected"], expected);
                        assert_eq!(row["answer"], expected);
                        assert_eq!(row["validated"], true);
                        assert_eq!(row["accepted"], true);
                        assert_eq!(row["rank_us"], Value::Null);
                        let reading: Reading =
                            serde_json::from_value(row["reading"].clone()).unwrap();
                        let outcome: CalibrationResult =
                            serde_json::from_value(row["outcome"].clone()).unwrap();
                        let CalibrationResult::Recorded(Measurement::Success(cost)) = outcome
                        else {
                            panic!("missing successful measurement");
                        };
                        assert_eq!(row["tokens"], 1 + cost.decode_intervals);
                        assert_eq!(cost.energy_microjoules, reading.microjoules());
                        assert!(cost.energy_microjoules.is_some());
                        let setup = row["setup_us"].as_u64().unwrap();
                        assert!(setup > 0 && setup <= cost.setup_us);
                        assert!(
                            cost.setup_us
                                + cost.queue_us
                                + cost.first_visible_us
                                + cost.remaining_decode_us
                                + cost.validation_us
                                <= reading.elapsed_us
                        );
                        times[arm].push(reading.elapsed_us);
                        if training {
                            table
                                .record_with_memory(
                                    keys[placement],
                                    cost,
                                    serde_json::from_value(row["peaks"].clone()).unwrap(),
                                )
                                .unwrap();
                        }
                    }
                }
                if !pairs.is_empty() {
                    let p95 = times.map(|mut samples| {
                        samples.sort_unstable();
                        samples[(95 * samples.len()).div_ceil(100) - 1]
                    });
                    println!("{prefix}{first} {phase} caller p95 {p95:?} us");
                }
            }
            if scoped {
                assert!(data["review"].is_null());
            } else {
                let review = &data["review"];
                assert_eq!(review["control_id"], "metal");
                assert_eq!(review["challenger_id"], "cpu");
                assert_eq!(review["control"], json!(table.estimate(keys[1]).unwrap()));
                assert_eq!(
                    review["challenger"],
                    json!(table.estimate(keys[0]).unwrap())
                );
                let evidence = table.placement_evidence(keys[1], keys[0]).unwrap();
                println!("{first} first\n{evidence}");
                for window in evidence.windows {
                    assert_eq!(window.latency, CostChange::MeetsGain);
                    assert_eq!(window.energy, CostChange::ExceedsLimit);
                }
                let recommendation = table.compare_placement(keys[1], keys[0]);
                assert_eq!(evidence.recommendation(), recommendation);
                assert_eq!(recommendation, Recommendation::KeepControl);
                assert_eq!(review["recommendation"], json!(recommendation));
                assert_eq!(review["applied"], false);
            }
        }
    }
}
