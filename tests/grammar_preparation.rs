#![cfg(all(feature = "validation", feature = "backend-llamacpp"))]

#[path = "support/native_calls.rs"]
mod native_calls;

use gen2::{
    Error, RequestSchema, Runtime, Session,
    model::ThinkingMode,
    output::FinishReason,
    planning::{Candidate, HostSignals, Outcome, Task, ValidationOutcome},
};
use serde_json::{Value, json};
use std::{
    env,
    fs::File,
    time::{Duration, Instant},
};

const LABELS: [&str; 3] = ["green", "blue", "red"];

#[test]
#[ignore = "one fresh Metal pair, set GEN2_FIRST_TEXT_MODEL, PIO_TEST_MODEL, GEN2_PREP_PAIR and GEN2_PREP_OUTPUT"]
fn first_checked_answer() {
    let calls = native_calls::NativeCalls::install();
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
    let pair = env::var("GEN2_PREP_PAIR")
        .unwrap()
        .parse::<usize>()
        .unwrap();
    let expected = LABELS[pair % 3];
    let prompt =
        "Identify the repeated color in one word.".to_owned() + &format!(" {expected}").repeat(128);
    let schema = RequestSchema::<String>::new()
        .unwrap()
        .string_enum_at("", LABELS)
        .unwrap();
    let output = File::create_new(env::var_os("GEN2_PREP_OUTPUT").unwrap()).unwrap();
    let mut rows = Vec::new();
    for prepare in [pair % 2 == 1, pair % 2 == 0] {
        let rt = Runtime::builder()
            .execution_history(4)
            .resident_memory_budget_mb(4096)
            .catalog([candidate.clone()])
            .build()
            .unwrap();
        let load = Instant::now();
        let model = rt
            .auto()
            .task(Task::Extraction)
            .context(4096)
            .load()
            .unwrap();
        let load_us = load.elapsed().as_micros();
        let offload = model.info().offload.unwrap();
        assert_eq!(offload.backend.as_deref(), Some("MTL"));
        assert_eq!(offload.layers, 29);
        let counts = || model.grammar_ownership().unwrap().unwrap();
        assert_eq!(counts(), Default::default());
        calls.take();
        let start = Instant::now();
        if prepare {
            assert!(model.prepare_grammar().unwrap());
        }
        let prepare_us = if prepare {
            start.elapsed().as_micros()
        } else {
            0
        };
        let mut session = Session::new();
        let task = Instant::now();
        let answer = model
            .turn(&mut session)
            .user(&prompt)
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(32)
            .validated_request(&schema)
            .unwrap();
        let task_us = task.elapsed().as_micros();
        let total_us = start.elapsed().as_micros();
        let grammar_setup_us = calls.take()["grammar_setup"];
        let (value, response) = answer.into_parts();
        let report = response.execution_report().unwrap();
        assert_eq!(response.finish_reason, FinishReason::Stop);
        assert_eq!(report.outcome, Outcome::Stop);
        assert!(report.plan.grammar && report.plan.full_context);
        assert_eq!(value, expected);
        let release = Instant::now();
        while rt
            .controller_timing(report.request_id)
            .unwrap()
            .slot_released_us
            .is_none()
        {
            assert!(release.elapsed() < Duration::from_secs(5));
            std::thread::yield_now();
        }
        let analysis = rt.explain_analyze(report.request_id).unwrap();
        assert_eq!(
            analysis.validation.unwrap().outcome,
            ValidationOutcome::Accepted
        );
        assert_eq!(counts().vocabulary_builds, 1);
        assert!(!model.prepare_grammar().unwrap());
        // A disjoint domain on the same loaded vocabulary still needs its own matcher.
        let other = RequestSchema::<String>::new()
            .unwrap()
            .string_enum_at("", ["silver"])
            .unwrap();
        let next = model
            .turn(&mut Session::new())
            .user("Reply with silver.")
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(32)
            .validated_request(&other)
            .unwrap();
        assert_eq!(next.value(), "silver");
        assert_eq!(counts().vocabulary_builds, 1);
        rt.evict(&model).unwrap();
        let released = counts();
        assert_eq!(released.live_vocabularies, 0);
        assert_eq!(released.active_matchers, 0);
        assert_eq!(released.vocabulary_releases, 1);
        assert!(matches!(
            model.prepare_grammar(),
            Err(Error::ModelNotLoaded)
        ));
        assert_eq!(rt.stats().resident_models, 0);
        assert_eq!(counts(), released);
        rows.push(json!({
            "prepared":prepare,"task_us":task_us,"load_us":load_us,"prepare_us":prepare_us,
            "total_us":total_us,"grammar_setup_us":grammar_setup_us,"expected":expected,
            "value":value,"text":response.text(),"next":next.value(),"layers":offload.layers,
            "prompt_tokens":report.prompt_tokens,"completion_tokens":report.completion_tokens,
            "released":released
        }));
        if rows.len() == 2 {
            rt.preload(&model).unwrap();
            let mut hints = HostSignals::at(Instant::now());
            hints.power_saving = Some(true);
            assert!(rt.update_host_signals(hints));
            assert!(matches!(model.prepare_grammar(), Err(Error::Busy)));
            assert_eq!(counts(), released);
            assert!(rt.update_host_signals(HostSignals::at(Instant::now())));
            assert!(model.prepare_grammar().unwrap());
            assert_eq!(counts().vocabulary_builds, 2);
            assert_eq!(counts().active_matchers, 0);
            rt.evict(&model).unwrap();
            assert_eq!(counts().vocabulary_releases, 2);
        }
    }
    assert_eq!(rows[0]["text"], rows[1]["text"]);
    use sha2::{Digest, Sha256};
    let binary = std::fs::read(env::current_exe().unwrap()).unwrap();
    serde_json::to_writer(
        output,
        &json!({
            "pair":pair,"model":name,"digest":hash,"arms":rows,
            "executable":hex::encode(Sha256::digest(binary)),"native":env!("GEN2_LLAMA_REVISION"),
            "pid":std::process::id()
        }),
    )
    .unwrap();
}

#[test]
fn replay_first_checked_answers() {
    let pins: Value =
        serde_json::from_str(include_str!("../benches/fixtures/embedded/models.json")).unwrap();
    let data = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/benches/results/embedded/grammar/preparation.jsonl"
    ))
    .unwrap();
    let mut runs = data
        .lines()
        .map(|s| serde_json::from_str::<Value>(s).unwrap());
    let mut processes = std::collections::HashSet::new();
    for (model, prompt_tokens) in [("qwen3-0.6b", 190), ("llama-3.2-3b-instruct", 204)] {
        let mut arms = [Vec::new(), Vec::new()];
        for pair in 0..12 {
            let row = runs.next().unwrap();
            assert_eq!(row["model"], model);
            assert_eq!(row["digest"], pins[model]["sha256"]);
            assert_eq!(row["native"], "8642541b255bfb5dc39cd351a178be09013a55d6");
            assert_eq!(
                row["executable"],
                "6d085daef41eb775c25c075b69dae4c1ac714edd4ad0821fc9bee31b0402746f"
            );
            assert!(processes.insert(row["pid"].as_u64().unwrap()));
            assert_eq!(row["pair"], pair);
            let [first, second] = row["arms"].as_array().unwrap().as_slice() else {
                panic!("missing arm")
            };
            assert_eq!(first["text"], second["text"]);
            for (index, arm) in [first, second].into_iter().enumerate() {
                let prepared = (index + pair) % 2;
                assert_eq!(arm["prepared"], prepared == 1);
                let expected = LABELS[pair % 3];
                assert_eq!(arm["expected"], expected);
                assert_eq!(arm["value"], expected);
                assert_eq!(
                    serde_json::from_str::<String>(arm["text"].as_str().unwrap()).unwrap(),
                    expected
                );
                assert_eq!(arm["next"], "silver");
                assert_eq!(arm["prompt_tokens"], prompt_tokens);
                assert_eq!(arm["completion_tokens"], 3);
                assert_eq!(arm["layers"], 29);
                assert_eq!(
                    arm["released"],
                    json!({"vocabulary_builds":1,"vocabulary_releases":1,"live_vocabularies":0,"active_matchers":0})
                );
                let us = |key: &str| arm[key].as_u64().unwrap();
                assert!(us("load_us") > 0 && us("grammar_setup_us") > 0);
                assert_eq!(us("prepare_us") > 0, prepared == 1);
                assert!(us("task_us") >= us("grammar_setup_us"));
                assert!(us("total_us") >= us("prepare_us") + us("task_us"));
                arms[prepared].push(arm.clone());
            }
        }
        for (prepared, rows) in arms.iter().enumerate() {
            for metric in [
                "load_us",
                "prepare_us",
                "task_us",
                "grammar_setup_us",
                "total_us",
            ] {
                let mut values: Vec<_> = rows.iter().map(|r| r[metric].as_u64().unwrap()).collect();
                values.sort_unstable();
                println!(
                    "{model} prepared={prepared} {metric} median {} range {}..{} under 100ms {}",
                    (values[5] + values[6]) as f64 / 2.,
                    values[0],
                    values[11],
                    values.iter().filter(|&&v| v < 100_000).count()
                );
            }
        }
    }
    assert!(runs.next().is_none());
}

#[test]
fn replay_grammar_wait_cancellations() {
    let pins: Value =
        serde_json::from_str(include_str!("../benches/fixtures/embedded/models.json")).unwrap();
    let data = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/benches/results/embedded/grammar/overlap.json"
    ))
    .unwrap();
    let run: Value = serde_json::from_str(&data).unwrap();
    assert_eq!(
        run["test"],
        "backend::llama::engine::grammar_overlap::grammar_wait_releases_controller_before_preparation_finishes"
    );
    assert_eq!(
        run["executable"],
        "ddaf8b0d1ae3223dda552a4e7acdfee8947d90652a186dd49349d9499bc5ae6f"
    );
    let mut processes = std::collections::HashSet::new();
    let mut rows = run["launches"].as_array().unwrap().iter();
    let models = ["qwen3-0.6b", "llama-3.2-3b-instruct"];
    let mut samples = [Vec::new(), Vec::new()];
    for pair in 0..10 {
        for i in [pair % 2, 1 - pair % 2] {
            let launch = rows.next().unwrap();
            assert_eq!(launch["run"], pair);
            assert_eq!(launch["model"], models[i]);
            assert_eq!(launch["sha256"], pins[models[i]]["sha256"]);
            assert!(processes.insert(launch["pid"].as_u64().unwrap()));
            let values = launch["cancel_to_release_us"].as_array().unwrap();
            assert_eq!(values.len(), 12);
            samples[i].extend(values.iter().map(|n| n.as_u64().unwrap()));
        }
    }
    assert!(rows.next().is_none());
    for (model, mut times) in models.into_iter().zip(samples) {
        times.sort_unstable();
        assert_eq!(times.len(), 120);
        println!(
            "{model} cancel to release in µs   median {}   p95 {}   max {}   below 20 ms {}/120",
            (times[59] as f64 + times[60] as f64) / 2.,
            times[113],
            times[119],
            times.iter().filter(|&&us| us < 20_000).count()
        );
    }
}
