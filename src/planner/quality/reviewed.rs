use super::{CASES, Input, measure};
use crate::{
    Runtime,
    planning::{Candidate, KvType, PrefillPolicy, Reason, Task},
};
use serde_json::{Value, json};
use std::{fs::File, path::PathBuf};
use uuid::Uuid;

const TASKS: [(&str, Uuid); 3] = [
    ("Assistant", Uuid::from_u128(1)),
    ("Extraction", Uuid::from_u128(2)),
    ("Tools", Uuid::from_u128(3)),
];

fn reviewed(id: &str, key: &str, variable: &str) -> Candidate {
    let pins: Value = serde_json::from_str(include_str!(
        "../../../benches/fixtures/embedded/models.json"
    ))
    .unwrap();
    let path = PathBuf::from(std::env::var_os(variable).unwrap());
    let digest = hex::decode(pins[key]["sha256"].as_str().unwrap())
        .unwrap()
        .try_into()
        .unwrap();
    let mut candidate = Candidate::verified_local(id, &path, digest)
        .unwrap()
        .gpu_layers(29);
    let runtime = Runtime::builder().max_active_sessions(1).build().unwrap();
    let request = runtime.auto().candidates([candidate.clone()]).context(2048);
    let (mut run, loaded) = measure(&path, digest, &request);
    let model = loaded.unwrap();
    let offload = model.info().offload.unwrap();
    assert_eq!(
        (offload.layers, offload.backend.as_deref()),
        (29, Some("MTL"))
    );
    run["variant"]["offload"] = json!(offload);

    for (task, workload) in TASKS {
        let mut ranking = vec![];
        let mut holdout = vec![];
        for (index, line) in CASES.lines().enumerate() {
            let case: Input = serde_json::from_str(line).unwrap();
            if case.task != task {
                continue;
            }
            let answer = &run["answers"][&case.id];
            let correct = answer["status"] == "completed" && answer["value"] == case.expected;
            let set = match case.split.as_str() {
                "qualification" => &mut ranking,
                "holdout" => &mut holdout,
                _ => panic!("unknown quality split"),
            };
            set.push((index as u64, correct));
        }
        candidate = candidate
            .reviewed_workload(workload, &model, &ranking, &holdout)
            .unwrap();
    }
    let dir = PathBuf::from(std::env::var_os("GEN2_REVIEW_DIR").unwrap());
    serde_json::to_writer(
        File::create_new(dir.join(format!("{id}.json"))).unwrap(),
        &run,
    )
    .unwrap();
    candidate
}

#[test]
#[ignore = "requires both pinned Metal models and a new GEN2_REVIEW_DIR"]
fn reviewed_quality_selection() {
    let catalog = [
        reviewed("qwen", "qwen3-0.6b", "PIO_TEST_MODEL"),
        reviewed("llama", "llama-3.2-3b-instruct", "PIO_TEST_SECOND_MODEL"),
    ];
    let runtime = Runtime::builder()
        .catalog(catalog.clone())
        .max_active_sessions(1)
        .build()
        .unwrap();
    for (name, id) in TASKS {
        let request = runtime.auto().task(Task::Workload(id)).min_quality(80);
        let plan = request.explain().unwrap();
        let (winner, rejected, reason) = match name {
            "Assistant" => (None, "llama", Reason::HoldoutBelowQualityFloor),
            "Extraction" => (Some("llama"), "qwen", Reason::HoldoutBelowQualityFloor),
            "Tools" => (Some("qwen"), "llama", Reason::BelowQualityFloor),
            _ => unreachable!(),
        };
        assert_eq!(plan.selected(), winner, "{name}");
        let loser = plan.candidates.iter().find(|c| c.id == rejected).unwrap();
        assert_eq!(loser.reasons, [reason], "{name}");
        assert_eq!(plan.candidates.len(), 2);
        let unfiltered = runtime.auto().task(Task::Workload(id)).explain().unwrap();
        for (before, after) in unfiltered.candidates.iter().zip(&plan.candidates) {
            assert_eq!(before.quality, after.quality);
            assert!(before.reasons.is_empty());
        }
        if let Some(selected) = plan.selected() {
            let report = runtime.load_plan_report(&request.plan().unwrap());
            assert_eq!(report.attempts[0].explanation.selected(), Some(selected));
            let model = report.result.unwrap();
            assert_eq!(model.memory_plan().unwrap().context_tokens, 2048);
        } else {
            assert!(request.plan().is_err());
        }
        println!(
            "REVIEW {}",
            json!({"task":name,"selected":plan.selected(),
            "alternatives":plan.candidates.iter().map(|c|json!({
                "id":c.id, "score":c.quality, "reasons":c.reasons,
            })).collect::<Vec<_>>() })
        );
    }
    let task = Task::Workload(TASKS[0].1);
    let mut settings = crate::engine::Settings::default();
    settings.sampling.temperature = Some(0.3);
    for builder in [
        Runtime::builder().max_active_sessions(1).settings(settings),
        Runtime::builder().max_active_sessions(2),
        Runtime::builder()
            .max_active_sessions(1)
            .prefill_policy(PrefillPolicy::FirstText),
    ] {
        let changed = builder.catalog(catalog.clone()).build().unwrap();
        let plan = changed.auto().task(task).explain().unwrap();
        assert!(plan.selected().is_none());
        for alt in plan.candidates {
            assert_eq!(alt.quality, None);
            assert!(alt.reasons.contains(&Reason::UnqualifiedVariant));
        }
    }
    for c in catalog {
        for changed in [c.clone().gpu_layers(0), c.kv_type(KvType::Q8)] {
            let plan = runtime
                .auto()
                .task(task)
                .candidates([changed])
                .explain()
                .unwrap();
            assert!(plan.selected().is_none());
            assert!(
                plan.candidates[0]
                    .reasons
                    .contains(&Reason::UnqualifiedVariant)
            );
        }
    }
}
