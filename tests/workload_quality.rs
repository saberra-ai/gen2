#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Runtime,
    planning::{CalibrationScope, Candidate, Degradation, DegradationPolicy, Reason, Task},
};
use sha2::{Digest, Sha256};

#[path = "../src/test_support/local_gguf.rs"]
mod fixtures;

const LETTERS: Task = Task::Workload(uuid::Uuid::from_u128(1));
const WORDS: Task = Task::Workload(uuid::Uuid::from_u128(2));

fn candidate(file: &std::path::Path, id: &str) -> Candidate {
    let hash = Sha256::digest(std::fs::read(file).unwrap()).into();
    Candidate::verified_local(id, file, hash).unwrap()
}

#[test]
fn workload_never_borrows_another_approval_or_unverified_weights() {
    let dir = tempfile::tempdir().unwrap();
    let file = fixtures::hybrid_header(dir.path());
    let runtime = Runtime::builder()
        .catalog([
            candidate(&file, "general").quality(Task::Assistant, 100),
            candidate(&file, "words").quality(WORDS, 99),
            Candidate::local("unchecked", &file).quality(LETTERS, 100),
            candidate(&file, "unchecked-draft")
                .quality(LETTERS, 99)
                .dflash2(&file, 4),
        ])
        .build()
        .unwrap();
    let request = runtime.auto().task(LETTERS).context(2048);
    let preview = request.explain().unwrap();
    assert_eq!(preview.selected(), None);
    assert_eq!(preview.candidates[0].reasons, [Reason::MissingEvidence]);
    assert_eq!(preview.candidates[1].reasons, [Reason::UnverifiedWorkload]);
    assert_eq!(preview.candidates[2].reasons, [Reason::UnverifiedWorkload]);
    assert_eq!(preview.candidates[3].reasons, [Reason::MissingEvidence]);
    assert!(request.plan().is_err());
    assert!(
        runtime
            .auto()
            .task(Task::Workload(uuid::Uuid::nil()))
            .explain()
            .is_err()
    );
    assert!(runtime.models().is_empty());
}

#[test]
fn task_identity_follows_plan_recovery_and_calibration() {
    let dir = tempfile::tempdir().unwrap();
    let file = fixtures::hybrid_header(dir.path());
    let model = candidate(&file, "local")
        .quality_by_context(LETTERS, [(2048, 92), (32768, 98)])
        .unwrap()
        .quality_by_context(WORDS, [(2048, 70), (32768, 99)])
        .unwrap();
    let runtime = Runtime::builder()
        .catalog([model])
        .resident_memory_budget_mb(8192)
        .build()
        .unwrap();
    let req = |task| {
        runtime
            .auto()
            .task(task)
            .context(2048)
            .expected_output_tokens(1)
    };
    let scope = CalibrationScope {
        device: "fixture",
        workload: "same prompt family",
    };
    let key = |task| req(task).calibration_key(scope, "local").unwrap();
    assert_ne!(key(LETTERS), key(WORDS));
    let request = req(LETTERS);
    let preview = request.explain().unwrap();
    let id = "00000000-0000-0000-0000-000000000001";
    assert_eq!(
        serde_json::to_value(&preview).unwrap()["requirements"]["task"]["Workload"],
        id
    );
    assert!(preview.to_string().contains(id));
    assert_eq!(&preview, request.plan().unwrap().explanation());
    let small = preview.candidates[0]
        .admission
        .as_ref()
        .unwrap()
        .snapshot
        .memory
        .total_mb;
    let policy = DegradationPolicy::new([Degradation::ReduceContext]);
    let recover = |task| {
        runtime
            .auto()
            .task(task)
            .min_quality(90)
            .context_window(32768, 1536, 512)
            .memory_budget_mb(small)
            .recovery_plan(&policy)
            .unwrap()
    };
    let plan = recover(LETTERS).unwrap();
    assert_eq!(plan.explanation().requirements.task, Some(LETTERS));
    assert_eq!(plan.explanation().candidates[0].quality, Some(92));
    assert!(recover(WORDS).is_none());
    assert!(runtime.models().is_empty());
}

#[test]
fn changing_task_after_preview_rechecks_quality_before_latency() {
    use gen2::planning::Costs;
    use std::time::Duration;
    let dir = tempfile::tempdir().unwrap();
    let file = fixtures::hybrid_header(dir.path());
    let costs = |ms| Costs {
        first_visible: Duration::from_millis(ms),
        per_token: Duration::ZERO,
        energy_microjoules: None,
    };
    let fast = candidate(&file, "fast")
        .quality(LETTERS, 33)
        .quality(WORDS, 96)
        .costs(costs(1000))
        .task_costs(LETTERS, Some(costs(5)), None);
    let strong = candidate(&file, "strong")
        .quality(LETTERS, 91)
        .quality(WORDS, 95)
        .costs(costs(1))
        .task_costs(LETTERS, Some(costs(105)), None);
    let runtime = Runtime::builder().build().unwrap();
    for catalog in [[fast.clone(), strong.clone()], [strong, fast]] {
        let request = runtime
            .auto()
            .candidates(catalog)
            .task(LETTERS)
            .context(2048)
            .min_quality(90)
            .expected_output_tokens(1)
            .completion_target(Duration::from_millis(100));
        let preview = request.explain().unwrap();
        assert_eq!(preview.selected(), Some("strong"));
        assert_eq!(preview.candidates[0].costs, Some(costs(5)));
        assert_eq!(preview.candidates[1].costs, Some(costs(105)));
        assert_eq!(preview.candidates[0].reasons, [Reason::BelowQualityFloor]);
        let other = request.task(WORDS).explain().unwrap();
        assert_eq!(other.selected(), Some("fast"));
        assert!(other.candidates.iter().all(|c| c.costs.is_none()));
    }
}

#[test]
#[ignore = "requires pinned Qwen3 0.6B in PIO_TEST_MODEL"]
fn resident_eligibility_and_costs_follow_the_requested_workload() {
    use gen2::planning::Costs;
    use std::time::Duration;
    let models: serde_json::Value =
        serde_json::from_str(include_str!("../benches/fixtures/embedded/models.json")).unwrap();
    let digest = hex::decode(models["qwen3-0.6b"]["sha256"].as_str().unwrap())
        .unwrap()
        .try_into()
        .unwrap();
    let cost = |ms| Costs {
        first_visible: Duration::from_millis(ms),
        per_token: Duration::ZERO,
        energy_microjoules: None,
    };
    let candidate =
        Candidate::verified_local("local", std::env::var_os("PIO_TEST_MODEL").unwrap(), digest)
            .unwrap()
            .quality_by_context(LETTERS, [(2048, 94)])
            .unwrap()
            .quality_by_context(WORDS, [(2048, 60)])
            .unwrap()
            .costs(cost(1))
            .task_costs(LETTERS, Some(cost(200)), Some(cost(20)))
            .task_costs(WORDS, Some(cost(180)), None);
    let runtime = Runtime::builder().catalog([candidate]).build().unwrap();
    let request = |task| {
        runtime
            .auto()
            .task(task)
            .context(2048)
            .gpu_layers(0)
            .min_quality(80)
    };
    let cold = request(LETTERS);
    assert_eq!(cold.explain().unwrap().candidates[0].costs, Some(cost(200)));
    let _model = cold.load().unwrap();
    let warm = request(LETTERS).explain().unwrap();
    assert!(warm.candidates[0].resident);
    assert_eq!(warm.candidates[0].costs, Some(cost(20)));
    let rejected = request(WORDS).explain().unwrap();
    assert!(rejected.candidates[0].resident);
    assert_eq!(rejected.candidates[0].costs, None);
    assert_eq!(rejected.candidates[0].reasons, [Reason::BelowQualityFloor]);
    assert!(request(WORDS).load().is_err());
    assert_eq!(request(LETTERS).explain().unwrap(), warm);
}
