#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Runtime,
    planning::{CalibrationScope, Candidate, Costs, Degradation, DegradationPolicy, Reason, Task},
};
use sha2::{Digest, Sha256};
use std::time::Duration;

#[path = "../src/test_support/local_gguf.rs"]
mod fixtures;

const LETTERS: Task = Task::Workload(uuid::Uuid::from_u128(1));
const WORDS: Task = Task::Workload(uuid::Uuid::from_u128(2));

fn timing(ms: u64) -> Costs {
    Costs {
        first_visible: Duration::from_millis(ms),
        per_token: Duration::ZERO,
        energy_microjoules: None,
    }
}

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
        .task_costs_by_context(
            LETTERS,
            [
                (2048, Some(timing(50)), None),
                (32768, Some(timing(150)), None),
            ],
        )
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
    assert_eq!(plan.explanation().candidates[0].costs, Some(timing(50)));
    assert!(recover(WORDS).is_none());
    assert!(runtime.models().is_empty());
}

#[test]
fn changing_task_after_preview_rechecks_quality_before_latency() {
    let dir = tempfile::tempdir().unwrap();
    let file = fixtures::hybrid_header(dir.path());
    let fast = candidate(&file, "fast")
        .quality(LETTERS, 33)
        .quality(WORDS, 96)
        .costs(timing(1000))
        .task_costs(LETTERS, Some(timing(5)), None);
    let strong = candidate(&file, "strong")
        .quality(LETTERS, 91)
        .quality(WORDS, 95)
        .costs(timing(1))
        .task_costs(LETTERS, Some(timing(105)), None);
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
        assert_eq!(preview.candidates[0].costs, Some(timing(5)));
        assert_eq!(preview.candidates[1].costs, Some(timing(105)));
        assert_eq!(preview.candidates[0].reasons, [Reason::BelowQualityFloor]);
        let other = request.task(WORDS).explain().unwrap();
        assert_eq!(other.selected(), Some("fast"));
        assert!(other.candidates.iter().all(|c| c.costs.is_none()));
    }
}

#[test]
#[ignore = "requires pinned Qwen3 0.6B in PIO_TEST_MODEL"]
fn resident_eligibility_and_costs_follow_the_requested_workload() {
    let models: serde_json::Value =
        serde_json::from_str(include_str!("../benches/fixtures/embedded/models.json")).unwrap();
    let digest = hex::decode(models["qwen3-0.6b"]["sha256"].as_str().unwrap())
        .unwrap()
        .try_into()
        .unwrap();
    let candidate =
        Candidate::verified_local("local", std::env::var_os("PIO_TEST_MODEL").unwrap(), digest)
            .unwrap()
            .quality_by_context(LETTERS, [(2048, 94)])
            .unwrap()
            .quality_by_context(WORDS, [(2048, 60)])
            .unwrap()
            .costs(timing(1))
            .task_costs(LETTERS, Some(timing(200)), Some(timing(20)))
            .task_costs(WORDS, Some(timing(180)), None);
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
    assert_eq!(
        cold.explain().unwrap().candidates[0].costs,
        Some(timing(200))
    );
    let _model = cold.load().unwrap();
    let warm = request(LETTERS).explain().unwrap();
    assert!(warm.candidates[0].resident);
    assert_eq!(warm.candidates[0].costs, Some(timing(20)));
    let rejected = request(WORDS).explain().unwrap();
    assert!(rejected.candidates[0].resident);
    assert_eq!(rejected.candidates[0].costs, None);
    assert_eq!(rejected.candidates[0].reasons, [Reason::BelowQualityFloor]);
    assert!(request(WORDS).load().is_err());
    assert_eq!(request(LETTERS).explain().unwrap(), warm);
    let scoped = Candidate::verified_local(
        "scoped",
        std::env::var_os("PIO_TEST_MODEL").unwrap(),
        digest,
    )
    .unwrap()
    .quality(LETTERS, 94)
    .task_costs_by_context(
        LETTERS,
        [
            (2048, Some(timing(300)), Some(timing(30))),
            (4096, Some(timing(400)), Some(timing(40))),
        ],
    )
    .unwrap();
    let preview = |model, window| {
        request(LETTERS)
            .candidates([model])
            .context(window)
            .explain()
            .unwrap()
            .candidates
            .remove(0)
    };
    let reused = preview(scoped.clone(), 2048);
    assert!(reused.resident);
    assert_eq!(reused.costs, Some(timing(30)));
    let cold = preview(scoped.clone(), 4096);
    assert!(!cold.resident);
    assert_eq!(cold.costs, Some(timing(400)));
    let no_warm = scoped
        .task_costs_by_context(LETTERS, [(2048, Some(timing(9)), None)])
        .unwrap();
    assert_eq!(preview(no_warm, 2048).costs, None);
}

#[test]
fn the_selected_window_sets_the_latency_and_quality_together() {
    let dir = tempfile::tempdir().unwrap();
    let file = fixtures::hybrid_header(dir.path());
    let runtime = Runtime::builder()
        .resident_memory_budget_mb(8192)
        .build()
        .unwrap();
    let flexible = candidate(&file, "flex")
        .quality_by_context(WORDS, [(2048, 91), (32768, 98)])
        .unwrap()
        .task_costs_by_context(
            WORDS,
            [
                (32768, Some(timing(150)), None),
                (2048, Some(timing(50)), None),
            ],
        )
        .unwrap();
    let other =
        candidate(&file, "steady")
            .quality(WORDS, 95)
            .task_costs(WORDS, Some(timing(90)), None);
    for options in [[flexible.clone(), other.clone()], [other, flexible]] {
        for (deadline, expected, window, ms) in [
            (30, "flex", 2048, 50),
            (70, "flex", 2048, 50),
            (100, "steady", 2048, 50),
            (200, "flex", 32768, 150),
        ] {
            let request = runtime
                .auto()
                .candidates(options.clone())
                .task(WORDS)
                .context_at_least(2048)
                .expected_output_tokens(1)
                .min_quality(90)
                .completion_target(Duration::from_millis(deadline));
            let plan = request.explain().unwrap();
            assert_eq!(plan.selected(), Some(expected));
            let flex = plan.candidates.iter().find(|a| a.id == "flex").unwrap();
            assert_eq!(flex.costs, Some(timing(ms)));
            assert_eq!(
                flex.admission
                    .as_ref()
                    .unwrap()
                    .snapshot
                    .memory
                    .context_tokens,
                window
            );
            assert_eq!(request.plan().unwrap().explanation(), &plan);
            let fixed = request.context(32768).explain().unwrap();
            assert_eq!(
                fixed.selected(),
                Some(if deadline < 150 { "steady" } else { "flex" })
            );
        }
    }
    assert!(runtime.models().is_empty());
}

#[test]
fn exact_timings_never_fill_gaps_from_another_scope() {
    let dir = tempfile::tempdir().unwrap();
    let file = fixtures::hybrid_header(dir.path());
    let runtime = Runtime::builder().build().unwrap();
    let model = candidate(&file, "model")
        .quality(Task::Assistant, 90)
        .costs(timing(5))
        .task_costs(Task::Assistant, Some(timing(10)), None)
        .task_costs_by_context(
            Task::Assistant,
            [
                (2048, Some(timing(20)), None),
                (4096, None, Some(timing(30))),
            ],
        )
        .unwrap();
    let estimate = |model, task, window| {
        runtime
            .auto()
            .task(task)
            .candidates([model])
            .context(window)
            .explain()
            .unwrap()
            .candidates[0]
            .costs
    };
    assert_eq!(
        estimate(model.clone(), Task::Assistant, 2048),
        Some(timing(20))
    );
    assert_eq!(estimate(model.clone(), Task::Assistant, 4096), None);
    assert_eq!(estimate(model.clone(), Task::Assistant, 8192), None);
    assert_eq!(estimate(model.clone(), Task::Tools, 2048), Some(timing(5)));
    assert_eq!(
        estimate(
            model
                .clone()
                .task_costs(Task::Assistant, Some(timing(15)), None),
            Task::Assistant,
            2048
        ),
        Some(timing(15))
    );
    let row = (2048, Some(timing(1)), None);
    for rows in [
        vec![],
        vec![row, row],
        vec![(0, row.1, None)],
        vec![(1, None, None)],
        (1..=17).map(|n| (n, row.1, None)).collect(),
    ] {
        assert!(model.clone().task_costs_by_context(WORDS, rows).is_err());
    }
    assert!(
        model
            .task_costs_by_context(WORDS, (1..=16).map(|n| (n, row.1, None)))
            .is_ok()
    );
}
