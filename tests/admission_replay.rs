use gen2::planning::{Decision, LoadPreview, LoadSnapshot, Reason};
use serde_json::Value;

#[test]
fn replay_preview_and_commit_without_the_model_or_device() {
    let record: Value = serde_json::from_str(include_str!(
        "../benches/fixtures/embedded/admission-v1.json"
    ))
    .unwrap();
    for phase in ["preview", "commit"] {
        let snapshot: LoadSnapshot =
            serde_json::from_value(record[phase]["snapshot"].clone()).unwrap();
        assert_eq!(
            serde_json::to_value(LoadPreview::from(snapshot.clone())).unwrap(),
            record[phase]
        );

        let quota = snapshot.committed_mb.unwrap() + snapshot.memory.total_mb;
        let at_limit = LoadSnapshot {
            quota_mb: quota,
            ..snapshot
        };
        assert_eq!(at_limit.evaluate(), Decision::Eligible);
        let over = LoadSnapshot {
            committed_mb: at_limit.committed_mb.map(|n| n + 1),
            ..at_limit.clone()
        };
        let refused = |reason| Decision::Refused {
            reasons: vec![reason],
        };
        assert_eq!(over.evaluate(), refused(Reason::MemoryLimit));
        let process_limit = LoadSnapshot {
            process_limit_mb: at_limit.process_mb + at_limit.memory.total_mb,
            ..at_limit.clone()
        };
        assert_eq!(process_limit.evaluate(), refused(Reason::ProcessLimit));
        let hit = LoadSnapshot {
            already_resident: true,
            ..over
        };
        assert_eq!(hit.evaluate(), Decision::Eligible);
        let paused = LoadSnapshot {
            pressure_allows: false,
            ..hit
        };
        assert_eq!(paused.evaluate(), refused(Reason::MemoryPressure));
    }
}

#[cfg(feature = "backend-llamacpp")]
#[path = "../src/test_support/local_gguf.rs"]
mod fixtures;

#[cfg(feature = "backend-llamacpp")]
#[test]
fn pinned_preview_keeps_pending_checks_and_refuses_a_replaced_artifact() {
    use gen2::{Runtime, model::RequestCapabilities};

    let directory = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(directory.path());
    let runtime = Runtime::builder()
        .resident_memory_budget_mb(8192)
        .build()
        .unwrap();
    let request = runtime
        .load_with(&path)
        .gpu_layers(0)
        .context(2048)
        .require(RequestCapabilities::REQUEST_SCHEMA);
    let before = runtime.stats();
    let plan = request.plan().unwrap();
    let frozen = serde_json::to_value(plan.explanation()).unwrap();
    let candidate = &frozen["candidates"][0];
    assert_eq!(frozen["version"], 1);
    assert_eq!(frozen["pinned"], true);
    assert_eq!(candidate["id"], "pinned");
    assert_eq!(candidate["capabilities_pending"], true);
    assert_eq!(candidate["admission"]["decision"], "Eligible");
    assert_eq!(candidate["reasons"], serde_json::json!([]));
    assert_eq!(runtime.stats(), before);
    std::fs::write(&path, b"changed").unwrap();
    assert!(matches!(plan.load(), Err(gen2::Error::InvalidRequest(_))));
    assert_eq!(
        serde_json::to_value(request.explain().unwrap()).unwrap(),
        frozen
    );
    let current = runtime.load_with(&path).explain().unwrap();
    assert_eq!(current.selected(), None);
    assert_eq!(current.candidates[0].reasons, [Reason::InvalidArtifact]);
    assert!(runtime.models().is_empty());
}
