use gen2::{
    Runtime, Session,
    advanced::generation::Settings,
    planning::{Decision, LoadSnapshot, Outcome, Reason},
};

#[path = "../src/test_support/local_gguf.rs"]
mod fixtures;

#[test]
fn explain_denied_preserves_all_charges_and_cannot_load_or_evict() {
    let directory = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(directory.path());
    let mut settings = Settings::default();
    settings.system.ctx_size = Some(1024);
    settings.system.gpu_layers = Some(0);
    let runtime = Runtime::builder()
        .settings(settings)
        .max_active_sessions(1)
        .resident_memory_budget_mb(0)
        .execution_history(4)
        .build()
        .unwrap();
    let before = runtime.stats();
    let preview = runtime.explain_load(&path).unwrap();
    assert_eq!(preview.snapshot.memory.total_mb, 1210);
    assert_eq!(preview.snapshot.memory.context_tokens, 1024);
    let Decision::Refused { reasons } = &preview.decision else {
        panic!("expected denial")
    };
    assert!(reasons.contains(&Reason::MemoryLimit));
    assert!(preview.to_string().contains("1210"));
    let encoded = serde_json::to_string(&preview).unwrap();
    assert!(!encoded.contains("synthetic-hybrid"));
    let replay: LoadSnapshot =
        serde_json::from_value(serde_json::to_value(&preview.snapshot).unwrap()).unwrap();
    assert_eq!(replay.evaluate(), preview.decision);
    assert!(runtime.models().is_empty());
    assert_eq!(runtime.stats(), before);
    assert!(runtime.execution_reports().is_empty());
}

#[test]
#[ignore = "requires PIO_TEST_MODEL"]
fn live_observation_does_not_change_output_or_run_twice() {
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let run = |history| {
        let runtime = Runtime::builder()
            .execution_history(history)
            .build()
            .unwrap();
        let preview = runtime.explain_load(&path).unwrap();
        assert!(matches!(preview.decision, Decision::Eligible));
        assert!(runtime.models().is_empty());
        let model = runtime.load(&path).unwrap();
        let mut session = Session::new();
        let turn = model
            .turn(&mut session)
            .user("Say hello")
            .greedy()
            .max_tokens(12);
        let plan = turn.explain();
        let id = turn.request_id();
        assert_eq!(plan.max_tokens, Some(12));
        assert!(runtime.execution_reports().is_empty());
        let reply = turn.run().unwrap();
        assert!(!reply.text().is_empty() || reply.reasoning().is_some());
        if history == 0 {
            assert!(reply.execution_report().is_none());
            assert!(runtime.execution_reports().is_empty());
        } else {
            let report = reply.execution_report().unwrap();
            assert_eq!(report.request_id, id.unwrap());
            assert_eq!(report.plan, plan);
            assert_eq!(
                report.completion_tokens,
                Some(reply.usage().completion_tokens)
            );
            assert_eq!(
                report.plan.load.as_ref().unwrap().snapshot.memory,
                *model.memory_plan().unwrap()
            );
            assert_eq!(
                runtime.execution_report(report.request_id).as_deref(),
                Some(report)
            );
            assert_eq!(runtime.execution_reports().len(), 1);
            assert!(!serde_json::to_string(report).unwrap().contains("Say hello"));
            let turn = model.turn(&mut session).user("Never stage this");
            turn.canceller().cancel();
            let cancelled = turn.run().unwrap();
            assert_eq!(
                cancelled.execution_report().unwrap().outcome,
                Outcome::Cancelled
            );
            assert!(runtime.execution_report(report.request_id).is_none());
            assert_eq!(session.len(), 2);
        }
        (reply.text(), reply.reasoning())
    };
    assert_eq!(run(0), run(1));
}
