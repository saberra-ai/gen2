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
            let analysis = runtime.explain_analyze(report.request_id).unwrap();
            assert_eq!(&analysis.report, report);
            assert!(analysis.load.is_none());
            assert_eq!(analysis.failure_code, None);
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

#[test]
#[ignore = "requires PIO_TEST_MODEL"]
fn cancellation_reports_slot_release_independently_of_event_delivery() {
    use std::time::{Duration, Instant};
    let runtime = Runtime::builder()
        .execution_history(2)
        .max_active_sessions(1)
        .build()
        .unwrap();
    let model = runtime
        .load(std::env::var_os("PIO_TEST_MODEL").unwrap())
        .unwrap();
    let mut session = Session::new();
    let turn = model
        .turn(&mut session)
        .user("Count from 1 to 500 and describe each number.")
        .max_tokens(512);
    let id = turn.request_id().unwrap();
    let stop = turn.canceller();
    let mut stream = turn.stream().unwrap();
    for event in &mut stream {
        if matches!(
            event.unwrap(),
            gen2::Event::TextDelta(_) | gen2::Event::ReasoningDelta(_)
        ) {
            stop.cancel();
            break;
        }
    }
    let _reply = stream.finish().unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let timing = runtime.controller_timing(id).unwrap();
        if let Some(released) = timing.slot_released_us {
            assert!(timing.started_us.unwrap() <= released);
            assert!(timing.cooperative_steps > 0);
            assert!(timing.cooperative_prefill_us <= released);
            assert!(timing.cancel_to_release_us.unwrap() <= released);
            break;
        }
        assert!(Instant::now() < deadline, "controller slot remained active");
        std::thread::sleep(Duration::from_millis(1));
    }
    let completed = runtime.controller_timing(id).unwrap();
    stop.cancel();
    assert_eq!(runtime.controller_timing(id).unwrap(), completed);
    let analysis = runtime.explain_analyze(id).unwrap();
    assert_eq!(analysis.controller, completed);
    assert_eq!(analysis.yields, runtime.yield_stats(id));
    assert_eq!(analysis.prefill, runtime.prefill_stats(id));
    assert_eq!(analysis.failure_code, None);
    assert_eq!(
        runtime.execution_report(id).unwrap().outcome,
        Outcome::Cancelled
    );
}

#[test]
#[ignore = "requires PIO_TEST_MODEL"]
fn live_cancel_to_release_by_phase() {
    use std::time::{Duration, Instant};
    let (model, trials) = scheduler_fixture();
    for (phase, completed_steps) in [
        ("setup", 0),
        ("prefill", 1),
        ("prefill_late", 6),
        ("decode", 0),
    ] {
        let mut releases = Vec::new();
        let mut terminals = Vec::new();
        for _ in 0..trials {
            let mut session = Session::new();
            let input = if phase == "decode" {
                "Describe the Amazon rainforest in detail.".to_owned()
            } else {
                " apple".repeat(1300)
            };
            let turn = model
                .turn(&mut session)
                .user(input)
                .max_tokens(256)
                .greedy();
            let stop = turn.canceller();
            let mut stream = turn.stream().unwrap();
            let wait = Instant::now();
            if phase == "decode" {
                assert!(stream.any(|event| matches!(
                    event.unwrap(),
                    gen2::Event::TextDelta(_) | gen2::Event::ReasoningDelta(_)
                )));
            } else {
                loop {
                    let progress = stop.controller_timing().unwrap();
                    if progress.started_us.is_some()
                        && progress.cooperative_steps >= completed_steps
                    {
                        break;
                    }
                    assert!(wait.elapsed() < Duration::from_secs(10), "{phase}");
                    std::thread::sleep(Duration::from_micros(200));
                }
            }
            let start = Instant::now();
            stop.cancel();
            let reply = stream.finish().unwrap();
            terminals.push(start.elapsed().as_micros());
            assert_eq!(
                reply.execution_report().unwrap().outcome,
                Outcome::Cancelled
            );
            loop {
                if let Some(elapsed) = stop.controller_timing().unwrap().cancel_to_release_us {
                    releases.push(elapsed);
                    break;
                }
                assert!(start.elapsed() < Duration::from_secs(10), "{phase}");
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        releases.sort();
        terminals.sort();
        let index = (95 * trials).div_ceil(100) - 1;
        eprintln!(
            "cancel phase={phase} trials={trials} release_p95_us={} terminal_p95_us={}",
            releases[index], terminals[index]
        );
    }
}

#[test]
#[ignore = "requires PIO_TEST_MODEL"]
fn live_long_prefill_first_visible() {
    use gen2::model::ThinkingMode;
    let (model, trials) = scheduler_fixture();
    let runtime = model.runtime();
    let mut latencies = Vec::new();
    let mut steps = Vec::new();
    let mut expected = None;
    let input = " apple".repeat(1300) + "\nWhat fruit was repeated? Answer in one word.";
    for trial in 0..=trials {
        let reply = model
            .generate(input.clone())
            .max_tokens(8)
            .reasoning(ThinkingMode::Off)
            .greedy()
            .run()
            .unwrap();
        let report = reply.execution_report().unwrap();
        let timing = runtime.controller_timing(report.request_id).unwrap();
        assert!(timing.cooperative_steps > 0);
        let text = reply.text();
        assert!(!text.trim().is_empty());
        assert_eq!(&text, expected.get_or_insert_with(|| text.clone()));
        if trial > 0 {
            latencies.push(report.first_visible_us.unwrap());
            steps.push(timing.cooperative_steps);
        }
    }
    latencies.sort();
    steps.sort();
    let p95 = (95 * trials).div_ceil(100) - 1;
    eprintln!(
        "long prefill trials={trials} median_us={} p95_us={} median_steps={}",
        latencies[(trials - 1) / 2],
        latencies[p95],
        steps[(trials - 1) / 2]
    );
}

fn scheduler_fixture() -> (gen2::Model, usize) {
    let trials = std::env::var("PIO_SCHEDULER_TRIALS")
        .ok()
        .and_then(|n| n.parse::<usize>().ok())
        .unwrap_or(1)
        .clamp(1, 1000);
    let runtime = Runtime::builder()
        .execution_history(2)
        .max_active_sessions(1)
        .build()
        .unwrap();
    let model = runtime
        .load_with(std::env::var_os("PIO_TEST_MODEL").unwrap())
        .context(2048)
        .load()
        .unwrap();
    (model, trials)
}
