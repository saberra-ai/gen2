use gen2::{
    Runtime, Session,
    advanced::generation::Settings,
    planning::{Decision, LoadSnapshot, Outcome, Reason},
};

#[path = "../src/test_support/local_gguf.rs"]
mod fixtures;

#[cfg(feature = "backend-llamacpp")]
#[test]
fn default_load_respects_hard_limits_without_loading_an_alternative() {
    use gen2::planning::Candidate;
    let directory = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(directory.path());
    let mut settings = Settings::default();
    settings.system.ctx_size = Some(1024);
    settings.system.gpu_layers = Some(0);
    let rt = Runtime::builder()
        .settings(settings)
        .max_active_sessions(1)
        .resident_memory_budget_mb(0)
        .catalog([Candidate::local(
            "other",
            directory.path().join("other.gguf"),
        )])
        .build()
        .unwrap();
    let before = rt.stats();
    let error = rt.load(path).unwrap_err().to_string();
    assert!(error.contains("model admission denied"), "{error}");
    assert!(error.contains("context_tokens=1024"), "{error}");
    assert!(error.contains("available_for_model_mb=0"), "{error}");
    assert_eq!(rt.stats(), before);
    assert!(rt.models().is_empty());
}

#[cfg(feature = "backend-llamacpp")]
#[test]
#[ignore = "requires PIO_TEST_MODEL"]
fn live_default_load_and_generation_share_weights_and_respect_overrides() -> gen2::Result<()> {
    use gen2::planning::{ContextPolicy, PrefillPolicy};
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    {
        let model = gen2::load(&path)?;
        let cold = model.load_explanation().unwrap();
        assert_eq!(cold.selected(), Some("pinned"));
        assert!(!cold.candidates[0].resident);
        let rt = model.runtime();
        assert!(rt.explain_load(&path)?.snapshot.already_resident);
        let again = rt.load(&path)?;
        let mut session = Session::new();
        let plan = again.turn(&mut session).user("Hi").explain();
        assert!(plan.load.unwrap().snapshot.already_resident);
        assert_eq!(model.id(), again.id());
        assert_eq!(rt.models().len(), 1);
        assert!(again.load_explanation().unwrap().candidates[0].resident);
        assert!(!cold.candidates[0].resident);
        let request = again.generate("Name one color.").greedy().max_tokens(16);
        assert_eq!(
            request.explain_blocking_schedule().context_policy,
            Some(ContextPolicy::TryReuse)
        );
        let answer = request.text()?;
        assert!(!answer.is_empty());
        assert_eq!(
            model
                .generate("Name one color.")
                .greedy()
                .max_tokens(16)
                .text()?,
            answer
        );
    }
    let mut settings = Settings::default();
    settings.system.ctx_size = Some(2048);
    settings.system.gpu_layers = Some(0);
    let rt = Runtime::builder()
        .settings(settings)
        .prefill_policy(PrefillPolicy::Responsive)
        .reuse_one_shot_contexts(false)
        .build()?;
    let model = rt.load(path)?;
    assert_eq!(model.memory_plan().unwrap().context_tokens, 2048);
    assert_eq!(
        model.load_explanation().unwrap().candidates[0].gpu_layers,
        Some(0)
    );
    let plan = model
        .generate("Hello")
        .greedy()
        .max_tokens(8)
        .explain_blocking_schedule();
    assert_eq!(plan.prefill_policy, PrefillPolicy::Responsive);
    assert_eq!(plan.context_policy, Some(ContextPolicy::Disabled));
    Ok(())
}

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
            let load = analysis.load.as_ref().unwrap();
            assert_eq!(load.attempts.len(), 1);
            assert_eq!(load.attempts[0].explanation.selected(), Some("pinned"));
            assert_eq!(load.commits.len(), 1);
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

#[cfg(feature = "backend-llamacpp")]
#[test]
#[ignore = "requires PIO_TEST_MODEL"]
fn oversized_text_reports_capacity_before_native_prefill() -> gen2::Result<()> {
    use gen2::planning::NativePhase;
    let rt = Runtime::builder().execution_history(1).build()?;
    let model = rt
        .load_with(std::env::var_os("PIO_TEST_MODEL").unwrap())
        .context(2048)
        .load()?;
    let mut request = model.generate(" x".repeat(8192)).greedy().max_tokens(4);
    let receipt = request.execution_receipt().unwrap();
    let error = request.run().unwrap_err();
    assert_eq!(error.code(), Some("context_overflow"));
    assert_eq!(error.failure_kind(), gen2::FailureKind::InvalidRequest);
    let analysis = receipt.explain_analyze().unwrap();
    assert_eq!(analysis.report.text_events, 0);
    assert!(!analysis.native.contains_key(&NativePhase::Prefill));
    assert!(!analysis.native.contains_key(&NativePhase::Decode));
    assert!(
        model
            .generate("Hello")
            .greedy()
            .max_tokens(4)
            .run()?
            .usage()
            .completion_tokens
            > 0
    );
    Ok(())
}

#[cfg(feature = "backend-llamacpp")]
#[test]
#[ignore = "requires the Qwen3 0.6B fixture in PIO_TEST_MODEL"]
fn cold_and_warm_history_use_the_same_overflow_policy() -> gen2::Result<()> {
    let rt = Runtime::builder().include_meta(false).build()?;
    let model = rt
        .load_with(std::env::var_os("PIO_TEST_MODEL").unwrap())
        .context(2048)
        .load()?;
    let submit = |session: &mut Session| {
        model
            .turn(session)
            .user(" x".repeat(1200))
            .reasoning(gen2::model::ThinkingMode::Off)
            .greedy()
            .max_tokens(4)
            .run()
    };
    let mut warm = Session::new();
    submit(&mut warm)?;
    let mut cold = warm.fork();
    for session in [&mut warm, &mut cold] {
        let result = submit(session);
        if env!("CARGO_PKG_VERSION_MAJOR") == "0" {
            result?;
            assert!(session.shed() > 0);
        } else {
            assert_eq!(result.unwrap_err().code(), Some("context_overflow"));
            assert_eq!(session.shed(), 0);
        }
        assert_eq!(session.messages()[0].text(), " x".repeat(1200));
    }
    Ok(())
}

#[cfg(feature = "backend-llamacpp")]
#[test]
#[ignore = "requires the Qwen3 0.6B fixture in PIO_TEST_MODEL"]
fn a_short_reply_can_use_the_last_64_tokens_of_a_window() -> gen2::Result<()> {
    let rt = Runtime::builder().include_meta(false).build()?;
    let model = rt
        .load_with(std::env::var_os("PIO_TEST_MODEL").unwrap())
        .context(2048)
        .load()?;
    let submit = |n| {
        model
            .generate(" x".repeat(n))
            .reasoning(gen2::model::ThinkingMode::Off)
            .max_tokens(4)
            .greedy()
            .run()
    };
    let overhead = submit(1)?.usage().prompt_tokens as usize - 1;
    let response = submit(2000 - overhead)?;
    assert_eq!(response.usage().prompt_tokens, 2000);
    assert!((1..=4).contains(&response.usage().completion_tokens));
    Ok(())
}

#[cfg(feature = "backend-llamacpp")]
#[test]
#[ignore = "requires the Qwen3 0.6B fixture in PIO_TEST_MODEL"]
fn implicit_prompt_matches_the_host_policy_for_this_major_version() -> gen2::Result<()> {
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let count = |configured: Option<bool>| -> gen2::Result<u32> {
        let mut builder = Runtime::builder();
        if let Some(enabled) = configured {
            builder = builder.include_meta(enabled);
        }
        let model = builder.build()?.load_with(&path).context(2048).load()?;
        Ok(model
            .generate("Hello")
            .greedy()
            .max_tokens(1)
            .run()?
            .usage()
            .prompt_tokens)
    };
    let standalone = count(Some(false))?;
    let pio = count(Some(true))?;
    let default = count(None)?;
    if std::env::var("PIO_DISABLE_META_PROMPT").as_deref() == Ok("1") {
        assert_eq!(pio, standalone);
    } else {
        assert!(pio > standalone);
    }
    assert_eq!(
        default,
        if env!("CARGO_PKG_VERSION_MAJOR") == "0" {
            pio
        } else {
            standalone
        }
    );
    Ok(())
}
