use gen2::{
    Runtime,
    planning::{HostSignals, Pressure, Thermal},
};
use std::time::{Duration, Instant};

#[test]
fn severe_pressure_blocks_admission_and_old_samples_cannot_reopen_it() {
    let runtime = Runtime::builder()
        .resident_memory_budget_mb(4096)
        .build()
        .unwrap();
    let now = Instant::now();
    let mut severe = HostSignals::at(now);
    severe.pressure = Some(Pressure::Severe);
    severe.thermal = Some(Thermal::Serious);
    severe.power_saving = Some(true);
    assert!(runtime.update_host_signals(severe));
    assert!(!runtime.update_host_signals(HostSignals::at(now - Duration::from_secs(1))));
    assert!(runtime.reserve_working_memory(1).is_err());
    assert_eq!(
        runtime.memory_snapshot().budgets.inference_resident_mb,
        4096
    );
    assert!(runtime.memory_snapshot().pressure >= Pressure::Severe);
    let mut normal = HostSignals::at(Instant::now());
    normal.pressure = Some(Pressure::Normal);
    assert!(runtime.update_host_signals(normal));
    assert!(runtime.reserve_working_memory(1).is_err());
    assert_eq!(runtime.working_memory_reserved_mb(), 0);
}

#[test]
fn expired_signals_and_future_samples_do_not_override_live_limits() {
    let runtime = Runtime::builder()
        .resident_memory_budget_mb(256)
        .build()
        .unwrap();
    let mut sample = HostSignals::at(Instant::now() - Duration::from_secs(90));
    sample.pressure = Some(Pressure::Emergency);
    assert!(!runtime.update_host_signals(sample));
    sample.observed_at = Instant::now() + Duration::from_secs(5);
    assert!(!runtime.update_host_signals(sample));
    assert!(runtime.reserve_working_memory(1).is_ok());
    assert!(runtime.reserve_working_memory(257).is_err());
}

#[test]
fn utility_denial_and_failed_load_do_not_leave_reservations() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing.gguf");
    let tiny = Runtime::builder()
        .resident_memory_budget_mb(1)
        .build()
        .unwrap();
    assert!(matches!(
        tiny.load_embedder(&missing),
        Err(gen2::Error::ResourceLimit { .. })
    ));
    assert!(matches!(
        tiny.load_reranker(&missing),
        Err(gen2::Error::ResourceLimit { .. })
    ));
    let ordinary = Runtime::new().unwrap();
    assert!(ordinary.load_embedder(&missing).is_err());
    assert!(ordinary.load_reranker(&missing).is_err());
    assert_eq!(ordinary.working_memory_reserved_mb(), 0);
    assert_eq!(tiny.working_memory_reserved_mb(), 0);
}

#[cfg(feature = "backend-llamacpp")]
fn publish_host_sample(runtime: &Runtime, sample: HostSignals) {
    let deadline = Instant::now() + Duration::from_secs(2);
    while !runtime.update_host_signals(sample) {
        assert!(Instant::now() < deadline, "host sample never accepted");
        std::thread::yield_now();
    }
}

#[cfg(feature = "backend-llamacpp")]
#[test]
#[ignore = "requires local GEN2_TEST_EMBEDDER and GEN2_TEST_RERANKER GGUFs"]
fn native_utilities_share_one_charge_per_engine_until_the_last_handle_drops() {
    let runtime = Runtime::builder()
        .queue_limits(1, 4096)
        .resident_memory_budget_mb(4096)
        .build()
        .unwrap();
    let embedder = runtime
        .load_embedder(std::env::var_os("GEN2_TEST_EMBEDDER").unwrap())
        .unwrap();
    let first = runtime.working_memory_reserved_mb();
    assert!(first > 0);
    let second = embedder.clone();
    drop(embedder);
    let excess = std::iter::once("x".repeat(4097)).chain(std::iter::from_fn(|| {
        panic!("read past the oversized item")
    }));
    assert!(matches!(second.embed(excess), Err(gen2::Error::Busy)));
    assert_eq!(runtime.working_memory_reserved_mb(), first);
    assert!(!second.embed_one("A local test").unwrap().is_empty());
    let reranker = runtime
        .load_reranker(std::env::var_os("GEN2_TEST_RERANKER").unwrap())
        .unwrap();
    let combined = runtime.working_memory_reserved_mb();
    assert!(combined > first);
    assert_eq!(runtime.admission_ledger().unwrap().total_mb, Some(combined));
    assert!(runtime.reserve_working_memory(4097 - combined).is_err());
    let occupied = runtime.reserve_working_memory(4096 - combined).unwrap();
    let embedding_plan = second.memory_plan(&["A local test".into()]);
    let ranking_plan = reranker.memory_plan("apple", &["apple pie".into(), "railway".into()]);
    assert_eq!(embedding_plan.resident_mb, first);
    assert_eq!(ranking_plan.resident_mb, combined - first);
    let embedding = second.embed_one("A local test");
    let ranking = reranker.rerank("apple", ["apple pie", "railway"]);
    assert!(
        matches!(embedding, Err(gen2::Error::ResourceLimit { requested_mb }) if requested_mb == embedding_plan.scratch_mb + embedding_plan.request_mb),
        "embedding admission"
    );
    assert!(
        matches!(ranking, Err(gen2::Error::ResourceLimit { requested_mb }) if requested_mb == ranking_plan.scratch_mb + ranking_plan.request_mb),
        "rerank admission"
    );
    assert_eq!(runtime.working_memory_reserved_mb(), 4096);
    assert!(second.embed(Vec::<String>::new()).unwrap().is_empty());
    assert!(
        reranker
            .rerank("apple", Vec::<String>::new())
            .unwrap()
            .is_empty()
    );
    drop(occupied);
    assert!(matches!(
        second.embed_one("bad\0input"),
        Err(gen2::Error::Generation { code, .. }) if code == "embedding_failed"
    ));
    assert_eq!(runtime.working_memory_reserved_mb(), combined);
    assert!(matches!(
        reranker.rerank("apple", ["bad\0input"]),
        Err(gen2::Error::Generation { code, .. }) if code == "rerank_failed"
    ));
    assert_eq!(runtime.working_memory_reserved_mb(), combined);
    assert!(!second.embed_one("A local test").unwrap().is_empty());
    assert_eq!(runtime.working_memory_reserved_mb(), combined);
    assert!(matches!(
        reranker.rerank("x".repeat(4097), ["apple"]),
        Err(gen2::Error::Busy)
    ));
    assert_eq!(runtime.admission_ledger().unwrap().total_mb, Some(combined));
    assert_eq!(
        reranker
            .rerank("apple", ["apple pie", "railway"])
            .unwrap()
            .len(),
        2
    );
    drop(second);
    assert_eq!(runtime.working_memory_reserved_mb(), combined - first);
    drop(reranker);
    assert_eq!(runtime.working_memory_reserved_mb(), 0);
}

#[cfg(feature = "backend-llamacpp")]
#[test]
#[ignore = "requires a local PIO_TEST_MODEL GGUF"]
fn native_pressure_limits_adaptive_prefill_on_cold_and_warm_inputs() {
    check_thermal_prefill(false);
}

#[cfg(feature = "backend-llamacpp")]
#[test]
#[ignore = "requires a local PIO_TEST_MODEL GGUF"]
fn native_cpu_thermal_limits_preserve_replies_and_recover() {
    check_thermal_prefill(true);
}

#[cfg(feature = "backend-llamacpp")]
fn check_thermal_prefill(cpu: bool) {
    use gen2::model::{CapabilityError, RequestCapabilities as Caps, RequestSupport};
    use gen2::{Session, advanced::runtime::KvReuse, model::ThinkingMode};
    let rt = Runtime::builder()
        .execution_history(4)
        .max_active_sessions(1)
        .build()
        .unwrap();
    let load = rt.load_with(std::env::var_os("PIO_TEST_MODEL").unwrap());
    let model = if cpu { load.gpu_layers(0) } else { load }
        .context(2048)
        .require(Caps::ADAPTIVE_PREFILL)
        .load()
        .unwrap();
    assert_eq!(
        model.check_request(Caps::ADAPTIVE_PREFILL).unwrap(),
        RequestSupport::Supported
    );
    for cap in [
        Caps::HARD_GPU_UTILIZATION_LIMIT,
        Caps::HARD_COMPLETION_DEADLINE,
    ] {
        assert_eq!(
            model.check_request(cap).unwrap(),
            RequestSupport::Unsupported(CapabilityError::Missing(cap))
        );
    }
    eprintln!("offload={:?}", model.info().offload);
    let mut control = None;
    for limited in [false, true, true, false] {
        let mut chat = Session::new();
        let mut replies = Vec::new();
        for warm in [false, true] {
            let mut sample = HostSignals::at(Instant::now());
            if limited {
                sample.thermal = Some(Thermal::Serious);
            }
            publish_host_sample(&rt, sample);
            let prompt = format!(
                "{}\nWhat is the code word? One word only.",
                "The code word is river. ".repeat(if warm { 28 } else { 64 })
            );
            let turn = model
                .turn(&mut chat)
                .user(prompt)
                .reasoning(ThinkingMode::Off)
                .greedy()
                .max_tokens(8);
            let id = turn.request_id().unwrap();
            let plan = turn.explain_schedule();
            assert_eq!(plan.adaptive_prefill_limit.is_some(), limited);
            let response = turn.run().unwrap();
            let report = response.execution_report().unwrap();
            assert_eq!(Some(plan), rt.schedule_plan(id));
            if warm {
                assert!(
                    matches!(report.kv_reuse, Some(KvReuse::WarmAppend(n)) if n > 0),
                    "{:?}",
                    report.kv_reuse
                );
            }
            let deadline = Instant::now() + Duration::from_secs(5);
            while rt.controller_timing(id).unwrap().slot_released_us.is_none() {
                assert!(Instant::now() < deadline);
                std::thread::yield_now();
            }
            let stats = rt.prefill_stats(id).unwrap();
            assert_eq!(
                stats.steps,
                rt.controller_timing(id).unwrap().cooperative_steps
            );
            assert!(stats.steps > 1);
            assert_eq!(stats.adaptive_steps, stats.steps);
            if limited {
                assert_eq!(stats.limited_requests, stats.steps);
                assert_eq!(stats.limited_steps, stats.steps);
                assert!(stats.max_limited_tokens <= 4);
                assert!(
                    (1..=plan.adaptive_prefill_limit.unwrap().get())
                        .contains(&stats.max_limited_tokens)
                );
            } else {
                assert_eq!(stats.limited_requests, 0);
                assert_eq!(stats.limited_steps, 0);
            }
            assert!(!response.text().trim().is_empty());
            replies.push(response.text());
            eprintln!(
                "prefill={}",
                serde_json::json!({"limited":limited,"warm":warm,"elapsed_us":report.elapsed_us,"first_visible_us":report.first_visible_us,"stats":stats})
            );
        }
        if let Some(expected) = &control {
            assert_eq!(expected, &replies);
        } else {
            control = Some(replies);
        }
    }
}

#[cfg(feature = "backend-llamacpp")]
#[test]
#[ignore = "requires a local PIO_TEST_MODEL GGUF"]
fn native_priority_updates_resume_a_deferred_prompt_while_paused() {
    use gen2::{
        Priority, Session,
        model::{RequestCapabilities as Caps, ThinkingMode},
    };
    let rt = Runtime::builder()
        .execution_history(8)
        .max_active_sessions(2)
        .build()
        .unwrap();
    let model = rt
        .load_with(std::env::var_os("PIO_TEST_MODEL").unwrap())
        .context(2048)
        .require(Caps::ADAPTIVE_PREFILL)
        .load()
        .unwrap();
    let prompt = format!(
        "{}\nWhat is the code word? One word only.",
        "The code word is river. ".repeat(160)
    );
    let mut peer = Session::new();
    let request = model
        .turn(&mut peer)
        .user(&prompt)
        .priority(Priority::Background)
        .reasoning(ThinkingMode::Off)
        .greedy()
        .max_tokens(8);
    let priority = request.priority_handle();
    let cancel = request.canceller();
    let id = request.request_id().unwrap();
    let stream = request.stream().unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    while cancel.controller_timing().unwrap().cooperative_steps == 0 {
        assert!(
            Instant::now() < deadline,
            "background prefill did not start"
        );
        std::thread::sleep(Duration::from_micros(200));
    }
    let mut sample = HostSignals::at(Instant::now());
    sample.paused = true;
    publish_host_sample(&rt, sample);
    let mut local = Session::new();
    let mut foreground = || {
        let response = model
            .turn(&mut local)
            .user("Say hello.")
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(6)
            .run()
            .unwrap();
        assert!(!response.text().trim().is_empty());
        let timing = cancel.controller_timing().unwrap();
        assert!(timing.slot_released_us.is_none());
        timing.cooperative_steps
    };
    let paused_at = foreground();
    assert_eq!(paused_at, foreground());
    assert!(rt.host_state().paused);
    priority.set(Priority::Foreground);
    let reply = stream.finish().unwrap();
    assert!(rt.host_state().paused);
    assert_eq!(
        reply.execution_report().unwrap().plan.priority,
        Priority::Background
    );
    assert!(rt.schedule_plan(id).unwrap().background_allowed);
    let until = Instant::now() + Duration::from_secs(2);
    while rt.controller_timing(id).unwrap().slot_released_us.is_none() {
        assert!(Instant::now() < until);
        std::thread::yield_now();
    }
    let stats = rt.prefill_stats(id).unwrap();
    let waits = rt.yield_stats(id).unwrap();
    assert!(waits.host_us > 0);
    assert_eq!(waits.gpu_permit_us, 0);
    assert!(waits.host_us <= rt.controller_timing(id).unwrap().slot_released_us.unwrap());
    assert!(stats.limited_steps > 0);
    assert_eq!(stats.limited_steps + paused_at, stats.steps);
    assert!(stats.max_limited_tokens <= 8);
    assert_eq!(peer.len(), 2);
    priority.set(Priority::Background);
    let next = model
        .turn(&mut peer)
        .user("Repeat it.")
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(8)
        .start_before(Instant::now() + Duration::from_secs(5))
        .run()
        .unwrap();
    assert!(!next.text().trim().is_empty());
    publish_host_sample(&rt, HostSignals::at(Instant::now()));
    let control = model
        .generate(prompt)
        .reasoning(ThinkingMode::Off)
        .greedy()
        .max_tokens(8)
        .run()
        .unwrap();
    assert!(!control.text().trim().is_empty());
    assert_eq!(reply.text(), control.text());
    assert_eq!(reply.finish_reason(), control.finish_reason());
    eprintln!(
        "priority={}",
        serde_json::json!({"offload":format!("{:?}",model.info().offload),"paused_at":paused_at,"stats":stats,"waits":waits})
    );
}

#[cfg(feature = "backend-llamacpp")]
#[test]
#[ignore = "requires a local PIO_TEST_MODEL GGUF with cooperative prefill"]
fn pressure_changes_the_limit_during_native_prefill_and_drains_after_cancel() -> gen2::Result<()> {
    change_limit_during_prefill(false)
}

#[cfg(feature = "backend-llamacpp")]
#[test]
#[ignore = "requires a Metal GGUF in PIO_TEST_MODEL"]
fn pressure_overrides_first_text_during_native_prefill() -> gen2::Result<()> {
    change_limit_during_prefill(true)
}

#[cfg(feature = "backend-llamacpp")]
fn change_limit_during_prefill(first_text: bool) -> gen2::Result<()> {
    use gen2::{
        Session,
        model::ThinkingMode,
        planning::{Outcome, PrefillPolicy},
    };
    let policy = if first_text {
        PrefillPolicy::FirstText
    } else {
        PrefillPolicy::Responsive
    };
    let rt = Runtime::builder()
        .prefill_policy(policy)
        .execution_history(2)
        .max_active_sessions(1)
        .build()?;
    let load = rt
        .load_with(std::env::var_os("PIO_TEST_MODEL").unwrap())
        .context(2048);
    let model = if first_text {
        let model = load.load()?;
        assert!(
            model
                .info()
                .offload
                .is_some_and(|gpu| gpu.layers > 0 && gpu.backend.as_deref() == Some("MTL"))
        );
        model
    } else {
        load.gpu_layers(0).load()?
    };
    let mut chat = Session::new();
    let turn = model
        .turn(&mut chat)
        .user(" apple".repeat(1300))
        .reasoning(ThinkingMode::Off)
        .max_tokens(256)
        .greedy();
    let id = turn.request_id().unwrap();
    let schedule = turn.explain_schedule();
    assert_eq!(schedule.prefill_policy, policy);
    let stop = turn.canceller();
    let stream = turn.stream()?;
    let wait = |ready: &dyn Fn(gen2::planning::ControllerTiming) -> bool| {
        let start = Instant::now();
        loop {
            let timing = stop.controller_timing().unwrap();
            if ready(timing) {
                return timing;
            }
            assert!(start.elapsed() < Duration::from_secs(30), "{timing:?}");
            std::thread::sleep(Duration::from_micros(100));
        }
    };
    wait(&|t| t.cooperative_steps > 0);
    assert!(schedule.adaptive_prefill_limit.is_none());
    let mut sample = HostSignals::at(Instant::now());
    sample.pressure = Some(Pressure::Severe);
    publish_host_sample(&rt, sample);
    let limit = rt
        .host_state()
        .schedule()
        .adaptive_prefill_limit
        .unwrap()
        .get();
    assert_eq!(rt.trim_idle()?, 0);
    let start = stop.controller_timing().unwrap().cooperative_steps;
    wait(&|t| t.cooperative_steps >= start + 3);
    stop.cancel();
    let response = stream.finish()?;
    let report = response.execution_report().unwrap();
    assert_eq!(report.outcome, Outcome::Cancelled);
    assert_eq!(report.text_events, 0);
    wait(&|t| t.slot_released_us.is_some());
    let stats = rt.prefill_stats(id).unwrap();
    assert!(stats.limited_requests > 0, "{stats:?}");
    if first_text {
        assert!(stats.first_text_requests > 0);
        assert_eq!(stats.max_adaptive_tokens, 64);
        assert_eq!(
            stats.first_text_requests + stats.limited_requests,
            stats.steps
        );
    } else {
        assert_eq!(stats.first_text_requests, 0);
    }
    assert!(
        stats.limited_steps > 0 && (1..=limit).contains(&stats.max_limited_tokens),
        "{stats:?}"
    );
    assert_eq!(rt.schedule_plan(id), Some(schedule));
    assert_eq!(rt.trim_idle()?, 1);
    assert_eq!(rt.admission_ledger()?.total_mb, Some(0));
    Ok(())
}

#[cfg(feature = "backend-llamacpp")]
#[test]
#[ignore = "requires a local PIO_TEST_MODEL GGUF"]
fn native_emergency_releases_background_prefill_and_decode() -> gen2::Result<()> {
    use gen2::{
        Event, Priority, Session, model::ThinkingMode, output::FinishReason, planning::Outcome,
    };

    for decoding in [false, true] {
        let rt = Runtime::builder()
            .max_active_sessions(1)
            .execution_history(4)
            .shared_gpu_permit(true)
            .build()?;
        let model = rt
            .load_with(std::env::var_os("PIO_TEST_MODEL").unwrap())
            .context(2048)
            .load()?;
        let mut session = Session::new();
        let prompt = if decoding {
            "Write out the integers from 1 through 100, one per line.".into()
        } else {
            " apple".repeat(1300)
        };
        let turn = model
            .turn(&mut session)
            .user(prompt)
            .priority(Priority::Background)
            .reasoning(ThinkingMode::Off)
            .greedy()
            .max_tokens(128);
        let cancel = turn.canceller();
        let id = turn.request_id().unwrap();
        let mut stream = turn.stream()?;
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut first = None;
        if decoding {
            for event in stream.by_ref() {
                if let Event::TextDelta(text) = event?
                    && !text.is_empty()
                {
                    first = Some(text);
                    break;
                }
            }
            assert!(first.is_some());
        } else {
            while cancel.controller_timing().unwrap().cooperative_steps == 0 {
                assert!(Instant::now() < deadline);
                std::thread::sleep(Duration::from_micros(100));
            }
        }
        assert!(
            cancel
                .controller_timing()
                .unwrap()
                .slot_released_us
                .is_none()
        );
        let mut sample = HostSignals::at(Instant::now());
        sample.pressure = Some(Pressure::Emergency);
        publish_host_sample(&rt, sample);
        while cancel
            .controller_timing()
            .unwrap()
            .slot_released_us
            .is_none()
        {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_micros(100));
        }
        let reply = stream.finish()?;
        assert_eq!(reply.finish_reason(), &FinishReason::Cancelled);
        let report = rt.execution_report(id).unwrap();
        assert_eq!(report.outcome, Outcome::Cancelled);
        assert_eq!(
            rt.explain_analyze(id).unwrap().emergency_action,
            Some(gen2::planning::EmergencyAction::CancelledBackground)
        );
        if let Some(prefix) = first {
            assert!(reply.text().starts_with(&prefix));
            assert!(report.text_events > 0);
        } else {
            assert_eq!(report.text_events, 0);
        }
        println!(
            "background decoding={decoding} steps={} text_events={} offload={:?}",
            cancel.controller_timing().unwrap().cooperative_steps,
            report.text_events,
            model.info().offload
        );
        assert_eq!(rt.trim_idle()?, 1);
        assert_eq!(rt.admission_ledger()?.total_mb, Some(0));
    }
    Ok(())
}

#[cfg(feature = "backend-llamacpp")]
#[test]
#[ignore = "requires a local PIO_TEST_MODEL GGUF with adaptive prefill"]
fn native_timed_deferral_yields_and_resumes_without_a_host_update() -> gen2::Result<()> {
    use gen2::{
        Priority, Session,
        model::{RequestCapabilities as Caps, ThinkingMode},
    };
    let rt = Runtime::builder()
        .execution_history(8)
        .max_active_sessions(2)
        .build()?;
    let model = rt
        .load_with(std::env::var_os("PIO_TEST_MODEL").unwrap())
        .context(2048)
        .require(Caps::ADAPTIVE_PREFILL)
        .load()?;
    let mut peer = Session::new();
    let prompt = format!(
        "{}\nWhat is the code word? One word only.",
        "The code word is river. ".repeat(160)
    );
    let request = model
        .turn(&mut peer)
        .priority(Priority::Background)
        .user(&prompt)
        .reasoning(ThinkingMode::Off)
        .greedy()
        .max_tokens(8);
    let id = request.request_id().unwrap();
    let watch = request.canceller();
    let stream = request.stream()?;
    let steps = || watch.controller_timing().unwrap().cooperative_steps;
    let timeout = Instant::now() + Duration::from_secs(30);
    while steps() == 0 {
        assert!(Instant::now() < timeout);
        std::thread::sleep(Duration::from_micros(200));
    }
    let start = Instant::now();
    let until = start + Duration::from_secs(1);
    while !rt.defer_background_until(until) {
        assert!(Instant::now() < until);
    }
    let info = model.info();
    let observed_us = start.elapsed().as_micros();
    let at_barrier = steps();
    let urgent = model
        .generate("Say hello.")
        .greedy()
        .max_tokens(4)
        .reasoning(ThinkingMode::Off)
        .run()?;
    assert!(!urgent.text().trim().is_empty());
    let fg = urgent.execution_report().unwrap().request_id;
    let frozen = rt.schedule_plan(fg).unwrap();
    assert!(frozen.background_deferred && !frozen.prewarm_allowed);
    assert_eq!(frozen.adaptive_prefill_limit.unwrap().get(), 8);
    assert!(
        Instant::now() < until,
        "foreground overran the host interval"
    );
    assert_eq!(steps(), at_barrier);
    while steps() == at_barrier {
        assert!(Instant::now() < timeout);
        std::thread::sleep(Duration::from_micros(200));
    }
    let resumed = Instant::now();
    assert!(resumed >= until);
    let answer = stream.finish()?;
    assert!(!answer.text().trim().is_empty());
    model.info();
    let waits = rt.yield_stats(id).unwrap();
    assert!(waits.host_us > 0);
    assert_eq!(waits.gpu_permit_us, 0);
    assert!(rt.prefill_stats(id).unwrap().steps > at_barrier);
    assert!(rt.prefill_stats(fg).unwrap().limited_steps > 0);
    assert_eq!(rt.schedule_plan(fg), Some(frozen));
    assert!(!rt.schedule_plan(id).unwrap().background_deferred);
    assert!(rt.host_state().allows_background());
    let control = model
        .generate(prompt)
        .reasoning(ThinkingMode::Off)
        .greedy()
        .max_tokens(8)
        .run()?;
    assert_eq!(answer.text(), control.text());
    assert_eq!(answer.finish_reason(), control.finish_reason());
    eprintln!(
        "{}",
        serde_json::json!({
            "offload":info.offload,"barrier_us":observed_us,"paused_at_step":at_barrier,
            "host_us":waits.host_us,"step_after_expiry_us":resumed.duration_since(until).as_micros(),
            "foreground":rt.prefill_stats(fg),"background":rt.prefill_stats(id),
        })
    );
    Ok(())
}

#[cfg(feature = "backend-llamacpp")]
#[path = "host_pressure/periodic.rs"]
mod periodic;
