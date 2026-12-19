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
#[test]
#[ignore = "requires local GEN2_TEST_EMBEDDER and GEN2_TEST_RERANKER GGUFs"]
fn native_utilities_share_one_charge_per_engine_until_the_last_handle_drops() {
    let runtime = Runtime::builder()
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
    assert_eq!(runtime.working_memory_reserved_mb(), first);
    assert!(!second.embed_one("A local test").unwrap().is_empty());
    let reranker = runtime
        .load_reranker(std::env::var_os("GEN2_TEST_RERANKER").unwrap())
        .unwrap();
    let combined = runtime.working_memory_reserved_mb();
    assert!(combined > first);
    assert_eq!(runtime.admission_ledger().unwrap().total_mb, Some(combined));
    assert!(runtime.reserve_working_memory(4097 - combined).is_err());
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
    use gen2::{Session, advanced::runtime::KvReuse, model::ThinkingMode};
    let rt = Runtime::builder()
        .execution_history(4)
        .max_active_sessions(1)
        .build()
        .unwrap();
    let model = rt
        .load_with(std::env::var_os("PIO_TEST_MODEL").unwrap())
        .context(2048)
        .load()
        .unwrap();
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
            assert!(rt.update_host_signals(sample));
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
