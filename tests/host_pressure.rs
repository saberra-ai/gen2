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
