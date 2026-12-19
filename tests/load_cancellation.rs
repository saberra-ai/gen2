#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Error, Runtime,
    planning::{Degradation, DegradationPolicy, LoadStatus, NativePhase},
};
use std::sync::{
    Arc, Mutex, MutexGuard, OnceLock,
    atomic::{AtomicBool, Ordering},
};
use tracing::{
    Subscriber,
    field::{Field, Visit},
};
use tracing_subscriber::{Layer, layer::SubscriberExt};

#[derive(Clone, Default)]
struct CancelDuringLoad(Arc<Mutex<Option<Arc<AtomicBool>>>>);

impl Visit for CancelDuringLoad {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "phase"
            && value == "weight_load"
            && let Some(flag) = self.0.lock().unwrap().take()
        {
            flag.store(true, Ordering::Release);
        }
    }
    fn record_debug(&mut self, _: &Field, _: &dyn std::fmt::Debug) {}
}

impl<S: Subscriber> Layer<S> for CancelDuringLoad {
    fn enabled(
        &self,
        meta: &tracing::Metadata<'_>,
        _: tracing_subscriber::layer::Context<'_, S>,
    ) -> bool {
        meta.target() == "gen2::llama::blocking"
    }
    fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        event.record(&mut self.clone());
    }
}

#[path = "../src/test_support/local_gguf.rs"]
mod fixtures;

fn trigger() -> MutexGuard<'static, CancelDuringLoad> {
    static TRIGGER: OnceLock<Mutex<CancelDuringLoad>> = OnceLock::new();
    TRIGGER
        .get_or_init(|| {
            let layer = CancelDuringLoad::default();
            tracing::subscriber::set_global_default(
                tracing_subscriber::registry().with(layer.clone()),
            )
            .unwrap();
            Mutex::new(layer)
        })
        .lock()
        .unwrap()
}

impl CancelDuringLoad {
    fn arm(&self) -> Arc<AtomicBool> {
        let flag = Arc::new(AtomicBool::new(false));
        *self.0.lock().unwrap() = Some(flag.clone());
        flag
    }
}

#[test]
fn cancellation_during_failed_native_load() {
    let trigger = trigger();
    let dir = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(dir.path());
    let rt = Runtime::builder()
        .resident_memory_budget_mb(4096)
        .build()
        .unwrap();
    let request = rt.load_with(&path).gpu_layers(0).context(2048);
    let control = request.load_with_policy(&DegradationPolicy::default());
    assert_eq!(control.failure_code, Some("load_failed"));
    assert_eq!(control.commits[0].native[&NativePhase::WeightLoad].calls, 1);
    let flag = trigger.arm();
    let report = request.load_with_policy(&DegradationPolicy::default().cancel_when(flag.clone()));
    assert!(
        flag.load(Ordering::Acquire),
        "attempts: {:?}",
        report.attempts
    );
    assert!(
        matches!(report.result, Err(Error::LoadCancelled)),
        "{:?}",
        report.failure_code
    );
    assert_eq!(report.attempts.len(), 1);
    assert_eq!(report.attempts[0].status, LoadStatus::Cancelled);
    assert_eq!(report.commits[0].native[&NativePhase::WeightLoad].calls, 1);
    assert!(rt.models().is_empty());
    assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(0));
}

#[cfg(feature = "resource-audit")]
fn live_owners() -> std::collections::BTreeMap<&'static str, u64> {
    gen2::advanced::ownership::snapshot()
        .into_iter()
        .filter_map(|(kind, counts)| {
            let count = counts.created - counts.released;
            (count != 0).then_some((kind, count))
        })
        .collect()
}

#[test]
#[ignore = "requires PIO_TEST_MODEL"]
fn native_cancellation_before_publication() {
    let trigger = trigger();
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    #[cfg(feature = "resource-audit")]
    let initial = live_owners();
    for (retry, restore) in [(false, false), (true, false), (false, true), (true, true)] {
        let rt = Runtime::builder()
            .execution_history(2)
            .max_active_sessions(1)
            .resident_memory_budget_mb(8192)
            .build()
            .unwrap();
        let request = || rt.load_with(&path).gpu_layers(0);
        let small = request().context(2048);
        let charge = small.explain().unwrap().candidates[0]
            .admission
            .as_ref()
            .unwrap()
            .snapshot
            .memory
            .total_mb;
        let prior = restore.then(|| small.load().unwrap());
        if let Some(model) = &prior {
            rt.evict(model).unwrap();
        }
        let ids = rt.models();
        #[cfg(feature = "resource-audit")]
        let baseline = live_owners();
        let planned = if retry {
            request()
                .context_window(16384, 1536, 512)
                .memory_budget_mb(charge)
        } else {
            request().context(2048)
        };
        let flag = trigger.arm();
        let policy = DegradationPolicy::new([Degradation::ReduceContext]).cancel_when(flag.clone());
        let report = planned.load_with_policy(&policy);
        assert!(flag.load(Ordering::Acquire));
        let last = report.attempts.last().unwrap();
        eprintln!(
            "retry={retry} restore={restore} status={:?} resident={} registered={} charged={:?}",
            last.status,
            rt.stats().resident_models,
            rt.models().len(),
            rt.admission_ledger().unwrap().total_mb
        );
        assert!(matches!(report.result, Err(Error::LoadCancelled)));
        assert_eq!(report.failure_code, Some("load_cancelled"));
        assert_eq!(last.status, LoadStatus::Cancelled);
        let commit = report.commits.last().unwrap();
        assert_eq!(commit.attempt, last.attempt);
        assert_eq!(commit.native[&NativePhase::WeightLoad].calls, 1);
        assert_eq!(rt.models(), ids);
        assert_eq!(rt.stats().resident_models, 0);
        assert_eq!(rt.stats().active_sessions, 0);
        assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(0));
        #[cfg(feature = "resource-audit")]
        assert_eq!(live_owners(), baseline);
        let attempt = if retry { 2 } else { 1 };
        assert_eq!(report.attempts.len(), attempt);
        if retry {
            assert_eq!(report.attempts[0].status, LoadStatus::Denied);
        }
        assert_eq!(last.action, retry.then_some(Degradation::ReduceContext));
        assert_eq!(last.attempt as usize, attempt);
        assert_eq!(report.commits.len(), 1);
        assert_eq!(report.commits[0].attempt, last.attempt);
        assert_eq!(
            report.commits[0].admission.snapshot.memory.context_tokens,
            2048
        );

        let next = planned.load_with_policy(&DegradationPolicy::new([Degradation::ReduceContext]));
        let model = next.result.unwrap();
        assert_ne!(next.id, report.id);
        if let Some(prior) = prior {
            assert_eq!(model.id(), prior.id());
        }
        assert!(matches!(
            small.load_with_policy(&policy).result,
            Err(Error::LoadCancelled)
        ));
        assert!(rt.residency().is_resident(model.id()));
        assert_eq!(rt.models(), vec![model.id()]);
        assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(charge));
        let reply = model
            .generate("Give one example of a tree.")
            .greedy()
            .reasoning(gen2::model::ThinkingMode::Off)
            .max_tokens(8)
            .run()
            .unwrap();
        assert!(!reply.text().is_empty());
        let trace = rt
            .explain_analyze(reply.execution_report().unwrap().request_id)
            .unwrap()
            .load
            .unwrap();
        assert_eq!(trace.id, next.id);
        assert_eq!(trace.attempts, next.attempts);
        assert_eq!(trace.commits, next.commits);
    }
    #[cfg(feature = "resource-audit")]
    assert_eq!(live_owners(), initial);
}
