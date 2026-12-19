#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Error, Runtime,
    planning::{Degradation, DegradationPolicy, LoadStatus},
};
use std::sync::{
    Arc, Mutex,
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

#[test]
#[ignore = "requires PIO_TEST_MODEL"]
fn native_cancellation_before_publication() {
    let trigger = CancelDuringLoad::default();
    tracing::subscriber::set_global_default(tracing_subscriber::registry().with(trigger.clone()))
        .unwrap();
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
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
        let baseline = rt.admission_ledger().unwrap().total_mb;
        let planned = if retry {
            request()
                .context_window(16384, 1536, 512)
                .memory_budget_mb(charge)
        } else {
            request().context(2048)
        };
        let flag = Arc::new(AtomicBool::new(false));
        *trigger.0.lock().unwrap() = Some(flag.clone());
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
        assert_eq!(rt.models(), ids);
        assert_eq!(rt.stats().resident_models, 0);
        assert_eq!(rt.admission_ledger().unwrap().total_mb, baseline);
    }
}
