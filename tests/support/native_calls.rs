use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};
use tracing::{
    Subscriber,
    field::{Field, Visit},
};
use tracing_subscriber::{Layer, layer::SubscriberExt};

#[derive(Clone, Default)]
pub struct NativeCalls(Arc<Mutex<BTreeMap<String, u64>>>);

#[derive(Default)]
struct Blocking {
    phase: String,
    elapsed: Option<u64>,
}

impl Visit for Blocking {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "phase" {
            self.phase = value.into();
        }
    }
    fn record_u64(&mut self, field: &Field, value: u64) {
        if field.name() == "elapsed_us" {
            self.elapsed = Some(value);
        }
    }
    fn record_debug(&mut self, _: &Field, _: &dyn std::fmt::Debug) {}
}

impl<S: Subscriber> Layer<S> for NativeCalls {
    fn enabled(
        &self,
        metadata: &tracing::Metadata<'_>,
        _: tracing_subscriber::layer::Context<'_, S>,
    ) -> bool {
        metadata.target() == "gen2::llama::blocking"
    }
    fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        let mut call = Blocking::default();
        event.record(&mut call);
        if let Some(us) = call.elapsed {
            let mut calls = self.0.lock().unwrap();
            let peak = calls.entry(call.phase).or_default();
            *peak = (*peak).max(us);
        }
    }
}

impl NativeCalls {
    pub fn install() -> Self {
        let calls = Self::default();
        tracing::subscriber::set_global_default(tracing_subscriber::registry().with(calls.clone()))
            .unwrap();
        calls
    }

    pub fn take(&self) -> BTreeMap<String, u64> {
        std::mem::take(&mut *self.0.lock().unwrap())
    }
}
