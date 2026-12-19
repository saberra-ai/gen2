#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Event, Runtime, Session,
    model::ThinkingMode,
    planning::{Outcome, PrefillPolicy},
};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use serde_json::json;
use std::{
    collections::BTreeMap,
    env,
    fs::File,
    io::Write,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tracing::{
    Subscriber,
    field::{Field, Visit},
};
use tracing_subscriber::{Layer, layer::SubscriberExt};

#[derive(Clone, Default)]
struct NativeCalls(Arc<Mutex<BTreeMap<String, u64>>>);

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

fn p95(samples: &mut [u64]) -> u64 {
    samples.sort_unstable();
    samples[(samples.len() * 95).div_ceil(100) - 1]
}

fn trials() -> usize {
    env::var("PIO_SCHEDULER_TRIALS")
        .map_or(20, |n| n.parse().unwrap())
        .clamp(1, 1000)
}

#[test]
#[ignore = "requires a local GGUF and a new GEN2_LATENCY_OUTPUT file"]
fn randomized_cancel() {
    let mut output = File::create_new(env::var_os("GEN2_LATENCY_OUTPUT").unwrap()).unwrap();
    let calls = NativeCalls::default();
    tracing::subscriber::set_global_default(tracing_subscriber::registry().with(calls.clone()))
        .unwrap();
    let policy = if env::var_os("GEN2_CANCEL_FIRST_TEXT").is_some() {
        PrefillPolicy::FirstText
    } else {
        PrefillPolicy::Responsive
    };
    let runtime = Runtime::builder()
        .prefill_policy(policy)
        .execution_history(2)
        .max_active_sessions(1)
        .build()
        .unwrap();
    let model = runtime
        .load_with(env::var_os("PIO_TEST_MODEL").unwrap())
        .context(2048)
        .load()
        .unwrap();
    let offload = model.info().offload;
    if policy == PrefillPolicy::FirstText {
        let device = offload.as_ref().expect("FirstText requires Metal");
        assert!(device.layers > 0 && device.backend.as_deref() == Some("MTL"));
    }
    let mut rng = StdRng::seed_from_u64(7462);
    let trials = trials();
    for phase in ["prefill", "decode"] {
        let mut releases = Vec::new();
        let mut terminals = Vec::new();
        let mut peaks = BTreeMap::<String, u64>::new();
        for trial in 0..=trials {
            let after = rng.random_range(1..=6u64);
            let offset_us = rng.random_range(0..16000u64);
            let mut chat = Session::new();
            let prompt = if phase == "prefill" {
                " apple".repeat(1300)
            } else {
                "Write a long essay on the Amazon rainforest.".into()
            };
            calls.0.lock().unwrap().clear();
            let turn = model
                .turn(&mut chat)
                .user(prompt)
                .reasoning(ThinkingMode::Off)
                .max_tokens(256)
                .greedy();
            let stop = turn.canceller();
            let mut stream = turn.stream().unwrap();
            let wait = Instant::now();
            if phase == "prefill" {
                while stop.controller_timing().unwrap().cooperative_steps < after {
                    assert!(wait.elapsed() < Duration::from_secs(10));
                    std::thread::sleep(Duration::from_micros(100));
                }
            } else {
                for _ in 0..after {
                    assert!(
                        stream.any(|e| matches!(e.unwrap(),Event::TextDelta(t) if !t.is_empty()))
                    );
                }
            }
            let boundary = Instant::now();
            std::thread::sleep(Duration::from_micros(offset_us));
            let start = Instant::now();
            stop.cancel();
            let cancel_call_us = start.elapsed().as_micros();
            let response = stream.finish().unwrap();
            let terminal_us = start.elapsed().as_micros() as u64;
            let report = response.execution_report().unwrap();
            assert_eq!(report.outcome, Outcome::Cancelled);
            assert_eq!(report.text_events == 0, phase == "prefill");
            let release_us = loop {
                if let Some(us) = stop.controller_timing().unwrap().cancel_to_release_us {
                    break us;
                }
                assert!(start.elapsed() < Duration::from_secs(10));
                std::thread::yield_now();
            };
            let native = std::mem::take(&mut *calls.0.lock().unwrap());
            assert!(native.contains_key(phase), "{native:?}");
            assert_eq!(
                runtime
                    .schedule_plan(report.request_id)
                    .unwrap()
                    .prefill_policy,
                policy
            );
            let prefill = runtime.prefill_stats(report.request_id).unwrap();
            if policy == PrefillPolicy::FirstText {
                assert_eq!(prefill.first_text_requests, prefill.steps);
                assert!(prefill.adaptive_steps > 0);
                assert!((1..=64).contains(&prefill.max_adaptive_tokens));
                if phase == "prefill" {
                    assert_eq!(prefill.max_adaptive_tokens, 64);
                }
            }
            let sample = json!({
                "prefill":prefill, "offload":format!("{offload:?}"),
                "policy":policy, "phase":phase,"trial":trial,"after":after,"offset_us":offset_us,
                "waited_us":start.duration_since(boundary).as_micros(),
                "cancel_call_us":cancel_call_us, "release_us":release_us,
                "terminal_us":terminal_us,"peak_us":native,
                "steps":stop.controller_timing().unwrap().cooperative_steps
            });
            writeln!(output, "{sample}").unwrap();
            if trial != 0 {
                for (name, us) in native {
                    let peak = peaks.entry(name).or_default();
                    *peak = (*peak).max(us);
                }
                releases.push(release_us);
                terminals.push(terminal_us);
            }
        }
        println!(
            "{phase} trials={trials} release_p95_us={} terminal_p95_us={} native_peaks_us={peaks:?}",
            p95(&mut releases),
            p95(&mut terminals)
        );
    }
}
