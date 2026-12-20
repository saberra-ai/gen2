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
    time::{Duration, Instant},
};
#[path = "support/native_calls.rs"]
mod native_calls;
use native_calls::NativeCalls;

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
    let calls = NativeCalls::install();
    let policy = if env::var_os("GEN2_CANCEL_FIRST_TEXT").is_some() {
        PrefillPolicy::FirstText
    } else {
        PrefillPolicy::Responsive
    };
    let cpu = env::var("GEN2_CANCEL_CPU").as_deref() == Ok("1");
    let mut builder = Runtime::builder();
    if cpu {
        let mut settings = gen2::advanced::generation::Settings::default();
        settings.system.threads = Some(4);
        settings.system.threads_batch = Some(4);
        builder = builder.settings(settings);
    }
    let runtime = builder
        .prefill_policy(policy)
        .execution_history(2)
        .max_active_sessions(1)
        .build()
        .unwrap();
    let request = runtime
        .load_with(env::var_os("PIO_TEST_MODEL").unwrap())
        .context(2048);
    let model = if cpu { request.gpu_layers(0) } else { request }
        .load()
        .unwrap();
    let offload = model.info().offload;
    if cpu {
        assert_eq!(offload.as_ref().unwrap().layers, 0);
    }
    if !cpu && policy == PrefillPolicy::FirstText {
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
            calls.take();
            let turn = model
                .turn(&mut chat)
                .user(prompt)
                .reasoning(ThinkingMode::Off)
                .max_tokens(256)
                .greedy();
            let turn = if cpu && policy == PrefillPolicy::FirstText {
                turn.prefill_trial(policy)
            } else {
                turn
            };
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
            let native = calls.take();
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
                if cpu {
                    assert!(prefill.measured_on_cpu);
                    assert_eq!(prefill.measured_steps, prefill.adaptive_steps);
                }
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
