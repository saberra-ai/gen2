#![cfg(all(feature = "validation", feature = "backend-llamacpp"))]

#[path = "support/native_calls.rs"]
mod native_calls;

use gen2::{
    Model, RequestSchema, Runtime, Session,
    model::ThinkingMode,
    planning::{ExecutionAnalysis, NativePhase, NativeTimings, RequestId},
};
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

fn released(rt: &Runtime, id: RequestId) -> ExecutionAnalysis {
    let start = Instant::now();
    while rt.controller_timing(id).unwrap().slot_released_us.is_none() {
        assert!(start.elapsed() < Duration::from_secs(10));
        std::thread::yield_now();
    }
    rt.explain_analyze(id).unwrap()
}

fn peaks(timings: &NativeTimings) -> BTreeMap<String, u64> {
    timings
        .iter()
        .map(|(phase, t)| {
            assert!(t.calls > 0 && t.total_us >= t.max_us);
            (phase.as_str().to_owned(), t.max_us)
        })
        .collect()
}

#[test]
#[ignore = "set PIO_TEST_MODEL to either pinned 29-layer Metal fixture"]
fn native_times_follow_each_load_and_turn() {
    use NativePhase::*;
    let tap = native_calls::NativeCalls::install();
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let rt = Runtime::builder()
        .execution_history(16)
        .resident_memory_budget_mb(4096)
        .max_active_sessions(2)
        .build()
        .unwrap();
    let load = || {
        rt.load_with(&path)
            .context(2048)
            .gpu_layers(29)
            .load()
            .unwrap()
    };
    let schema = RequestSchema::<String>::new()
        .unwrap()
        .string_enum_at("", ["silver"])
        .unwrap();
    let checked = |model: &Model| {
        let answer = model
            .turn(&mut Session::new())
            .user("Reply with silver.")
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(16)
            .validated_request(&schema)
            .unwrap();
        let (value, response) = answer.into_parts();
        assert_eq!(value, "silver");
        let a = released(&rt, response.execution_report().unwrap().request_id);
        assert_eq!(a.native[&GrammarSetup].calls, 1);
        for phase in [Tokenization, Prefill, Sampling, Decode] {
            assert!(a.native.contains_key(&phase), "{a}");
        }
        assert!(a.to_string().contains("Native grammar_setup"));
        let json = serde_json::to_value(&a).unwrap();
        assert_eq!(json["native"]["grammar_setup"]["calls"], 1);
        assert!(!json.to_string().contains("silver"));
        println!(
            "first_visible_us={:?} native={:?}",
            a.report.first_visible_us, a.native
        );
        a
    };

    let first = load();
    let initial = tap.take();
    let hit = load();
    assert!(tap.take().is_empty());
    let a = checked(&first);
    let commit = &a.load.as_ref().unwrap().commits[0];
    assert_eq!(commit.native[&WeightLoad].calls, 1);
    assert!(commit.native[&WeightLoad].max_us <= commit.elapsed_us);
    assert_eq!(peaks(&commit.native), initial);
    assert_eq!(peaks(&a.native), tap.take());
    assert!(!a.native.contains_key(&WeightLoad));

    let b = checked(&hit);
    assert_eq!(peaks(&b.native), tap.take());
    let resident = &b.load.as_ref().unwrap().commits[0];
    assert!(resident.native.is_empty());
    assert!(
        serde_json::to_value(resident)
            .unwrap()
            .get("native")
            .is_none()
    );
    assert_ne!(a.load.unwrap().id, b.load.as_ref().unwrap().id);

    rt.evict(&hit).unwrap();
    tap.take();
    let reloaded = checked(&hit);
    assert_eq!(reloaded.load, b.load);
    assert_eq!(reloaded.native[&WeightLoad].calls, 1);
    assert_eq!(peaks(&reloaded.native), tap.take());

    rt.evict(&hit).unwrap();
    tap.take();
    let restored = load();
    let restored_peaks = tap.take();
    let mut session = Session::new();
    let stream = restored
        .turn(&mut session)
        .user("Count from one to one hundred.")
        .greedy()
        .max_tokens(64)
        .reasoning(ThinkingMode::Off)
        .stream()
        .unwrap();
    let constrained = checked(&restored);
    let response = stream.finish().unwrap();
    let ordinary = released(&rt, response.execution_report().unwrap().request_id);
    assert_ne!(ordinary.report.request_id, constrained.report.request_id);
    assert_eq!(ordinary.load, constrained.load);
    let reload = &ordinary.load.as_ref().unwrap().commits[0];
    assert_eq!(reload.native[&WeightLoad].calls, 1);
    assert_eq!(peaks(&reload.native), restored_peaks);
    assert!(!ordinary.native.contains_key(&GrammarSetup));
    assert!(ordinary.native[&Decode].calls > 0);
    assert!(ordinary.native[&Sampling].calls >= ordinary.native[&Decode].calls);
    println!("ordinary {:?} {:?}", ordinary.report, ordinary.native);
    let mut combined = peaks(&ordinary.native);
    for (phase, us) in peaks(&constrained.native) {
        let row = combined.entry(phase).or_default();
        *row = (*row).max(us);
    }
    assert_eq!(combined, tap.take());
}
