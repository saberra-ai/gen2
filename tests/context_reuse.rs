#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Model, Runtime, Session,
    advanced::runtime::KvReuse,
    model::ThinkingMode,
    planning::{Candidate, NativePhase, NativeTimings, Outcome, PrefillPolicy, Task},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{env, fs::File, io::Write, time::Instant};

fn prompt(word: &str) -> String {
    format!(
        "Repeat this sequence. Respond with only the sequence.\n{}",
        [word; 16].join(" ")
    )
}

fn phase_us(native: &NativeTimings, phase: NativePhase, expected: bool) -> Option<u64> {
    let timing = native.get(&phase);
    assert_eq!(timing.map(|t| t.calls), expected.then_some(1), "{phase:?}");
    timing.map(|t| t.total_us)
}

fn retained(model: &Model, session: &mut Session, initial: bool) -> Value {
    let response = model
        .turn(session)
        .user(prompt("apple"))
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(1)
        .run()
        .unwrap();
    let report = response.execution_report().unwrap();
    let count = model.runtime().stats().active_sessions;
    let analysis = model.runtime().explain_analyze(report.request_id).unwrap();
    assert_eq!(report.outcome, Outcome::Length);
    assert_eq!(analysis.native[&NativePhase::Decode].calls, 1);
    assert_eq!(count, 1);
    assert_eq!(response.text(), "apple");
    if initial {
        assert_eq!(report.kv_reuse, Some(KvReuse::Cold));
    } else {
        assert!(matches!(report.kv_reuse, Some(KvReuse::WarmAppend(n)) if n > 0));
    }
    phase_us(&analysis.native, NativePhase::ContextCreate, initial);
    phase_us(&analysis.native, NativePhase::ContextReset, false);
    phase_us(&analysis.native, NativePhase::ContextReuse, false);
    json!({"reuse":report.kv_reuse, "sessions":count})
}

#[test]
#[ignore = "pinned Metal model and fresh GEN2_CONTEXT_OUTPUT file"]
fn paired_context_reuse() {
    let mut output = File::create_new(env::var_os("GEN2_CONTEXT_OUTPUT").unwrap()).unwrap();
    let reuse = match env::var("GEN2_CONTEXT_REUSE").unwrap().as_str() {
        "0" => false,
        "1" => true,
        _ => panic!("GEN2_CONTEXT_REUSE must be 0 or 1"),
    };
    let name = env::var("GEN2_FIRST_TEXT_MODEL").unwrap();
    let pins: Value =
        serde_json::from_str(include_str!("../benches/fixtures/embedded/models.json")).unwrap();
    let hash = pins[&name]["sha256"].as_str().unwrap();
    let candidate = Candidate::verified_local(
        &name,
        env::var_os("PIO_TEST_MODEL").unwrap(),
        hex::decode(hash).unwrap().try_into().unwrap(),
    )
    .unwrap();
    let runtime = Runtime::builder()
        .include_meta(false)
        .reuse_one_shot_contexts(reuse)
        .prefill_policy(PrefillPolicy::FirstText)
        .execution_history(4)
        .max_active_sessions(2)
        .resident_memory_budget_mb(4096)
        .catalog([candidate])
        .build()
        .unwrap();
    let model = runtime
        .auto()
        .task(Task::Assistant)
        .context(4096)
        .load()
        .unwrap();
    let device = model.info().offload.unwrap();
    assert!(device.layers > 0 && device.backend.as_deref() == Some("MTL"));
    let mut session = Session::new();
    let initial = retained(&model, &mut session, true);
    writeln!(output,"{}",json!({"model":name,"sha256":hash,"native":env!("GEN2_LLAMA_REVISION"),
        "debug":cfg!(debug_assertions),"offload":format!("{device:?}"),"reuse":reuse,"initial":initial})).unwrap();
    for trial in 0..7 {
        let order = if trial % 2 == 0 { [0, 1, 2] } else { [2, 1, 0] };
        for index in order {
            let cap = [1, 4, 16][index];
            let case = (trial + index) % 3;
            let word = ["apple", "blue", "green"][case];
            let input = prompt(word);
            let start = Instant::now();
            let response = model
                .generate(input)
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(cap)
                .run()
                .unwrap();
            let caller_us = start.elapsed().as_micros() as u64;
            let count = runtime.stats().active_sessions;
            let barrier_us = start.elapsed().as_micros() as u64;
            let r = response.execution_report().unwrap();
            let a = runtime.explain_analyze(r.request_id).unwrap();
            assert_eq!(count, 1);
            assert_eq!(r.outcome, Outcome::Length);
            assert_eq!(r.kv_reuse, Some(KvReuse::Cold));
            assert_eq!(r.completion_tokens, Some(cap as u32));
            assert!(r.first_reasoning_us.is_none());
            assert_eq!(response.text(), vec![word; cap].join(" "));
            let schedule = a.schedule.unwrap();
            assert!(schedule.one_shot);
            assert_eq!(schedule.prefill_policy, PrefillPolicy::FirstText);
            let stats = a.prefill.unwrap();
            assert_eq!(stats.steps, 1);
            assert_eq!(stats.batch_tokens(), &[r.prompt_tokens.unwrap() as usize]);
            let samples = a.native[&NativePhase::Sampling].calls;
            let advances = a.native.get(&NativePhase::Decode).map_or(0, |d| d.calls);
            assert_eq!(samples, cap as u64);
            assert_eq!(advances, samples - 1);

            let hit = reuse && (trial != 0 || index != 0);
            let row = json!({
                "trial":trial, "cap":cap, "case":case, "prompt":r.prompt_tokens,
                "batch":stats.batch_tokens(), "tokens":r.completion_tokens,
                "output_sha256":hex::encode(Sha256::digest(response.text().as_bytes())),
                "samples":samples, "advances":advances, "sessions":count, "kv_reuse":r.kv_reuse,
                "first_us":r.first_visible_us.unwrap(), "caller_us":caller_us,
                "released_us":a.controller.slot_released_us.unwrap(), "barrier_us":barrier_us,
                "create_us":phase_us(&a.native, NativePhase::ContextCreate, !hit),
                "reset_us":phase_us(&a.native, NativePhase::ContextReset, reuse),
                "reuse_us":phase_us(&a.native, NativePhase::ContextReuse, hit)
            });
            writeln!(output, "{row}").unwrap();
        }
    }
    let resumed = retained(&model, &mut session, false);
    writeln!(output, "{}", json!({"resumed":resumed})).unwrap();
}

#[test]
#[ignore = "requires a pinned PIO_TEST_MODEL"]
fn preview_never_claims_a_spare_or_overrides_a_host_veto() {
    use gen2::planning::{ContextPolicy, GenerationContext, HostSignals, Thermal};

    let runtime = Runtime::builder()
        .execution_history(8)
        .max_active_sessions(1)
        .resident_memory_budget_mb(4096)
        .reuse_one_shot_contexts(true)
        .build()
        .unwrap();
    let model = runtime
        .load_with(env::var_os("PIO_TEST_MODEL").unwrap())
        .context(4096)
        .load()
        .unwrap();
    let request = |word: &str| {
        model
            .generate(prompt(word))
            .reasoning(ThinkingMode::Off)
            .greedy()
            .max_tokens(4)
    };
    let publish = |thermal| {
        let start = Instant::now();
        loop {
            let mut signal = HostSignals::at(Instant::now());
            signal.thermal = thermal;
            if runtime.update_host_signals(signal) {
                break;
            }
            assert!(start.elapsed().as_secs() < 1);
            std::thread::yield_now();
        }
    };
    let run =
        |generation: gen2::model::Generation<'_>, word: &str, policy: ContextPolicy, hit: bool| {
            let preview = generation.explain_blocking_schedule();
            assert!(preview.one_shot);
            assert_eq!(preview.context_policy, Some(policy));
            let expected = (policy == ContextPolicy::TryReuse).then_some(if hit {
                GenerationContext::Reused
            } else {
                GenerationContext::Created
            });
            assert_eq!(preview.expected_context, expected);
            let response = generation.run().unwrap();
            assert_eq!(response.text(), [word; 4].join(" "));
            assert_eq!(runtime.stats().active_sessions, 0);
            let report = response.execution_report().unwrap();
            let analysis = runtime.explain_analyze(report.request_id).unwrap();
            assert_eq!(analysis.schedule, Some(preview));
            assert_eq!(report.kv_reuse, Some(KvReuse::Cold));
            assert_eq!(report.outcome, Outcome::Length);
            assert!(analysis.controller.slot_released_us.is_some());
            assert!(
                analysis
                    .to_string()
                    .contains(&format!("Context policy {policy:?}"))
            );
            let json = serde_json::to_value(&analysis).unwrap();
            assert_eq!(json["schedule"]["context_policy"], json!(policy));
            assert_eq!(
                json["schedule"].get("expected_context").cloned(),
                expected.map(|value| json!(value))
            );
            phase_us(&analysis.native, NativePhase::ContextCreate, !hit);
            phase_us(&analysis.native, NativePhase::ContextReuse, hit);
            phase_us(
                &analysis.native,
                NativePhase::ContextReset,
                policy == ContextPolicy::TryReuse,
            );
            json!(report.request_id).as_u64().unwrap()
        };

    let first = run(request("apple"), "apple", ContextPolicy::TryReuse, false);
    let second = request("green");
    for _ in 0..4 {
        let plan = second.explain_schedule();
        assert_eq!(plan.context_policy, Some(ContextPolicy::TryReuse));
        assert_eq!(plan.expected_context, Some(GenerationContext::Reused));
    }
    assert_eq!(runtime.execution_reports().len(), 1);
    assert_eq!(
        run(second, "green", ContextPolicy::TryReuse, true),
        first + 1
    );

    let stale = request("apple");
    let original = stale.explain_schedule();
    assert_eq!(original.expected_context, Some(GenerationContext::Reused));
    publish(Some(Thermal::Fair));
    publish(None);
    let current = stale.explain_schedule();
    assert_eq!(current.context_policy, original.context_policy);
    assert_eq!(current.expected_context, Some(GenerationContext::Created));
    run(stale, "apple", ContextPolicy::TryReuse, false);

    let pending = request("blue");
    assert_eq!(
        pending.explain_schedule().context_policy,
        Some(ContextPolicy::TryReuse)
    );
    publish(Some(Thermal::Fair));
    run(pending, "blue", ContextPolicy::Host, false);
    publish(None);
    run(request("green"), "green", ContextPolicy::TryReuse, false);
    runtime.evict(&model).unwrap();
    let after_eviction = request("apple");
    assert!(after_eviction.explain_schedule().one_shot);
    assert_eq!(runtime.stats().estimated_resident_mb, 0);
    assert_ne!(
        after_eviction.explain_schedule().expected_context,
        Some(GenerationContext::Reused)
    );
    assert_eq!(runtime.execution_reports().len(), 5);
}

#[path = "context_reuse/forecast.rs"]
mod forecast;

#[path = "context_reuse/prepare.rs"]
mod prepare;

#[path = "context_reuse/variants.rs"]
mod variants;

#[cfg(feature = "validation")]
#[test]
#[ignore = "requires pinned PIO_TEST_MODEL"]
fn checked_one_shot_rebuilds_each_contract_and_obeys_host_limits() {
    use gen2::{
        RequestSchema, ValidationFailure,
        planning::{ContextPolicy, GenerationContext, HostSignals, Thermal, ValidationOutcome},
    };
    let rt = Runtime::builder()
        .execution_history(8)
        .max_active_sessions(1)
        .include_meta(false)
        .reuse_one_shot_contexts(true)
        .build()
        .unwrap();
    let model = rt
        .load_with(env::var_os("PIO_TEST_MODEL").unwrap())
        .gpu_layers(0)
        .context(512)
        .load()
        .unwrap();
    let domain = |id: &str| {
        RequestSchema::<String>::new()
            .unwrap()
            .string_enum_at("", [id])
            .unwrap()
    };
    let request = || {
        model
            .generate("Return the allowed identifier.")
            .greedy()
            .max_tokens(48)
    };
    let released = |response: &gen2::Response| {
        let id = response.execution_report().unwrap().request_id;
        let start = Instant::now();
        while rt.controller_timing(id).unwrap().slot_released_us.is_none() {
            assert!(start.elapsed().as_secs() < 5);
            std::thread::yield_now();
        }
    };
    let check = |id: &str, policy: ContextPolicy, hit: bool| {
        let schema = domain(id);
        let request = request();
        let preview = request.explain_checked_schedule();
        let result = request.validated_request(&schema).unwrap();
        assert_eq!(result.value(), id);
        let report = result.response().execution_report().unwrap();
        released(result.response());
        let analysis = rt.explain_analyze(report.request_id).unwrap();
        let plan = analysis.schedule.unwrap();
        assert_eq!(preview, plan);
        assert!(plan.one_shot && plan.checked_json);
        assert_eq!(plan.context_policy, Some(policy));
        assert_eq!(
            analysis.validation.unwrap().outcome,
            ValidationOutcome::Accepted
        );
        let actual = if hit {
            GenerationContext::Reused
        } else {
            GenerationContext::Created
        };
        assert_eq!(analysis.generation_context(), Some(actual));
        assert_eq!(
            plan.expected_context,
            (policy == ContextPolicy::TryReuse).then_some(actual)
        );
        phase_us(
            &analysis.native,
            NativePhase::ContextReset,
            policy == ContextPolicy::TryReuse,
        );
        phase_us(&analysis.native, NativePhase::GrammarSetup, true);
        assert_eq!(
            analysis.native[&NativePhase::Prefill].submitted_tokens,
            report.prompt_tokens.map(u64::from)
        );
        assert_eq!(rt.stats().active_sessions, 0);
    };
    let publish = |thermal| {
        let mut signals = HostSignals::at(Instant::now());
        signals.thermal = thermal;
        assert!(rt.update_host_signals(signals));
    };
    let first = "alpha-2026-0042";
    let second = "bravo-2026-0051";
    assert!(request().prepare_context().unwrap());
    check(first, ContextPolicy::TryReuse, true);
    check(second, ContextPolicy::TryReuse, true);
    let bad = RequestSchema::<String>::new()
        .unwrap()
        .string_enum_at("", std::iter::empty::<String>())
        .unwrap();
    let failed = |e: gen2::ValidationError, expected: &str| {
        let gen2::ValidationError::Generation(error) = e else {
            panic!("expected {expected}, got {e:?}")
        };
        assert_eq!(error.code(), Some(expected));
        assert_eq!(rt.stats().active_sessions, 0);
    };
    failed(
        request().validated_request(&bad).unwrap_err(),
        "strict_grammar_construction_failed",
    );
    failed(
        model
            .generate("no cap")
            .greedy()
            .validated_request(&domain(second))
            .unwrap_err(),
        "invalid_request",
    );
    assert!(request().prepare_context().unwrap());
    failed(
        model
            .generate(" word".repeat(1024))
            .greedy()
            .max_tokens(48)
            .validated_request(&domain(second))
            .unwrap_err(),
        "context_overflow",
    );
    check(first, ContextPolicy::TryReuse, false);
    let truncated = request()
        .max_tokens(1)
        .validated_request(&domain(second))
        .unwrap_err();
    assert_eq!(truncated.reason(), Some(ValidationFailure::Incomplete));
    released(truncated.response().unwrap());
    check(second, ContextPolicy::TryReuse, true);
    publish(Some(Thermal::Fair));
    check(first, ContextPolicy::Host, false);
    publish(None);
    check(second, ContextPolicy::TryReuse, false);
    let sampled = request().temperature(0.8);
    let policy = sampled.explain_checked_schedule();
    assert_eq!(policy.context_policy, Some(ContextPolicy::NonGreedy));
    let answer = sampled.validated_request(&domain(first)).unwrap();
    released(answer.response());
    let id = answer.response().execution_report().unwrap().request_id;
    let analysis = rt.explain_analyze(id).unwrap();
    assert_eq!(analysis.schedule, Some(policy));
    assert_eq!(
        analysis.generation_context(),
        Some(GenerationContext::Created)
    );
    phase_us(&analysis.native, NativePhase::ContextReset, false);
    check(first, ContextPolicy::TryReuse, false);
    let ordinary = request().max_tokens(2).run().unwrap();
    released(&ordinary);
    let id = ordinary.execution_report().unwrap().request_id;
    assert_eq!(
        rt.explain_analyze(id).unwrap().generation_context(),
        Some(GenerationContext::Reused)
    );
    let mut session = Session::new();
    let result = model
        .turn(&mut session)
        .user("Select the permitted identifier.")
        .greedy()
        .max_tokens(48)
        .validated_request(&domain(first))
        .unwrap();
    let id = result.response().execution_report().unwrap().request_id;
    let session_analysis = rt.explain_analyze(id).unwrap();
    assert_eq!(session_analysis.generation_context(), None);
    phase_us(&session_analysis.native, NativePhase::ContextCreate, true);
    phase_us(&session_analysis.native, NativePhase::ContextReuse, false);
    check(first, ContextPolicy::TryReuse, false);
}
