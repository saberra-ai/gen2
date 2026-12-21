#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Runtime,
    planning::{
        Calibration, CalibrationScope, Candidate, CostSample, KvType, Measurement, Power,
        Recommendation, Task,
    },
};
use sha2::{Digest, Sha256};

#[path = "../src/test_support/local_gguf.rs"]
mod fixtures;

const SCOPE: CalibrationScope<'static> = CalibrationScope {
    device: "test host, runtime build A, driver 1",
    workload: "held-out greetings, greedy",
};

fn artifact(dir: &std::path::Path, size: u64) -> (std::path::PathBuf, [u8; 32]) {
    let path = fixtures::hybrid_header(dir);
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(size)
        .unwrap();
    let digest = Sha256::digest(std::fs::read(&path).unwrap()).into();
    (path, digest)
}

#[test]
fn keys_follow_verified_bytes_and_settings_across_catalog_aliases() {
    let folder = tempfile::tempdir().unwrap();
    let (path, digest) = artifact(folder.path(), 4096);
    let copy = folder.path().join("other.gguf");
    std::fs::copy(&path, &copy).unwrap();
    let rt = Runtime::builder()
        .catalog([
            Candidate::verified_local("first", &path, digest).unwrap(),
            Candidate::verified_local("second", &copy, digest).unwrap(),
            Candidate::local("unchecked", path),
        ])
        .build()
        .unwrap();
    let request = || {
        rt.auto()
            .task(Task::Assistant)
            .context(2048)
            .expected_output_tokens(8)
    };
    let base = request().calibration_key(SCOPE, "first").unwrap();
    assert_eq!(base, request().calibration_key(SCOPE, "second").unwrap());
    assert!(request().calibration_key(SCOPE, "missing").is_err());
    assert!(request().calibration_key(SCOPE, "unchecked").is_err());
    assert!(rt.auto().calibration_key(SCOPE, "first").is_err());
    for changed in [
        request().gpu_layers(0),
        request().kv_type(KvType::Q8),
        request().context(4096),
        request().power(Power::Saving),
        request().expected_output_tokens(10),
        request().task(Task::Extraction),
    ] {
        assert_ne!(base, changed.calibration_key(SCOPE, "first").unwrap());
    }
    for changed in [
        CalibrationScope {
            device: "driver 2",
            ..SCOPE
        },
        CalibrationScope {
            workload: "tools",
            ..SCOPE
        },
    ] {
        assert_ne!(base, request().calibration_key(changed, "first").unwrap());
    }
    assert!(!serde_json::to_string(&base).unwrap().contains("greetings"));
    assert!(rt.models().is_empty());
}

fn train_pair(table: &mut Calibration, baseline: &gen2::planning::Request) {
    for (id, us) in [("a", 100), ("b", 50)] {
        let key = baseline.calibration_key(SCOPE, id).unwrap();
        for _ in 0..60 {
            table
                .record(
                    key,
                    Measurement::Success(CostSample {
                        first_visible_us: us,
                        remaining_decode_us: us * 7,
                        decode_intervals: 7,
                        queue_us: 0,
                        setup_us: 0,
                        validation_us: 0,
                        peak_bytes: 0,
                        energy_microjoules: Some(10),
                    }),
                )
                .unwrap();
        }
    }
}

#[test]
fn verified_promotion_is_specific_to_offload_and_kv_on_the_same_file() {
    let folder = tempfile::tempdir().unwrap();
    let (path, digest) = artifact(folder.path(), 4096);
    let rt = Runtime::new().unwrap();
    let variant = |id, layers, kv| {
        Candidate::verified_local(id, &path, digest)
            .unwrap()
            .gpu_layers(layers)
            .kv_type(kv)
            .quality(Task::Assistant, 90)
    };
    let request = |layers, kv| {
        rt.auto()
            .candidates([variant("a", 0, KvType::F16), variant("b", layers, kv)])
            .context(2048)
            .task(Task::Assistant)
            .min_quality(85)
            .expected_output_tokens(8)
    };
    let mut table = Calibration::new(4);
    use gen2::advanced::runtime::{GpuBackend, HardwareProfile};
    let layers = if HardwareProfile::cached().gpu_backend == GpuBackend::Cpu {
        0
    } else {
        12
    };
    let baseline = request(layers, KvType::Q8);
    assert_eq!(baseline.explain().unwrap().selected(), Some("a"));
    train_pair(&mut table, &baseline);
    let mut cases = vec![(layers, KvType::Q8, "b")];
    if layers > 0 {
        cases.extend([(12, KvType::F16, "a"), (11, KvType::Q8, "a")]);
    }
    for (layers, kv, winner) in cases {
        let preview = request(layers, kv)
            .calibrate_verified_pair(&table, SCOPE, "a", "b")
            .unwrap()
            .explain()
            .unwrap();
        assert_eq!(preview.selected(), Some(winner));
        assert_eq!(preview.calibration.unwrap().applied, winner == "b");
    }
}

#[test]
fn replacing_a_verified_variant_with_the_same_name_cannot_reuse_its_promotion() {
    let dirs = [
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
    ];
    let a = artifact(dirs[0].path(), 4096);
    let b = artifact(dirs[1].path(), 8192);
    let c = artifact(dirs[2].path(), 16384);
    let rt = Runtime::new().unwrap();
    let request = |second: &(std::path::PathBuf, [u8; 32])| {
        rt.auto()
            .candidates([
                Candidate::verified_local("a", &a.0, a.1)
                    .unwrap()
                    .quality(Task::Assistant, 90),
                Candidate::verified_local("b", &second.0, second.1)
                    .unwrap()
                    .quality(Task::Assistant, 90),
            ])
            .context(2048)
            .task(Task::Assistant)
            .min_quality(85)
            .expected_output_tokens(8)
    };
    let mut table = Calibration::new(4);
    let baseline = request(&b);
    assert_eq!(baseline.explain().unwrap().selected(), Some("a"));
    train_pair(&mut table, &baseline);
    let explain = |model| {
        request(model)
            .calibrate_verified_pair(&table, SCOPE, "a", "b")
            .unwrap()
            .explain()
            .unwrap()
    };
    let before = explain(&b);
    assert_eq!(before.selected(), Some("b"));
    assert!(before.calibration.unwrap().applied);
    let after = explain(&c);
    assert_eq!(after.selected(), Some("a"));
    assert_eq!(
        after.calibration.unwrap().recommendation,
        Recommendation::InsufficientEvidence
    );
    assert!(rt.models().is_empty());
}

#[cfg(feature = "llama-dflash2")]
#[test]
fn paired_profiles_track_verified_draft_bytes_and_width() {
    let dirs = [
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
    ];
    let (target, digest) = artifact(dirs[0].path(), 4096);
    let (first, one) = artifact(dirs[1].path(), 8192);
    let (second, two) = artifact(dirs[2].path(), 16384);
    let base = Candidate::verified_local("base", &target, digest).unwrap();
    let paired = base.clone().verified_dflash2(&first, 5, one).unwrap();
    let rt = Runtime::new().unwrap();
    let profile = |candidate| {
        rt.auto()
            .candidates([candidate])
            .task(Task::Assistant)
            .context(2048)
            .expected_output_tokens(64)
            .calibration_key(SCOPE, "base")
    };
    let key = profile(paired.clone()).unwrap();
    assert_ne!(key, profile(base).unwrap());
    assert_ne!(
        key,
        profile(paired.clone().verified_dflash2(&first, 6, one).unwrap()).unwrap()
    );
    assert_ne!(
        key,
        profile(paired.clone().verified_dflash2(&second, 5, two).unwrap()).unwrap()
    );
    assert!(profile(paired.dflash2(first, 5)).is_err());
}

#[test]
#[ignore = "requires PIO_TEST_MODEL pointing to Qwen3-0.6B-Q4_K_M.gguf"]
fn profile_residency_agrees_with_each_native_load_commit() {
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let digest = hex::decode("ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a")
        .unwrap()
        .try_into()
        .unwrap();
    let rt = Runtime::builder()
        .execution_history(4)
        .max_active_sessions(1)
        .catalog([Candidate::verified_local("qwen", &path, digest).unwrap()])
        .build()
        .unwrap();
    let request = || {
        rt.auto()
            .task(Task::Assistant)
            .expected_output_tokens(8)
            .context(2048)
            .gpu_layers(0)
    };
    let mut profiles = Calibration::new(2);
    let mut run = || {
        let req = request();
        let key = req.calibration_key(SCOPE, "qwen").unwrap();
        let model = req.load().unwrap();
        let reply = model
            .generate("Say hello in English")
            .greedy()
            .reasoning(gen2::model::ThinkingMode::Off)
            .max_tokens(8)
            .run()
            .unwrap();
        assert!(!reply.text().is_empty());
        let report = reply.execution_report().unwrap();
        let analysis = rt.explain_analyze(report.request_id).unwrap();
        let trace = analysis.load.unwrap();
        let [commit] = trace.commits.as_slice() else {
            panic!("expected a single load")
        };
        assert_eq!(commit.admission.snapshot.already_resident, key.warm);
        assert_eq!(
            commit.admission.snapshot.memory.context_tokens,
            key.context_tokens
        );
        let sample = Measurement::visible_text(report, true, commit.elapsed_us, 0, None).unwrap();
        assert!(matches!(sample, Measurement::Success(_)));
        profiles.record(key, sample).unwrap();
        (model, key)
    };
    let (first, cold) = run();
    let (second, warm) = run();
    assert_eq!(first.id(), second.id());
    assert!(!cold.warm && warm.warm);
    assert_eq!(
        cold,
        gen2::planning::CalibrationKey {
            warm: false,
            ..warm
        }
    );
    rt.evict(&second).unwrap();
    assert_eq!(cold, request().calibration_key(SCOPE, "qwen").unwrap());
    let data = profiles.export().unwrap();
    for private in [
        "Say hello",
        "qwen",
        SCOPE.workload,
        SCOPE.device,
        path.to_str().unwrap(),
    ] {
        assert!(!std::str::from_utf8(&data).unwrap().contains(private));
    }
    let history = Calibration::import(&data, 2).unwrap();
    for key in [cold, warm] {
        assert_eq!(history.estimate(key).unwrap().successes, 1);
    }
}

#[test]
fn collection_rejects_unknown_scope_and_conflicting_power_state() {
    use gen2::planning::HostSignals;
    let folder = tempfile::tempdir().unwrap();
    let (path, digest) = artifact(folder.path(), 4096);
    let rt = Runtime::builder()
        .catalog([Candidate::verified_local("only", &path, digest).unwrap()])
        .build()
        .unwrap();
    let request = || {
        rt.auto()
            .context(2048)
            .task(Task::Assistant)
            .expected_output_tokens(8)
    };
    for empty in [
        CalibrationScope {
            device: "  ",
            ..SCOPE
        },
        CalibrationScope {
            workload: "",
            ..SCOPE
        },
    ] {
        assert!(request().calibration_key(empty, "only").is_err());
    }
    let mut host = HostSignals::at(std::time::Instant::now());
    host.power_saving = Some(true);
    assert!(rt.update_host_signals(host));
    assert!(request().calibration_key(SCOPE, "only").is_err());
    assert!(
        request()
            .power(Power::Saving)
            .calibration_key(SCOPE, "only")
            .unwrap()
            .power_saving
    );
}

#[test]
fn trials_refuse_missing_history_or_unverified_artifacts_before_load() {
    let folder = tempfile::tempdir().unwrap();
    let (path, digest) = artifact(folder.path(), 4096);
    for (history, candidate) in [
        (
            0,
            Candidate::verified_local("checked", &path, digest).unwrap(),
        ),
        (4, Candidate::local("unchecked", &path)),
    ] {
        let rt = Runtime::builder()
            .execution_history(history)
            .catalog([candidate])
            .build()
            .unwrap();
        let req = rt
            .auto()
            .task(Task::Assistant)
            .context(2048)
            .expected_output_tokens(8);
        assert!(req.explain().unwrap().selected().is_some());
        assert!(matches!(
            req.calibration_trial(SCOPE),
            Err(gen2::Error::InvalidRequest(_))
        ));
        assert_eq!(rt.stats().models, 0);
        assert!(rt.execution_reports().is_empty());
    }
}

fn native_trial_runtime() -> Runtime {
    static MODEL: std::sync::OnceLock<Candidate> = std::sync::OnceLock::new();
    let candidate =
        MODEL.get_or_init(|| trial_model::candidate(std::env::var_os("PIO_TEST_MODEL").unwrap()));
    Runtime::builder()
        .execution_history(2)
        .max_active_sessions(1)
        .catalog([candidate.clone()])
        .build()
        .unwrap()
}

fn trial_request(rt: &Runtime) -> gen2::planning::Request {
    rt.auto()
        .task(Task::Assistant)
        .expected_output_tokens(8)
        .context(2048)
        .gpu_layers(0)
}

fn finish_trial(
    trial: &mut gen2::planning::CalibrationTrial,
    table: &mut Calibration,
    accepted: bool,
    peaks: gen2::planning::MemoryPeaks,
) -> gen2::planning::TrialOutcome {
    use std::time::{Duration, Instant};
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let outcome = trial.record(table, accepted, None, peaks).unwrap();
        if !matches!(outcome, gen2::planning::TrialOutcome::Pending) {
            return outcome;
        }
        assert!(Instant::now() < deadline, "no final scheduling receipt");
        std::thread::yield_now();
    }
}

#[test]
fn verified_workload_distinguishes_runtime_prefill_defaults() {
    use gen2::planning::PrefillPolicy::*;
    let dir = tempfile::tempdir().unwrap();
    let (path, digest) = artifact(dir.path(), 4096);
    let mut keys = std::collections::HashSet::new();
    for policy in [Responsive, Interruptible, FirstText] {
        let rt = Runtime::builder()
            .prefill_policy(policy)
            .catalog([Candidate::verified_local("fixture", &path, digest).unwrap()])
            .build()
            .unwrap();
        let key = trial_request(&rt)
            .calibration_key(SCOPE, "fixture")
            .unwrap();
        assert!(keys.insert(key.workload));
    }
}

#[test]
fn generation_keys_separate_context_outcomes_and_preserve_verified_settings() {
    use gen2::planning::{CalibrationKey, GenerationContext::*};

    let dir = tempfile::tempdir().unwrap();
    let (path, digest) = artifact(dir.path(), 4096);
    let rt = Runtime::builder()
        .catalog([Candidate::verified_local("fixture", path, digest).unwrap()])
        .build()
        .unwrap();
    let req = trial_request(&rt);
    let base = req.calibration_key(SCOPE, "fixture").unwrap();
    let other = req
        .calibration_key(
            CalibrationScope {
                workload: "other",
                ..SCOPE
            },
            "fixture",
        )
        .unwrap();
    let mut workloads = std::collections::HashSet::from([base.workload]);
    for context in [Created, Reused, Unobserved] {
        let key = base.for_generation(context);
        assert!(workloads.insert(key.workload));
        assert_eq!(
            key,
            CalibrationKey {
                workload: key.workload,
                ..base
            }
        );
        assert_eq!(key, base.for_generation(context));
        assert_ne!(key, other.for_generation(context));
    }
    assert!(rt.models().is_empty());
}

#[test]
#[ignore = "requires a local PIO_TEST_MODEL GGUF"]
fn native_generation_preview_consumes_the_trial_without_dispatch() {
    use gen2::planning::{ContextPolicy, TrialOutcome, TrialSkip};

    let rt = native_trial_runtime();
    let mut trial = trial_request(&rt).calibration_trial(SCOPE).unwrap();
    {
        let generation = trial.generate("Preview only").unwrap().greedy();
        let preview = generation.explain_schedule();
        assert!(preview.one_shot);
        assert_eq!(preview.context_policy, Some(ContextPolicy::Disabled));
    }
    assert!(rt.execution_reports().is_empty());
    assert!(trial.generate("again").is_err());
    assert!(trial.turn(&mut gen2::Session::new()).is_err());
    let mut table = Calibration::new(1);
    let empty = table.export().unwrap();
    assert_eq!(
        finish_trial(&mut trial, &mut table, true, Default::default()),
        TrialOutcome::Skipped(TrialSkip::MissingHistory)
    );
    assert_eq!(trial.recorded_key(), None);
    assert_eq!(table.export().unwrap(), empty);
}

#[test]
#[ignore = "requires a local PIO_TEST_MODEL GGUF"]
fn native_retained_trial_distinguishes_live_kv_from_loaded_weights() {
    use gen2::{
        Session,
        model::ThinkingMode,
        planning::{TrialOutcome, TrialSkip},
    };
    let rt = native_trial_runtime();
    let _resident = trial_request(&rt).load().unwrap();
    let mut table = Calibration::new(3);
    let scope = CalibrationScope {
        workload: "fruit, greedy, thinking off, cap 1",
        ..SCOPE
    };
    let trial = || {
        trial_request(&rt)
            .expected_output_tokens(1)
            .calibration_trial(scope)
            .unwrap()
    };
    let mut key = None;
    for accepted in [true, false] {
        let mut session = Session::new();
        for live in [false, true] {
            let mut turn = trial();
            assert!(turn.key().warm);
            let base = turn.key();
            let (stream, watch) = turn
                .retained_turn(&mut session)
                .unwrap()
                .user("Name a fruit in one word.")
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(1)
                .stream_with_retained_forecast(&table, base)
                .unwrap();
            let reply = stream.finish().unwrap();
            assert_eq!(watch.is_some(), live);
            let boundary = watch.and_then(|handle| {
                assert!(handle.get().is_none());
                handle.boundary()
            });
            assert!(!reply.text().trim().is_empty());
            let id = reply.execution_report().unwrap().request_id;
            assert!(turn.generate("duplicate").is_err());
            let outcome =
                finish_trial(&mut turn, &mut table, !live || accepted, Default::default());
            let analysis = rt.explain_analyze(id).unwrap();
            let observed = analysis.retained_input();
            assert_eq!(boundary, analysis.retained_boundary);
            assert_eq!(boundary.map(|b| b.input), observed);
            if live {
                assert!(observed.is_some());
                if accepted {
                    assert!(matches!(
                        outcome,
                        TrialOutcome::Recorded(Measurement::Success(_))
                    ));
                } else {
                    assert_eq!(outcome, TrialOutcome::Recorded(Measurement::Failed));
                }
                let recorded = turn.recorded_key().unwrap();
                assert_ne!(turn.key(), recorded);
                assert_eq!(*key.get_or_insert(recorded), recorded);
            } else {
                assert_eq!(observed, None);
                assert_eq!(outcome, TrialOutcome::Skipped(TrialSkip::Residency));
                assert_eq!(turn.recorded_key(), None);
            }
        }
    }
}

#[test]
#[ignore = "requires the pinned Qwen3-0.6B-Q4_K_M in PIO_TEST_MODEL"]
fn native_one_shot_forecasts_stay_with_their_batch_policy() {
    use gen2::{
        model::ThinkingMode,
        planning::{GenerationContext::Reused, PrefillPolicy::*, TrialOutcome},
    };
    let candidate = trial_model::candidate(std::env::var_os("PIO_TEST_MODEL").unwrap());
    let rt = Runtime::builder()
        .execution_history(4)
        .max_active_sessions(1)
        .reuse_one_shot_contexts(true)
        .include_meta(false)
        .catalog([candidate])
        .build()
        .unwrap();
    let request = || trial_request(&rt).expected_output_tokens(1);
    let scope = CalibrationScope {
        device: "CPU with one cleared context",
        workload: "repeat fruit, greedy, one token, reasoning off",
    };
    let model = request().load().unwrap();
    let input = format!(
        "Repeat this sequence. Respond with only the sequence.\n{}",
        ["apple"; 16].join(" ")
    );
    let generate = |policy| {
        model
            .generate(input.clone())
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(1)
            .prefill_policy(policy)
    };
    assert!(generate(Responsive).prepare_context().unwrap());
    let mut table = Calibration::new(2);
    let base = request().calibration_key(scope, "fixture").unwrap();
    let mut keys = vec![];
    for policy in [Responsive, Interruptible] {
        let preview = generate(policy).explain_blocking_schedule();
        assert_eq!(preview.expected_context, Some(Reused));
        assert_eq!(preview.generation_forecast(&table, base), None);
        for _ in 0..30 {
            let mut trial = request().calibration_trial(scope).unwrap();
            assert_eq!(trial.key(), base);
            let turn = trial
                .generate(input.clone())
                .unwrap()
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(1)
                .prefill_policy(policy);
            let plan = turn.explain_blocking_schedule();
            assert_eq!(plan.expected_context, Some(Reused));
            let response = turn.run().unwrap();
            assert_eq!(response.text(), "apple");
            let outcome = finish_trial(&mut trial, &mut table, true, Default::default());
            assert!(
                matches!(outcome, TrialOutcome::Recorded(Measurement::Success(_))),
                "{outcome:?}"
            );
            let id = response.execution_report().unwrap().request_id;
            let analysis = rt.explain_analyze(id).unwrap();
            assert_eq!(analysis.schedule, Some(plan));
            assert_eq!(analysis.generation_context(), Some(Reused));
            let stats = analysis.prefill.unwrap();
            if policy == Interruptible {
                assert!(stats.steps > 1 && stats.limited_steps == stats.steps);
                assert!(stats.max_limited_tokens <= 4);
            } else {
                assert_eq!(stats.limited_requests, 0);
            }
            let key = trial.recorded_key().unwrap();
            assert_eq!(
                key == base.for_generation_delivery(Reused, gen2::planning::Delivery::Complete),
                policy == Responsive
            );
            if !keys.contains(&key) {
                keys.push(key);
            }
        }
    }
    assert_eq!(keys.len(), 2);
    for policy in [Responsive, Interruptible] {
        let plan = generate(policy).explain_blocking_schedule();
        assert_eq!(
            plan.generation_forecast(&table, base).unwrap().successes,
            30
        );
    }
    assert_eq!(
        generate(FirstText)
            .explain_blocking_schedule()
            .generation_forecast(&table, base),
        None
    );
}

#[test]
#[ignore = "requires a local PIO_TEST_MODEL GGUF"]
fn native_generation_records_its_own_report_after_a_later_retained_turn() {
    use gen2::{
        model::ThinkingMode,
        planning::{GenerationContext, TrialOutcome},
    };

    let rt = native_trial_runtime();
    let _resident = trial_request(&rt).load().unwrap();
    let fresh = || trial_request(&rt).calibration_trial(SCOPE).unwrap();
    let mut trial = fresh();
    let base = trial.key();
    let created = base.for_generation_delivery(
        GenerationContext::Created,
        gen2::planning::Delivery::Complete,
    );
    let reply = trial
        .generate("Say hello in English")
        .unwrap()
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(8)
        .run()
        .unwrap();
    let report = reply.execution_report().unwrap();
    assert_eq!(trial.recorded_key(), None);
    assert!(trial.generate("again").is_err());
    assert!(trial.turn(&mut gen2::Session::new()).is_err());

    let mut retained = fresh();
    assert_eq!(retained.key(), base);
    let other = retained
        .turn(&mut gen2::Session::new())
        .unwrap()
        .user("Say hello in English")
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(4)
        .run()
        .unwrap();
    assert!(retained.generate("again").is_err());
    let other_id = other.execution_report().unwrap().request_id;
    assert_ne!(other_id, report.request_id);
    assert_eq!(
        rt.explain_analyze(other_id).unwrap().generation_context(),
        None
    );

    let mut table = Calibration::new(3);
    let outcome = finish_trial(&mut trial, &mut table, true, Default::default());
    let analysis = rt.explain_analyze(report.request_id).unwrap();
    assert_eq!(
        analysis.generation_context(),
        Some(GenerationContext::Created)
    );
    let setup = analysis.load.unwrap().commits[0].elapsed_us;
    let expected = Measurement::visible_text(report, true, setup, 0, None).unwrap();
    assert!(matches!(expected, Measurement::Success(_)));
    assert_eq!(outcome, TrialOutcome::Recorded(expected));
    assert_eq!(trial.key(), base);
    assert_eq!(trial.recorded_key(), Some(created));
    assert!(
        trial
            .record(&mut table, true, None, Default::default())
            .is_err()
    );
    assert_eq!(table.estimate(created).unwrap().successes, 1);
    assert!(table.estimate(base).is_none());
    assert!(matches!(
        finish_trial(&mut retained, &mut table, true, Default::default()),
        TrialOutcome::Recorded(Measurement::Success(_))
    ));
    assert_eq!(retained.recorded_key(), Some(base));
    assert_eq!(table.estimate(base).unwrap().successes, 1);

    let mut cancelled = fresh();
    let mut stream = cancelled
        .generate("Count from 1 to 200, spelling out every number.")
        .unwrap()
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(512)
        .stream()
        .unwrap();
    assert!(matches!(stream.next(), Some(Ok(gen2::Event::TextDelta(_)))));
    stream.canceller().cancel();
    stream.finish().unwrap();
    assert_eq!(
        finish_trial(&mut cancelled, &mut table, false, Default::default()),
        TrialOutcome::Recorded(Measurement::Cancelled)
    );
    let streamed = base.for_generation(GenerationContext::Created);
    assert_eq!(cancelled.recorded_key(), Some(streamed));
    assert_eq!(table.estimate(created).unwrap().cancellations, 0);
    assert_ne!(created, streamed);
    assert_eq!(table.estimate(base).unwrap().cancellations, 0);
}

#[test]
#[ignore = "requires a local PIO_TEST_MODEL GGUF"]
fn native_generation_skips_evicted_history_without_recording_a_replacement() {
    use gen2::{
        model::ThinkingMode,
        planning::{TrialOutcome, TrialSkip},
    };

    let rt = native_trial_runtime();
    let model = trial_request(&rt).load().unwrap();
    let mut trial = trial_request(&rt).calibration_trial(SCOPE).unwrap();
    let run = |g: gen2::model::Generation<'_>| {
        g.greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(4)
            .run()
            .unwrap()
            .execution_report()
            .unwrap()
            .request_id
    };
    let id = run(trial.generate("Say hello").unwrap());
    assert!(rt.execution_report(id).is_some());
    for _ in 0..2 {
        run(model.generate("Say hello"));
    }
    assert!(rt.execution_report(id).is_none());
    let mut table = Calibration::new(2);
    let empty = table.export().unwrap();
    assert_eq!(
        finish_trial(&mut trial, &mut table, true, Default::default()),
        TrialOutcome::Skipped(TrialSkip::MissingHistory)
    );
    assert_eq!(trial.recorded_key(), None);
    assert!(
        trial
            .record(&mut table, true, None, Default::default())
            .is_err()
    );
    assert_eq!(table.export().unwrap(), empty);
}

#[test]
#[ignore = "requires a local PIO_TEST_MODEL GGUF"]
fn native_trials_bind_one_commit_and_one_turn_to_each_observation() {
    use gen2::{
        Session,
        model::ThinkingMode,
        planning::{MemoryPeaks, TrialOutcome},
    };
    let rt = native_trial_runtime();
    let mut table = Calibration::new(2);
    for warm in [false, true] {
        let req = trial_request(&rt);
        let key = req.calibration_key(SCOPE, "fixture").unwrap();
        assert_eq!(key.warm, warm);
        let mut trial = req.calibration_trial(SCOPE).unwrap();
        assert_eq!(trial.key(), key);
        let mut peaks = MemoryPeaks::default();
        peaks.sample(&rt).unwrap();
        let mut session = Session::new();
        let turn = trial
            .turn(&mut session)
            .unwrap()
            .user("Say hello in English")
            .reasoning(ThinkingMode::Off)
            .max_tokens(8)
            .greedy();
        let id = turn.request_id().unwrap();
        let response = turn.run().unwrap();
        assert!(!response.text().is_empty());
        assert!(trial.turn(&mut session).is_err());
        peaks.sample(&rt).unwrap();
        let TrialOutcome::Recorded(Measurement::Success(cost)) =
            finish_trial(&mut trial, &mut table, true, peaks)
        else {
            panic!("expected an uncontended text sample")
        };
        let analysis = rt.explain_analyze(id).unwrap();
        let stats = analysis.decode.unwrap();
        let first = stats.first_sample.unwrap();
        assert!(first.sample_us + first.advance_us.unwrap() <= stats.total_us);
        assert!(analysis.to_string().contains("Context advance"));
        let commit = &analysis.load.as_ref().unwrap().commits[0];
        assert_eq!(cost.setup_us, commit.elapsed_us);
        assert_eq!(
            cost.queue_us + cost.first_visible_us + cost.remaining_decode_us,
            analysis.report.elapsed_us
        );
        assert_eq!(
            cost.decode_intervals + 1,
            analysis.report.completion_tokens.unwrap()
        );
        assert_eq!(cost.validation_us, 0);
        assert_eq!(table.memory_peaks(key), Some(peaks));
        assert_eq!(table.estimate(key).unwrap().successes, 1);
        assert!(trial.record(&mut table, true, None, peaks).is_err());
        assert_eq!(table.estimate(key).unwrap().successes, 1);
        eprintln!("warm={warm} sample={cost:?} peaks={peaks:?}");
    }

    let mut cancelled = trial_request(&rt).calibration_trial(SCOPE).unwrap();
    let key = cancelled.key();
    let mut session = Session::new();
    let mut stream = cancelled
        .turn(&mut session)
        .unwrap()
        .user("Count from 1 to 200, spelling out every number.")
        .reasoning(ThinkingMode::Off)
        .greedy()
        .max_tokens(512)
        .stream()
        .unwrap();
    assert!(matches!(stream.next(), Some(Ok(gen2::Event::TextDelta(_)))));
    stream.canceller().cancel();
    stream.finish().unwrap();
    assert!(matches!(
        finish_trial(&mut cancelled, &mut table, false, MemoryPeaks::default()),
        TrialOutcome::Recorded(Measurement::Cancelled)
    ));
    let mut session = Session::new();
    let mut failed = trial_request(&rt).calibration_trial(SCOPE).unwrap();
    failed
        .turn(&mut session)
        .unwrap()
        .user("Say hello in English")
        .reasoning(ThinkingMode::Off)
        .max_tokens(8)
        .greedy()
        .run()
        .unwrap();
    assert!(matches!(
        finish_trial(&mut failed, &mut table, false, MemoryPeaks::default()),
        TrialOutcome::Recorded(Measurement::Failed)
    ));
    let estimate = table.estimate(key).unwrap();
    assert_eq!(
        (
            estimate.successes,
            estimate.cancellations,
            estimate.failures
        ),
        (1, 1, 1)
    );
    let archive = table.export().unwrap();
    let restored = Calibration::import(&archive, 2).unwrap();
    assert_eq!(restored.estimate(key).unwrap(), estimate);
    assert!(!String::from_utf8(archive).unwrap().contains("Say hello"));
}

#[path = "fixtures/trial_model.rs"]
mod trial_model;

#[test]
#[ignore = "requires a local PIO_TEST_MODEL GGUF"]
fn native_trials_skip_unmatched_and_missing_observations() {
    use gen2::{
        Session,
        model::ThinkingMode,
        planning::{CalibrationTrial, HostSignals, TrialOutcome, TrialSkip},
    };
    use std::time::{Duration, Instant};

    let rt = native_trial_runtime();
    let stale = trial_request(&rt);
    assert!(!stale.calibration_key(SCOPE, "fixture").unwrap().warm);
    let resident = trial_request(&rt).load().unwrap();
    let fresh = || trial_request(&rt).calibration_trial(SCOPE).unwrap();
    let run = |trial: &mut CalibrationTrial| {
        trial
            .turn(&mut Session::new())
            .unwrap()
            .user("Say hello in English")
            .reasoning(ThinkingMode::Off)
            .max_tokens(8)
            .greedy()
            .run()
            .unwrap()
    };
    let mut table = Calibration::new(2);
    let empty = table.export().unwrap();
    let mut skip = |trial: &mut CalibrationTrial, why| {
        let outcome = finish_trial(trial, &mut table, true, Default::default());
        assert_eq!(outcome, TrialOutcome::Skipped(why));
        assert!(
            trial
                .record(&mut table, true, None, Default::default())
                .is_err()
        );
        assert_eq!(table.export().unwrap(), empty);
    };
    let mut changed = stale.calibration_trial(SCOPE).unwrap();
    let response = run(&mut changed);
    assert!(
        rt.explain_analyze(response.execution_report().unwrap().request_id)
            .unwrap()
            .load
            .unwrap()
            .commits[0]
            .admission
            .snapshot
            .already_resident
    );
    skip(&mut changed, TrialSkip::Residency);

    let mut missing = fresh();
    let id = run(&mut missing).execution_report().unwrap().request_id;
    let mut disabled = fresh();
    run(&mut disabled);
    assert_eq!(
        finish_trial(
            &mut disabled,
            &mut Calibration::new(0),
            true,
            Default::default()
        ),
        TrialOutcome::Skipped(TrialSkip::Disabled)
    );
    let mut refused = fresh();
    let mut session = Session::new();
    let turn = refused.turn(&mut session).unwrap().user("never dispatched");
    turn.canceller().cancel();
    turn.run().unwrap();
    skip(&mut refused, TrialSkip::NoDispatch);
    assert!(rt.execution_report(id).is_none());
    skip(&mut missing, TrialSkip::MissingHistory);

    let mut restore = fresh();
    rt.evict(&resident).unwrap();
    let response = run(&mut restore);
    assert!(response.execution_report().unwrap().plan.requires_restore);
    skip(&mut restore, TrialSkip::Residency);

    let mut changed = fresh();
    let mut sample = HostSignals::at(Instant::now());
    sample.power_saving = Some(true);
    let deadline = Instant::now() + Duration::from_secs(2);
    while !rt.update_host_signals(sample) {
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    run(&mut changed);
    skip(&mut changed, TrialSkip::Host);
}

#[cfg(feature = "validation")]
#[test]
#[ignore = "requires PIO_TEST_MODEL with strict JSON support"]
fn native_trials_charge_checked_output_once_and_reject_incomplete_json() {
    use gen2::{
        RequestSchema, Session,
        planning::{TrialOutcome, ValidationOutcome},
    };
    let rt = native_trial_runtime();
    let mut table = Calibration::new(2);
    let schema = RequestSchema::<String>::new()
        .unwrap()
        .string_enum_at("", ["merchant_42"])
        .unwrap();
    let req = || {
        trial_request(&rt)
            .task(Task::Extraction)
            .calibration_trial(CalibrationScope {
                workload: "string enum, greedy",
                ..SCOPE
            })
            .unwrap()
    };
    let mut trial = req();
    let mut session = Session::new();
    let turn = trial
        .turn(&mut session)
        .unwrap()
        .user("Copy the permitted value.")
        .greedy()
        .max_tokens(32);
    let id = turn.request_id().unwrap();
    let text = turn.validated_request(&schema).unwrap();
    let result = finish_trial(
        &mut trial,
        &mut table,
        text.value() == "merchant_42",
        Default::default(),
    );
    let TrialOutcome::Recorded(Measurement::Success(cost)) = result else {
        panic!("expected a qualified sample, got {result:?}")
    };
    let analysis = rt.explain_analyze(id).unwrap();
    let stats = analysis.decode.unwrap();
    let first = stats.first_sample.unwrap();
    assert!(first.sample_us + first.advance_us.unwrap() <= stats.total_us);
    assert_eq!(stats.draft, None);
    let validation = analysis.validation.unwrap();
    assert_eq!(validation.outcome, ValidationOutcome::Accepted);
    assert_eq!(
        cost.setup_us,
        analysis.load.unwrap().commits[0].elapsed_us + validation.prepare_us
    );
    assert_eq!(Some(cost.validation_us), validation.check_us);
    assert_eq!(
        cost.queue_us + cost.first_visible_us + cost.remaining_decode_us,
        analysis.report.elapsed_us
    );
    eprintln!("checked sample={cost:?}");

    let mut truncated = req();
    let mut session = Session::new();
    let turn = truncated
        .turn(&mut session)
        .unwrap()
        .user("Copy the permitted value.")
        .greedy()
        .max_tokens(1);
    assert!(turn.validated_request(&schema).is_err());
    assert_eq!(
        finish_trial(&mut truncated, &mut table, true, Default::default()),
        TrialOutcome::Recorded(Measurement::Failed)
    );
}

#[test]
fn visible_target_uses_p95_including_setup_and_queue_without_inflating_total_cost() {
    use gen2::planning::Preference;
    use std::time::Duration;
    let dir = tempfile::tempdir().unwrap();
    let (path, digest) = artifact(dir.path(), 4096);
    let rt = Runtime::builder()
        .resident_memory_budget_mb(4096)
        .catalog([("a", KvType::F16), ("b", KvType::Q8)].map(|(id, kv)| {
            Candidate::verified_local(id, &path, digest)
                .unwrap()
                .gpu_layers(0)
                .kv_type(kv)
                .quality(Task::Assistant, 90)
        }))
        .build()
        .unwrap();
    let request = || {
        rt.auto()
            .context(2048)
            .task(Task::Assistant)
            .min_quality(85)
            .expected_output_tokens(8)
    };
    let setup = |a_tail, b_tail| {
        let mut table = Calibration::new(2);
        for (id, typical, tail, remaining_decode_us) in [
            ("a", 70_000, a_tail, 350_000),
            ("b", 30_000, b_tail, 70_000),
        ] {
            let key = request().calibration_key(SCOPE, id).unwrap();
            for trial in 0..60 {
                // One outlier changes the maximum without moving p95.
                let visible = if id == "a" && trial == 59 {
                    200_000_u64
                } else if trial % 10 == 0 {
                    tail
                } else {
                    typical
                };
                table
                    .record(
                        key,
                        Measurement::Success(CostSample {
                            setup_us: 12_000,
                            queue_us: 8_000,
                            first_visible_us: visible - 20_000,
                            remaining_decode_us,
                            decode_intervals: 7,
                            validation_us: 25_000,
                            peak_bytes: 0,
                            energy_microjoules: Some(100),
                        }),
                    )
                    .unwrap();
            }
        }
        table
    };
    let preview = |table: &Calibration, target| {
        let request = request()
            .first_visible_target(Duration::from_millis(target))
            .calibrate_verified_pair(table, SCOPE, "a", "b")
            .unwrap();
        let forecast = request.explain().unwrap();
        let detail = request.explain_detailed().unwrap();
        assert_eq!(detail.plan, forecast);
        let evidence = detail.calibration_evidence.as_deref().unwrap();
        assert_eq!(evidence.recommendation(), Recommendation::Candidate);
        assert_eq!(
            request.plan().unwrap().calibration_evidence(),
            Some(evidence)
        );
        assert_eq!(request.plan().unwrap().explanation(), &forecast);
        forecast
    };
    let table = setup(100_000, 110_000);
    let protected = preview(&table, 100);
    assert_eq!(protected.selected(), Some("a"));
    let b = protected.candidates.iter().find(|v| v.id == "b").unwrap();
    assert_eq!(b.outranked_by, Some(Preference::FirstVisibleTarget));
    assert_eq!(b.expected_duration(8), Some(Duration::from_millis(125)));
    assert_eq!(
        protected.ranked_completion_p95("b"),
        Some(Duration::from_millis(205))
    );
    let review = protected.calibration.as_ref().unwrap();
    assert!(review.applied);
    assert_eq!(
        review.recommendation,
        Recommendation::RankByFirstVisible {
            target: Duration::from_millis(100),
            control_p95: Duration::from_millis(100),
            challenger_p95: Duration::from_millis(110),
        }
    );
    assert!(protected.to_string().contains("RankByFirstVisible"));
    let encoded = serde_json::to_value(&protected).unwrap();
    assert_eq!(
        encoded["calibration"]["recommendation"]["RankByFirstVisible"]["challenger_p95"]["nanos"],
        110_000_000
    );

    // Both miss, both fit, and the challenger alone fits.
    assert_eq!(preview(&table, 80).selected(), Some("a"));
    assert_eq!(preview(&table, 110).selected(), Some("b"));
    assert_eq!(preview(&setup(110_000, 100_000), 100).selected(), Some("b"));
    let no_target = request()
        .calibrate_verified_pair(&table, SCOPE, "a", "b")
        .unwrap()
        .explain()
        .unwrap();
    assert_eq!(no_target.selected(), Some("b"));
    assert_eq!(
        no_target.calibration.unwrap().recommendation,
        Recommendation::Candidate
    );

    // Both completion tails reach 475 ms, despite the different first-text tails.
    let tied = request()
        .calibrate_verified_pair(&setup(100_000, 380_000), SCOPE, "a", "b")
        .unwrap();
    let detail = tied.explain_detailed().unwrap();
    assert_eq!(detail.plan.selected(), Some("a"));
    assert_eq!(
        detail.plan.calibration.as_ref().unwrap().recommendation,
        Recommendation::KeepControl
    );
    assert!(detail.to_string().contains("control a -> challenger b"));
    let evidence = detail.calibration_evidence.unwrap();
    assert_eq!(evidence.recommendation(), Recommendation::KeepControl);
    for w in evidence.windows {
        assert_eq!(w.control.completion_p95_us, 475_000);
        assert_eq!(w.challenger.completion_p95_us, 475_000);
    }
    let plain = request().explain_detailed().unwrap();
    assert_eq!(
        serde_json::to_value(&plain).unwrap(),
        serde_json::to_value(&plain.plan).unwrap()
    );
    assert!(rt.models().is_empty());
}

#[test]
fn one_token_rank_includes_work_after_first_text() {
    check_completion_rank(1);
}

#[test]
fn multi_token_rank_uses_observed_completion_when_the_linear_order_is_reversed() {
    check_completion_rank(8);
}

fn check_completion_rank(tokens: u32) {
    use gen2::planning::Preference;
    use std::time::Duration;
    let dir = tempfile::tempdir().unwrap();
    let (path, digest) = artifact(dir.path(), 4096);
    let variants = |quality| {
        [("a", KvType::F16, 90), ("b", KvType::Q8, quality)].map(|(id, kv, score)| {
            Candidate::verified_local(id, &path, digest)
                .unwrap()
                .gpu_layers(0)
                .kv_type(kv)
                .quality(Task::Assistant, score)
        })
    };
    let rt = Runtime::builder()
        .resident_memory_budget_mb(4096)
        .catalog(variants(90))
        .build()
        .unwrap();
    let request = || {
        rt.auto()
            .context(2048)
            .task(Task::Assistant)
            .min_quality(85)
            .expected_output_tokens(tokens)
    };
    assert_eq!(
        request().explain().unwrap().ranked_completion_p95("a"),
        None
    );
    let mut table = Calibration::new(4);
    for power in [Power::Balanced, Power::Saving] {
        for (id, first, tail) in [("a", 20_000, 45_000), ("b", 30_000, 5_000)] {
            let key = request().power(power).calibration_key(SCOPE, id).unwrap();
            for i in 0..60 {
                table
                    .record(
                        key,
                        Measurement::Success(CostSample {
                            setup_us: 2_000,
                            queue_us: 3_000,
                            first_visible_us: first,
                            remaining_decode_us: if id == "a" && i % 10 != 0 {
                                1_000
                            } else {
                                tail
                            },
                            decode_intervals: tokens - 1,
                            validation_us: 4_000,
                            peak_bytes: 0,
                            energy_microjoules: Some(if id == "a" { 100 } else { 104 }),
                        }),
                    )
                    .unwrap();
            }
        }
    }
    let apply = |r: gen2::planning::Request| {
        let req = r.calibrate_verified_pair(&table, SCOPE, "a", "b").unwrap();
        let plan = req.explain().unwrap();
        assert_eq!(req.plan().unwrap().explanation(), &plan);
        plan
    };
    let plan = apply(request());
    assert!(plan.calibration.as_ref().unwrap().applied);
    let linear = |id| {
        plan.candidates
            .iter()
            .find(|a| a.id == id)
            .unwrap()
            .expected_duration(tokens)
            .unwrap()
    };
    assert!(linear("a") < linear("b"));
    assert_eq!(plan.selected(), Some("b"));
    let loser = plan.candidates.iter().find(|a| a.id == "a").unwrap();
    assert_eq!(loser.outranked_by, Some(Preference::Duration));
    assert_eq!(
        plan.ranked_completion_p95("a"),
        Some(Duration::from_millis(74))
    );
    assert_eq!(
        plan.ranked_completion_p95("b"),
        Some(Duration::from_millis(44))
    );
    assert_eq!(plan.ranked_completion_p95("missing"), None);
    assert!(plan.to_string().contains("Measured completion p95 44ms"));
    assert!(!plan.to_string().contains("Expected completion"));
    let json = serde_json::to_value(&plan).unwrap();
    assert_eq!(json["selected"], "b");
    assert_eq!(json["calibration"]["challenger"]["p95_us"], 44_000);
    let stronger = apply(request().candidates(variants(89)));
    assert!(stronger.calibration.as_ref().unwrap().applied);
    assert_eq!(stronger.selected(), Some("a"));
    assert_eq!(
        stronger
            .candidates
            .iter()
            .find(|a| a.id == "b")
            .unwrap()
            .outranked_by,
        Some(Preference::Quality)
    );
    for power in [Power::Balanced, Power::Saving] {
        let timed = |limit| {
            request()
                .candidates(variants(89))
                .power(power)
                .completion_target(Duration::from_millis(limit))
        };
        let target = timed(44)
            .calibrate_verified_pair(&table, SCOPE, "a", "b")
            .unwrap();
        let detail = target.explain_detailed().unwrap();
        assert_eq!(detail.plan.selected(), Some("b"));
        assert_eq!(target.plan().unwrap().explain_detailed(), detail);
        let estimates = &detail.completion.unwrap().estimates;
        for (id, ms) in [("a", 74), ("b", 44)] {
            assert_eq!(
                estimates[id],
                gen2::planning::CompletionEstimate::MeasuredP95(Duration::from_millis(ms))
            );
        }
        assert_eq!(apply(timed(74)).selected(), Some("a"));
        assert_eq!(
            apply(timed(44).first_visible_target(Duration::from_millis(30))).selected(),
            Some("a")
        );
        let changed = target
            .completion_target(Duration::from_millis(43))
            .explain()
            .unwrap();
        assert!(changed.calibration.is_none());
        assert_eq!(changed.selected(), Some("a"));
    }
    let below_floor = apply(request().candidates(variants(84)));
    assert_eq!(below_floor.selected(), Some("a"));
    assert_eq!(below_floor.ranked_completion_p95("b"), None);
    assert!(!below_floor.calibration.unwrap().applied);
    let different = apply(request().expected_output_tokens(tokens + 1));
    assert_eq!(different.selected(), Some("a"));
    assert_eq!(different.ranked_completion_p95("a"), None);
    assert!(!different.calibration.unwrap().applied);
    let saving = apply(request().power(Power::Saving));
    assert!(saving.calibration.as_ref().unwrap().applied);
    assert_eq!(saving.selected(), Some("a"));
    assert_eq!(saving.ranked_completion_p95("b"), None);
    assert_eq!(
        saving
            .candidates
            .iter()
            .find(|c| c.id == "b")
            .unwrap()
            .outranked_by,
        Some(Preference::Energy)
    );
    let early = apply(request().first_visible_target(Duration::from_millis(30)));
    assert_eq!(early.selected(), Some("a"));
    assert_eq!(
        early
            .candidates
            .iter()
            .find(|a| a.id == "b")
            .unwrap()
            .outranked_by,
        Some(Preference::FirstVisibleTarget)
    );
}

#[test]
fn verified_profiles_follow_effective_meta_prompt() {
    let dir = tempfile::tempdir().unwrap();
    let (path, digest) = artifact(dir.path(), 4096);
    let key = |include: Option<bool>| {
        let mut builder = Runtime::builder();
        if let Some(enabled) = include {
            builder = builder.include_meta(enabled);
        }
        builder
            .catalog([Candidate::verified_local("local", &path, digest).unwrap()])
            .build()
            .unwrap()
            .auto()
            .task(Task::Assistant)
            .expected_output_tokens(1)
            .context(2048)
            .calibration_key(SCOPE, "local")
            .unwrap()
    };
    let default = key(None);
    let disabled = key(Some(false));
    let enabled = key(Some(true));
    let implicit = env!("CARGO_PKG_VERSION_MAJOR") == "0";
    assert_eq!(default, if implicit { enabled } else { disabled });
    assert_eq!(default.variant, disabled.variant);
    assert_eq!(default.environment, disabled.environment);
    assert_eq!(
        enabled.workload == disabled.workload,
        std::env::var("PIO_DISABLE_META_PROMPT").as_deref() == Ok("1")
    );
}

#[test]
#[ignore = "requires the pinned Qwen3-0.6B-Q4_K_M in PIO_TEST_MODEL"]
fn verified_comparison_matches_residency_independently_and_detects_changes() {
    use gen2::planning::{Costs, MemoryPeaks, Reason};
    use std::time::Duration;
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let digest = hex::decode("ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a")
        .unwrap()
        .try_into()
        .unwrap();
    let variants = [("cold", KvType::F16, 1), ("warm", KvType::Q8, 2)].map(|(id, kv, ms)| {
        Candidate::verified_local(id, &path, digest)
            .unwrap()
            .gpu_layers(0)
            .kv_type(kv)
            .quality(Task::Assistant, 95)
            .costs(Costs {
                first_visible: Duration::from_millis(ms),
                per_token: Duration::from_millis(1),
                energy_microjoules: None,
            })
    });
    let rt = Runtime::builder()
        .execution_history(4)
        .resident_memory_budget_mb(4096)
        .max_active_sessions(1)
        .catalog(variants.clone())
        .build()
        .unwrap();
    let request = || trial_request(&rt).min_quality(90);
    let [cold, warm] = variants;
    let estimated = |ms| Costs {
        first_visible: Duration::from_millis(ms),
        per_token: Duration::from_millis(1),
        energy_microjoules: None,
    };
    let scoped = || {
        request().candidates([
            cold.clone().cold_costs(estimated(150)),
            warm.clone().resident_costs(estimated(5)),
        ])
    };
    let before = scoped().explain().unwrap();
    assert_eq!(before.candidates[1].costs, Some(estimated(2)));
    let loaded = request().candidates([warm.clone()]).load().unwrap();
    let mixed = scoped().explain().unwrap();
    assert_eq!(mixed.candidates[0].costs, Some(estimated(150)));
    assert_eq!(mixed.candidates[1].costs, Some(estimated(5)));
    assert_eq!(mixed.selected(), Some("warm"));
    assert!(mixed.to_string().contains("Weights  resident"));
    assert!(mixed.to_string().contains("Weights  load required"));
    let keys = ["cold", "warm"].map(|id| request().calibration_key(SCOPE, id).unwrap());
    assert!(!keys[0].warm && keys[1].warm);
    assert_eq!(request().explain().unwrap().selected(), Some("cold"));
    let mut table = Calibration::new(2);
    let cost = |setup_us| CostSample {
        setup_us,
        first_visible_us: 10_000,
        queue_us: 1_000,
        remaining_decode_us: 70_000,
        decode_intervals: 7,
        validation_us: 2_000,
        peak_bytes: 0,
        energy_microjoules: Some(100),
    };
    for _ in 0..60 {
        table
            .record(keys[0], Measurement::Success(cost(100_000)))
            .unwrap();
        table
            .record(keys[1], Measurement::Success(cost(50)))
            .unwrap();
    }
    let compare = |table: &Calibration| {
        request()
            .calibrate_verified_pair(table, SCOPE, "cold", "warm")
            .unwrap()
    };
    let deadline_request = request()
        .completion_target(Duration::from_millis(100))
        .calibrate_verified_pair(&table, SCOPE, "cold", "warm")
        .unwrap();
    let detailed = deadline_request.explain_detailed().unwrap();
    assert_eq!(detailed.plan.selected(), Some("warm"));
    let load = deadline_request.plan().unwrap();
    assert_eq!(load.explain_detailed(), detailed);
    let measured = load.load().unwrap();
    assert_eq!(measured.id(), loaded.id());
    let output = measured
        .generate("Say hello")
        .greedy()
        .max_tokens(8)
        .run()
        .unwrap();
    let observed = rt
        .explain_analyze(output.execution_report().unwrap().request_id)
        .unwrap();
    assert!(observed.to_string().contains("Completion target  100ms"));
    assert_eq!(
        observed.load.unwrap().commits[0].completion,
        detailed.completion
    );
    drop(measured);
    let qualified = compare(&table);
    let plan = qualified.explain().unwrap();
    assert_eq!(plan.selected(), Some("warm"));
    assert_eq!(
        plan.ranked_completion_p95("cold"),
        Some(Duration::from_micros(183_000))
    );
    assert_eq!(
        plan.ranked_completion_p95("warm"),
        Some(Duration::from_micros(83_050))
    );
    let detail = qualified.explain_detailed().unwrap();
    assert_eq!(detail.plan, plan);
    let evidence = detail.calibration_evidence.as_deref().unwrap();
    let mut json = serde_json::to_value(&detail).unwrap();
    assert_eq!(
        json.as_object_mut()
            .unwrap()
            .remove("calibration_evidence")
            .unwrap(),
        serde_json::to_value(evidence).unwrap()
    );
    assert_eq!(json, serde_json::to_value(&plan).unwrap());
    let preview = qualified.plan().unwrap();
    assert_eq!(preview.calibration_evidence(), Some(evidence));
    let chosen = preview.load().unwrap();
    assert_eq!(chosen.id(), loaded.id());
    let reply = chosen
        .generate("Say hello")
        .greedy()
        .reasoning(gen2::model::ThinkingMode::Off)
        .max_tokens(8)
        .run()
        .unwrap();
    let analysis = rt
        .explain_analyze(reply.execution_report().unwrap().request_id)
        .unwrap();
    assert!(analysis.to_string().contains(&evidence.to_string()));
    assert_eq!(
        analysis.load.unwrap().commits[0]
            .calibration_evidence
            .as_deref(),
        Some(evidence)
    );
    drop(chosen);
    let stale_cold = compare(&table);
    let other = request().candidates([cold.clone()]).load().unwrap();
    let both = scoped().explain().unwrap();
    assert_eq!(both.candidates[0].costs, Some(estimated(1)));
    assert_eq!(both.selected(), Some("cold"));
    assert_eq!(
        stale_cold
            .explain()
            .unwrap()
            .calibration
            .unwrap()
            .recommendation,
        Recommendation::Incompatible
    );
    assert!(
        stale_cold
            .explain_detailed()
            .unwrap()
            .calibration_evidence
            .is_none()
    );
    rt.evict(&other).unwrap();
    assert_eq!(scoped().explain().unwrap().selected(), Some("warm"));
    let stale_warm = compare(&table);
    table
        .record_with_memory(
            keys[1],
            cost(50),
            MemoryPeaks {
                managed_bytes: Some(4097 * 1024 * 1024),
                process_bytes: None,
            },
        )
        .unwrap();
    let detailed = compare(&table).explain_detailed().unwrap();
    assert!(detailed.calibration_evidence.is_none());
    assert_eq!(qualified.explain_detailed().unwrap(), detail);
    let limited = detailed.plan;
    assert!(
        limited
            .candidates
            .iter()
            .find(|a| a.id == "warm")
            .unwrap()
            .reasons
            .contains(&Reason::MeasuredMemoryLimit)
    );
    assert_eq!(limited.selected(), Some("cold"));
    rt.evict(&loaded).unwrap();
    assert_eq!(
        stale_warm
            .explain()
            .unwrap()
            .calibration
            .unwrap()
            .recommendation,
        Recommendation::Incompatible
    );
}

#[test]
fn calibrated_speed_cannot_bypass_window_approval() {
    let first = tempfile::tempdir().unwrap();
    let second = tempfile::tempdir().unwrap();
    let (a, left) = artifact(first.path(), 4096);
    let (b, right) = artifact(second.path(), 8192);
    let rt = Runtime::builder()
        .catalog([
            Candidate::verified_local("a", a, left)
                .unwrap()
                .quality_by_context(Task::Assistant, [(2048, 90), (4096, 90)])
                .unwrap(),
            Candidate::verified_local("b", b, right)
                .unwrap()
                .quality_by_context(Task::Assistant, [(2048, 90), (4096, 79)])
                .unwrap(),
        ])
        .build()
        .unwrap();
    let request = || {
        rt.auto()
            .task(Task::Assistant)
            .min_quality(80)
            .expected_output_tokens(8)
    };
    let mut table = Calibration::new(4);
    train_pair(&mut table, &request());
    for (minimum, expected) in [(2048, "b"), (2049, "a")] {
        let explanation = request()
            .context_at_least(minimum)
            .calibrate_verified_pair(&table, SCOPE, "a", "b")
            .unwrap()
            .explain()
            .unwrap();
        assert_eq!(explanation.selected(), Some(expected));
        assert_eq!(explanation.calibration.unwrap().applied, expected == "b");
        let challenger = &explanation.candidates[1];
        if minimum > 2048 {
            assert_eq!(challenger.quality, Some(79));
            assert_eq!(
                challenger.reasons,
                [gen2::planning::Reason::BelowQualityFloor]
            );
        }
    }
}

#[test]
#[ignore = "requires a local PIO_TEST_MODEL GGUF"]
fn verified_reload_checks_forecasts_on_a_previously_unverified_handle() {
    use gen2::{model::ThinkingMode, planning::GenerationContext::Created};

    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let runtime = Runtime::builder()
        .execution_history(8)
        .max_active_sessions(1)
        .reuse_one_shot_contexts(true)
        .catalog([trial_model::candidate(&path)])
        .build()
        .unwrap();
    let direct = || runtime.load_with(&path).context(2048).gpu_layers(0);
    let verified = || trial_request(&runtime);
    let first = direct().load().unwrap();
    let matching = verified().calibration_key(SCOPE, "fixture").unwrap();
    let second = direct().kv_type(KvType::Q8).load().unwrap();
    let other = verified()
        .kv_type(KvType::Q8)
        .calibration_key(SCOPE, "fixture")
        .unwrap();
    assert!(matching.warm);
    assert_ne!(matching.variant, other.variant);
    assert!(other.warm);
    assert_ne!(second.id(), first.id());
    let mut table = Calibration::new(2);
    for key in [matching, other] {
        for _ in 0..30 {
            table
                .record(
                    key.for_generation(Created),
                    Measurement::Success(CostSample {
                        first_visible_us: 10_000,
                        remaining_decode_us: 70_000,
                        decode_intervals: 7,
                        queue_us: 0,
                        setup_us: 0,
                        validation_us: 0,
                        peak_bytes: 0,
                        energy_microjoules: None,
                    }),
                )
                .unwrap();
        }
    }
    let schedule = |m: &gen2::Model| {
        m.generate("Name a fruit.")
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(8)
            .explain_schedule()
    };
    let prior = schedule(&first);
    assert!(
        !prior
            .explain_generation_forecast(&table, matching)
            .verified_load
    );
    assert!(prior.generation_forecast(&table, other).is_some());
    let resident_mb = runtime.residency().resident_mb();
    let handle = verified().load().unwrap();
    assert_eq!(handle.id(), first.id());
    assert_eq!(runtime.residency().resident_mb(), resident_mb);
    runtime.evict(&second).unwrap();
    let restored = verified().kv_type(KvType::Q8).load().unwrap();
    assert_eq!(restored.id(), second.id());
    assert_eq!(runtime.residency().resident_mb(), resident_mb);
    assert_eq!(runtime.models().len(), 2);
    assert!(prior.generation_forecast(&table, other).is_some());
    for model in [
        &handle,
        &first,
        &direct().load().unwrap(),
        &second,
        &restored,
    ] {
        let (own, wrong) = if model.id() == first.id() {
            (matching, other)
        } else {
            (other, matching)
        };
        let plan = schedule(model);
        assert_eq!(plan.expected_context, Some(Created));
        assert!(plan.generation_forecast(&table, own).is_some());
        assert_eq!(plan.generation_forecast(&table, wrong), None);
        let detail = plan.explain_generation_forecast(&table, wrong);
        assert!(detail.verified_load);
        assert_eq!(
            detail.outcome,
            Err(gen2::planning::ForecastMiss::VariantMismatch)
        );
    }
    let mut session = gen2::Session::new();
    for (key, expected) in [(matching, false), (other, false), (matching, true)] {
        let (stream, watch) = first
            .turn(&mut session)
            .user("Name a fruit.")
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(8)
            .stream_with_retained_forecast(&table, key)
            .unwrap();
        let reply = stream.finish().unwrap();
        assert!(!reply.text().is_empty());
        assert_eq!(watch.is_some(), expected);
        if let Some(watch) = watch {
            assert!(watch.boundary().is_some());
        }
    }
}

#[cfg(feature = "validation")]
#[test]
#[ignore = "requires pinned Qwen in PIO_TEST_MODEL and GEN2_PROFILE_DIR"]
fn checked_identifier_profile() {
    use gen2::{
        RequestSchema, Session,
        model::ThinkingMode,
        planning::{CalibrationKey, ForecastMiss, NativePhase, TrialOutcome},
    };
    use serde_json::{Value, json};
    use std::{env, fs, io::Write, path::PathBuf};
    const IDS: [&str; 3] = [
        "green-2026-0042-18",
        "blue-2026-0051-22",
        "red-2026-0077-31",
    ];
    let dir = PathBuf::from(env::var_os("GEN2_PROFILE_DIR").unwrap());
    let pins: Value =
        serde_json::from_str(include_str!("../benches/fixtures/embedded/models.json")).unwrap();
    let sha = pins["qwen3-0.6b"]["sha256"].as_str().unwrap();
    let candidate = Candidate::verified_local(
        "qwen",
        env::var_os("PIO_TEST_MODEL").unwrap(),
        hex::decode(sha).unwrap().try_into().unwrap(),
    )
    .unwrap();
    let rt = Runtime::builder()
        .execution_history(8)
        .reuse_one_shot_contexts(true)
        .include_meta(false)
        .catalog([candidate])
        .build()
        .unwrap();
    let request = || {
        rt.auto()
            .task(Task::Extraction)
            .context(2048)
            .expected_output_tokens(16)
    };
    let scope = CalibrationScope {
        device: "same host and version",
        workload: "checked JSON ID, greedy, fresh session",
    };
    let model = request().load().unwrap();
    let key = request().calibration_key(scope, "qwen").unwrap();
    assert!(key.warm);
    if dir.join("table").exists() {
        let plan = model.generate("test").greedy().explain_schedule();
        let table = Calibration::import(&fs::read(dir.join("table")).unwrap(), 2).unwrap();
        let saved: CalibrationKey =
            serde_json::from_slice(&fs::read(dir.join("key")).unwrap()).unwrap();
        assert!(table.turn_forecast(saved).is_some());
        assert!(
            table.turn_forecast(key).is_none(),
            "borrowed a different decoder's forecast"
        );
        assert_eq!(
            CalibrationKey {
                environment: saved.environment,
                variant: saved.variant,
                ..key
            },
            saved
        );
        assert_ne!(key.environment, saved.environment);
        assert_ne!(key.variant, saved.variant);
        assert_eq!(
            table.compare_placement(key, saved),
            Recommendation::Incompatible
        );
        assert_eq!(
            plan.explain_generation_forecast(&table, saved).outcome,
            Err(ForecastMiss::VariantMismatch)
        );
        return;
    }
    let mut trace = fs::File::create_new(dir.join("rows.jsonl")).unwrap();
    let save = |name: &str, bytes: &[u8]| {
        fs::File::create_new(dir.join(name))
            .unwrap()
            .write_all(bytes)
            .unwrap();
    };
    save("key", &serde_json::to_vec(&key).unwrap());
    let header = json!({
        "model": sha, "native": env!("GEN2_LLAMA_REVISION"),
        "lookahead": cfg!(feature="llama-grammar-lookahead"),
        "direct": cfg!(feature="llama-direct-greedy"),
        "offload": model.info().offload, "debug": cfg!(debug_assertions)
    });
    writeln!(trace, "{header}").unwrap();
    let schema = RequestSchema::<String>::new()
        .unwrap()
        .string_enum_at("", IDS)
        .unwrap();
    let mut table = Calibration::new(2);
    for i in 0..64 {
        if i == 34 {
            let forecast = table.turn_forecast(key).unwrap();
            assert_eq!(forecast.successes, 30);
            let prediction = json!({
                "forecast_us": forecast.completion_p50.as_micros(),
                "p95_us": forecast.completion_p95.as_micros()
            });
            writeln!(trace, "{prediction}").unwrap();
            let bytes = table.export().unwrap();
            let restored = Calibration::import(&bytes, 2).unwrap();
            assert_eq!(restored.turn_forecast(key), Some(forecast));
            save("table", &bytes);
        }
        let expected = IDS[if i < 34 { i % 2 } else { 2 }];
        let prompt = format!(
            "Return the repeated value as a JSON string. {expected} {expected} {expected} {expected}"
        );
        let mut trial = request().calibration_trial(scope).unwrap();
        assert_eq!(trial.key(), key);
        let mut session = Session::new();
        let turn = trial
            .turn(&mut session)
            .unwrap()
            .user(prompt)
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(48);
        let id = turn.request_id().unwrap();
        let reply = turn.validated_request(&schema).unwrap();
        assert_eq!(reply.value(), expected);
        let mut discard = Calibration::new(1);
        let dest = if (4..34).contains(&i) {
            &mut table
        } else {
            &mut discard
        };
        let result = finish_trial(&mut trial, dest, true, Default::default());
        let TrialOutcome::Recorded(Measurement::Success(cost)) = result else {
            panic!("{result:?}")
        };
        assert_eq!(trial.recorded_key(), Some(key));
        let analysis = rt.explain_analyze(id).unwrap();
        let report = &analysis.report;
        let us = report.elapsed_us + cost.validation_us;
        assert_eq!(
            us,
            cost.queue_us + cost.first_visible_us + cost.remaining_decode_us + cost.validation_us
        );
        assert_eq!(report.completion_tokens, Some(16));
        let advances = analysis.native[&NativePhase::Decode]
            .submitted_tokens
            .unwrap();
        let lookahead = cfg!(feature = "llama-grammar-lookahead");
        assert_eq!(advances, if lookahead { 1 } else { 15 });
        let row = json!({
            "i": i, "id": expected, "prompt": report.prompt_tokens,
            "tokens": report.completion_tokens, "advances": advances,
            "turn_us": us, "first_us": report.first_visible_us
        });
        writeln!(trace, "{row}").unwrap();
    }
}

fn reply_catalog(folder: &tempfile::TempDir) -> [Candidate; 6] {
    let candidate = |id: &str, score, bytes| {
        let dir = folder.path().join(id);
        std::fs::create_dir(&dir).unwrap();
        let (path, digest) = artifact(&dir, bytes);
        let entry = if id == "unchecked" {
            Candidate::local(id, path)
        } else {
            Candidate::verified_local(id, path, digest).unwrap()
        };
        entry.quality(Task::Assistant, score)
    };
    [
        candidate("fast", 90, 4100),
        candidate("unseen", 90, 4200),
        candidate("control", 95, 4300),
        candidate("early", 90, 4400),
        candidate("excluded", 75, 4500),
        candidate("unchecked", 90, 4600),
    ]
}

#[test]
fn catalog_reply_advice_compares_each_eligible_variant_on_the_frozen_baseline() {
    use gen2::planning::Request;
    use serde_json::json;
    use std::time::Duration;
    let folder = tempfile::tempdir().unwrap();
    let catalog = reply_catalog(&folder);
    let rt = Runtime::builder().catalog(catalog.clone()).build().unwrap();
    let us = Duration::from_micros;
    let base = || {
        rt.auto()
            .task(Task::Assistant)
            .context(2048)
            .expected_output_tokens(8)
    };
    let request = || base().min_quality(85).completion_target(us(10));
    let data = |r: &Request, over: &str, fast_energy: u64| {
        let entries = [
            ("control", 4, 100, 100),
            ("early", 1, 40, 82),
            ("fast", 8, 10, fast_energy),
        ]
        .map(|(id, first, remaining, energy)| {
            let key = r.calibration_key(SCOPE, id).unwrap().for_reply(32);
            let sample = CostSample {
                setup_us: 1,
                queue_us: 1,
                first_visible_us: first,
                remaining_decode_us: remaining,
                decode_intervals: 0,
                validation_us: 0,
                peak_bytes: 0,
                energy_microjoules: Some(energy),
            };
            let peaks = (id == over).then_some(u64::MAX);
            let row = json!({"reply":sample,"peaks":{"managed_bytes":peaks,"process_bytes":null}});
            json!({"key":key,"observations":vec![row;60]})
        });
        let archive = json!({"version":3,"entries":entries});
        Calibration::import(&serde_json::to_vec(&archive).unwrap(), 3).unwrap()
    };
    let r = request();
    let baseline = r.explain_detailed().unwrap();
    assert_eq!(baseline.plan.selected(), Some("control"));
    let table = data(&r, "", 98);
    let review = r.review_verified_replies(&table, SCOPE, 32).unwrap();
    assert_eq!(review.baseline, baseline);
    assert_eq!(review.suggested_challenger.as_deref(), Some("fast"));
    assert_eq!(
        review
            .comparisons
            .iter()
            .map(|row| row.review.challenger_id.as_str())
            .collect::<Vec<_>>(),
        ["early", "fast", "unchecked", "unseen"]
    );
    for row in &review.comparisons[..2] {
        assert!(row.review.applied);
        assert_eq!(row.selected.as_ref(), Some(&row.review.challenger_id));
        assert_eq!(row.evidence.unwrap().samples_per_window, 30);
    }
    assert_eq!(
        review.comparisons[2].review.recommendation,
        Recommendation::Incompatible
    );
    assert_eq!(review.comparisons[2].selected, None);
    assert_eq!(
        review.comparisons[3].review.recommendation,
        Recommendation::InsufficientEvidence
    );
    assert_eq!(review.comparisons[3].selected.as_deref(), Some("control"));
    let json = serde_json::to_string(&review).unwrap();
    for private in [
        SCOPE.device,
        SCOPE.workload,
        folder.path().to_str().unwrap(),
        "\"environment\"",
        "\"variant\"",
    ] {
        assert!(!json.contains(private));
    }
    let advice = |req: Request, t: &Calibration| {
        req.review_verified_replies(t, SCOPE, 32)
            .unwrap()
            .suggested_challenger
    };
    assert_eq!(
        advice(request().first_visible_target(us(5)), &table).as_deref(),
        Some("early")
    );
    assert_eq!(
        advice(request(), &data(&r, "", 106)).as_deref(),
        Some("early")
    );
    assert_eq!(
        advice(request(), &data(&r, "fast", 98)).as_deref(),
        Some("early")
    );
    assert_eq!(advice(request(), &data(&r, "control", 98)), None);
    let saving = || request().power(Power::Saving).completion_target(us(50));
    let energy = data(&saving(), "", 98);
    assert_eq!(advice(saving().completion_target(us(1000)), &energy), None);
    assert_eq!(advice(saving(), &energy).as_deref(), Some("early"));
    assert_eq!(advice(saving(), &table), None);
    assert_eq!(
        r.review_verified_replies(&table, SCOPE, 31)
            .unwrap()
            .suggested_challenger,
        None
    );
    assert!(base().review_verified_replies(&table, SCOPE, 32).is_err());
    for cap in [0, 2048, usize::MAX] {
        assert!(r.review_verified_replies(&table, SCOPE, cap).is_err());
    }
    assert!(
        request()
            .calibrate_verified_replies(&table, SCOPE, "control", "fast", 32)
            .unwrap()
            .review_verified_replies(&table, SCOPE, 32)
            .is_err()
    );
    assert_eq!(r.plan().unwrap().explain_detailed(), baseline);
    let single = |index: usize| request().candidates([catalog[index].clone()]);
    assert!(
        single(5)
            .review_verified_replies(&table, SCOPE, 32)
            .is_err()
    );
    let only = single(2)
        .review_verified_replies(&table, SCOPE, 32)
        .unwrap();
    assert_eq!(only.baseline.plan.selected(), Some("control"));
    assert!(only.comparisons.is_empty());
    assert!(only.suggested_challenger.is_none());
    let mut host = gen2::planning::HostSignals::at(std::time::Instant::now());
    host.power_saving = Some(true);
    assert!(rt.update_host_signals(host));
    assert_eq!(
        r.review_verified_replies(&table, SCOPE, 32).unwrap(),
        review
    );
    assert!(
        request()
            .review_verified_replies(&table, SCOPE, 32)
            .is_err()
    );
    assert_eq!(rt.residency().resident_mb(), 0);
}

#[test]
fn independent_reply_windows_can_veto_but_never_reselect() {
    use gen2::planning::ReplyQualificationOutcome::{HoldoutRejected, NoSuggestion, Qualified};
    use serde_json::json;
    let folder = tempfile::tempdir().unwrap();
    let catalog = reply_catalog(&folder);
    let rt = Runtime::builder().catalog(catalog.clone()).build().unwrap();
    let request = |rt: &Runtime| {
        rt.auto()
            .task(Task::Assistant)
            .context(2048)
            .min_quality(85)
            .expected_output_tokens(8)
            .completion_target(std::time::Duration::from_micros(10))
    };
    let r = request(&rt);
    let baseline = r.explain_detailed().unwrap();
    let holdout = CalibrationScope {
        workload: "independent test family",
        ..SCOPE
    };
    let profile = |scope, id, total| {
        let key = r.calibration_key(scope, id).unwrap().for_reply(32);
        let cost = CostSample {
            setup_us: 1,
            queue_us: 1,
            first_visible_us: 3,
            remaining_decode_us: total,
            decode_intervals: 0,
            validation_us: 0,
            peak_bytes: 0,
            energy_microjoules: Some(100),
        };
        let sample = json!({"reply":cost,"peaks":{"managed_bytes":null,"process_bytes":null}});
        json!({"key":key,"observations":vec![sample;60]})
    };
    let entries = json!([
        profile(SCOPE, "control", 100),
        profile(SCOPE, "fast", 10),
        profile(SCOPE, "early", 40),
        profile(holdout, "control", 100),
        profile(holdout, "fast", 20),
        profile(holdout, "early", 8),
    ]);
    let import = |rows: &serde_json::Value| {
        let data = json!({"version":3,"entries":rows});
        Calibration::import(&serde_json::to_vec(&data).unwrap(), 6).unwrap()
    };
    let plan = |rows: &serde_json::Value| {
        r.plan_qualified_replies(&import(rows), SCOPE, holdout.workload, 32)
    };
    let preview = plan(&entries).unwrap().explain_detailed();
    let qualification = preview.reply_qualification.as_ref().unwrap();
    assert_eq!(qualification.outcome, Qualified);
    assert!(
        preview
            .to_string()
            .contains("Holdout  RankByReply, selected fast")
    );
    assert_eq!(qualification.max_tokens, 32);
    assert_eq!(qualification.control_id, "control");
    assert_eq!(qualification.suggested_challenger.as_deref(), Some("fast"));
    assert_eq!(qualification.comparisons.len(), 4);
    assert_eq!(
        qualification.holdout.as_ref().unwrap().review.challenger_id,
        "fast"
    );
    assert_eq!(preview.plan.selected(), Some("fast"));
    let pair = request(&rt)
        .candidates([catalog[0].clone(), catalog[2].clone()])
        .calibrate_verified_replies(&import(&entries), SCOPE, "control", "fast", 32)
        .unwrap()
        .explain_detailed()
        .unwrap();
    assert_eq!(preview.plan.selected(), pair.plan.selected());
    assert_eq!(preview.plan.calibration, pair.plan.calibration);
    for (actual, expected) in preview.plan.candidates.iter().zip(&pair.plan.candidates) {
        assert_eq!(actual.id, expected.id);
        assert_eq!(actual.costs, expected.costs);
        assert_eq!(actual.outranked_by, expected.outranked_by);
    }
    assert_eq!(preview.completion, pair.completion);
    assert_eq!(preview.calibration_evidence, pair.calibration_evidence);
    assert_eq!(r.explain_detailed().unwrap(), baseline);
    let display = serde_json::to_string(&preview).unwrap();
    for hidden in [
        SCOPE.device,
        SCOPE.workload,
        holdout.workload,
        folder.path().to_str().unwrap(),
    ] {
        assert!(!display.contains(hidden));
    }
    let fallback = |data: &serde_json::Value, expected| {
        let view = plan(data).unwrap().explain_detailed();
        assert_eq!(view.plan, baseline.plan);
        assert_eq!(view.completion, baseline.completion);
        assert!(view.calibration_evidence.is_none());
        let gate = view.reply_qualification.unwrap();
        assert_eq!(gate.outcome, expected);
        gate.holdout
    };
    let mut sparse = entries.clone();
    sparse[4]["observations"].as_array_mut().unwrap().pop();
    let rejected = fallback(&sparse, HoldoutRejected).unwrap();
    assert!(
        plan(&sparse)
            .unwrap()
            .explain_detailed()
            .to_string()
            .contains("Holdout  InsufficientEvidence")
    );
    assert_eq!(
        rejected.review.recommendation,
        Recommendation::InsufficientEvidence
    );
    for error in ["Failed", "Cancelled"] {
        let mut failed = entries.clone();
        failed[4]["observations"][59] = json!(error);
        let rejected = fallback(&failed, HoldoutRejected).unwrap();
        assert_eq!(rejected.review.recommendation, Recommendation::Unreliable);
    }
    let mut energy = entries.clone();
    energy[4]["observations"][30]["reply"]["energy_microjoules"] = json!(251);
    assert_eq!(
        fallback(&energy, HoldoutRejected)
            .unwrap()
            .review
            .recommendation,
        Recommendation::KeepControl
    );
    let mut unsafe_choice = entries.clone();
    unsafe_choice[4]["observations"][17]["peaks"]["managed_bytes"] = json!(u64::MAX);
    assert!(matches!(
        fallback(&unsafe_choice, HoldoutRejected)
            .unwrap()
            .review
            .recommendation,
        Recommendation::MemoryLimit { .. }
    ));
    for control in [0, 3] {
        let mut unsafe_control = entries.clone();
        unsafe_control[control]["observations"][0]["peaks"]["process_bytes"] = json!(u64::MAX);
        let data = import(&unsafe_control);
        assert!(plan(&unsafe_control).is_err());
        assert!(
            request(&rt)
                .candidates([catalog[2].clone()])
                .plan_qualified_replies(&data, SCOPE, holdout.workload, 32)
                .is_err()
        );
    }
    let empty = r
        .plan_qualified_replies(&Calibration::new(6), SCOPE, holdout.workload, 32)
        .unwrap()
        .explain_detailed();
    assert_eq!(empty.plan, baseline.plan);
    let gate = empty.reply_qualification.unwrap();
    assert_eq!(gate.outcome, NoSuggestion);
    assert!(gate.holdout.is_none());
    for bad in ["", "  ", SCOPE.workload, &format!(" {} ", SCOPE.workload)] {
        assert!(
            r.plan_qualified_replies(&import(&entries), SCOPE, bad, 32)
                .is_err()
        );
    }
    let changed = r
        .plan_qualified_replies(&import(&entries), SCOPE, holdout.workload, 31)
        .unwrap();
    assert_eq!(changed.explanation(), &baseline.plan);
    assert_eq!(rt.residency().resident_mb(), 0);
}

const HOLDOUT: CalibrationScope<'static> = CalibrationScope {
    workload: "independent deadline trials",
    ..SCOPE
};

fn reply_request(rt: &Runtime) -> gen2::planning::Request {
    rt.auto()
        .task(Task::Assistant)
        .context(2048)
        .min_quality(85)
        .expected_output_tokens(8)
}

fn joint_request(rt: &Runtime) -> gen2::planning::Request {
    use std::time::Duration;
    reply_request(rt)
        .first_visible_target(Duration::from_micros(5))
        .completion_target(Duration::from_micros(10))
}

fn deadline_table(
    r: &gen2::planning::Request,
    training_misses: [usize; 2],
    holdout_misses: [usize; 2],
) -> Calibration {
    use gen2::planning::MemoryPeaks;
    use serde_json::json;
    let mut entries = Vec::new();
    for (scope, misses) in [(SCOPE, training_misses), (HOLDOUT, holdout_misses)] {
        for id in ["control", "fast", "early"] {
            let key = r.calibration_key(scope, id).unwrap().for_reply(32);
            let mut observations = Vec::new();
            for n in misses {
                for i in 0..30 {
                    let (first, total) = match id {
                        "control" if i < 6 => (10, 30),
                        "early" if i < 6 => (7, 15),
                        "fast" if i < n => (6, 10),
                        "fast" if i < 2 * n => (5, 11),
                        _ => (5, 10),
                    };
                    let reply = CostSample {
                        setup_us: 1,
                        queue_us: 1,
                        first_visible_us: first - 2,
                        remaining_decode_us: total - first - 1,
                        decode_intervals: 0,
                        validation_us: 1,
                        peak_bytes: 0,
                        energy_microjoules: Some(100),
                    };
                    observations.push(json!({"reply":reply, "peaks":MemoryPeaks::default()}));
                }
            }
            entries.push(json!({"key":key,"observations":observations}));
        }
    }
    let archive = json!({"version":3,"entries":entries});
    Calibration::import(&serde_json::to_vec(&archive).unwrap(), 6).unwrap()
}

#[test]
fn joint_deadlines_protect_the_static_winner() {
    use gen2::planning::ReplyQualificationOutcome::NoSuggestion;
    let folder = tempfile::tempdir().unwrap();
    let catalog = reply_catalog(&folder);
    let rt = Runtime::builder().catalog(catalog.clone()).build().unwrap();
    let table = deadline_table(&joint_request(&rt), [6, 0], [0, 0]);
    let pair = || joint_request(&rt).candidates([catalog[0].clone(), catalog[2].clone()]);
    let request = pair();
    let baseline = request.explain_detailed().unwrap();
    assert_eq!(baseline.plan.selected(), Some("control"));
    let explicit = pair()
        .calibrate_verified_replies(&table, SCOPE, "control", "fast", 32)
        .unwrap()
        .explain_detailed()
        .unwrap();
    assert_eq!(explicit.plan.selected(), Some("fast"));

    let review = request.review_verified_replies(&table, SCOPE, 32).unwrap();
    assert_eq!(review.suggested_challenger, None);
    let decision = request
        .plan_qualified_replies(&table, SCOPE, HOLDOUT.workload, 32)
        .unwrap()
        .explain_detailed();
    assert_eq!(decision.plan, baseline.plan);
    let gate = decision.reply_qualification.unwrap();
    assert_eq!(gate.outcome, NoSuggestion);
    assert!(gate.holdout.is_none());
}

#[test]
fn joint_deadlines_compare_same_turns_before_choosing_a_challenger() {
    use gen2::planning::{DeadlineHits, ReplyDeadlineWindow};
    use std::time::Duration;
    let folder = tempfile::tempdir().unwrap();
    let rt = Runtime::builder()
        .catalog(reply_catalog(&folder))
        .build()
        .unwrap();
    let r = joint_request(&rt);
    let table = deadline_table(&r, [6, 0], [0, 0]);
    let review = r.review_verified_replies(&table, SCOPE, 32).unwrap();
    assert_eq!(review.suggested_challenger.as_deref(), Some("early"));
    let fast = &review.comparisons[1];
    assert!(fast.review.applied);
    assert_eq!(fast.selected.as_deref(), Some("fast"));
    assert!(fast.deadline_regressed());
    let [older, newer]: [ReplyDeadlineWindow; 2] = fast.deadline_windows.unwrap();
    let hits = |h: DeadlineHits| (h.first_visible, h.completion, h.both);
    assert_eq!(hits(older.control), (24, 24, 24));
    assert_eq!(hits(older.challenger), (24, 24, 18));
    assert_eq!(newer.control, older.control);
    assert_eq!(hits(newer.challenger), (30, 30, 30));
    for missing in &review.comparisons[2..] {
        assert_eq!(missing.deadline_windows, None);
        assert!(!missing.deadline_regressed());
    }

    for (request, expected) in [
        (
            joint_request(&rt).first_visible_target(Duration::from_nanos(4999)),
            (0, 24, 0),
        ),
        (
            joint_request(&rt).completion_target(Duration::from_nanos(9999)),
            (24, 0, 0),
        ),
    ] {
        let rows = request
            .review_verified_replies(&table, SCOPE, 32)
            .unwrap()
            .comparisons;
        assert_eq!(
            hits(rows[1].deadline_windows.unwrap()[0].challenger),
            expected
        );
    }
}

#[test]
fn joint_deadlines_check_only_the_training_winner_on_holdout() {
    use gen2::planning::ReplyQualificationOutcome::{HoldoutRejected, Qualified};
    let folder = tempfile::tempdir().unwrap();
    let rt = Runtime::builder()
        .catalog(reply_catalog(&folder))
        .build()
        .unwrap();
    let r = joint_request(&rt);
    let plan = |misses| {
        let table = deadline_table(&r, [3, 3], misses);
        r.plan_qualified_replies(&table, SCOPE, HOLDOUT.workload, 32)
            .unwrap()
            .explain_detailed()
    };
    let equal = plan([3, 3]);
    assert_eq!(equal.plan.selected(), Some("fast"));
    assert_eq!(equal.reply_qualification.unwrap().outcome, Qualified);
    let rejected = plan([0, 6]);
    assert_eq!(rejected.plan, r.explain().unwrap());
    assert!(rejected.calibration_evidence.is_none());
    let gate = rejected.reply_qualification.as_ref().unwrap();
    assert_eq!(gate.outcome, HoldoutRejected);
    assert_eq!(gate.suggested_challenger.as_deref(), Some("fast"));
    let holdout = gate.holdout.as_ref().unwrap();
    assert!(holdout.review.applied);
    assert_eq!(holdout.selected.as_deref(), Some("fast"));
    assert!(holdout.deadline_regressed());
    let text = rejected.to_string();
    assert!(text.contains("First visible target  5µs"));
    assert!(text.contains("Completion target  10µs"));
    assert!(text.contains("Holdout  RankByReply, projected fast"));
    assert!(text.contains("fewer replies met both deadlines"));
    let json = serde_json::to_value(&rejected).unwrap();
    let windows = &json["reply_qualification"]["holdout"]["deadline_windows"];
    assert_eq!(windows[0]["challenger"]["both"], 30);
    assert_eq!(windows[1]["challenger"]["both"], 18);
    let serialized = json.to_string();
    for private in [
        SCOPE.device,
        SCOPE.workload,
        HOLDOUT.workload,
        folder.path().to_str().unwrap(),
        "\"environment\"",
        "\"variant\"",
        "\"workload\"",
    ] {
        assert!(!serialized.contains(private) && !text.contains(private));
    }
}

#[test]
#[ignore = "synthetic deadlines with a real Qwen3-0.6B-Q4_K_M control in PIO_TEST_MODEL"]
fn joint_deadlines_preserve_the_holdout_veto_in_the_native_load_trace() {
    use gen2::planning::ReplyQualificationOutcome::HoldoutRejected;

    let folder = tempfile::tempdir().unwrap();
    let mut catalog = reply_catalog(&folder);
    let digest = hex::decode("ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a")
        .unwrap()
        .try_into()
        .unwrap();
    catalog[2] = Candidate::verified_local(
        "control",
        std::env::var_os("PIO_TEST_MODEL").unwrap(),
        digest,
    )
    .unwrap()
    .quality(Task::Assistant, 95);
    let rt = Runtime::builder()
        .catalog(catalog)
        .execution_history(2)
        .build()
        .unwrap();
    let request = joint_request(&rt).gpu_layers(0);
    let table = deadline_table(&request, [3, 3], [0, 6]);
    let plan = request
        .plan_qualified_replies(&table, SCOPE, HOLDOUT.workload, 32)
        .unwrap();
    let preview = plan.explain_detailed();
    let gate = preview.reply_qualification.as_ref().unwrap();
    assert_eq!(gate.outcome, HoldoutRejected);
    assert!(gate.holdout.as_ref().unwrap().deadline_regressed());
    assert_eq!(preview.plan.selected(), Some("control"));
    let load = rt.load_plan_report(&plan);
    assert!(
        load.to_string()
            .contains("fewer replies met both deadlines")
    );
    let model = load.result.unwrap();
    let answer = model
        .turn(&mut gen2::Session::new())
        .user("Write one word.")
        .reasoning(gen2::model::ThinkingMode::Off)
        .max_tokens(32)
        .greedy()
        .run()
        .unwrap();
    assert!(!answer.text().is_empty());
    let id = answer.execution_report().unwrap().request_id;
    let analysis = rt.explain_analyze(id).unwrap();
    let trace = analysis.load.as_ref().unwrap();
    assert_eq!(trace.attempts[0].explanation, preview.plan);
    assert_eq!(trace.commits[0].reply_qualification.as_ref(), Some(gate));
    assert!(
        analysis
            .to_string()
            .contains("fewer replies met both deadlines")
    );
}

#[test]
fn single_target_reply_qualification_keeps_the_p95_winner() {
    use std::time::Duration;
    let folder = tempfile::tempdir().unwrap();
    let rt = Runtime::builder()
        .catalog(reply_catalog(&folder))
        .build()
        .unwrap();
    let table = deadline_table(&joint_request(&rt), [6, 0], [0, 6]);
    for request in [
        reply_request(&rt).first_visible_target(Duration::from_micros(5)),
        reply_request(&rt).completion_target(Duration::from_micros(10)),
    ] {
        let decision = request
            .plan_qualified_replies(&table, SCOPE, HOLDOUT.workload, 32)
            .unwrap()
            .explain_detailed();
        assert_eq!(decision.plan.selected(), Some("fast"));
        assert!(
            !serde_json::to_string(&decision)
                .unwrap()
                .contains("deadline_windows")
        );
        assert!(
            !decision
                .to_string()
                .contains("fewer replies met both deadlines")
        );
    }
}

#[test]
#[ignore = "requires the pinned Qwen3-0.6B-Q4_K_M in PIO_TEST_MODEL"]
fn withdrawn_context_records_the_actual_whole_reply_allocation() {
    use gen2::{
        model::ThinkingMode,
        planning::{
            GenerationContext::{Created, Reused},
            HostSignals, Thermal, TrialOutcome,
        },
    };
    use std::time::{Duration, Instant};
    let candidate = trial_model::candidate(std::env::var_os("PIO_TEST_MODEL").unwrap());
    let rt = Runtime::builder()
        .execution_history(2)
        .include_meta(false)
        .max_active_sessions(1)
        .reuse_one_shot_contexts(true)
        .catalog([candidate])
        .build()
        .unwrap();
    let model = trial_request(&rt).load().unwrap();
    let scope = CalibrationScope {
        workload: "independent short sentence, reasoning off, greedy",
        ..SCOPE
    };
    let mut table = Calibration::new(2);
    let mut trial = trial_request(&rt).calibration_trial(scope).unwrap();
    let base = trial.key();
    let input = "Repeat exactly this sentence and nothing else: The blue bicycle is parked beside the wooden gate.";
    let generation = trial
        .generate_reply(input)
        .unwrap()
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(32);
    assert!(generation.prepare_context().unwrap());
    let preview = generation.explain_for(gen2::planning::Delivery::Complete);
    assert_eq!(
        preview.schedule().prefill_policy,
        gen2::planning::PrefillPolicy::Responsive
    );
    let initial = preview.forecast(&table, base);
    assert_eq!(initial.expected_context, Some(Reused));
    for thermal in [Some(Thermal::Fair), None] {
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let mut signals = HostSignals::at(Instant::now());
            signals.thermal = thermal;
            if rt.update_host_signals(signals) {
                break;
            }
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
    }
    assert!(rt.execution_reports().is_empty());
    let result = generation.run().unwrap();
    assert_eq!(
        result.text().trim(),
        "The blue bicycle is parked beside the wooden gate."
    );
    let outcome = finish_trial(&mut trial, &mut table, true, Default::default());
    assert!(
        matches!(outcome, TrialOutcome::Recorded(Measurement::Success(cost)) if cost.decode_intervals == 0)
    );
    assert_eq!(
        trial.recorded_key(),
        Some(
            base.for_generation_delivery(Created, gen2::planning::Delivery::Complete)
                .for_reply(32)
        )
    );
    let id = result.execution_report().unwrap().request_id;
    let analysis = rt.explain_analyze(id).unwrap();
    assert_eq!(analysis.schedule.unwrap().expected_context, Some(Created));
    assert_eq!(analysis.generation_context(), Some(Created));
    let table = Calibration::import(&table.export().unwrap(), 2).unwrap();
    let next = model
        .generate(input)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(32);
    assert_eq!(
        next.explain_for(gen2::planning::Delivery::Complete)
            .forecast(&table, base),
        initial
    );
    assert_eq!(preview.forecast(&table, base), initial);
}
