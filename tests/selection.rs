#![cfg(feature = "backend-llamacpp")]
use gen2::{
    Runtime,
    planning::{Candidate, Reason, Task},
};
#[path = "../src/test_support/local_gguf.rs"]
mod fixtures;

#[test]
fn planner_denials_keep_the_memory_check_without_claiming_a_reservation() {
    use gen2::{
        Error, FailureKind,
        planning::{Degradation, DegradationPolicy, LoadStatus},
    };
    let directory = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(directory.path());
    let runtime = Runtime::builder()
        .catalog([Candidate::local("small", &path)])
        .resident_memory_budget_mb(0)
        .build()
        .unwrap();
    let before = runtime.stats();
    let policy = DegradationPolicy::new([Degradation::EvictIdle, Degradation::Cpu]);
    for request in [runtime.auto(), runtime.load_with(&path)] {
        let plan = request.explain().unwrap();
        let preview = plan.candidates[0].admission.as_ref().unwrap();
        let report = request.load_with_policy(&policy);
        assert_eq!(report.failure_code, Some("resource_limit"));
        assert_eq!(report.attempts.len(), 1);
        assert_eq!(report.attempts[0].status, LoadStatus::Denied);
        assert!(report.commits.is_empty());
        for error in [request.load().unwrap_err(), report.result.unwrap_err()] {
            assert_eq!(error.failure_kind(), FailureKind::ResourceLimit);
            assert_eq!(error.code(), Some("resource_limit"));
            let Error::Admission(refusal) = error else {
                panic!("{error}")
            };
            assert!(refusal.reasons().contains(&Reason::MemoryLimit));
            assert_eq!(refusal.preview(), Some(preview));
        }
    }
    let error = runtime.load(&path).unwrap_err();
    assert_eq!(error.failure_kind(), FailureKind::ResourceLimit);
    let Error::Admission(refusal) = error else {
        panic!("{error}")
    };
    assert!(refusal.reasons().contains(&Reason::MemoryLimit));
    assert_eq!(refusal.preview().unwrap().snapshot.quota_mb, 0);
    assert_eq!(runtime.stats(), before);
    assert!(runtime.models().is_empty());
}

#[test]
fn invalid_windows_are_request_errors_even_without_models() {
    let rt = Runtime::builder().build().unwrap();
    for request in [
        rt.auto().context(0),
        rt.auto().context_at_least(0),
        rt.auto().context(1024).context_at_least(2048),
        rt.auto().context_window(2048, u32::MAX, 1),
    ] {
        assert_eq!(
            request.load().unwrap_err().failure_kind(),
            gen2::FailureKind::InvalidRequest
        );
    }
    assert!(rt.models().is_empty());
}

#[test]
fn catalog_refusals_keep_every_reason_and_prioritize_the_actionable_failure() {
    use gen2::{Error, FailureKind, advanced::generation::Settings, planning::KvType};
    let directory = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(directory.path());
    let mut settings = Settings::default();
    settings.system.flash_attn = Some(false);
    let runtime = Runtime::builder()
        .settings(settings)
        .resident_memory_budget_mb(0)
        .build()
        .unwrap();
    let error = runtime.auto().load().unwrap_err();
    assert_eq!(error.failure_kind(), FailureKind::Unsupported);
    let Error::Admission(refusal) = error else {
        panic!("{error}")
    };
    assert!(refusal.reasons().is_empty());
    assert!(refusal.preview().is_none());

    let request = |invalid| {
        let mut catalog = vec![
            Candidate::local("a", &path).quality(Task::Assistant, 95),
            Candidate::local("b", &path).quality(Task::Assistant, 20),
        ];
        if invalid {
            catalog.push(Candidate::local("c", &path).kv_type(KvType::Q8));
        }
        runtime
            .auto()
            .candidates(catalog)
            .task(Task::Assistant)
            .min_quality(80)
    };
    for (invalid, kind) in [
        (false, FailureKind::Unsupported),
        (true, FailureKind::InvalidRequest),
    ] {
        let report = request(invalid).load_with_policy(&Default::default());
        assert_eq!(report.failure_code, Some(kind.as_str()));
        let error = report.result.unwrap_err();
        assert_eq!(error.failure_kind(), kind);
        let Error::Admission(refusal) = error else {
            panic!("{error}")
        };
        assert!(refusal.preview().is_none());
        assert!(refusal.reasons().contains(&Reason::BelowQualityFloor));
        assert!(refusal.reasons().contains(&Reason::MemoryLimit));
        assert_eq!(
            refusal
                .reasons()
                .contains(&Reason::Q8RequiresFlashAttention),
            invalid
        );
        assert_eq!(
            refusal.reasons().contains(&Reason::InvalidSettings),
            invalid
        );
    }
    assert!(runtime.models().is_empty());
}

#[test]
fn scheduling_advice_does_not_satisfy_hard_limits() {
    use gen2::model::RequestCapabilities as Caps;
    let dir = tempfile::tempdir().unwrap();
    let file = fixtures::hybrid_header(dir.path());
    let runtime = Runtime::builder()
        .resident_memory_budget_mb(4096)
        .shared_gpu_permit(true)
        .build()
        .unwrap();
    for explicit in [false, true] {
        let request = || {
            if explicit {
                runtime.load_with(&file)
            } else {
                runtime.auto().candidates([Candidate::local("test", &file)])
            }
        };
        let plan = request().require(Caps::ADAPTIVE_PREFILL).explain().unwrap();
        assert!(plan.selected().is_some(), "{plan:?}");
        for flags in [
            Caps::HARD_GPU_UTILIZATION_LIMIT,
            Caps::HARD_COMPLETION_DEADLINE,
            Caps::ADAPTIVE_PREFILL | Caps::EXACT_CONTEXT,
            Caps::ADAPTIVE_PREFILL | Caps::SPECULATION,
        ] {
            let candidate = request().require(flags);
            let plan = candidate.explain().unwrap();
            assert_eq!(plan.selected(), None);
            assert!(plan.candidates[0].reasons.contains(&Reason::Capability));
            assert!(candidate.plan().is_err());
        }
    }
    assert!(runtime.models().is_empty());
}

#[test]
fn reject_invalid_catalogs_before_runtime_construction() {
    let d = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(d.path());
    let candidate = Candidate::local("known", &path);
    for invalid in [
        vec![candidate.clone(), candidate.clone()],
        vec![Candidate::local("secret/path", &path)],
        vec![candidate.quality(Task::Assistant, 101)],
        (0..257)
            .map(|i| Candidate::local(i.to_string(), &path))
            .collect(),
    ] {
        let err = Runtime::builder().catalog(invalid).build().unwrap_err();
        assert!(matches!(err, gen2::Error::InvalidRequest(_)));
        assert!(!err.to_string().contains("secret/path"));
    }
}

#[test]
fn candidate_order_cannot_change_the_selected_configuration() {
    let d = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(d.path());
    let runtime = Runtime::builder()
        .resident_memory_budget_mb(4096)
        .build()
        .unwrap();
    let a = Candidate::local("first", &path).quality(Task::Assistant, 90);
    let b = Candidate::local("second", &path).quality(Task::Assistant, 75);
    let c = Candidate::local("other-task", &path).quality(Task::Extraction, 100);
    for catalog in [[a.clone(), b.clone(), c.clone()], [c, b, a]] {
        let request = runtime
            .auto()
            .candidates(catalog)
            .task(Task::Assistant)
            .min_quality(80);
        let decision = request.explain().unwrap();
        assert_eq!(decision.selected(), Some("first"));
        assert_eq!(
            serde_json::to_value(&decision).unwrap()["selected"],
            "first"
        );
        let reasons = |id: &str| {
            decision
                .candidates
                .iter()
                .find(|x| x.id == id)
                .unwrap()
                .reasons
                .clone()
        };
        assert!(reasons("second").contains(&Reason::BelowQualityFloor));
        assert!(reasons("other-task").contains(&Reason::MissingEvidence));
        assert!(runtime.models().is_empty());
        let plan = request.plan().unwrap();
        assert_eq!(plan.explanation(), &decision);
        let json = serde_json::to_string(&decision).unwrap();
        assert!(!json.contains("synthetic-hybrid"));
    }
}

#[test]
fn plans_do_not_transfer_or_reserve_capacity() {
    let d = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(d.path());
    let runtime = Runtime::builder()
        .resident_memory_budget_mb(2048)
        .max_active_sessions(1)
        .build()
        .unwrap();
    let plan = runtime
        .load_with(&path)
        .context(1024)
        .gpu_layers(0)
        .plan()
        .unwrap();
    assert!(matches!(
        Runtime::new().unwrap().load_plan(&plan),
        Err(gen2::Error::InvalidRequest(_))
    ));
    let _hold = runtime.reserve_working_memory(1000).unwrap();
    let error = runtime.load_plan(&plan).unwrap_err();
    assert_eq!(error.failure_kind(), gen2::FailureKind::ResourceLimit);
    assert!(matches!(error, gen2::Error::ResourceLimit { .. }));
    assert!(runtime.models().is_empty());
}

#[test]
fn stale_and_unqualified_variants_are_refused_without_loading() {
    let d = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(d.path());
    let runtime = Runtime::new().unwrap();
    let selection = runtime.load_with(&path).context(2048);
    let plan = selection.plan().unwrap();
    std::fs::write(&path, b"replaced file").unwrap();
    assert!(matches!(
        runtime.load_plan(&plan),
        Err(gen2::Error::InvalidRequest(_))
    ));
    assert!(runtime.models().is_empty());
    assert!(runtime.auto().offline().plan().is_err());
    assert!(
        runtime
            .load_with("hf:untrusted/never-download")
            .plan()
            .is_err()
    );
}

#[test]
#[ignore = "requires PIO_TEST_MODEL"]
fn planned_load_uses_the_selected_context_and_runs() {
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let runtime = Runtime::builder()
        .catalog([Candidate::local("smoke", &path)])
        .build()
        .unwrap();
    let plan = runtime.auto().offline().context(2048).plan().unwrap();
    let model = runtime.load_plan(&plan).unwrap();
    assert_eq!(model.memory_plan().unwrap().context_tokens, 2048);
    let output = model
        .generate("Hello")
        .greedy()
        .max_tokens(16)
        .run()
        .unwrap();
    assert!(output.usage().completion_tokens > 0);
}

#[test]
fn hard_constraints_precede_latency_and_cost_goals() {
    use gen2::planning::{Backend, Costs, Power, Speculation};
    use std::time::Duration;
    let dir = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(dir.path());
    let candidate = |id, quality, ms, energy| {
        Candidate::local(id, &path)
            .quality(Task::Assistant, quality)
            .costs(Costs {
                first_visible: Duration::from_millis(ms),
                per_token: Duration::from_millis(1),
                energy_microjoules: Some(energy),
            })
    };
    let runtime = Runtime::builder()
        .resident_memory_budget_mb(4096)
        .catalog([
            candidate("fast", 80, 200, 45),
            candidate("cheap", 80, 400, 15),
            candidate("strong", 98, 600, 35),
            candidate("unqualified", 72, 50, 1),
        ])
        .build()
        .unwrap();
    let req = || runtime.auto().task(Task::Assistant).min_quality(80);
    assert_eq!(req().explain().unwrap().selected(), Some("strong"));
    for target in [100, 300] {
        assert_eq!(
            req()
                .first_visible_target(Duration::from_millis(target))
                .explain()
                .unwrap()
                .selected(),
            Some("fast")
        );
    }
    assert_eq!(
        req()
            .first_visible_target(Duration::from_millis(450))
            .power(Power::Saving)
            .explain()
            .unwrap()
            .selected(),
        Some("cheap")
    );
    for rejected in [
        req().backend(Backend::Mlx),
        req().quantization("Q6_K"),
        req().context(2048).context_at_least(4096),
        req().memory_budget_mb(32),
        req().speculation(Speculation::DFlash2),
    ] {
        assert!(rejected.explain().unwrap().selected().is_none());
        assert!(rejected.plan().is_err());
    }
    assert!(runtime.models().is_empty());
}

#[test]
fn local_catalog_scope_and_exact_memory_limits_are_binding() {
    let d = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(d.path());
    let runtime = Runtime::builder()
        .resident_memory_budget_mb(4096)
        .build()
        .unwrap();
    let request = || runtime.load_with(&path).context(2048);
    let size = request().explain().unwrap().candidates[0]
        .admission
        .as_ref()
        .unwrap()
        .snapshot
        .memory
        .total_mb;
    assert!(request().memory_budget_mb(size).plan().is_ok());
    assert!(request().memory_budget_mb(size - 1).plan().is_err());
    let other = Runtime::builder()
        .resident_memory_budget_mb(size - 1)
        .build()
        .unwrap();
    assert!(
        other
            .load_with(&path)
            .context(2048)
            .memory_budget_mb(u64::MAX)
            .plan()
            .is_err()
    );
    let c = Candidate::local("good", &path);
    assert!(
        runtime
            .auto()
            .candidates([c.clone(), c.clone()])
            .explain()
            .is_err()
    );
    assert!(
        runtime
            .auto()
            .candidates([Candidate::local("a/private/path", &path)])
            .explain()
            .is_err()
    );
    std::fs::write(&path, b"substituted artifact").unwrap();
    assert!(
        runtime.auto().candidates([c]).explain().unwrap().candidates[0]
            .reasons
            .contains(&Reason::StaleEvidence)
    );
}

#[test]
#[ignore = "requires PIO_TEST_MODEL"]
fn concurrent_commits_share_one_charge_and_restore_the_same_handle() {
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let runtime = Runtime::builder()
        .resident_memory_budget_mb(2048)
        .max_active_sessions(1)
        .build()
        .unwrap();
    let plan = runtime
        .load_with(&path)
        .context(2048)
        .gpu_layers(0)
        .plan()
        .unwrap();
    let (first, second) = std::thread::scope(|scope| {
        let task = scope.spawn(|| plan.load().unwrap());
        (plan.load().unwrap(), task.join().unwrap())
    });
    assert_eq!(first.id(), second.id());
    assert_eq!(first.load_explanation(), Some(plan.explanation()));
    assert_eq!(second.load_explanation(), Some(plan.explanation()));
    let first_check = first.load_admission().unwrap();
    let second_check = second.load_admission().unwrap();
    assert_ne!(
        first_check.snapshot.already_resident,
        second_check.snapshot.already_resident
    );
    assert!(!plan.explanation().candidates[0].resident);
    let hit = plan.load().unwrap();
    assert!(hit.load_admission().unwrap().snapshot.already_resident);
    assert_eq!(hit.load_explanation(), Some(plan.explanation()));
    assert_eq!(runtime.models().len(), 1);
    assert_eq!(
        runtime.residency().resident_mb(),
        first.memory_plan().unwrap().total_mb
    );
    assert_eq!(first.info().offload.unwrap().layers, 0);
    runtime.evict(&first).unwrap();
    assert_eq!(runtime.residency().resident_mb(), 0);
    let hold = runtime.reserve_working_memory(1800).unwrap();
    assert!(matches!(
        plan.load(),
        Err(gen2::Error::ResourceLimit { .. })
    ));
    drop(hold);
    let restored = plan.load().unwrap();
    assert_eq!(restored.id(), first.id());
    assert!(!restored.load_admission().unwrap().snapshot.already_resident);
    assert!(
        hit.clone()
            .load_admission()
            .unwrap()
            .snapshot
            .already_resident
    );
    assert_eq!(restored.info().context_window, Some(2048));
    assert_eq!(restored.memory_plan().unwrap().context_tokens, 2048);
    assert_eq!(restored.info().offload.unwrap().layers, 0);
    assert!(
        restored
            .generate("A short greeting")
            .greedy()
            .max_tokens(8)
            .run()
            .unwrap()
            .usage()
            .completion_tokens
            > 0
    );
}

#[test]
#[ignore = "requires PIO_TEST_MODEL"]
fn a_streaming_model_is_not_an_eviction_victim() {
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let runtime = Runtime::builder()
        .resident_memory_budget_mb(2048)
        .max_active_sessions(1)
        .build()
        .unwrap();
    let model = runtime.load_with(path).context(2048).load().unwrap();
    let mut stream = model
        .generate("Count to 300.")
        .greedy()
        .max_tokens(128)
        .stream()
        .unwrap();
    assert!(runtime.evict(&model).is_err());
    assert!(runtime.reserve_working_memory(1800).is_err());
    assert!(runtime.residency().is_resident(model.id()));
    stream.canceller().cancel();
    for result in stream.by_ref() {
        result.unwrap();
    }
    runtime.evict(&model).unwrap();
    assert_eq!(runtime.residency().resident_mb(), 0);
}

#[test]
fn historical_draft_crossover_includes_setup_and_first_visible_costs() {
    use gen2::planning::Costs;
    use std::time::Duration;
    let dir = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(dir.path());
    let runtime = Runtime::new().unwrap();
    let ordinary = Candidate::local("ordinary", &path).costs(Costs {
        first_visible: Duration::from_millis(650),
        per_token: Duration::from_secs_f64(1.0 / 13.98),
        energy_microjoules: None,
    });
    let choice = |extra: u64, tokens| {
        runtime
            .auto()
            .candidates([
                ordinary.clone(),
                Candidate::local("draft", &path).costs(Costs {
                    first_visible: Duration::from_millis(977 + extra),
                    per_token: Duration::from_secs_f64(1.0 / 21.04),
                    energy_microjoules: None,
                }),
            ])
            .expected_output_tokens(tokens)
    };
    for (extra, n, id) in [
        (0, 14, "ordinary"),
        (0, 15, "draft"),
        (500, 35, "ordinary"),
        (500, 36, "draft"),
    ] {
        let plan = choice(extra, n).explain().unwrap();
        assert_eq!(plan.selected(), Some(id));
        assert!(
            plan.to_string()
                .contains(&format!("Expected output  {n} tokens"))
        );
        assert!(plan.to_string().contains("Expected completion"));
    }
    assert_eq!(
        choice(0, 100)
            .first_visible_target(Duration::from_millis(800))
            .explain()
            .unwrap()
            .selected(),
        Some("ordinary")
    );
}

#[test]
fn listing_tools_alone_does_not_qualify_a_template_for_native_tool_calls() {
    use gen2::model::RequestCapabilities as Caps;
    let runtime = Runtime::new().unwrap();
    for (template, accepted) in [
        ("{{ tools | tojson }}", false),
        (
            "{{ tools | tojson }} {{ message.tool_calls | tojson }}",
            true,
        ),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let path = fixtures::hybrid_with_template(dir.path(), Some(template));
        let info = gen2::advanced::fit::ModelInfo::read(&path).unwrap();
        assert!(info.supports_tools);
        let offered = runtime
            .load_with(&path)
            .require(Caps::TOOL_DECLARATIONS)
            .explain()
            .unwrap();
        assert!(offered.selected().is_some());
        let decision = runtime
            .load_with(&path)
            .require(Caps::NATIVE_TOOLS)
            .explain()
            .unwrap();
        assert_eq!(decision.selected().is_some(), accepted);
        assert_eq!(
            decision.candidates[0].reasons.contains(&Reason::Capability),
            !accepted
        );
    }
    assert!(runtime.models().is_empty());
}

#[test]
fn incompatible_requests_never_start_a_backend() {
    use gen2::model::RequestCapabilities as Caps;
    let dir = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(dir.path());
    let runtime = Runtime::new().unwrap();
    for required in [
        Caps::IMAGES,
        Caps::REQUEST_SCHEMA | Caps::SPECULATION,
        Caps::REQUIRED_TOOL,
        Caps::TOOL_DECLARATIONS,
        Caps::NATIVE_TOOLS,
        Caps::EXACT_CONTEXT | Caps::SNAPSHOT_RESTORE,
    ] {
        let decision = runtime
            .load_with(&path)
            .require(required)
            .explain()
            .unwrap();
        assert_eq!(decision.selected(), None);
        assert!(decision.candidates[0].reasons.contains(&Reason::Capability));
    }
    let allowed = runtime
        .load_with(&path)
        .require(Caps::REQUEST_SCHEMA)
        .plan()
        .unwrap();
    assert!(allowed.explanation().candidates[0].capabilities_pending);
    assert!(runtime.models().is_empty());
}

#[test]
fn explicit_context_must_validate_and_replacing_requirements_invalidates_the_preview() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(dir.path());
    let runtime = Runtime::builder()
        .catalog([Candidate::local("approved", &path)])
        .build()
        .unwrap();
    let invalid = runtime.auto().context(1).explain().unwrap();
    assert!(invalid.selected().is_none());
    let req = runtime.auto().context_at_least(4096).context(4096);
    let preview = req.explain().unwrap();
    assert_eq!(preview.selected(), Some("approved"));
    assert!(req.context(2048).plan().is_err());
}

#[test]
fn explain_names_the_deciding_factor_between_eligible_models() {
    use gen2::planning::Preference;
    let d = tempfile::tempdir().unwrap();
    let model = fixtures::hybrid_header(d.path());
    let runtime = Runtime::new().unwrap();
    let preview = runtime
        .auto()
        .task(Task::Assistant)
        .candidates([
            Candidate::local("b", &model).quality(Task::Assistant, 90),
            Candidate::local("a", &model).quality(Task::Assistant, 80),
            Candidate::local("c", &model).quality(Task::Assistant, 90),
        ])
        .explain()
        .unwrap();
    assert_eq!(preview.selected(), Some("b"));
    assert_eq!(
        preview.candidates[0].outranked_by,
        Some(Preference::Quality)
    );
    assert_eq!(preview.candidates[1].outranked_by, None);
    assert_eq!(
        preview.candidates[2].outranked_by,
        Some(Preference::StableId)
    );
    assert!(preview.candidates.iter().all(|c| c.reasons.is_empty()));
    assert!(preview.to_string().contains("Quality"));
}

#[test]
fn recovery_respects_exact_choices_and_an_expired_deadline() {
    use gen2::planning::{Degradation, DegradationPolicy};
    let d = tempfile::tempdir().unwrap();
    let model = fixtures::hybrid_header(d.path());
    let runtime = Runtime::new().unwrap();
    let request = runtime.load_with(&model).context(4096).memory_budget_mb(1);
    let policy = DegradationPolicy::new([Degradation::SmallerModel, Degradation::Cpu]);
    let report = request.load_with_policy(&policy);
    assert!(report.result.is_err());
    assert_eq!(report.attempts.len(), 1);
    assert!(runtime.models().is_empty());
    let policy = policy.start_before(std::time::Instant::now());
    let report = runtime.load_with(&model).load_with_policy(&policy);
    assert!(matches!(report.result, Err(gen2::Error::DeadlineExceeded)));
    assert!(report.attempts.is_empty());
    assert!(runtime.models().is_empty());
}

#[test]
#[ignore = "requires PIO_TEST_MODEL"]
fn impossible_working_memory_does_not_displace_idle_models() {
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let runtime = Runtime::builder()
        .max_active_sessions(1)
        .resident_memory_budget_mb(2048)
        .build()
        .unwrap();
    let model = runtime.load_with(&path).load().unwrap();
    let hold = runtime.reserve_working_memory(1).unwrap();
    assert!(matches!(
        runtime.reserve_working_memory(2048),
        Err(gen2::Error::ResourceLimit { .. })
    ));
    assert!(runtime.residency().is_resident(model.id()));
    assert_eq!(runtime.working_memory_reserved_mb(), 1);
    let preview = runtime.load_with(&path).explain().unwrap();
    assert!(preview.candidates[0].resident);
    assert_eq!(runtime.load_with(&path).load().unwrap().id(), model.id());
    drop(hold);
}

#[test]
#[ignore = "requires PIO_TEST_MODEL and a larger PIO_TEST_SECOND_MODEL"]
fn recovery_rechecks_a_cheaper_approved_model_once_before_output() {
    use gen2::planning::{Degradation, DegradationPolicy, LoadStatus};
    use std::sync::{Arc, atomic::AtomicBool};
    let runtime = Runtime::builder()
        .execution_history(2)
        .resident_memory_budget_mb(8192)
        .max_active_sessions(1)
        .build()
        .unwrap();
    let request = runtime
        .auto()
        .context(2048)
        .task(Task::Assistant)
        .min_quality(75)
        .candidates([
            Candidate::local("large", std::env::var_os("PIO_TEST_SECOND_MODEL").unwrap())
                .quality(Task::Assistant, 90),
            Candidate::local("small", std::env::var_os("PIO_TEST_MODEL").unwrap())
                .quality(Task::Assistant, 80),
        ]);
    let preview = request.explain().unwrap();
    assert_eq!(preview.selected(), Some("large"));
    let large = preview.candidates[0]
        .admission
        .as_ref()
        .unwrap()
        .snapshot
        .memory
        .total_mb;
    let _hold = runtime.reserve_working_memory(8192 - large + 1).unwrap();
    let policy = DegradationPolicy::new([Degradation::SmallerModel]);
    let cancelled = policy.clone().cancel_when(Arc::new(AtomicBool::new(true)));
    assert!(matches!(
        request.load_with_policy(&cancelled).result,
        Err(gen2::Error::LoadCancelled)
    ));
    assert!(matches!(
        request.load(),
        Err(gen2::Error::ResourceLimit { .. })
    ));
    let report = request.load_with_policy(&policy);
    let model = report.result.unwrap();
    assert_eq!(report.attempts.len(), 2);
    assert_eq!(report.attempts[0].status, LoadStatus::Denied);
    assert_eq!(report.attempts[1].status, LoadStatus::Loaded);
    assert_eq!(report.attempts[1].explanation.selected(), Some("small"));
    assert_eq!(report.attempts[1].action, Some(Degradation::SmallerModel));
    assert_eq!(model.memory_plan().unwrap().context_tokens, 2048);
    assert_eq!(runtime.models().len(), 1);
    assert_eq!(request.explain().unwrap(), preview);
    let response = model.generate("private input").max_tokens(1).run().unwrap();
    let id = response.execution_report().unwrap().request_id;
    let analysis = runtime.explain_analyze(id).unwrap();
    let load = analysis.load.as_ref().unwrap();
    assert_eq!(load.attempts, report.attempts);
    assert_eq!(load.attempts[0].explanation, preview);
    let [primary, retry] = load.commits.as_slice() else {
        panic!("expected two admission checks")
    };
    assert_eq!((primary.attempt, retry.attempt), (1, 2));
    assert_eq!(
        primary.admission.snapshot.committed_mb,
        Some(8192 - large + 1)
    );
    assert_eq!(
        primary.admission.decision,
        gen2::planning::Decision::Refused {
            reasons: vec![Reason::MemoryLimit]
        }
    );
    assert_eq!(retry.admission.decision, gen2::planning::Decision::Eligible);
    assert!(analysis.to_string().contains("MemoryLimit"));
    assert!(analysis.to_string().contains("SmallerModel"));
}

#[test]
fn opt_in_calibration_requires_exact_workload_and_two_reliable_windows() {
    use gen2::planning::{Calibration, CalibrationKey, CostSample, Measurement, Recommendation};
    let d = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(d.path());
    let runtime = Runtime::new().unwrap();
    let key = |variant| CalibrationKey {
        environment: [1; 32],
        workload: [2; 32],
        variant: [variant; 32],
        context_tokens: 2048,
        output_tokens: 8,
        warm: false,
        power_saving: false,
    };
    let mut table = Calibration::new(2);
    let preview = |table: &Calibration, n| {
        runtime
            .auto()
            .candidates([
                Candidate::local("a", &path).quality(Task::Assistant, 95),
                Candidate::local("b", &path).quality(Task::Assistant, 95),
            ])
            .task(Task::Assistant)
            .min_quality(80)
            .context(2048)
            .expected_output_tokens(n)
            .calibrate_pair(table, ("a", key(3)), ("b", key(4)))
            .explain()
            .unwrap()
    };
    assert_eq!(preview(&table, 8).selected(), Some("a"));
    for _ in 0..60 {
        for (id, us) in [(3, 10000), (4, 8000)] {
            table
                .record(
                    key(id),
                    Measurement::Success(CostSample {
                        setup_us: 0,
                        queue_us: 0,
                        first_visible_us: us,
                        remaining_decode_us: us * 7,
                        decode_intervals: 7,
                        validation_us: 0,
                        peak_bytes: 256,
                        energy_microjoules: Some(100),
                    }),
                )
                .unwrap();
        }
    }
    let measured = preview(&table, 8);
    assert_eq!(measured.selected(), Some("b"));
    let evidence = measured.calibration.unwrap();
    assert_eq!(evidence.recommendation, Recommendation::Candidate);
    assert_eq!(evidence.challenger.unwrap().successes, 60);
    assert!(evidence.applied);
    let different = preview(&table, 16);
    assert_eq!(different.selected(), Some("a"));
    assert_eq!(
        different.calibration.unwrap().recommendation,
        Recommendation::Incompatible
    );
    table.record(key(4), Measurement::Failed).unwrap();
    assert_eq!(preview(&table, 8).selected(), Some("a"));
}

#[test]
fn approved_hub_variant_needs_exact_cached_bytes_before_it_can_be_planned() {
    use gen2::hf::HfModel;
    use sha2::{Digest, Sha256};
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("models--example--text/snapshots/version");
    let hub = HfModel::new("example/text")
        .file("synthetic-hybrid.gguf")
        .cache_dir(dir.path());
    assert!(Candidate::verified_hub("text", &hub, [0; 32]).is_err());
    std::fs::create_dir_all(&root).unwrap();
    let path = fixtures::hybrid_header(&root);
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(4096)
        .unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let pin: [u8; 32] = Sha256::digest(&bytes).into();
    assert!(Candidate::verified_local("text", &path, [0; 32]).is_err());
    let candidate = Candidate::verified_hub("text", &hub, pin).unwrap();
    let runtime = Runtime::builder().catalog([candidate]).build().unwrap();
    let request = runtime.auto().context(2048);
    let preview = request.explain().unwrap();
    assert_eq!(preview.selected(), Some("text"));
    assert_eq!(
        preview.candidates[0].verified_sha256,
        Some(hex::encode(pin))
    );
    std::fs::write(&path, [1; 4096]).unwrap();
    assert!(request.load().is_err());
    assert!(runtime.models().is_empty());
    assert!(Candidate::verified_hub("text", &hub, pin).is_err());
    assert!(HfModel::from_zoo("unknown", u32::MAX).is_none());
    assert!(HfModel::from_zoo("gemma-4", 0).is_none());
    let reference = HfModel::from_zoo("gemma-4", 8192);
    if !cfg!(feature = "backend-mlx") {
        assert!(reference.unwrap().reference().ends_with(".gguf"));
    }
}

#[test]
fn context_recovery_requires_a_complete_bounded_reservation() {
    use gen2::planning::{Degradation, DegradationPolicy};
    let d = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(d.path());
    let runtime = Runtime::builder()
        .resident_memory_budget_mb(8192)
        .max_active_sessions(1)
        .build()
        .unwrap();
    let request = || runtime.load_with(&path).gpu_layers(0);
    for (input, output) in [(0, 512), (4096, 0), (3900, 200), (u32::MAX, 1)] {
        let req = request().context_window(4096, input, output);
        let plan = req.explain().unwrap();
        assert_eq!(
            req.load().unwrap_err().failure_kind(),
            gen2::FailureKind::InvalidRequest
        );
        assert_eq!(plan.selected(), None);
        assert!(plan.candidates[0].reasons.contains(&Reason::Context));
    }
    let cost = |size| {
        request().context(size).explain().unwrap().candidates[0]
            .admission
            .as_ref()
            .unwrap()
            .snapshot
            .memory
            .total_mb
    };
    let small = cost(2048);
    assert!(cost(32768) > small);
    let policy = DegradationPolicy::new([Degradation::ReduceContext]);
    let bounded = || {
        request()
            .context_window(32768, 1536, 512)
            .memory_budget_mb(small)
    };
    assert!(bounded().plan().is_err());
    let target = std::time::Duration::from_millis(75);
    let alternative = bounded()
        .completion_target(target)
        .recovery_plan(&policy)
        .unwrap()
        .unwrap();
    let detail = alternative.explain_detailed();
    assert!(detail.plan.pinned);
    assert_eq!(detail.completion.unwrap().target, target);
    assert_eq!(alternative.explanation().requirements.context, Some(2048));
    assert!(
        bounded()
            .context(32768)
            .recovery_plan(&policy)
            .unwrap()
            .is_none()
    );
    assert!(
        bounded()
            .context_at_least(32768)
            .recovery_plan(&policy)
            .unwrap()
            .is_none()
    );
    assert!(
        bounded()
            .recovery_plan(&Default::default())
            .unwrap()
            .is_none()
    );
    assert!(runtime.models().is_empty());
}

#[test]
#[ignore = "requires PIO_TEST_MODEL"]
fn context_recovery_loads_only_the_authorized_window_on_a_real_model() {
    use gen2::planning::{Degradation, DegradationPolicy, LoadStatus};
    let runtime = Runtime::builder()
        .execution_history(1)
        .resident_memory_budget_mb(8192)
        .max_active_sessions(1)
        .build()
        .unwrap();
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let request = || runtime.load_with(&path).gpu_layers(0);
    let small = request().context(2048).explain().unwrap().candidates[0]
        .admission
        .as_ref()
        .unwrap()
        .snapshot
        .memory
        .total_mb;
    let bounded = request()
        .context_window(16384, 1536, 512)
        .memory_budget_mb(small);
    assert!(bounded.load().is_err());
    let report = bounded.load_with_policy(&DegradationPolicy::new([Degradation::ReduceContext]));
    let model = report.result.unwrap();
    assert_eq!(report.attempts.len(), 2);
    assert_eq!(report.attempts[0].status, LoadStatus::Denied);
    assert_eq!(report.attempts[1].action, Some(Degradation::ReduceContext));
    assert_eq!(report.attempts[1].status, LoadStatus::Loaded);
    assert_eq!(model.memory_plan().unwrap().context_tokens, 2048);
    assert_eq!(runtime.models().len(), 1);
    let response = model
        .generate("Name a river in Egypt.")
        .max_tokens(32)
        .run()
        .unwrap();
    assert!(!response.text().is_empty());
    let analysis = runtime
        .explain_analyze(response.execution_report().unwrap().request_id)
        .unwrap();
    let load = analysis.load.unwrap();
    assert_eq!(load.attempts, report.attempts);
    assert!(load.attempts[1].explanation.pinned);
    let [commit] = load.commits.as_slice() else {
        panic!("only the reduced window gets a commit")
    };
    assert_eq!(commit.attempt, 2);
    assert_eq!(commit.admission.snapshot.memory.context_tokens, 2048);
}

#[test]
#[ignore = "measures fresh requests against a resident catalog"]
fn warm_catalog_latency() {
    use std::time::Instant;
    let trials: usize = std::env::var("GEN2_PLANNER_TRIALS")
        .map(|n| n.parse().unwrap())
        .unwrap_or(200);
    assert!(trials > 0);
    let directory = tempfile::tempdir().unwrap();
    let real = std::env::var_os("PIO_TEST_MODEL");
    for size in [32, 128] {
        let catalog = (0..size).map(|index| {
            let path = match &real {
                Some(path) => std::path::PathBuf::from(path),
                None => {
                    let parent = directory.path().join(format!("{size}-{index}"));
                    std::fs::create_dir(&parent).unwrap();
                    fixtures::hybrid_header(&parent)
                }
            };
            Candidate::local(format!("id-{index:03}"), path)
                .quality(Task::Assistant, (index % 100) as u8)
        });
        let runtime = Runtime::builder()
            .catalog(catalog)
            .resident_memory_budget_mb(4096)
            .build()
            .unwrap();
        let measure = || {
            let start = Instant::now();
            let plan = runtime
                .auto()
                .task(Task::Assistant)
                .min_quality(15)
                .context(2048)
                .plan()
                .unwrap();
            let ns = start.elapsed().as_nanos();
            assert_eq!(plan.explanation().candidates.len(), size);
            assert_eq!(
                plan.explanation().selected(),
                Some(if size == 32 { "id-031" } else { "id-099" })
            );
            ns
        };
        let first = measure();
        let mut samples = (0..trials).map(|_| measure()).collect::<Vec<_>>();
        samples.sort_unstable();
        println!(
            "catalog={size} real={} trials={trials} first_ns={first} median_ns={} p95_ns={}",
            real.is_some(),
            samples[(trials - 1) / 2],
            samples[(trials * 95).div_ceil(100) - 1]
        );
        assert!(runtime.models().is_empty());
    }
}

#[test]
fn resident_catalog_rechecks_the_budget_and_rejects_replaced_files() {
    let d = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(d.path());
    let candidate = Candidate::local("approved", &path);
    let runtime = Runtime::builder()
        .resident_memory_budget_mb(4096)
        .catalog([candidate])
        .build()
        .unwrap();
    let request = || runtime.auto().context(2048);
    let initial = request().plan().unwrap();
    assert!(request().memory_budget_mb(1).plan().is_err());
    assert_eq!(
        request().plan().unwrap().explanation().selected(),
        Some("approved")
    );
    std::fs::write(path, b"new file").unwrap();
    let decision = request().explain().unwrap();
    assert_eq!(decision.selected(), None);
    assert!(
        decision.candidates[0]
            .reasons
            .contains(&Reason::StaleEvidence)
    );
    assert!(runtime.load_plan(&initial).is_err());
    assert!(runtime.models().is_empty());
}

#[test]
fn a_matching_size_and_modified_time_cannot_reuse_a_replaced_header() {
    let d = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(d.path());
    let approved = std::fs::metadata(&path).unwrap();
    let runtime = Runtime::builder()
        .resident_memory_budget_mb(4096)
        .catalog([Candidate::local("approved", &path)])
        .build()
        .unwrap();
    assert!(runtime.auto().plan().is_ok());
    std::fs::rename(&path, d.path().join("old.gguf")).unwrap();
    let replacement = std::fs::File::create(&path).unwrap();
    replacement.set_len(approved.len()).unwrap();
    replacement
        .set_modified(approved.modified().unwrap())
        .unwrap();
    drop(replacement);
    let decision = runtime.auto().explain().unwrap();
    assert_eq!(decision.selected(), None);
    assert!(
        decision.candidates[0]
            .reasons
            .iter()
            .any(|r| matches!(r, Reason::StaleEvidence | Reason::InvalidArtifact))
    );
}

mod measured_memory {
    use super::*;
    use gen2::planning::{
        Calibration, CalibrationKey, CostSample, Measurement, MemoryPeaks, Recommendation,
    };

    fn profile(variant: u8) -> CalibrationKey {
        CalibrationKey {
            environment: [1; 32],
            workload: [2; 32],
            variant: [variant; 32],
            context_tokens: 2048,
            output_tokens: 8,
            warm: false,
            power_saving: false,
        }
    }

    fn sample(us: u64) -> CostSample {
        CostSample {
            setup_us: 0,
            queue_us: 0,
            first_visible_us: us,
            remaining_decode_us: us * 7,
            decode_intervals: 7,
            validation_us: 0,
            peak_bytes: u64::MAX,
            energy_microjoules: Some(100),
        }
    }

    fn trials(peaks: MemoryPeaks) -> Calibration {
        let mut table = Calibration::new(2);
        for i in 0..60 {
            table
                .record(profile(1), Measurement::Success(sample(1000)))
                .unwrap();
            if i == 0 {
                table
                    .record_with_memory(profile(2), sample(800), peaks)
                    .unwrap();
            } else {
                table
                    .record(profile(2), Measurement::Success(sample(800)))
                    .unwrap();
            }
        }
        table
    }

    #[test]
    fn calibrated_promotion_obeys_independent_managed_and_process_peaks() {
        let dir = tempfile::tempdir().unwrap();
        let path = fixtures::hybrid_header(dir.path());
        let runtime = Runtime::builder()
            .resident_memory_budget_mb(4096)
            .build()
            .unwrap();
        let request = || {
            runtime
                .auto()
                .candidates([
                    Candidate::local("a", &path).quality(Task::Assistant, 95),
                    Candidate::local("b", &path).quality(Task::Assistant, 95),
                ])
                .task(Task::Assistant)
                .min_quality(80)
                .context(2048)
                .expected_output_tokens(8)
        };
        let initial = request().explain().unwrap();
        let snapshot = &initial.candidates[0].admission.as_ref().unwrap().snapshot;
        let budget = snapshot.memory.total_mb;
        let mib = 1024 * 1024;
        let process = snapshot.process_limit_mb * mib;
        for (managed_bytes, process_bytes, allowed) in [
            (Some(budget * mib), Some(process - 1), true),
            (Some(budget * mib + 1), None, false),
            (None, Some(process), false),
            (Some(u64::MAX), Some(u64::MAX), false),
        ] {
            let peaks = MemoryPeaks {
                managed_bytes,
                process_bytes,
            };
            let mut table = trials(peaks);
            assert_eq!(
                table.compare(profile(1), profile(2)),
                Recommendation::Candidate
            );
            let request = request().memory_budget_mb(budget).calibrate_pair(
                &table,
                ("a", profile(1)),
                ("b", profile(2)),
            );
            table.reset();
            let plan = request.explain().unwrap();
            let review = plan.calibration.as_ref().unwrap();
            assert_eq!(plan.selected(), Some(if allowed { "b" } else { "a" }));
            assert_eq!(review.applied, allowed);
            if !allowed {
                assert_eq!(plan.candidates[1].reasons, [Reason::MeasuredMemoryLimit]);
                assert_eq!(
                    review.recommendation,
                    Recommendation::MemoryLimit {
                        control: None,
                        challenger: Some(peaks),
                        managed_limit_mb: budget,
                        process_limit_mb: snapshot.process_limit_mb,
                    }
                );
                assert!(plan.to_string().contains("MemoryLimit"));
                assert!(
                    serde_json::to_string(&plan)
                        .unwrap()
                        .contains("managed_limit_mb")
                );
            }
            assert_eq!(request.plan().unwrap().explanation(), &plan);
            assert!(runtime.models().is_empty());
        }
    }

    #[test]
    fn matched_memory_limits_can_exclude_either_or_both_variants() {
        let dir = tempfile::tempdir().unwrap();
        let path = fixtures::hybrid_header(dir.path());
        let runtime = Runtime::builder()
            .resident_memory_budget_mb(4096)
            .build()
            .unwrap();
        let mut table = Calibration::new(2);
        let over = MemoryPeaks {
            managed_bytes: Some(u64::MAX),
            process_bytes: None,
        };
        for (id, expected) in [(1, Some("b")), (2, None)] {
            table
                .record_with_memory(profile(id), sample(800), over)
                .unwrap();
            let request = || {
                runtime
                    .auto()
                    .candidates(
                        ["a", "b"]
                            .map(|id| Candidate::local(id, &path).quality(Task::Assistant, 95)),
                    )
                    .task(Task::Assistant)
                    .min_quality(80)
                    .context(2048)
            };
            let evaluate = |length| {
                request()
                    .expected_output_tokens(length)
                    .calibrate_pair(&table, ("a", profile(1)), ("b", profile(2)))
                    .explain()
                    .unwrap()
            };
            let plan = evaluate(8);
            assert_eq!(plan.selected(), expected);
            assert_eq!(plan.candidates[0].reasons, [Reason::MeasuredMemoryLimit]);
            assert_eq!(evaluate(9).selected(), Some("a"));
        }
    }

    #[test]
    #[ignore = "requires PIO_TEST_MODEL and a larger PIO_TEST_SECOND_MODEL"]
    fn measured_peak_veto_survives_a_late_smaller_model_retry() {
        use gen2::planning::{Costs, Degradation, DegradationPolicy, LoadStatus};
        use std::time::Duration;
        let runtime = Runtime::builder()
            .max_active_sessions(1)
            .resident_memory_budget_mb(8192)
            .build()
            .unwrap();
        let request = |table: &Calibration| {
            runtime
                .auto()
                .candidates([
                    Candidate::local("large", std::env::var_os("PIO_TEST_SECOND_MODEL").unwrap())
                        .quality(Task::Assistant, 90)
                        .costs(Costs {
                            first_visible: Duration::from_millis(1),
                            per_token: Duration::from_millis(1),
                            energy_microjoules: None,
                        }),
                    Candidate::local("small", std::env::var_os("PIO_TEST_MODEL").unwrap())
                        .quality(Task::Assistant, 90),
                ])
                .task(Task::Assistant)
                .min_quality(80)
                .context(2048)
                .expected_output_tokens(8)
                .calibrate_pair(table, ("large", profile(1)), ("small", profile(2)))
        };
        let mut table = trials(MemoryPeaks {
            managed_bytes: Some(8192 * 1024 * 1024 + 1),
            process_bytes: None,
        });
        let blocked = request(&table);
        let plan = blocked.explain().unwrap();
        assert_eq!(plan.selected(), Some("large"));
        assert!(matches!(
            plan.calibration.unwrap().recommendation,
            Recommendation::MemoryLimit { .. }
        ));
        let large = plan.candidates[0]
            .admission
            .as_ref()
            .unwrap()
            .snapshot
            .memory
            .total_mb;
        let hold = runtime.reserve_working_memory(8192 - large + 1).unwrap();
        let rechecked = request(&table).explain().unwrap();
        assert_eq!(rechecked.selected(), None);
        assert!(matches!(
            blocked.generate("Say hello."),
            Err(gen2::Error::Admission(refusal))
                if refusal.reasons().contains(&Reason::MeasuredMemoryLimit)
        ));
        assert_eq!(
            rechecked.candidates[1].reasons,
            [Reason::MeasuredMemoryLimit]
        );
        let policy = DegradationPolicy::new([Degradation::SmallerModel]);
        let report = blocked.load_with_policy(&policy);
        assert_eq!(report.attempts.len(), 1);
        assert_eq!(report.attempts[0].status, LoadStatus::Denied);
        assert!(matches!(
            report.result,
            Err(gen2::Error::ResourceLimit { .. })
        ));
        assert!(runtime.models().is_empty());
        drop(hold);
        table
            .record(profile(2), Measurement::Success(sample(800)))
            .unwrap();
        let fresh = request(&table);
        assert_eq!(fresh.explain().unwrap().selected(), Some("small"));
        assert_eq!(blocked.explain().unwrap().selected(), Some("large"));
        let loaded = fresh.load().unwrap();
        let answer = loaded
            .generate("Say hello.")
            .greedy()
            .max_tokens(16)
            .run()
            .unwrap();
        assert!(!answer.text().is_empty());
        assert_eq!(runtime.models().len(), 1);
        assert_eq!(runtime.working_memory_reserved_mb(), 0);
    }
}

#[test]
#[ignore = "requires PIO_TEST_MODEL"]
fn analysis_follows_the_load_handle_across_resident_hits_and_eviction() {
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let runtime = Runtime::builder().execution_history(2).build().unwrap();
    let plan = |id| {
        runtime
            .auto()
            .candidates([Candidate::local(id, &path)])
            .context(2048)
            .plan()
            .unwrap()
    };
    let a = plan("first").load().unwrap();
    let b = runtime.load_plan(&plan("second")).unwrap();
    assert_eq!(a.id(), b.id());
    let analyze = |model: &gen2::Model| {
        let response = model.generate("private input").max_tokens(1).run().unwrap();
        let report = response.execution_report().unwrap();
        let analysis = runtime.explain_analyze(report.request_id).unwrap();
        assert_eq!(&analysis.report, report);
        assert_eq!(analysis.version, 1);
        let json = serde_json::to_string(&analysis).unwrap();
        assert!(!json.contains("private input") && !json.contains(path.to_str().unwrap()));
        analysis
    };
    let first = analyze(&a);
    let second = analyze(&b);
    let again = analyze(&a.clone());
    let load = first.load.as_ref().unwrap();
    assert_eq!(load.attempts[0].explanation.selected(), Some("first"));
    let other = second.load.unwrap();
    assert_eq!(other.attempts[0].explanation.selected(), Some("second"));
    assert_ne!(load.id, other.id);
    assert!(!load.commits[0].admission.snapshot.already_resident);
    assert!(other.commits[0].admission.snapshot.already_resident);
    assert_eq!(first.load, again.load);
    assert!(runtime.explain_analyze(first.report.request_id).is_none());
    assert!(first.to_string().contains("Selected  first"));
}

#[test]
fn unknown_comparison_ids_do_not_enter_diagnostics() {
    use gen2::planning::{Calibration, CalibrationKey, Recommendation};
    let dir = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(dir.path());
    let runtime = Runtime::new().unwrap();
    let key = CalibrationKey {
        environment: [1; 32],
        workload: [2; 32],
        variant: [3; 32],
        context_tokens: 2048,
        output_tokens: 8,
        warm: false,
        power_saving: false,
    };
    let comparison = runtime
        .auto()
        .candidates([Candidate::local("known", path)])
        .task(Task::Assistant)
        .context(2048)
        .expected_output_tokens(8)
        .calibrate_pair(
            &Calibration::new(1),
            ("known", key),
            (
                "/private/secret/model.gguf",
                CalibrationKey {
                    variant: [4; 32],
                    ..key
                },
            ),
        )
        .explain()
        .unwrap();
    assert_eq!(comparison.selected(), Some("known"));
    assert_eq!(
        comparison.calibration.as_ref().unwrap().recommendation,
        Recommendation::Incompatible
    );
    assert!(
        !serde_json::to_string(&comparison)
            .unwrap()
            .contains("secret")
    );
}

fn recovery_runtime(decode: u32, prefill: u32) -> Runtime {
    let mut settings = gen2::advanced::generation::Settings::default();
    settings.system.threads = Some(decode);
    settings.system.threads_batch = Some(prefill);
    Runtime::builder()
        .settings(settings)
        .max_active_sessions(1)
        .execution_history(3)
        .resident_memory_budget_mb(8192)
        .build()
        .unwrap()
}

fn tree_reply(model: &gen2::Model) -> gen2::Response {
    model
        .generate("Give one example of a tree.")
        .greedy()
        .reasoning(gen2::model::ThinkingMode::Off)
        .max_tokens(8)
        .run()
        .unwrap()
}

#[test]
#[ignore = "measures greedy CPU repeatability on the pinned Qwen3 0.6B"]
fn measure_cpu_replies_before_and_after_reloading() {
    use sha2::{Digest, Sha256};
    use std::time::Instant;
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let pins: serde_json::Value =
        serde_json::from_str(include_str!("../benches/fixtures/embedded/models.json")).unwrap();
    let digest = hex::decode(pins["qwen3-0.6b"]["sha256"].as_str().unwrap())
        .unwrap()
        .try_into()
        .unwrap();
    let candidate = Candidate::verified_local("qwen", &path, digest)
        .unwrap()
        .gpu_layers(0);
    let mut reference = None;
    for (decode, prefill) in [(4, 1), (1, 4), (1, 1), (4, 4)] {
        let rt = recovery_runtime(decode, prefill);
        let model = rt
            .auto()
            .candidates([candidate.clone()])
            .context(2048)
            .load()
            .unwrap();
        for index in 0..24 {
            if index == 12 {
                rt.evict(&model).unwrap();
                assert!(!rt.residency().is_resident(model.id()));
            }
            let start = Instant::now();
            let answer = tree_reply(&model);
            let micros = start.elapsed().as_micros();
            assert!(!answer.text().is_empty());
            let result = serde_json::json!({
                "sha256": hex::encode(Sha256::digest(answer.text().as_bytes())),
                "finish": format!("{:?}", answer.finish_reason()),
            });
            println!(
                "CPU_REPEAT {}",
                serde_json::json!({
                    "decode": decode, "prefill": prefill, "index": index,
                    "elapsed_us": micros, "result": result,
                })
            );
            if prefill == 1 || option_env!("GEN2_ARM_BATCH_PARITY") == Some("1") {
                assert_eq!(&result, reference.get_or_insert_with(|| result.clone()));
            }
        }
    }
}

#[test]
#[ignore = "requires PIO_TEST_MODEL"]
fn idle_recovery_preserves_exact_context_and_tracks_releases_across_a_race() {
    use gen2::planning::{Decision, Degradation, DegradationPolicy, LoadStatus};
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let rt = recovery_runtime(
        4,
        if option_env!("GEN2_ARM_BATCH_PARITY").is_some() {
            4
        } else {
            1
        },
    );
    let request = |ctx| rt.load_with(&path).gpu_layers(0).context(ctx);
    let cap = request(4096).explain().unwrap().candidates[0]
        .admission
        .as_ref()
        .unwrap()
        .snapshot
        .memory
        .total_mb;
    let late = request(4096).memory_budget_mb(cap);
    let preview = late.explain().unwrap();
    assert!(preview.selected().is_some());
    let first = request(2048).load().unwrap();
    let charge = first.memory_plan().unwrap().total_mb;
    let original = tree_reply(&first);
    assert!(!original.text().is_empty());
    let policy = DegradationPolicy::new([Degradation::EvictIdle]);
    let denied = request(4096).memory_budget_mb(cap);
    let plan = denied.recovery_plan(&policy).unwrap().unwrap();
    assert!(plan.explanation().to_string().contains("Would release"));
    assert!(denied.load().is_err());
    assert!(late.load().is_err());
    assert_eq!(rt.stats().evictions, 0);
    assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(charge));
    let report = late.load_with_policy(&policy);
    let model = report.result.unwrap();
    assert_eq!(model.memory_plan().unwrap().context_tokens, 4096);
    assert_eq!(report.attempts.len(), 2);
    assert_eq!(report.attempts[0].status, LoadStatus::Denied);
    assert_eq!(report.attempts[1].action, Some(Degradation::EvictIdle));
    assert_eq!(report.attempts[1].status, LoadStatus::Loaded);
    let released = &report.attempts[1].released;
    assert_eq!(released.len(), 1);
    assert_eq!(released[0].model_id, first.id());
    assert_eq!(released[0].charge_mb, charge);
    assert_eq!(
        released,
        &report.attempts[1].explanation.candidates[0].idle_releases
    );
    assert_eq!(late.explain().unwrap(), preview);
    assert_eq!(rt.stats().evictions, 1);
    assert!(!rt.residency().is_resident(first.id()));
    assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(cap));
    let reply = tree_reply(&model);
    let analysis = rt
        .explain_analyze(reply.execution_report().unwrap().request_id)
        .unwrap();
    assert!(analysis.to_string().contains("Released model-"));
    assert!(
        !serde_json::to_string(&analysis)
            .unwrap()
            .contains(path.to_str().unwrap())
    );
    let trace = analysis.load.unwrap();
    assert_eq!(trace.id, report.id);
    assert_eq!(trace.commits, report.commits);
    assert!(report.failure_code.is_none());
    assert_eq!(trace.attempts, report.attempts);
    assert_eq!(trace.commits.len(), 2);
    assert_eq!(
        trace.commits[0].admission.snapshot.committed_mb,
        Some(charge)
    );
    assert_eq!(trace.commits[1].admission.snapshot.committed_mb, Some(0));
    assert_eq!(trace.commits[1].admission.decision, Decision::Eligible);
    let already = plan.load().unwrap();
    assert_eq!(already.id(), model.id());
    let analysis = rt
        .explain_analyze(tree_reply(&already).execution_report().unwrap().request_id)
        .unwrap();
    assert!(analysis.load.unwrap().attempts[0].released.is_empty());
    rt.evict(&model).unwrap();
    assert_eq!(tree_reply(&first).text(), original.text());
    assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(charge));
    let early = denied.load_with_policy(&policy);
    let second = early.result.unwrap();
    assert_eq!(second.id(), model.id());
    assert_eq!(early.attempts[1].released[0].model_id, first.id());
    assert_eq!(rt.stats().evictions, 2);
    rt.evict(&second).unwrap();
    assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(0));
}

#[test]
fn failed_load_diagnostics_exclude_paths_and_unknown_filters_without_history() {
    use gen2::planning::{DegradationPolicy, LoadStatus};
    let secret = "/Users/example/Private/customer.gguf";
    let dir = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(dir.path());
    let rt = Runtime::new().unwrap();
    let req = rt.load_with(&path).quantization(secret);
    let preview = req.explain().unwrap();
    assert_eq!(preview.candidates[0].reasons, [Reason::Quantization]);
    assert_eq!(
        serde_json::to_value(&preview).unwrap().get("selected"),
        Some(&serde_json::Value::Null)
    );
    assert!(!format!("{preview:?}").contains(secret));
    assert_eq!(
        rt.load_with(&path)
            .quantization("Q6_K")
            .explain()
            .unwrap()
            .requirements
            .quantization
            .as_deref(),
        Some("Q6_K")
    );
    let denied = req.load_with_policy(&Default::default());
    assert_eq!(denied.version, 1);
    assert_eq!(denied.attempts[0].status, LoadStatus::Denied);
    assert!(denied.commits.is_empty());
    assert_eq!(denied.failure_code, Some("unsupported"));
    let expired = rt
        .load_with(&path)
        .load_with_policy(&DegradationPolicy::default().start_before(std::time::Instant::now()));
    assert_eq!(expired.failure_code, Some("deadline_exceeded"));
    assert!(expired.attempts.is_empty() && expired.commits.is_empty());
    assert_ne!(denied.id, expired.id);
    let stale = rt.load_with(&path).context(2048);
    stale.plan().unwrap();
    std::fs::write(&path, b"stale").unwrap();
    let rejected = stale.load_with_policy(&Default::default());
    assert_eq!(rejected.failure_code, Some("invalid_request"));
    assert_eq!(rejected.attempts[0].status, LoadStatus::Failed);
    assert!(rejected.commits.is_empty());
    for report in [&denied, &expired, &rejected] {
        let json = serde_json::to_string(report).unwrap();
        for output in [json, report.to_string()] {
            assert!(!output.contains(path.to_str().unwrap()));
            assert!(!output.contains(secret));
            assert!(output.contains(report.failure_code.unwrap()));
            assert!(!output.contains("selected artifact changed"));
        }
    }
    assert!(rt.models().is_empty());
}

#[test]
fn disabled_flash_attention_refuses_quantized_values_before_admission() {
    use gen2::{advanced::generation::Settings, planning::KvType};
    let d = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(d.path());
    let mut settings = Settings::default();
    settings.system.flash_attn = Some(false);
    let runtime = Runtime::builder()
        .settings(settings)
        .resident_memory_budget_mb(4096)
        .catalog([Candidate::local("local", &path)])
        .build()
        .unwrap();
    for request in [runtime.auto(), runtime.load_with(&path)] {
        let request = request.kv_type(KvType::Q8);
        let plan = request.explain().unwrap();
        assert_eq!(plan.selected(), None);
        assert!(
            plan.candidates[0]
                .reasons
                .contains(&Reason::InvalidSettings)
        );
        assert!(plan.candidates[0].admission.is_none());
        assert!(request.plan().is_err());
        assert!(request.kv_type(KvType::F16).plan().is_ok());
    }
    assert!(runtime.models().is_empty());
}

#[test]
fn resident_only_costs_cannot_make_a_cold_load_look_fast() {
    use gen2::planning::Costs;
    use std::time::Duration;
    let dir = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(dir.path());
    let runtime = Runtime::new().unwrap();
    let cost = |ms| Costs {
        first_visible: Duration::from_millis(ms),
        per_token: Duration::from_millis(1),
        energy_microjoules: Some(ms),
    };
    let plan = runtime
        .auto()
        .context(2048)
        .candidates([
            Candidate::local("a", &path).resident_costs(cost(1)),
            Candidate::local("b", &path)
                .cold_costs(cost(50))
                .resident_costs(cost(2)),
            Candidate::local("c", &path)
                .cold_costs(cost(1))
                .costs(cost(100)),
        ])
        .explain()
        .unwrap();
    assert_eq!(plan.selected(), Some("b"));
    assert!(plan.candidates.iter().all(|a| !a.resident));
    assert_eq!(
        plan.candidates.iter().map(|a| a.costs).collect::<Vec<_>>(),
        [None, Some(cost(50)), Some(cost(100))]
    );
}

#[test]
fn completion_target_preserves_quality_within_budget_and_minimizes_misses() {
    use gen2::planning::{Costs, Power, Preference};
    use std::time::Duration;
    let dir = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(dir.path());
    let ms = Duration::from_millis;
    let variant = |id, quality, first, step, energy| {
        Candidate::local(id, &path)
            .quality(Task::Assistant, quality)
            .costs(Costs {
                first_visible: ms(first),
                per_token: ms(step),
                energy_microjoules: Some(energy),
            })
    };
    let candidates = [
        variant("strong", 96, 10, 10, 20),
        variant("fast", 89, 20, 5, 80),
        variant("below-floor", 79, 1, 1, 1),
        Candidate::local("unknown", &path).quality(Task::Assistant, 99),
    ];
    let rt = Runtime::builder()
        .resident_memory_budget_mb(4096)
        .build()
        .unwrap();
    for catalog in [candidates.clone(), {
        let mut reverse = candidates;
        reverse.reverse();
        reverse
    }] {
        let request = || {
            rt.auto()
                .candidates(catalog.clone())
                .task(Task::Assistant)
                .min_quality(80)
                .expected_output_tokens(11)
        };
        assert_eq!(request().explain().unwrap().selected(), Some("unknown"));
        for (target, winner) in [(110, "strong"), (109, "fast"), (70, "fast"), (10, "fast")] {
            let req = request().completion_target(ms(target));
            let detail = req.explain_detailed().unwrap();
            assert_eq!(detail.plan.selected(), Some(winner));
            assert_eq!(req.explain().unwrap(), detail.plan);
            let frozen = req.plan().unwrap();
            assert_eq!(frozen.explanation(), &detail.plan);
            assert_eq!(frozen.explain_detailed(), detail);
            let json = serde_json::to_value(&detail).unwrap();
            assert_eq!(json["selected"], winner);
            let ranking = &json["completion"];
            assert_eq!(ranking["target"], serde_json::to_value(ms(target)).unwrap());
            assert_eq!(
                ranking["estimates"]["fast"]["Linear"],
                serde_json::to_value(ms(70)).unwrap()
            );
            assert_eq!(ranking["estimates"]["unknown"], "Unknown");
            assert!(ranking["estimates"].get("below-floor").is_none());
            assert!(detail.to_string().contains("Completion target"));
            assert!(detail.to_string().contains("Completion unknown"));
            assert!(
                detail
                    .plan
                    .candidates
                    .iter()
                    .find(|c| c.id == "below-floor")
                    .unwrap()
                    .reasons
                    .contains(&Reason::BelowQualityFloor)
            );
            if target == 109 {
                assert_eq!(
                    detail
                        .plan
                        .candidates
                        .iter()
                        .find(|c| c.id == "strong")
                        .unwrap()
                        .outranked_by,
                    Some(Preference::Duration)
                );
            }
        }
        let fast = || request().power(Power::Saving).completion_target(ms(80));
        assert_eq!(fast().explain().unwrap().selected(), Some("fast"));
        assert_eq!(
            fast()
                .first_visible_target(ms(15))
                .explain()
                .unwrap()
                .selected(),
            Some("strong")
        );
        assert_eq!(
            fast().min_quality(95).explain().unwrap().selected(),
            Some("strong")
        );
        assert_eq!(
            fast()
                .expected_output_tokens(2)
                .explain()
                .unwrap()
                .selected(),
            Some("strong")
        );
    }
    assert!(rt.models().is_empty());
}

#[test]
fn completion_target_never_invents_an_output_length_or_wraps_a_cost() {
    use gen2::planning::Costs;
    use std::time::Duration;
    let dir = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(dir.path());
    let variant = |id, quality, per_token| {
        Candidate::local(id, &path)
            .quality(Task::Assistant, quality)
            .costs(Costs {
                first_visible: Duration::from_millis(1),
                per_token,
                energy_microjoules: None,
            })
    };
    let rt = Runtime::builder()
        .resident_memory_budget_mb(4096)
        .catalog([
            variant("overflow", 95, Duration::MAX),
            variant("known", 80, Duration::from_millis(5)),
        ])
        .build()
        .unwrap();
    let req = || {
        rt.auto()
            .task(Task::Assistant)
            .completion_target(Duration::from_millis(20))
    };
    for request in [req(), req().expected_output_tokens(0)] {
        let detail = request.explain_detailed().unwrap();
        assert_eq!(detail.plan.selected(), Some("overflow"));
        assert!(detail.to_string().contains("Completion unknown"));
    }
    let plan = req().expected_output_tokens(3).explain_detailed().unwrap();
    assert_eq!(plan.plan.selected(), Some("known"));
    assert!(plan.to_string().contains("Completion unknown"));
}
