use gen2::Runtime;
use gen2::advanced::runtime::KvCachePolicy;
use std::time::Duration;

const MIB: u64 = 1024 * 1024;

#[test]
fn snapshot_memory_participates_in_admission_and_disable_releases_it() {
    let runtime = Runtime::builder()
        .resident_memory_budget_mb(64)
        .kv_cache(KvCachePolicy::memory("alice", 8 * MIB + 1))
        .build()
        .unwrap();
    assert_eq!(runtime.working_memory_reserved_mb(), 9);
    assert!(runtime.reserve_working_memory(56).is_err());
    assert_eq!(runtime.kv_cache_stats().tokens_skipped, 0);
    runtime.clear_kv_cache().unwrap();
    assert_eq!(runtime.working_memory_reserved_mb(), 9);
    runtime.clone().disable_kv_cache();
    runtime.disable_kv_cache();
    assert!(!runtime.kv_cache_stats().enabled);
    assert_eq!(runtime.working_memory_reserved_mb(), 0);
    assert!(runtime.reserve_working_memory(56).is_ok());
}

#[test]
fn invalid_scope_retention_or_budget_is_refused_before_creating_files() {
    let dir = tempfile::tempdir().unwrap();
    for policy in [
        KvCachePolicy::memory("", MIB),
        KvCachePolicy::memory("alice", 0),
        KvCachePolicy::memory("alice", MIB).with_retention(Duration::ZERO),
        KvCachePolicy::memory("alice", 3 * MIB),
    ] {
        assert!(
            Runtime::builder()
                .resident_memory_budget_mb(2)
                .kv_cache(policy.with_disk(dir.path(), MIB))
                .build()
                .is_err()
        );
    }
    assert_eq!(dir.path().read_dir().unwrap().count(), 0);
}

#[test]
fn explicit_disable_overrides_keepwarm() {
    if std::env::var_os("GEN2_KV_TEST_CHILD").is_some() {
        assert!(Runtime::new().unwrap().kv_cache_stats().enabled);
        let runtime = Runtime::builder()
            .kv_cache(KvCachePolicy::disabled())
            .build()
            .unwrap();
        assert!(!runtime.kv_cache_stats().enabled);
        runtime.clear_kv_cache().unwrap();
        return;
    }
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "explicit_disable_overrides_keepwarm"])
        .env("GEN2_KV_TEST_CHILD", "1")
        .env("PIO_KV_KEEPWARM", "1")
        .output()
        .unwrap();
    assert!(child.status.success(), "{child:?}");
}

#[test]
#[ignore = "requires PIO_TEST_MODEL"]
fn native_restore_matches_live_append_and_rejects_an_edited_assistant() {
    use gen2::advanced::runtime::KvReuse;
    use gen2::model::ThinkingMode;
    use gen2::planning::NativePhase::{ContextCreate, Restore};
    use gen2::{Model, Session};
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let open = |namespace: &str| {
        let runtime = Runtime::builder()
            .max_active_sessions(1)
            .execution_history(8)
            .kv_cache(KvCachePolicy::memory(namespace, 128 * MIB).with_disk(dir.path(), 128 * MIB))
            .build()
            .unwrap();
        let model = runtime
            .load_with(&path)
            .context(2048)
            .gpu_layers(0)
            .load()
            .unwrap();
        (runtime, model)
    };
    let run = |model: &Model, chat: &mut Session, input: &str| {
        let response = model
            .turn(chat)
            .input(input)
            .reasoning(ThinkingMode::Off)
            .greedy()
            .max_tokens(16)
            .run()
            .unwrap();
        assert!(response.usage().completion_tokens > 0);
        response.text()
    };
    let first = "The code word is river. Say OK.";
    let second = "What is the code word?";
    let (reference, model) = open("reference");
    let mut chat = Session::new();
    run(&model, &mut chat, first);
    assert_eq!(reference.kv_cache_stats().cold_starts, 1);
    let expected = run(&model, &mut chat, second);
    let stats = reference.kv_cache_stats();
    assert_eq!(stats.warm_appends, 1);
    assert!(stats.tokens_skipped > 0);
    assert_eq!(stats.exact_restores, 0);
    let reports = reference.execution_reports();
    assert_eq!(reports[0].kv_reuse, Some(KvReuse::Cold));
    let cold = reference.explain_analyze(reports[0].request_id).unwrap();
    assert_eq!(cold.native[&ContextCreate].calls, 1);
    assert!(!cold.native.contains_key(&Restore));
    let warm = reference.explain_analyze(reports[1].request_id).unwrap();
    assert!(!warm.native.contains_key(&ContextCreate));
    assert!(!warm.native.contains_key(&Restore));
    assert_eq!(
        reports[1].kv_reuse,
        Some(KvReuse::WarmAppend(stats.tokens_skipped as usize))
    );
    let retained = stats.tokens_skipped;
    drop((reference, model));

    let (writer, model) = open("alice");
    let mut chat = Session::new();
    run(&model, &mut chat, first);
    let bytes = serde_json::to_vec(&chat).unwrap();
    assert_eq!(writer.kv_cache_stats().saves, 1);
    drop((writer, model));

    let (isolated, model) = open("bob");
    let mut other = serde_json::from_slice(&bytes).unwrap();
    run(&model, &mut other, second);
    assert_eq!(isolated.kv_cache_stats().tokens_skipped, 0);
    isolated.clear_kv_cache().unwrap();
    drop((isolated, model));

    use gen2::planning::{ResumeChoice, ResumeCosts};
    let costs = ResumeCosts {
        cold_prefill_us: 1_000_000,
        restore_us: 100,
        prepare_us: None,
    };
    let (reader, model) = open("alice");
    let mut restored = serde_json::from_slice(&bytes).unwrap();
    {
        use gen2::planning::{HostSignals, PrewarmStatus};
        let hint = model.prewarm(&restored);
        assert_eq!(hint.explain().status, PrewarmStatus::Eligible);
        let before = reader.kv_cache_stats();
        let unknown = hint.plan_resume(costs, u64::MAX);
        assert_eq!(unknown.choice, ResumeChoice::Probe);
        assert_eq!(unknown.snapshot_bytes, None);
        assert!(hint.prepare_if_faster(costs, u64::MAX).is_none());
        assert_eq!(before, reader.kv_cache_stats());
        assert_eq!(reader.kv_cache_stats().memory_bytes, 0);
        let mut signal = HostSignals::at(std::time::Instant::now());
        signal.thermal = Some(gen2::planning::Thermal::Fair);
        assert!(reader.update_host_signals(signal));
        assert!(reader.host_state().allows_background());
        assert_eq!(hint.prepare().status, PrewarmStatus::HostBusy);
        let mut signal = HostSignals::at(std::time::Instant::now());
        signal.paused = true;
        assert!(reader.update_host_signals(signal));
        assert_eq!(hint.prepare().status, PrewarmStatus::HostBusy);
        assert_eq!(reader.kv_cache_stats().memory_bytes, 0);
        assert!(reader.update_host_signals(HostSignals::at(std::time::Instant::now())));
        let receipt = hint.prepare();
        assert_eq!(receipt.status, PrewarmStatus::Prepared);
        assert!(receipt.bytes > 0);
        assert_eq!(reader.kv_cache_stats().memory_bytes, receipt.bytes);
        assert_eq!(reader.kv_cache_stats().exact_restores, 0);
        let mut signal = HostSignals::at(std::time::Instant::now());
        signal.power_saving = Some(true);
        assert!(reader.update_host_signals(signal));
        assert_eq!(reader.kv_cache_stats().memory_bytes, 0);
        assert!(reader.update_host_signals(HostSignals::at(std::time::Instant::now())));
        let measured = hint.plan_resume(costs, u64::MAX);
        assert_eq!(measured.choice, ResumeChoice::Prewarm);
        assert_eq!(measured.snapshot_bytes, Some(receipt.bytes));
        assert_eq!(measured.peak_extra_bytes, Some(receipt.bytes));
        assert_eq!(measured.prepare_us, hint.explain().last_prepare_us);
        assert_eq!(reader.kv_cache_stats().memory_bytes, 0);
        let other = model.prewarm(&Session::new()).plan_resume(costs, u64::MAX);
        assert_eq!(other.choice, ResumeChoice::Probe);
        assert_eq!(other.prepare_us, None);
        assert_eq!(
            hint.prepare_if_faster(costs, u64::MAX).unwrap().status,
            PrewarmStatus::Prepared
        );
        hint.revoke();
        assert_eq!(reader.kv_cache_stats().memory_bytes, 0);
        assert_eq!(hint.prepare().status, PrewarmStatus::Revoked);
    }
    let hint = model.prewarm(&restored);
    assert_eq!(
        hint.prepare().status,
        gen2::planning::PrewarmStatus::Prepared
    );
    // Force restore to use the prepared bytes, with no disk fallback.
    let mut removed = 0;
    for scope in dir.path().read_dir().unwrap() {
        for item in scope.unwrap().path().read_dir().unwrap() {
            let path = item.unwrap().path();
            if path.extension().is_some_and(|ext| ext == "piokv") {
                std::fs::remove_file(path).unwrap();
                removed += 1;
            }
        }
    }
    assert!(removed > 0);
    let plan = hint.plan_resume(costs, 0);
    assert_eq!(plan.choice, ResumeChoice::Exact);
    assert_eq!(plan.peak_extra_bytes, Some(0));
    let attempt = model
        .turn(&mut restored)
        .input(second)
        .reasoning(ThinkingMode::Off)
        .greedy()
        .max_tokens(16)
        .resume_costs(costs);
    let request_id = attempt.request_id().unwrap();
    assert_eq!(attempt.run().unwrap().text(), expected);
    assert_eq!(reader.resume_plan(request_id).unwrap(), plan);
    let resumed = reader.explain_analyze(request_id).unwrap();
    assert_eq!(resumed.native[&ContextCreate].calls, 1);
    assert_eq!(resumed.native[&Restore].calls, 1);
    drop(hint);
    let stats = reader.kv_cache_stats();
    assert_eq!(stats.exact_restores, 1, "{stats:?}");
    assert_eq!(
        stats.tokens_skipped, retained,
        "restored and live prefix lengths differ"
    );
    assert_eq!(
        reader.execution_reports()[0].kv_reuse,
        Some(KvReuse::ExactRestore(stats.tokens_skipped as usize))
    );
    assert!(stats.tokens_skipped > 0);

    let mut rebuild: Session =
        serde_json::from_slice(&serde_json::to_vec(&restored).unwrap()).unwrap();
    let no_savings = ResumeCosts {
        cold_prefill_us: costs.restore_us,
        ..costs
    };
    let preview = model.prewarm(&rebuild).plan_resume(no_savings, 0);
    assert!(preview.resident);
    assert_eq!(preview.choice, ResumeChoice::Cold);
    let attempt = model
        .turn(&mut rebuild)
        .input("Repeat.")
        .reasoning(ThinkingMode::Off)
        .greedy()
        .max_tokens(16)
        .resume_costs(no_savings);
    let id = attempt.request_id().unwrap();
    attempt.run().unwrap();
    assert_eq!(reader.resume_plan(id).unwrap(), preview);
    assert_eq!(
        reader.execution_report(id).unwrap().kv_reuse,
        Some(KvReuse::Miss(
            gen2::advanced::runtime::KvMiss::PredictedCost
        ))
    );

    let mut edited = Session::new();
    run(&model, &mut edited, first);
    let id = edited.all_messages().last().unwrap().id;
    edited
        .replace_message(id, gen2::Message::assistant_structured("edited", None))
        .unwrap();
    let mut edited = serde_json::from_slice(&serde_json::to_vec(&edited).unwrap()).unwrap();
    run(&model, &mut edited, second);
    assert_eq!(reader.kv_cache_stats().exact_restores, 1);
    assert!(reader.kv_cache_stats().misses > 0);
    reader.clear_kv_cache().unwrap();
    assert_eq!(reader.kv_cache_stats().memory_bytes, 0);
}

#[test]
#[ignore = "requires PIO_TEST_MODEL"]
fn scoped_prompt_checkpoint_matches_cold_forks() {
    use gen2::{Session, advanced::runtime::KvReuse, model::ThinkingMode};
    let runtime = Runtime::builder()
        .max_active_sessions(3)
        .execution_history(16)
        .kv_cache(KvCachePolicy::memory("alice", 128 * MIB).with_shared_prompts())
        .build()
        .unwrap();
    let model = runtime
        .load_with(std::env::var_os("PIO_TEST_MODEL").unwrap())
        .context(2048)
        .gpu_layers(0)
        .load()
        .unwrap();
    let run = |mut session: Session| {
        let response = model
            .turn(&mut session)
            .user("Repeat the code word.")
            .reasoning(ThinkingMode::Off)
            .greedy()
            .max_tokens(8)
            .run()
            .unwrap();
        assert!(response.usage().completion_tokens > 0);
        response.text()
    };
    let mut chat = Session::new().with_system("Be concise.");
    let id = chat.push_user("The code word is river. ".repeat(48));
    let expected = run(chat.fork());
    let mut signal = gen2::planning::HostSignals::at(std::time::Instant::now());
    signal.thermal = Some(gen2::planning::Thermal::Serious);
    assert!(runtime.update_host_signals(signal));
    let (left, right) = std::thread::scope(|scope| {
        let a = scope.spawn(|| run(chat.fork()));
        let b = scope.spawn(|| run(chat.fork_at(id).unwrap()));
        (a.join().unwrap(), b.join().unwrap())
    });
    assert_eq!(left, expected);
    assert_eq!(right, expected);
    for report in &runtime.execution_reports()[1..] {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while runtime
            .controller_timing(report.request_id)
            .unwrap()
            .slot_released_us
            .is_none()
        {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
        let stats = runtime.prefill_stats(report.request_id).unwrap();
        assert!(stats.limited_requests > 0);
        assert_eq!(stats.adaptive_steps, 0);
        assert_eq!(stats.limited_steps, 0);
    }
    assert!(
        runtime.update_host_signals(gen2::planning::HostSignals::at(std::time::Instant::now()))
    );
    let stats = runtime.kv_cache_stats();
    assert_eq!(stats.shared_prompts, 2, "{stats:?}");
    assert!(stats.tokens_skipped > 0);
    assert!(
        matches!(runtime.execution_reports()[1].kv_reuse, Some(KvReuse::SharedPrompt(n)) if n > 0)
    );
    let mut changed = chat.fork();
    changed.set_system("Reply in French.");
    run(changed);
    assert_eq!(runtime.kv_cache_stats().shared_prompts, 2);
    runtime.clear_kv_cache().unwrap();
    assert_eq!(runtime.kv_cache_stats().memory_bytes, 0);
    assert_eq!(run(chat.fork()), expected);
    assert_eq!(runtime.kv_cache_stats().shared_prompts, 2);
}

#[cfg(feature = "snapshot-compression")]
#[test]
fn compression_preview_checks_both_cost_and_exact_scratch_before_encoding() {
    use gen2::advanced::runtime::{KvCompression, KvCompressionDecision::*};
    let costs = KvCompression {
        codec_us_per_mib: 10,
        storage_us_per_mib: 25,
        estimated_savings_percent: 41,
    };
    let plan = costs.explain(MIB, u64::MAX);
    assert_eq!(plan.decision, TryEncoding);
    assert_eq!(plan.encoded_bytes, None);
    assert_eq!(plan.encode_time, Duration::ZERO);
    let required = plan.scratch_bytes.unwrap();
    assert!(required > MIB);
    assert_eq!(costs.explain(MIB, required).decision, TryEncoding);
    assert_eq!(
        costs.explain(MIB, required - 1).decision,
        InsufficientMemory
    );
    assert_eq!(costs.explain(u64::MAX, u64::MAX).decision, UnsupportedSize);
    assert_eq!(costs.explain(0, u64::MAX).decision, UnsupportedSize);
    for savings in [0, 40, 100, 255] {
        let other = KvCompression {
            estimated_savings_percent: savings,
            ..costs
        };
        assert_eq!(other.explain(MIB, required).decision, PredictedCost);
    }
}

#[test]
fn host_pressure_releases_cache_capacity_without_permanently_disabling_it() {
    use gen2::planning::{HostSignals, Pressure};
    let runtime = Runtime::builder()
        .resident_memory_budget_mb(64)
        .kv_cache(KvCachePolicy::memory("paused", 8 * MIB + 1))
        .build()
        .unwrap();
    assert!(!runtime.resume_kv_cache().unwrap());
    assert_eq!(runtime.trim_idle().unwrap(), 0);
    assert_eq!(runtime.working_memory_reserved_mb(), 9);
    let mut signal = HostSignals::at(std::time::Instant::now());
    signal.pressure = Some(Pressure::Constrained);
    assert!(runtime.update_host_signals(signal));
    assert_eq!(runtime.trim_idle().unwrap(), 0);
    assert!(runtime.kv_cache_stats().suspended);
    assert!(!runtime.kv_cache_stats().enabled);
    assert_eq!(runtime.working_memory_reserved_mb(), 0);
    let work = runtime.reserve_working_memory(64).unwrap();
    assert!(!runtime.resume_kv_cache().unwrap());
    drop(work);
    signal.observed_at = std::time::Instant::now();
    signal.pressure = Some(Pressure::Normal);
    assert!(runtime.update_host_signals(signal));
    assert!(runtime.host_state().cooling_down);
    assert!(!runtime.resume_kv_cache().unwrap());
    assert_eq!(runtime.working_memory_reserved_mb(), 0);
    runtime.disable_kv_cache();
    assert!(!runtime.kv_cache_stats().suspended);
    assert!(!runtime.resume_kv_cache().unwrap());
}

#[cfg(feature = "backend-llamacpp")]
#[test]
#[ignore = "requires PIO_TEST_MODEL"]
fn native_cache_suspension_preserves_context_and_restores_after_readmission() {
    use gen2::Session;
    use gen2::model::ThinkingMode;
    use gen2::planning::{Degradation, DegradationPolicy, LoadStatus};
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let builder = || Runtime::builder().max_active_sessions(1);
    let probe = builder().resident_memory_budget_mb(8192).build().unwrap();
    let charge = probe
        .load_with(&path)
        .gpu_layers(0)
        .context(2048)
        .explain()
        .unwrap()
        .candidates[0]
        .admission
        .as_ref()
        .unwrap()
        .snapshot
        .memory
        .total_mb;
    drop(probe);
    let dir = tempfile::tempdir().unwrap();
    let rt = builder()
        .resident_memory_budget_mb(charge + 128)
        .execution_history(4)
        .kv_cache(KvCachePolicy::memory("scope", 128 * MIB).with_disk(dir.path(), 128 * MIB))
        .build()
        .unwrap();
    let req = rt.load_with(&path).gpu_layers(0).context(2048);
    let primary = req.plan().unwrap();
    let work = rt.reserve_working_memory(1).unwrap();
    assert!(primary.load().is_err());
    assert!(rt.kv_cache_stats().enabled);
    let report = req.load_with_policy(&DegradationPolicy::new([Degradation::SuspendSnapshots]));
    let model = report.result.unwrap();
    assert_eq!(model.memory_plan().unwrap().context_tokens, 2048);
    assert_eq!(report.attempts.len(), 2);
    assert_eq!(report.attempts[0].status, LoadStatus::Denied);
    assert_eq!(report.attempts[1].snapshot_release.unwrap().charge_mb, 128);
    assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(charge + 1));
    assert!(rt.kv_cache_stats().suspended);
    assert!(matches!(
        rt.resume_kv_cache(),
        Err(gen2::Error::ResourceLimit { requested_mb: 128 })
    ));
    let run = |chat: &mut Session, input: &str| {
        let response = model
            .turn(chat)
            .user(input)
            .reasoning(ThinkingMode::Off)
            .greedy()
            .max_tokens(16)
            .run()
            .unwrap();
        let analysis = rt
            .explain_analyze(response.execution_report().unwrap().request_id)
            .unwrap();
        assert_eq!(analysis.load.unwrap().attempts, report.attempts);
        assert!(!response.text().is_empty());
        response.text()
    };
    run(&mut Session::new(), "Hello");
    assert_eq!(rt.kv_cache_stats().saves, 0);
    drop(work);
    assert!(rt.resume_kv_cache().unwrap());
    assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(charge + 128));
    let first = "The code word is river. Say OK.";
    let question = "What is the code word?";
    let mut reference = Session::new();
    let first_reply = run(&mut reference, first);
    assert_eq!(rt.kv_cache_stats().saves, 1);
    let expected = run(&mut reference, question);
    assert_eq!(rt.kv_cache_stats().warm_appends, 1);
    let mut chat = Session::new();
    assert_eq!(run(&mut chat, first), first_reply);
    let saved = serde_json::to_vec(&chat).unwrap();
    rt.evict(&model).unwrap();
    rt.preload(&model).unwrap();
    let mut restored = serde_json::from_slice(&saved).unwrap();
    assert_eq!(run(&mut restored, question), expected);
    assert_eq!(rt.kv_cache_stats().exact_restores, 1);
    rt.evict(&model).unwrap();
    rt.disable_kv_cache();
    assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(0));
}

#[cfg(feature = "backend-llamacpp")]
#[test]
#[ignore = "requires PIO_TEST_MODEL"]
fn host_pressure_during_generation_preserves_the_pin_and_restores_after_cooldown()
-> gen2::Result<()> {
    use gen2::{
        Session,
        event::Event,
        model::ThinkingMode,
        output::FinishReason,
        planning::{HostSignals, Pressure},
    };
    use std::time::Instant;

    fn publish(rt: &Runtime, level: Pressure) {
        let start = Instant::now();
        loop {
            let mut next = HostSignals::at(Instant::now());
            next.pressure = Some(level);
            if rt.update_host_signals(next) {
                break;
            }
            assert!(start.elapsed() < Duration::from_secs(1));
            std::thread::yield_now();
        }
    }

    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let rt = Runtime::builder()
        .resident_memory_budget_mb(8192)
        .max_active_sessions(1)
        .kv_cache(KvCachePolicy::memory("pressure", 128 << 20))
        .build()?;
    let model = rt.load_with(path).gpu_layers(0).context(2048).load()?;
    let charge = model.memory_plan().unwrap().total_mb;
    let mut session = Session::new();
    let mut stream = model
        .turn(&mut session)
        .user("Count from 1 to 500, one number per line.")
        .reasoning(ThinkingMode::Off)
        .greedy()
        .max_tokens(400)
        .stream()?;
    assert!(matches!(stream.next().unwrap()?, Event::TextDelta(_)));
    publish(&rt, Pressure::Severe);
    assert_eq!(rt.trim_idle()?, 0);
    assert!(rt.kv_cache_stats().suspended);
    assert_eq!(rt.admission_ledger()?.total_mb, Some(charge));
    assert!(rt.reserve_working_memory(1).is_err());
    stream.canceller().cancel();
    let partial = stream.finish()?;
    assert_eq!(*partial.finish_reason(), FinishReason::Cancelled);
    session.remove_message(partial.message_id().unwrap())?;
    assert_eq!(rt.trim_idle()?, 1);
    assert_eq!(rt.admission_ledger()?.total_mb, Some(0));
    publish(&rt, Pressure::Normal);
    assert!(!rt.resume_kv_cache()?);
    assert!(rt.preload(&model).is_err());
    let start = Instant::now();
    while rt.host_state().cooling_down {
        assert!(start.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(rt.resume_kv_cache()?);
    rt.preload(&model)?;
    assert_eq!(rt.admission_ledger()?.total_mb, Some(charge + 128));
    let reply = model
        .turn(&mut session)
        .user("Reply with hello.")
        .reasoning(ThinkingMode::Off)
        .greedy()
        .max_tokens(16)
        .run()?;
    assert!(!reply.text().is_empty());
    rt.evict(&model)?;
    rt.disable_kv_cache();
    assert_eq!(rt.admission_ledger()?.total_mb, Some(0));
    Ok(())
}

#[cfg(feature = "backend-llamacpp")]
#[test]
#[ignore = "requires PIO_TEST_MODEL"]
fn restored_history_respects_the_flash_attention_layout() {
    use gen2::{
        Session, advanced::generation::Settings, advanced::runtime::KvReuse, model::ThinkingMode,
    };
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let open = |auto| {
        let mut settings = Settings::default();
        settings.system.flash_attn = Some(auto);
        Runtime::builder()
            .settings(settings)
            .max_active_sessions(1)
            .execution_history(4)
            .kv_cache(
                KvCachePolicy::memory("same-user", 128 * MIB).with_disk(dir.path(), 128 * MIB),
            )
            .build()
            .unwrap()
            .load_with(&path)
            .context(2048)
            .load()
            .unwrap()
    };
    let ask = |model: &gen2::Model, chat: &mut Session, text: &str| {
        let reply = model
            .turn(chat)
            .user(text)
            .reasoning(ThinkingMode::Off)
            .greedy()
            .max_tokens(8)
            .run()
            .unwrap();
        assert!(!reply.text().is_empty());
        (reply.text(), reply.execution_report().unwrap().kv_reuse)
    };
    let seed = "Remember the code word river. Say OK.";
    let question = "What is the code word?";
    let model = open(false);
    let mut chat = Session::new();
    ask(&model, &mut chat, seed);
    let (expected, Some(KvReuse::WarmAppend(kept))) = ask(&model, &mut chat, question) else {
        panic!("missing live prefix")
    };
    assert!(kept > 0);
    drop((chat, model));

    for auto in [false, true] {
        // The cache keeps the latest turn for each session ID.
        let writer = open(false);
        let mut source = Session::new();
        ask(&writer, &mut source, seed);
        let saved = serde_json::to_vec(&source).unwrap();
        assert_eq!(writer.runtime().kv_cache_stats().saves, 1);
        drop((writer, source));

        let reader = open(auto);
        let mut restored = serde_json::from_slice(&saved).unwrap();
        let (text, reuse) = ask(&reader, &mut restored, question);
        if auto {
            assert_eq!(
                reuse,
                Some(KvReuse::Miss(gen2::advanced::runtime::KvMiss::Incompatible))
            );
            assert_eq!(reader.runtime().kv_cache_stats().tokens_skipped, 0);
        } else {
            assert_eq!(reuse, Some(KvReuse::ExactRestore(kept)));
            assert_eq!(text, expected);
        }
    }
}

#[cfg(all(unix, feature = "backend-llamacpp"))]
#[test]
#[ignore = "requires a local PIO_TEST_MODEL with a multi-megabyte snapshot"]
fn restore_large_snapshot_without_room_for_a_second_payload() {
    use gen2::{Session, advanced::runtime::KvReuse, model::ThinkingMode};
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let run = |budget, evict| {
        let rt = Runtime::builder()
            .max_active_sessions(1)
            .execution_history(4)
            .kv_cache(KvCachePolicy::memory("direct", budget))
            .build()
            .unwrap();
        let model = rt
            .load_with(&path)
            .context(2048)
            .gpu_layers(0)
            .load()
            .unwrap();
        let respond = |chat: &mut Session, query: &str| {
            model
                .turn(chat)
                .user(query)
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(16)
                .run()
                .unwrap()
        };
        let mut chat = Session::new();
        let first = respond(&mut chat, "The code word is river. Say OK.");
        let stats = rt.kv_cache_stats();
        assert_eq!(stats.saves, 1);
        assert!(stats.memory_bytes <= budget);
        if evict {
            let saved = serde_json::to_vec(&chat).unwrap();
            rt.evict(&model).unwrap();
            rt.preload(&model).unwrap();
            chat = serde_json::from_slice(&saved).unwrap();
        }
        let second = respond(&mut chat, "What is the code word?");
        let reuse = second.execution_report().unwrap().kv_reuse;
        let tokens = match (evict, reuse) {
            (true, Some(KvReuse::ExactRestore(n))) | (false, Some(KvReuse::WarmAppend(n))) => n,
            _ => panic!("unexpected context {reuse:?}"),
        };
        assert!(tokens > 0);
        assert!(!first.text().is_empty() && !second.text().is_empty());
        rt.evict(&model).unwrap();
        rt.disable_kv_cache();
        assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(0));
        eprintln!(
            "limit={budget} stored={} reuse={reuse:?}",
            stats.memory_bytes
        );
        (stats.memory_bytes, (first.text(), second.text(), tokens))
    };
    let (bytes, reference) = run(128 * MIB, false);
    let budget = bytes + (64 << 10);
    assert!(bytes >= MIB && budget < 2 * (bytes - (64 << 10)));
    let (_, restored) = run(budget, true);
    assert_eq!(restored, reference);
}

#[cfg(all(unix, feature = "backend-llamacpp"))]
#[test]
#[ignore = "requires PIO_TEST_MODEL"]
fn mapped_continuation_survives_runtime_restart() {
    use gen2::{Session, advanced::runtime::KvReuse, model::ThinkingMode};
    let dir = tempfile::tempdir().unwrap();
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let open = || {
        // SAFETY: only Gen2 writes to this private directory, using atomic replacement.
        let policy = unsafe {
            KvCachePolicy::memory("mapped", 128 * MIB).with_mapped_disk(dir.path(), 128 * MIB)
        };
        Runtime::builder()
            .max_active_sessions(1)
            .execution_history(2)
            .kv_cache(policy)
            .build()
            .unwrap()
            .load_with(&path)
            .context(2048)
            .gpu_layers(0)
            .load()
            .unwrap()
    };
    let history = {
        let model = open();
        let mut chat = Session::new();
        model
            .turn(&mut chat)
            .user("The code word is river. Say OK.")
            .reasoning(ThinkingMode::Off)
            .greedy()
            .max_tokens(12)
            .run()
            .unwrap();
        assert_eq!(model.runtime().kv_cache_stats().saves, 1);
        serde_json::to_vec(&chat).unwrap()
    };
    let mut chat: Session = serde_json::from_slice(&history).unwrap();
    let model = open();
    let reply = model
        .turn(&mut chat)
        .user("What is the code word?")
        .reasoning(ThinkingMode::Off)
        .greedy()
        .max_tokens(16)
        .run()
        .unwrap();
    assert!(
        matches!(reply.execution_report().unwrap().kv_reuse, Some(KvReuse::ExactRestore(n)) if n > 0)
    );
    assert!(!reply.text().is_empty());
}
