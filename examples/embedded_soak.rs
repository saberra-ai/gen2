use gen2::{
    Runtime, Session,
    advanced::runtime::KvCachePolicy,
    event::Event,
    model::ThinkingMode,
    output::FinishReason,
    planning::{HostSignals, Pressure},
};
use serde_json::json;
use std::{
    process::Command,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn host() -> Result<(u64, u64, usize, usize)> {
    let pid = std::process::id().to_string();
    let ps = |args: &[&str]| -> Result<String> {
        let output = Command::new("ps").args(args).arg(&pid).output()?;
        if !output.status.success() {
            return Err("ps failed".into());
        }
        Ok(String::from_utf8(output.stdout)?)
    };
    let rss = ps(&["-o", "rss=", "-p"])?.trim().parse()?;
    let threads = if cfg!(target_os = "macos") {
        ps(&["-M", "-p"])?.lines().count().saturating_sub(1)
    } else {
        std::fs::read_dir("/proc/self/task")?.count()
    };
    let descriptors = std::fs::read_dir("/dev/fd")?.count();
    #[cfg(unix)]
    let peak = {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        // SAFETY: getrusage initializes the output struct on success.
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        // SAFETY: checked the return code above.
        let value = unsafe { usage.assume_init() }.ru_maxrss as u64;
        if cfg!(target_os = "macos") {
            value / 1024
        } else {
            value
        }
    };
    #[cfg(not(unix))]
    let peak = 0u64;
    Ok((rss, peak, descriptors, threads))
}

fn record(mut row: serde_json::Value, sample_regions: bool) -> Result<()> {
    #[cfg(target_os = "macos")]
    if std::env::var("GEN2_SOAK_HEAP").as_deref() == Ok("1") {
        let mut stats = libc::malloc_statistics_t {
            blocks_in_use: 0,
            size_in_use: 0,
            max_size_in_use: 0,
            size_allocated: 0,
        };
        // SAFETY: a null zone sums all zones into the writable statistics record.
        unsafe { libc::malloc_zone_statistics(std::ptr::null_mut(), &mut stats) };
        row["heap"] = json!({
            "blocks_in_use": stats.blocks_in_use,
            "bytes_in_use": stats.size_in_use,
            "bytes_allocated": stats.size_allocated,
        });
    }
    if sample_regions {
        let output = Command::new("/usr/bin/vmmap")
            .args(["-summary", "-pages"])
            .arg(std::process::id().to_string())
            .output()?;
        if !output.status.success() {
            return Err("vmmap failed".into());
        }
        let table = std::str::from_utf8(&output.stdout)?;
        let page = |label: &str| -> Result<u64> {
            let line = table.lines().find_map(|s| s.strip_prefix(label));
            let Some(fields) = line else { return Ok(0) };
            Ok(fields
                .split_whitespace()
                .nth(1)
                .ok_or("missing resident pages")?
                .parse()?)
        };
        if !table.lines().any(|s| s.starts_with("REGION TYPE"))
            || !table.lines().any(|s| s.starts_with("MALLOC_"))
        {
            return Err("missing allocator region summary".into());
        }
        let size = Command::new("/usr/bin/pagesize").output()?;
        let bytes: u64 = std::str::from_utf8(&size.stdout)?.trim().parse()?;
        row["empty_regions"] = json!({
            "page_bytes": bytes,
            "large_pages": page("MALLOC_LARGE (empty)")?,
            "small_pages": page("MALLOC_SMALL (empty)")?,
        });
    }
    println!("{row}");
    Ok(())
}

fn owners() -> serde_json::Value {
    #[cfg(feature = "resource-audit")]
    {
        json!(gen2::advanced::ownership::snapshot())
    }
    #[cfg(not(feature = "resource-audit"))]
    {
        serde_json::Value::Null
    }
}

#[cfg(feature = "resource-audit")]
fn probe_one_shot(
    runtime: &Runtime,
    model: &gen2::Model,
    session: &mut Session,
    peak: u64,
    working_mb: u64,
    reuse: bool,
    analyze: bool,
) -> Result<serde_json::Value> {
    use gen2::advanced::{ownership, runtime::KvReuse};

    use gen2::planning::{ContextPolicy, NativePhase, Outcome};

    let checkpoint = |stage: &str, contexts: u64| {
        let start = Instant::now();
        loop {
            let stats = runtime.stats();
            assert_eq!(stats.resident_models, 1);
            assert_eq!(stats.working_memory_reserved_mb, working_mb);
            assert_eq!(stats.estimated_resident_mb, peak);
            let snapshot = ownership::snapshot();
            let live = |kind: &str| {
                let counts = snapshot[kind];
                counts.created - counts.released
            };
            if stats.active_sessions == 1
                && live("llama_sessions") == 1
                && live("llama_contexts") == contexts
                && live("llama_pullers") == 0
                && live("streams") == 0
            {
                return snapshot;
            }
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "{stage} did not settle, active sessions {}, {snapshot:?}",
                stats.active_sessions
            );
            std::thread::sleep(Duration::from_millis(10));
        }
    };
    let before = checkpoint("before", 1);
    let mut created = before["llama_contexts"].created;
    let mut snapshots = json!({"before": before});
    let count = "Count from 1 to 500, one number per line.";
    for (stage, prompt, outcome, hit) in [
        ("capped", count, Outcome::Length, false),
        ("repeated", "Say hello.", Outcome::Length, true),
        ("cancelled", count, Outcome::Cancelled, reuse),
        ("dropped", count, Outcome::Dropped, false),
    ] {
        if stage == "repeated" && !reuse {
            continue;
        }
        let capped = outcome == Outcome::Length;
        let generation = model
            .generate(prompt)
            .reasoning(ThinkingMode::Off)
            .greedy()
            .max_tokens(if capped { 1 } else { 400 });
        let preview = reuse.then(|| generation.explain_schedule());
        if let Some(plan) = &preview {
            assert_eq!(plan.context_policy, Some(ContextPolicy::TryReuse));
        }
        if capped {
            assert_eq!(*generation.run()?.finish_reason(), FinishReason::Length);
        } else {
            let mut stream = generation.stream()?;
            assert!(matches!(stream.next().ok_or("empty temporary stream")??,
                Event::TextDelta(text) if !text.trim().is_empty()));
            if outcome == Outcome::Cancelled {
                stream.canceller().cancel();
                assert_eq!(*stream.finish()?.finish_reason(), FinishReason::Cancelled);
            }
        }
        let snapshot = checkpoint(stage, 1 + u64::from(reuse && capped));
        created += u64::from(!hit);
        assert_eq!(snapshot["llama_contexts"].created, created, "{stage}");
        snapshots[stage] = json!(snapshot);
        if reuse && analyze {
            let report = runtime
                .execution_reports()
                .pop()
                .ok_or("missing temporary report")?;
            assert_eq!(report.outcome, outcome);
            let analysis = runtime
                .explain_analyze(report.request_id)
                .ok_or("missing temporary analysis")?;
            assert_eq!(analysis.schedule, preview);
            for (phase, expected) in [
                (NativePhase::ContextCreate, !hit),
                (NativePhase::ContextReuse, hit),
                (NativePhase::ContextReset, capped),
            ] {
                let calls = analysis.native.get(&phase).map_or(0, |timing| timing.calls);
                assert_eq!(calls, u64::from(expected), "{stage} {phase:?}");
            }
        }
    }

    let prior = runtime.kv_cache_stats();
    let continued = model
        .turn(session)
        .user("Say hello again.")
        .reasoning(ThinkingMode::Off)
        .greedy()
        .max_tokens(12)
        .run()?;
    assert!(!continued.text().trim().is_empty());
    let after = runtime.kv_cache_stats();
    assert_eq!(after.warm_appends, prior.warm_appends + 1);
    assert!(after.tokens_skipped > prior.tokens_skipped);
    let reused_tokens = after.tokens_skipped - prior.tokens_skipped;
    if let Some(report) = continued.execution_report() {
        assert_eq!(
            report.kv_reuse,
            Some(KvReuse::WarmAppend(reused_tokens as usize))
        );
    }
    snapshots["reused_tokens"] = json!(reused_tokens);
    Ok(snapshots)
}

#[cfg(all(
    target_os = "macos",
    feature = "resource-audit",
    feature = "backend-llamacpp"
))]
#[path = "embedded_soak/reload.rs"]
mod reload;

fn main() -> Result<()> {
    #[cfg(all(
        target_os = "macos",
        feature = "resource-audit",
        feature = "backend-llamacpp"
    ))]
    if std::env::args().nth(1).as_deref() == Some("--reload-only") {
        return reload::run();
    }
    let seconds: u64 = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "0".into())
        .parse()?;
    for flag in ["GEN2_SOAK_REGIONS", "GEN2_SOAK_HEAP"] {
        if std::env::var(flag).as_deref() == Ok("1")
            && !cfg!(all(target_os = "macos", feature = "resource-audit"))
        {
            return Err(format!("{flag} requires macOS and resource-audit").into());
        }
    }
    let path = std::env::var("PIO_TEST_MODEL")?;
    let run_id = uuid::Uuid::new_v4();
    if cfg!(feature = "resource-audit") {
        exercise(&path, run_id, 0, true)?;
    }
    exercise(&path, run_id, seconds, false)
}

fn publish_pressure(runtime: &Runtime, level: Pressure) {
    let start = Instant::now();
    loop {
        let mut sample = HostSignals::at(Instant::now());
        sample.pressure = Some(level);
        if runtime.update_host_signals(sample) {
            return;
        }
        assert!(start.elapsed() < Duration::from_secs(2));
        std::thread::yield_now();
    }
}

fn exercise(path: &str, run_id: uuid::Uuid, seconds: u64, warmup: bool) -> Result<()> {
    let analyze = std::env::var("GEN2_SOAK_ANALYSIS").as_deref() == Ok("1");
    let pressure = std::env::var("GEN2_SOAK_PRESSURE").as_deref() == Ok("1");
    let reuse = std::env::var("GEN2_SOAK_CONTEXT_REUSE").as_deref() == Ok("1");
    let probe_enabled = reuse || std::env::var("GEN2_SOAK_ONESHOT").as_deref() == Ok("1");
    if probe_enabled && !cfg!(feature = "resource-audit") {
        let flag = if reuse {
            "GEN2_SOAK_CONTEXT_REUSE"
        } else {
            "GEN2_SOAK_ONESHOT"
        };
        return Err(format!("{flag} requires resource-audit").into());
    }
    let cache_mb = if pressure { 128 } else { 0 };
    let mut builder = Runtime::builder()
        .resident_memory_budget_mb(4096)
        .execution_history(if analyze { 2 } else { 0 });
    if probe_enabled {
        builder = builder
            .max_active_sessions(2)
            .reuse_one_shot_contexts(reuse);
    }
    if pressure {
        builder = builder.kv_cache(KvCachePolicy::memory("soak", cache_mb << 20));
    }
    let runtime = builder.build()?;
    let budget = runtime.memory_snapshot().budgets.inference_resident_mb;
    let charge = || -> Result<u64> {
        let ledger = runtime.inspect_local_admission(path)?.ledger;
        let total = ledger.total_mb.ok_or("charge overflow")?;
        assert_eq!(total, runtime.stats().estimated_resident_mb);
        assert!(total <= budget);
        Ok(total)
    };
    assert_eq!(charge()?, cache_mb);
    let gpu_layers = match std::env::var("GEN2_SOAK_GPU_LAYERS") {
        Ok(value) if analyze && cfg!(feature = "resource-audit") => Some(value.parse::<u32>()?),
        Ok(_) => {
            return Err(
                "GEN2_SOAK_GPU_LAYERS requires GEN2_SOAK_ANALYSIS=1 and resource-audit".into(),
            );
        }
        Err(std::env::VarError::NotPresent) => None,
        Err(e) => return Err(e.into()),
    };
    let planned = || {
        let request = runtime.load_with(path).context(2048);
        match gpu_layers {
            Some(n) => request.gpu_layers(n),
            None => request,
        }
        .load()
    };
    let mut model = if analyze {
        planned()?
    } else {
        runtime.load(path)?
    };
    let mut previous_load = None;
    let mut analyzed = 0u64;
    let inspect = |response: &gen2::Response| -> Result<_> {
        let report = response.execution_report().ok_or("missing report")?;
        let analysis = runtime
            .explain_analyze(report.request_id)
            .ok_or("missing analysis")?;
        assert_eq!(&analysis.report, report);
        assert_eq!(analysis.failure_code, None);
        let trace = analysis.load.ok_or("missing planned load")?;
        assert_eq!(trace.commits.len(), 1);
        Ok((report.request_id, trace.id))
    };
    let start = Instant::now();
    let regions = std::env::var("GEN2_SOAK_REGIONS").as_deref() == Ok("1");
    let mut sampled_window = None;
    let mut pressure_trims = 0u64;
    let mut cache_resumes = 0u64;
    for cycle in 1u64.. {
        if pressure && cycle > 1 {
            assert!(runtime.resume_kv_cache()?);
            assert_eq!(charge()?, cache_mb);
            cache_resumes += 1;
        }
        if analyze && cycle > 1 {
            let next = planned()?;
            assert_eq!(model.id(), next.id());
            model = next;
        }
        runtime.preload(&model)?;
        let offload = if cfg!(feature = "resource-audit") {
            let placement = model.info().offload;
            if let Some(n) = gpu_layers {
                assert_eq!(placement.as_ref().map(|p| p.layers), Some(n));
            }
            placement
        } else {
            None
        };
        let resident = charge()?;
        assert!(resident > cache_mb);
        let work = runtime.reserve_working_memory(1)?;
        let peak = charge()?;
        assert_eq!(peak, resident + 1);
        let mut session = Session::new();
        let mut stream = model
            .turn(&mut session)
            .user("Count from 1 to 500, one number per line.")
            .reasoning(ThinkingMode::Off)
            .greedy()
            .max_tokens(400)
            .stream()?;
        assert!(matches!(
            stream.next().ok_or("empty stream")??,
            Event::TextDelta(_)
        ));
        let canceller = stream.canceller();
        canceller.cancel();
        let mut terminal = false;
        for event in stream.by_ref() {
            assert!(!terminal, "event after terminal");
            if let Event::Finished(reason) = event? {
                assert_eq!(
                    reason,
                    FinishReason::Cancelled,
                    "cycle {cycle}, controller {:?}",
                    canceller.controller_timing()
                );
                terminal = true;
            }
        }
        assert!(terminal);
        let partial = stream.finish()?;
        assert_eq!(*partial.finish_reason(), FinishReason::Cancelled);
        let cancelled = analyze.then(|| inspect(&partial)).transpose()?;
        session.remove_message(partial.message_id().ok_or("missing partial reply")?)?;
        let reply = model
            .turn(&mut session)
            .user("Reply with hello.")
            .reasoning(ThinkingMode::Off)
            .greedy()
            .max_tokens(12)
            .run()?;
        assert!(!reply.text().trim().is_empty());
        if let Some((_, load)) = cancelled {
            assert_eq!(inspect(&reply)?.1, load);
        }
        #[cfg(feature = "resource-audit")]
        let one_shot = probe_enabled
            .then(|| {
                probe_one_shot(
                    &runtime,
                    &model,
                    &mut session,
                    peak,
                    cache_mb + 1,
                    reuse,
                    analyze,
                )
            })
            .transpose()?;
        #[cfg(not(feature = "resource-audit"))]
        let one_shot = serde_json::Value::Null;
        drop(session);
        drop(work);
        assert_eq!(charge()?, resident);
        runtime.evict(&model)?;
        assert_eq!(charge()?, cache_mb);
        runtime.preload(&model)?;
        if cfg!(feature = "resource-audit") {
            assert_eq!(model.info().offload, offload);
        }
        assert_eq!(charge()?, resident);
        let restored = model
            .generate("Say hello.")
            .reasoning(ThinkingMode::Off)
            .greedy()
            .max_tokens(12)
            .run()?;
        assert!(!restored.text().trim().is_empty());
        if let Some((oldest, load)) = cancelled {
            assert_ne!(previous_load, Some(load));
            previous_load = Some(load);
            assert_eq!(inspect(&restored)?.1, load);
            assert!(runtime.explain_analyze(oldest).is_none());
            assert_eq!(runtime.execution_reports().len(), 2);
            analyzed += 3;
        }
        let kv_before_trim = if pressure {
            let bytes = runtime.kv_cache_stats().memory_bytes;
            assert!(bytes > 0, "no snapshot to trim");
            publish_pressure(&runtime, Pressure::Severe);
            assert_eq!(runtime.trim_idle()?, 1);
            assert!(runtime.kv_cache_stats().suspended);
            assert_eq!(charge()?, 0);
            publish_pressure(&runtime, Pressure::Normal);
            assert!(!runtime.resume_kv_cache()?);
            let cooldown = Instant::now();
            while runtime.host_state().cooling_down {
                assert!(cooldown.elapsed() < Duration::from_secs(15));
                std::thread::sleep(Duration::from_millis(25));
            }
            pressure_trims += 1;
            bytes
        } else {
            runtime.evict(&model)?;
            0
        };
        let probe = runtime.reserve_working_memory(1)?;
        assert!(runtime.reserve_working_memory(budget).is_err());
        assert_eq!(charge()?, 1);
        drop(probe);
        let idle = charge()?;
        let stats = runtime.stats();
        assert_eq!(idle, 0);
        assert_eq!(stats.resident_models, 0);
        assert_eq!(stats.active_sessions, 0);
        assert_eq!(stats.working_memory_reserved_mb, 0);
        let kv_bytes = runtime.kv_cache_stats().memory_bytes;
        assert_eq!(kv_bytes, 0);
        if warmup {
            break;
        }
        let (rss, high, descriptors, threads) = host()?;
        let elapsed = start.elapsed();
        let window = elapsed.as_secs() / 900;
        let sample = regions && sampled_window != Some(window);
        sampled_window = Some(window);
        record(
            json!({
                "run_id":run_id, "owners":owners(), "kv_bytes":kv_bytes, "offload":offload,
                "pressure_trims":pressure_trims, "cache_resumes":cache_resumes,
                "kv_before_trim":kv_before_trim, "one_shot":one_shot,
                "cycle":cycle, "elapsed_ms":elapsed.as_millis(), "cancelled":cycle,
                "analyzed":analyzed, "recovered":cycle, "refused":cycle, "reloaded":cycle, "rss_kib":rss,
                "peak_rss_kib":high, "descriptors":descriptors, "threads":threads,
                "idle_mb":idle, "active_sessions":stats.active_sessions,
                "resident_models":stats.resident_models, "working_mb":stats.working_memory_reserved_mb,
                "peak_charge_mb":peak, "budget_mb":budget
            }),
            sample,
        )?;
        if cycle >= 2 && elapsed >= Duration::from_secs(seconds) {
            break;
        }
    }
    drop(model);
    drop(runtime);
    #[cfg(feature = "resource-audit")]
    std::thread::sleep(Duration::from_secs(5));
    let (rss, high, descriptors, threads) = host()?;
    let phase = if warmup { "baseline" } else { "teardown" };
    record(
        json!({"run_id":run_id, "owners":owners(), (phase):true, "rss_kib":rss, "peak_rss_kib":high,
                          "descriptors":descriptors, "threads":threads}),
        regions,
    )?;
    Ok(())
}
