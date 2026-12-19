use crate::{
    Runtime, Session,
    kv::{KvCachePolicy, KvMiss, KvReuse},
    model::ThinkingMode,
    planning::{PrewarmStatus, ResumeChoice, ResumeCosts},
};
use serde::Serialize;
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Clone, Copy, Serialize, serde::Deserialize)]
struct Sample {
    cold_us: u64,
    disk_us: u64,
    prepared_us: u64,
    read_us: u64,
    worker_us: u64,
}

#[test]
#[ignore = "requires a qualified PIO_TEST_MODEL and new GEN2_RESUME_OUTPUT"]
fn native_resume_costs() {
    let path = PathBuf::from(std::env::var_os("PIO_TEST_MODEL").unwrap());
    let output = std::env::var_os("GEN2_RESUME_OUTPUT").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let (history, file) = seed(&path, dir.path());
    let file = &file;
    let original = fs::read(file).unwrap();
    let mut samples = Vec::new();
    let mut tokens = None;
    let mut expected = None;
    let mut decisions = None;
    for trial in 0..6 {
        let mut visible = [0; 3];
        let mut read_us = 0;
        let mut worker_us = 0;
        for step in 0..3 {
            let route = (step + trial) % 3;
            fs::write(file, &original).unwrap();
            let model = open(&path, dir.path(), BUDGET);
            let mut session = serde_json::from_slice(&history).unwrap();
            let hint = model.prewarm(&session);
            if route == 2 {
                let receipt = hint.prepare();
                assert_eq!(receipt.status, PrewarmStatus::Prepared);
                assert_eq!(receipt.bytes, original.len() as u64);
                worker_us = receipt.elapsed_us;
                read_us = hint.explain().last_prepare_us.unwrap();
                fs::remove_file(file).unwrap();
            }
            let turn = model
                .turn(&mut session)
                .input("What is the code word?")
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(4);
            let turn = if route == 0 {
                turn.resume_costs(ResumeCosts {
                    cold_prefill_us: 0,
                    restore_us: 0,
                    prepare_us: None,
                })
            } else {
                turn
            };
            let response = turn.run().unwrap();
            let report = response.execution_report().unwrap();
            visible[route] = report.first_visible_us.unwrap();
            assert!(!response.text().is_empty());
            assert_eq!(
                expected.get_or_insert_with(|| response.text()),
                &response.text()
            );
            match (route, report.kv_reuse) {
                (0, Some(KvReuse::Miss(KvMiss::PredictedCost))) => (),
                (1 | 2, Some(KvReuse::ExactRestore(n))) if n > 0 => {
                    assert_eq!(*tokens.get_or_insert(n), n)
                }
                _ => panic!("unmatched route {route} {:?}", report.kv_reuse),
            }
        }
        samples.push(Sample {
            cold_us: visible[0],
            disk_us: visible[1],
            prepared_us: visible[2],
            read_us,
            worker_us,
        });
        if trial == 2 {
            decisions = Some(project(&samples, original.len() as u64));
        }
    }
    let plans = decisions.unwrap();
    let lead = plans[1].lead_us;
    let late = samples[3..].iter().filter(|s| s.worker_us > lead).count();
    let adjusted: Vec<_> = samples[3..]
        .iter()
        .map(|s| s.prepared_us + s.worker_us.saturating_sub(lead))
        .collect();
    let record = serde_json::json!({
        "offline_replay":true, "file_removed_after_prepare":true,
        "late_workers":late, "adjusted_holdout_us":adjusted,
        "version":1, "artifact":hex::encode(crate::planning::artifact_digest(&path).unwrap()),
        "native":include_str!("../../../vendor/llama-cpp-sys-2/native-revision").trim(),
        "context":2048, "gpu_layers":0, "tokens_skipped":tokens, "replies_matched":true,
        "calibration":samples[..3], "plans":plans, "holdout":samples[3..],
    });
    serde_json::to_writer_pretty(fs::File::create_new(output).unwrap(), &record).unwrap();
}

const BUDGET: u64 = 128 * 1024 * 1024;
fn project(samples: &[Sample], bytes: u64) -> [crate::planning::ResumePlan; 2] {
    assert_eq!(samples.len(), 3);
    let budget = BUDGET;
    let median = |f: fn(&Sample) -> u64| {
        let mut values = samples.iter().map(f).collect::<Vec<_>>();
        values.sort_unstable();
        values[1]
    };
    let costs = ResumeCosts {
        cold_prefill_us: median(|s| s.cold_us),
        restore_us: median(|s| s.prepared_us),
        prepare_us: Some(median(|s| s.read_us)),
    };
    let snapshot = || crate::planning::Snapshot {
        disk_enabled: true,
        bytes: Some(bytes),
        peak: Some(bytes),
        reclaimable_limit_bytes: budget,
        ..Default::default()
    };
    let now = snapshot().evaluate(costs, 0, budget, PrewarmStatus::Eligible);
    let ahead = snapshot().evaluate(
        costs,
        median(|s| s.worker_us),
        budget,
        PrewarmStatus::Eligible,
    );
    assert_ne!(now.choice, ResumeChoice::Probe);
    assert_ne!(ahead.choice, ResumeChoice::Probe);
    [now, ahead]
}

#[test]
fn replay_snapshot_choices_with_worker_overruns() {
    use serde_json::Value;
    let fixtures: Value = serde_json::from_str(include_str!(
        "../../../benches/fixtures/embedded/models.json"
    ))
    .unwrap();
    for (model, raw, skipped, medians, wins) in [
        (
            "qwen3-0.6b",
            include_str!("../../../benches/results/embedded/qwen-resume.json"),
            508,
            [1206946, 123666, 96608],
            3,
        ),
        (
            "llama-3.2-3b-instruct",
            include_str!("../../../benches/results/embedded/llama-resume.json"),
            534,
            [7194990, 212798, 184057],
            3,
        ),
    ] {
        let run: Value = serde_json::from_str(raw).unwrap();
        assert_eq!(run["artifact"], fixtures[model]["sha256"]);
        assert_eq!(run["tokens_skipped"], skipped);
        assert_eq!(run["file_removed_after_prepare"], true);
        assert_eq!(run["replies_matched"], true);
        let calibration: [Sample; 3] = serde_json::from_value(run["calibration"].clone()).unwrap();
        let holdout: [Sample; 3] = serde_json::from_value(run["holdout"].clone()).unwrap();
        let size = run["plans"][0]["snapshot_bytes"].as_u64().unwrap();
        let plans = project(&calibration, size);
        assert_eq!(serde_json::to_value(plans).unwrap(), run["plans"]);
        let lead = plans[1].lead_us;
        assert_eq!(
            run["late_workers"],
            holdout.iter().filter(|s| s.worker_us > lead).count()
        );
        let adjusted = holdout.map(|s| s.prepared_us + s.worker_us.saturating_sub(lead));
        assert_eq!(run["adjusted_holdout_us"], serde_json::json!(adjusted));
        let median = |mut times: [u64; 3]| {
            times.sort_unstable();
            times[1]
        };
        assert_eq!(
            [
                median(holdout.map(|s| s.cold_us)),
                median(holdout.map(|s| s.disk_us)),
                median(adjusted)
            ],
            medians
        );
        let score = holdout
            .iter()
            .zip(adjusted)
            .filter(|(s, t)| *t < s.cold_us.min(s.disk_us))
            .count();
        assert_eq!(score, wins);
        assert!(holdout.iter().all(|s| s.disk_us < s.cold_us));
    }
}

fn open(path: &Path, dir: &Path, budget: u64) -> crate::Model {
    let runtime = Runtime::builder()
        .max_active_sessions(1)
        .execution_history(2)
        .kv_cache(KvCachePolicy::memory("test", budget).with_disk(dir, BUDGET))
        .build()
        .unwrap();
    runtime
        .load_with(path)
        .context(2048)
        .gpu_layers(0)
        .load()
        .unwrap()
}

fn seed(path: &Path, dir: &Path) -> (Vec<u8>, PathBuf) {
    let model = open(path, dir, BUDGET);
    let mut session = Session::new();
    model
        .turn(&mut session)
        .input(format!(
            "{}The code word is river. Say OK.",
            "This is a quiet room. ".repeat(75)
        ))
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(16)
        .run()
        .unwrap();
    let history = serde_json::to_vec(&session).unwrap();
    assert_eq!(model.runtime().kv_cache_stats().saves, 1);
    drop(model);
    let files: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .flat_map(|e| fs::read_dir(e.unwrap().path()).unwrap())
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "piokv"))
        .collect();
    let [file] = files.as_slice() else {
        panic!("expected one snapshot")
    };
    (history, file.clone())
}

#[test]
#[ignore = "requires a qualified PIO_TEST_MODEL"]
fn native_interrupted_prewarm() {
    use super::interruptions::during_read;
    use crate::planning::{HostSignals, Pressure, Thermal};
    use std::time::Instant;

    let path = PathBuf::from(std::env::var_os("PIO_TEST_MODEL").unwrap());
    let dir = tempfile::tempdir().unwrap();
    let (history, file) = seed(&path, dir.path());
    let original = fs::read(&file).unwrap();
    let size = original.len() as u64;
    let costs = ResumeCosts {
        cold_prefill_us: u64::MAX,
        restore_us: 1,
        prepare_us: None,
    };
    let mut reference = None;
    for copies in [1, 2] {
        fs::write(&file, &original).unwrap();
        let model = open(&path, dir.path(), copies * size);
        let runtime = model.runtime();
        let mut chat = serde_json::from_slice(&history).unwrap();
        let hint = model.prewarm(&chat);
        let check = |hint: &crate::planning::Prewarm, action: &mut dyn FnMut()| {
            let report = during_read(hint, |n| {
                assert_eq!(n, 256 * 1024);
                assert_eq!(runtime.kv_cache_stats().memory_bytes, size);
                action();
                assert_eq!(runtime.kv_cache_stats().memory_bytes, size);
            });
            assert_eq!(report.status, PrewarmStatus::Revoked);
            assert_eq!(report.bytes, 0);
            assert_eq!(runtime.kv_cache_stats().memory_bytes, 0);
        };
        for event in ["pause", "thermal", "power", "background"] {
            check(&hint, &mut || {
                let mut busy = HostSignals::at(Instant::now());
                match event {
                    "pause" => busy.paused = true,
                    "thermal" => busy.thermal = Some(Thermal::Serious),
                    "power" => busy.power_saving = Some(true),
                    _ => busy.foreground = Some(false),
                }
                assert!(runtime.update_host_signals(busy));
                assert_eq!(hint.prepare().status, PrewarmStatus::HostBusy);
                assert!(runtime.update_host_signals(HostSignals::at(Instant::now())));
                assert_eq!(hint.explain().status, PrewarmStatus::CacheBusy);
            });
        }
        let abandoned = model.prewarm(&chat);
        check(&abandoned, &mut || abandoned.revoke());
        let probe = model.prewarm(&chat);
        assert_eq!(probe.prepare().status, PrewarmStatus::Prepared);
        drop(probe);
        assert_eq!(
            hint.plan_resume(costs, u64::MAX).choice,
            ResumeChoice::Prewarm
        );
        let mut reuse = None;
        check(&hint, &mut || {
            let turn = model
                .turn(&mut chat)
                .input("What is the code word?")
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(4)
                .resume_costs(costs);
            let reply = turn.run().unwrap();
            assert!(!reply.text().is_empty());
            assert_eq!(reference.get_or_insert_with(|| reply.text()), &reply.text());
            let report = reply.execution_report().unwrap();
            let plan = runtime.resume_plan(report.request_id).unwrap();
            assert_eq!(plan.prewarm_status, PrewarmStatus::CacheBusy);
            assert_eq!(plan.reclaimable_limit_bytes, (copies - 1) * size);
            reuse = report.kv_reuse;
            if copies == 1 {
                assert_eq!(plan.choice, ResumeChoice::Cold);
                assert_eq!(reuse, Some(KvReuse::Miss(KvMiss::Budget)));
            } else {
                assert_eq!(plan.choice, ResumeChoice::Exact);
                assert!(matches!(reuse, Some(KvReuse::ExactRestore(n)) if n > 0));
            }
        });
        check(&hint, &mut || {
            let mut busy = HostSignals::at(Instant::now());
            busy.pressure = Some(Pressure::Constrained);
            assert!(runtime.update_host_signals(busy));
            assert!(runtime.update_host_signals(HostSignals::at(Instant::now())));
            assert!(runtime.host_state().cooling_down);
        });
        let stats = runtime.kv_cache_stats().prewarm;
        assert_eq!(
            (
                stats.started,
                stats.aborted,
                stats.prepared,
                stats.discarded,
                stats.offered
            ),
            (8, 7, 1, 1, 0)
        );
        assert_eq!(stats.read_bytes, size + 7 * 256 * 1024);
        assert_eq!(stats.unused_bytes, stats.read_bytes);
        runtime.disable_kv_cache();
        assert_eq!(runtime.working_memory_reserved_mb(), 0);
        println!("budget_copies={copies} size={size} reuse={reuse:?} prewarm={stats:?}");
    }
}
