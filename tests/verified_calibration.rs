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
