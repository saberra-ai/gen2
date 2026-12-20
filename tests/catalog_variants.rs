#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Model, Runtime,
    model::ThinkingMode,
    planning::{Candidate, KvType, Task},
};
use std::env;

const CONTEXT: u32 = 2048;
// Both pinned models have 28 attention layers and one output layer.
const METAL: u32 = 29;

fn generate(model: &Model) {
    let reply = model
        .generate("Name a fruit.")
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(8)
        .run()
        .unwrap();
    assert!(reply.usage().completion_tokens > 0);
    assert!(!reply.text().trim().is_empty());
}

#[test]
#[ignore = "requires Metal and PIO_TEST_MODEL matching GEN2_FIRST_TEXT_MODEL"]
fn verified_variants_keep_distinct_residency_and_kv_charges() {
    let path = env::var_os("PIO_TEST_MODEL").unwrap();
    let name = env::var("GEN2_FIRST_TEXT_MODEL").unwrap();
    assert!(matches!(
        name.as_str(),
        "qwen3-0.6b" | "llama-3.2-3b-instruct"
    ));
    let pins: serde_json::Value =
        serde_json::from_str(include_str!("../benches/fixtures/embedded/models.json")).unwrap();
    let digest = hex::decode(pins[&name]["sha256"].as_str().unwrap())
        .unwrap()
        .try_into()
        .unwrap();
    let variants = [
        ("metal-q8", METAL, KvType::Q8),
        ("metal-f16", METAL, KvType::F16),
        ("cpu-f16", 0, KvType::F16),
    ];
    let catalog = variants.map(|(id, layers, kv)| {
        Candidate::verified_local(id, &path, digest)
            .unwrap()
            .gpu_layers(layers)
            .kv_type(kv)
    });
    let build = |budget| {
        Runtime::builder()
            .max_active_sessions(1)
            .resident_memory_budget_mb(budget)
            .catalog(catalog.clone())
            .build()
            .unwrap()
    };
    let runtime = build(12288);
    let request = || runtime.auto().task(Task::Assistant).context(CONTEXT);
    assert!(request().gpu_layers(0).kv_type(KvType::Q8).plan().is_err());

    // With all variants cold and no cost or quality difference, the
    // smaller KV allocation wins. Reuse that choice via explicit pins.
    let automatic = request().plan().unwrap();
    assert_eq!(automatic.explanation().selected(), Some("metal-q8"));

    let allowed = automatic
        .explanation()
        .candidates
        .iter()
        .find(|c| c.id == "metal-q8")
        .unwrap()
        .admission
        .as_ref()
        .unwrap()
        .snapshot
        .memory
        .total_mb;
    assert_eq!(
        request()
            .memory_budget_mb(allowed)
            .explain()
            .unwrap()
            .selected(),
        Some("metal-q8")
    );
    assert!(request().memory_budget_mb(allowed - 1).plan().is_err());
    assert!(
        request()
            .memory_budget_mb(allowed)
            .kv_type(KvType::F16)
            .plan()
            .is_err()
    );
    for budget in [allowed - 1, allowed] {
        let tight = build(budget);
        let result = tight.auto().task(Task::Assistant).context(CONTEXT).load();
        if budget < allowed {
            assert!(result.is_err());
            assert!(tight.models().is_empty());
            assert_eq!(tight.residency().resident_mb(), 0);
        } else {
            let model = result.unwrap();
            assert_eq!(tight.residency().resident_mb(), budget);
            assert_eq!(model.info().offload.unwrap().layers, METAL);
            generate(&model);
            println!("{name} reply at resident budget {budget} MiB");
        }
    }

    let mut ids = Vec::new();
    let mut total = 0;
    for (id, layers, kv) in variants {
        let pinned = request().gpu_layers(layers).kv_type(kv);
        let plan = pinned.plan().unwrap();
        let explanation = plan.explanation();
        assert_eq!(explanation.selected(), Some(id));
        let eligible: Vec<_> = explanation
            .candidates
            .iter()
            .filter(|a| a.reasons.is_empty() && a.admission.is_some())
            .collect();
        assert_eq!(eligible.len(), 1);
        let chosen = eligible[0];
        assert!(!chosen.resident);
        let preview = &chosen.admission.as_ref().unwrap().snapshot.memory;

        // Both models use 8 KV heads of width 128 for keys and values.
        // Q8_0 stores a two-byte scale with every 32 one-byte elements.
        let elements = u64::from(CONTEXT) * 28 * 8 * 128 * 2;
        let bytes = match kv {
            KvType::F16 => elements * 2,
            KvType::Q8 => elements / 32 * 34,
        };
        let context_mb = bytes.div_ceil(1024 * 1024);
        assert_eq!(preview.context_mb, context_mb);
        let model = if kv == KvType::Q8 {
            automatic.load().unwrap()
        } else {
            plan.load().unwrap()
        };
        let memory = model.memory_plan().unwrap();
        assert_eq!(memory.context_mb, context_mb);
        assert_eq!(memory.total_mb, preview.total_mb);
        let offload = model.info().offload.unwrap();
        assert_eq!(offload.layers, layers);
        if layers == METAL {
            assert_eq!(offload.backend.as_deref(), Some("MTL"));
        }
        assert!(!ids.contains(&model.id()));
        ids.push(model.id());
        total += memory.total_mb;
        assert_eq!(runtime.residency().resident_mb(), total);
        println!(
            "{name} {id} model={:?} layers={layers} kv={kv:?} context_mb={context_mb} plan_mb={} ledger_mb={total}",
            model.id(),
            memory.total_mb
        );
        generate(&model);

        let reused = pinned.load().unwrap();
        assert_eq!(reused.id(), model.id());
        assert_eq!(runtime.residency().resident_mb(), total);

        runtime.evict(&model).unwrap();
        assert_eq!(runtime.residency().resident_mb(), total - memory.total_mb);
        let restored = plan.load().unwrap();
        assert_eq!(restored.id(), model.id());
        assert_eq!(restored.memory_plan().unwrap().context_mb, context_mb);
        assert_eq!(restored.info().offload.unwrap().layers, layers);
        assert_eq!(runtime.residency().resident_mb(), total);
        generate(&restored);
    }
}

#[path = "../src/test_support/local_gguf.rs"]
mod fixtures;

#[test]
fn variant_evidence_cannot_follow_a_conflicting_pin() {
    use gen2::planning::{CalibrationScope, Costs, Reason};
    use sha2::{Digest, Sha256};
    use std::time::Duration;
    let dir = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(dir.path());
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(4096)
        .unwrap();
    let digest = Sha256::digest(std::fs::read(&path).unwrap()).into();
    let variant = |id, layers, kv, score, ms| {
        Candidate::verified_local(id, &path, digest)
            .unwrap()
            .gpu_layers(layers)
            .kv_type(kv)
            .quality(Task::Assistant, score)
            .costs(Costs {
                first_visible: Duration::from_millis(ms),
                per_token: Duration::from_millis(10),
                energy_microjoules: None,
            })
    };
    let small = variant("small", 12, KvType::Q8, 87, 70);
    let full = variant("full", 12, KvType::F16, 95, 140);
    let cpu = variant("cpu", 0, KvType::F16, 94, 300);
    let scope = CalibrationScope {
        device: "fixture",
        workload: "chat",
    };
    let rt = Runtime::builder()
        .resident_memory_budget_mb(4096)
        .build()
        .unwrap();
    for catalog in [
        [small.clone(), full.clone(), cpu.clone()],
        [cpu, full, small],
    ] {
        let request = || {
            rt.auto()
                .candidates(catalog.clone())
                .task(Task::Assistant)
                .context(CONTEXT)
                .expected_output_tokens(8)
        };
        use gen2::advanced::runtime::{GpuBackend, HardwareProfile};
        if HardwareProfile::cached().gpu_backend == GpuBackend::Cpu {
            assert_eq!(request().explain().unwrap().selected(), Some("cpu"));
            assert!(request().gpu_layers(12).plan().is_err());
            continue;
        }
        let target = || request().first_visible_target(Duration::from_millis(100));
        assert_eq!(request().explain().unwrap().selected(), Some("full"));
        assert_eq!(target().explain().unwrap().selected(), Some("small"));
        assert_eq!(
            target().min_quality(90).explain().unwrap().selected(),
            Some("full")
        );
        assert_eq!(
            target().kv_type(KvType::F16).explain().unwrap().selected(),
            Some("full")
        );
        let pinned = target().gpu_layers(0).kv_type(KvType::F16);
        let preview = pinned.explain().unwrap();
        assert_eq!(preview.selected(), Some("cpu"));
        let small = preview.candidates.iter().find(|c| c.id == "small").unwrap();
        assert_eq!(small.reasons, [Reason::GpuLayers, Reason::KvType]);
        assert!(small.admission.is_none());
        assert!(pinned.calibration_key(scope, "small").is_err());
        assert!(
            pinned
                .gpu_layers(12)
                .kv_type(KvType::Q8)
                .min_quality(90)
                .plan()
                .is_err()
        );
        let first = request().calibration_key(scope, "full").unwrap();
        for id in ["cpu", "small"] {
            let key = request().calibration_key(scope, id).unwrap();
            assert_eq!(first.workload, key.workload);
            assert_ne!(first.variant, key.variant);
        }
    }
    assert!(rt.models().is_empty());
}

#[test]
fn runtime_defaults_constrain_variants_and_explain_inherited_layouts() {
    use gen2::advanced::generation::Settings;
    let dir = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(dir.path());
    let mut defaults = Settings::default();
    defaults.system.gpu_layers = Some(0);
    defaults.system.kv_cache_type = Some("f16".into());
    let rt = Runtime::builder()
        .settings(defaults)
        .resident_memory_budget_mb(4096)
        .catalog([
            Candidate::local("fixed", &path)
                .gpu_layers(9)
                .kv_type(KvType::Q8),
            Candidate::local("inherited", &path),
        ])
        .build()
        .unwrap();
    let excessive = rt.load_with(&path).gpu_layers(18).explain().unwrap();
    assert_eq!(
        excessive.candidates[0].reasons,
        [gen2::planning::Reason::GpuLayers]
    );
    let preview = rt.auto().context(CONTEXT).explain().unwrap();
    assert_eq!(preview.selected(), Some("inherited"));
    let inherited = preview
        .candidates
        .iter()
        .find(|c| c.id == "inherited")
        .unwrap();
    assert_eq!(inherited.gpu_layers, Some(0));
    assert_eq!(inherited.kv_type, Some(KvType::F16));
    assert!(preview.to_string().contains("GPU layers  0"));
    assert!(preview.to_string().contains("KV storage  F16"));
    let pinned = rt.load_with(&path).context(CONTEXT).explain().unwrap();
    assert_eq!(
        inherited.admission.as_ref().unwrap().snapshot.memory,
        pinned.candidates[0]
            .admission
            .as_ref()
            .unwrap()
            .snapshot
            .memory
    );
}

#[test]
fn each_registration_checks_its_own_approval_for_a_shared_path() {
    let directory = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(directory.path());
    let before = Candidate::local("before", &path).quality(Task::Assistant, 99);
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(4096)
        .unwrap();
    let after = Candidate::local("after", &path).quality(Task::Assistant, 80);
    let rt = Runtime::builder().catalog([before, after]).build().unwrap();
    let preview = rt
        .auto()
        .task(Task::Assistant)
        .context(CONTEXT)
        .explain()
        .unwrap();
    assert_eq!(preview.selected(), Some("after"));
    let prior = preview
        .candidates
        .iter()
        .find(|v| v.id == "before")
        .unwrap();
    assert_eq!(prior.reasons, [gen2::planning::Reason::StaleEvidence]);
    assert!(prior.admission.is_none());
}

#[cfg(unix)]
#[test]
fn retargeting_one_alias_does_not_refresh_the_other_registered_path() {
    use std::os::unix::fs::symlink;
    let directory = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(directory.path());
    let other = tempfile::tempdir().unwrap();
    let second = fixtures::hybrid_header(other.path());
    let link = directory.path().join("preferred.gguf");
    symlink(&path, &link).unwrap();
    let rt = Runtime::builder()
        .catalog([
            Candidate::local("linked", &link).quality(Task::Assistant, 95),
            Candidate::local("direct", &path).quality(Task::Assistant, 90),
        ])
        .build()
        .unwrap();
    let request = || rt.auto().task(Task::Assistant).context(CONTEXT);
    let frozen = request();
    assert_eq!(frozen.explain().unwrap().selected(), Some("linked"));
    std::fs::remove_file(&link).unwrap();
    symlink(second, &link).unwrap();
    assert_eq!(frozen.explain().unwrap().selected(), Some("linked"));
    let preview = request().explain().unwrap();
    assert_eq!(preview.selected(), Some("direct"));
    let linked = preview
        .candidates
        .iter()
        .find(|v| v.id == "linked")
        .unwrap();
    assert_eq!(linked.reasons, [gen2::planning::Reason::StaleEvidence]);
    assert!(linked.admission.is_none());
    assert!(rt.models().is_empty());
}

#[test]
fn q8_requires_flash_attention_even_when_the_cache_would_fit() {
    use gen2::{advanced::generation::Settings, planning::Reason};
    let dir = tempfile::tempdir().unwrap();
    let path = fixtures::hybrid_header(dir.path());
    let mut defaults = Settings::default();
    defaults.system.flash_attn = Some(false);
    let runtime = Runtime::builder()
        .settings(defaults)
        .resident_memory_budget_mb(4096)
        .catalog([
            Candidate::local("small", &path).kv_type(KvType::Q8),
            Candidate::local("full", &path).kv_type(KvType::F16),
        ])
        .build()
        .unwrap();
    let preview = runtime.auto().context(CONTEXT).explain().unwrap();
    assert_eq!(preview.selected(), Some("full"));
    let explicit = runtime
        .load_with(&path)
        .context(CONTEXT)
        .kv_type(KvType::Q8);
    assert!(explicit.plan().is_err());
    for plan in [preview, explicit.explain().unwrap()] {
        let compact = plan
            .candidates
            .iter()
            .find(|c| c.kv_type == Some(KvType::Q8))
            .unwrap();
        assert_eq!(
            compact.reasons,
            [Reason::InvalidSettings, Reason::Q8RequiresFlashAttention]
        );
        assert!(compact.admission.is_none());
        assert!(plan.to_string().contains("Q8RequiresFlashAttention"));
    }
    assert!(runtime.models().is_empty());
}
