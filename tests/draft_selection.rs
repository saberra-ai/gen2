#![cfg(feature = "llama-dflash2")]

use gen2::{
    Runtime,
    advanced::generation::{DFlash2Config, Settings},
    model::RequestCapabilities as Caps,
    planning::{Candidate, Reason, Speculation},
};
#[path = "../src/test_support/local_gguf.rs"]
mod fixtures;

#[test]
fn automatic_catalog_does_not_inherit_an_unpaired_global_draft() {
    let primary = tempfile::tempdir().unwrap();
    let other = tempfile::tempdir().unwrap();
    let target = fixtures::hybrid_header(primary.path());
    let draft = fixtures::hybrid_header(other.path());
    let mut settings = Settings::default();
    settings.system.dflash2 = Some(DFlash2Config {
        model_path: draft.clone(),
        max_tokens: 5,
    });
    let runtime = Runtime::builder()
        .settings(settings)
        .resident_memory_budget_mb(8192)
        .catalog([
            Candidate::local("plain", &target),
            Candidate::local("paired", &target).dflash2(&draft, 5),
        ])
        .build()
        .unwrap();
    let pinned = runtime.load_with(&target).explain().unwrap();
    assert_eq!(pinned.candidates[0].speculation, Speculation::DFlash2);
    let ordinary = runtime
        .auto()
        .require(Caps::EXACT_CONTEXT)
        .explain()
        .unwrap();
    assert_eq!(ordinary.selected(), Some("plain"), "{ordinary}");
    let require_draft = runtime
        .auto()
        .speculation(Speculation::DFlash2)
        .explain()
        .unwrap();
    assert_eq!(require_draft.selected(), Some("paired"));
    let plain = require_draft
        .candidates
        .iter()
        .find(|a| a.id == "plain")
        .unwrap();
    assert_eq!(plain.reasons, [Reason::IncompatibleDraft]);
    assert!(runtime.models().is_empty());
}

#[test]
fn historical_pair_pays_for_draft_residency_and_obeys_constraints() {
    use gen2::planning::{Costs, Preference, Task};
    use std::time::Duration;

    let primary = tempfile::tempdir().unwrap();
    let other = tempfile::tempdir().unwrap();
    let target = fixtures::hybrid_header(primary.path());
    let draft = fixtures::hybrid_header(other.path());
    let runtime = Runtime::builder()
        .max_active_sessions(1)
        .resident_memory_budget_mb(8192)
        .build()
        .unwrap();
    let choice = |setup: u64, length| {
        let variant = |name, first, rate: f64| {
            Candidate::local(name, &target)
                .quality(Task::Assistant, 90)
                .costs(Costs {
                    first_visible: Duration::from_millis(first),
                    per_token: Duration::from_secs_f64(1.0 / rate),
                    energy_microjoules: None,
                })
        };
        runtime
            .auto()
            .candidates([
                variant("plain", 650, 13.98),
                variant("paired", 977 + setup, 21.04).dflash2(&draft, 5),
            ])
            .task(Task::Assistant)
            .min_quality(80)
            .context(2048)
            .expected_output_tokens(length)
    };
    for (extra, tokens, id) in [
        (0, 14, "plain"),
        (0, 15, "paired"),
        (500, 35, "plain"),
        (500, 36, "paired"),
    ] {
        let preview = choice(extra, tokens).explain().unwrap();
        assert_eq!(preview.selected(), Some(id), "{preview}");
    }
    let preview = choice(0, 100)
        .first_visible_target(Duration::from_millis(800))
        .explain()
        .unwrap();
    assert_eq!(preview.selected(), Some("plain"));
    let pair = &preview.candidates[0];
    assert_eq!(pair.id, "paired");
    assert_eq!(pair.outranked_by, Some(Preference::FirstVisibleTarget));
    assert_eq!(pair.draft_width, Some(5));
    let charge = |index: usize| {
        preview.candidates[index]
            .admission
            .as_ref()
            .unwrap()
            .snapshot
            .memory
            .total_mb
    };
    assert!(charge(0) > charge(1));
    let tight = choice(0, 100)
        .memory_budget_mb(charge(1))
        .explain()
        .unwrap();
    assert_eq!(tight.selected(), Some("plain"));
    assert!(tight.candidates[0].reasons.contains(&Reason::MemoryLimit));
    for requirement in [
        Caps::REQUEST_SCHEMA,
        Caps::ADAPTIVE_PREFILL,
        Caps::SNAPSHOT_RESTORE,
        Caps::GRAMMAR,
    ] {
        let plan = choice(0, 100).require(requirement).explain().unwrap();
        assert_eq!(plan.selected(), Some("plain"));
        assert_eq!(plan.candidates[0].reasons, [Reason::Capability]);
    }
    let disabled = choice(0, 100)
        .speculation(Speculation::Off)
        .explain()
        .unwrap();
    assert_eq!(disabled.selected(), Some("plain"));
    assert_eq!(disabled.candidates[0].reasons, [Reason::IncompatibleDraft]);
    assert!(runtime.models().is_empty());
}

#[test]
fn verified_pair_rejects_changed_draft_before_admission() {
    use sha2::{Digest, Sha256};
    let fixture = |dir: &std::path::Path, size| {
        let path = fixtures::hybrid_header(dir);
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(size)
            .unwrap();
        let digest: [u8; 32] = Sha256::digest(std::fs::read(&path).unwrap()).into();
        (path, digest)
    };
    let primary = tempfile::tempdir().unwrap();
    let other = tempfile::tempdir().unwrap();
    let (target, target_hash) = fixture(primary.path(), 4096);
    let (draft, draft_hash) = fixture(other.path(), 8192);
    assert!(
        Candidate::local("base", &target)
            .verified_dflash2(&draft, 5, draft_hash)
            .is_err()
    );
    let base = Candidate::verified_local("base", &target, target_hash).unwrap();
    assert!(
        base.clone()
            .verified_dflash2(&draft, 5, target_hash)
            .is_err()
    );
    let pair = base.verified_dflash2(&draft, 5, draft_hash).unwrap();
    let runtime = Runtime::builder().catalog([pair]).build().unwrap();
    let frozen = runtime.auto().context(2048).plan().unwrap();
    std::fs::write(&draft, b"changed").unwrap();
    let fresh = runtime.auto().context(2048).explain().unwrap();
    assert_eq!(fresh.selected(), None);
    assert_eq!(fresh.candidates[0].reasons, [Reason::StaleEvidence]);
    assert!(matches!(
        runtime.load_plan(&frozen),
        Err(gen2::Error::InvalidRequest(_))
    ));
    assert!(runtime.models().is_empty());
}
