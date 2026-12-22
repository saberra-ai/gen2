use gen2::{FailureKind, planning::CatalogIndex};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

#[path = "../src/test_support/local_gguf.rs"]
mod fixtures;

fn fixture(dir: &Path) -> (std::path::PathBuf, [u8; 32]) {
    let path = fixtures::hybrid_header(dir);
    fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(4096)
        .unwrap();
    let digest = Sha256::digest(fs::read(&path).unwrap()).into();
    (path, digest)
}

#[test]
fn index_is_path_free_bounded_and_recoverable() {
    let dir = tempfile::tempdir().unwrap();
    let (path, digest) = fixture(dir.path());
    let install = || CatalogIndex::install(dir.path(), [(&path, digest)]);
    let pin = install().unwrap();
    assert_eq!(install().unwrap(), pin);
    assert!(CatalogIndex::install(dir.path(), [(&path, [0; 32])]).is_err());
    let index = CatalogIndex::open(dir.path(), pin).unwrap();
    assert!(index.candidate("model", &path, [0; 32]).is_err());
    let cache = dir.path().join(format!("{}.gen2-index", hex::encode(pin)));
    let bytes = fs::read_to_string(&cache).unwrap();
    assert!(!bytes.contains("synthetic-hybrid"));
    fs::write(&cache, &bytes[..bytes.len() / 2]).unwrap();
    assert!(CatalogIndex::open(dir.path(), pin).is_err());
    assert_eq!(install().unwrap(), pin);
    let updated = bytes.replace("\"version\":1", "\"version\":99");
    let other = Sha256::digest(updated.as_bytes());
    fs::write(
        dir.path()
            .join(format!("{}.gen2-index", hex::encode(other))),
        updated,
    )
    .unwrap();
    assert!(CatalogIndex::open(dir.path(), other.into()).is_err());
    let previous = CatalogIndex::open(dir.path(), pin).unwrap();
    let _ = previous.candidate("restored", path, digest).unwrap();
}

#[test]
fn a_failed_multi_file_install_leaves_the_previous_index_usable() {
    let dir = tempfile::tempdir().unwrap();
    let (path, digest) = fixture(dir.path());
    let pin = CatalogIndex::install(dir.path(), [(&path, digest)]).unwrap();
    let bad = dir.path().join("invalid.gguf");
    fs::write(&bad, b"bad").unwrap();
    assert!(
        CatalogIndex::install(
            dir.path(),
            [(&path, digest), (&bad, Sha256::digest(b"bad").into())]
        )
        .is_err()
    );
    assert!(CatalogIndex::open(dir.path(), pin).is_ok());
    fs::write(&path, b"short").unwrap();
    assert_eq!(
        CatalogIndex::open(dir.path(), pin)
            .unwrap()
            .candidate("bad", path, digest)
            .err()
            .unwrap()
            .failure_kind(),
        FailureKind::InvalidRequest
    );
}

#[test]
fn index_rejects_oversized_inputs_and_shares_duplicate_headers() {
    let dir = tempfile::tempdir().unwrap();
    let (path, digest) = fixture(dir.path());
    let install =
        |count| CatalogIndex::install(dir.path(), std::iter::repeat_n((&path, digest), count));
    assert!(install(0).is_err());
    let pin = install(1).unwrap();
    assert_eq!(install(256).unwrap(), pin);
    assert!(install(257).is_err());
    let bytes = vec![0u8; 4 * 1024 * 1024 + 1];
    let hash = Sha256::digest(&bytes);
    fs::write(
        dir.path().join(format!("{}.gen2-index", hex::encode(hash))),
        bytes,
    )
    .unwrap();
    assert!(CatalogIndex::open(dir.path(), hash.into()).is_err());
}

#[cfg(feature = "backend-llamacpp")]
#[test]
fn indexed_plan_rechecks_file_identity_after_preview() -> gen2::Result<()> {
    let dir = tempfile::tempdir().unwrap();
    let (path, digest) = fixture(dir.path());
    let pin = CatalogIndex::install(dir.path(), [(&path, digest)])?;
    let index = CatalogIndex::open(dir.path(), pin)?;
    let rt = gen2::Runtime::builder()
        .resident_memory_budget_mb(8192)
        .build()?;
    let candidate = index.candidate("approved", &path, digest)?;
    let plan = rt.auto().candidates([candidate]).context(2048).plan()?;
    let replacement = dir.path().join("replaced.gguf");
    fs::write(&replacement, [1u8; 4096]).unwrap();
    fs::rename(replacement, &path).unwrap();
    assert_eq!(
        plan.load().unwrap_err().failure_kind(),
        FailureKind::InvalidRequest
    );
    assert!(rt.models().is_empty());
    Ok(())
}

#[cfg(feature = "backend-llamacpp")]
#[test]
fn planning_uses_the_index_but_commit_checks_the_winner_before_loading() -> gen2::Result<()> {
    use gen2::{
        Runtime,
        planning::{Candidate, Task},
    };
    let dir = tempfile::tempdir().unwrap();
    let (path, digest) = fixture(dir.path());
    let pin = CatalogIndex::install(dir.path(), [(&path, digest)])?;
    let eager = Candidate::verified_local("winner", &path, digest)?;
    let rt = Runtime::builder().resident_memory_budget_mb(8192).build()?;
    let preview = rt.auto().candidates([eager]).context(2048).explain()?;
    let index = CatalogIndex::open(dir.path(), pin)?;
    let broken = dir.path().join("wrong-content.gguf");
    fs::write(&broken, [0u8; 4096]).unwrap();
    let wrong = index.candidate("changed", &broken, digest)?;
    let first = index.candidate("winner", &path, digest)?;
    let request = rt
        .auto()
        .task(Task::Assistant)
        .candidates([
            first.quality(Task::Assistant, 95),
            wrong.clone().quality(Task::Assistant, 30),
        ])
        .context(2048);
    let plan = request.explain()?;
    assert_eq!(plan.selected(), Some("winner"));
    assert!(
        plan.candidates
            .iter()
            .all(|a| a.reasons.is_empty() && a.verified_sha256.is_none())
    );
    // A live process budget can change by a page between inspections.
    // Compare every geometry and charge field after verifying both fit.
    let charge = |candidate: &gen2::planning::Alternative| {
        let mut memory = candidate
            .admission
            .as_ref()
            .unwrap()
            .snapshot
            .memory
            .clone();
        assert!(memory.total_mb <= memory.admission_budget_mb);
        memory.admission_budget_mb = 0;
        memory
    };
    assert_eq!(charge(&plan.candidates[1]), charge(&preview.candidates[0]));
    let error = rt
        .auto()
        .candidates([wrong])
        .context(2048)
        .load()
        .unwrap_err();
    assert_eq!(error.failure_kind(), FailureKind::InvalidRequest);
    fs::remove_file(&path).unwrap();
    assert_eq!(
        request.load().unwrap_err().failure_kind(),
        FailureKind::InvalidRequest
    );
    assert!(rt.models().is_empty());
    Ok(())
}

#[cfg(feature = "backend-llamacpp")]
#[test]
#[ignore = "requires PIO_TEST_MODEL on local storage"]
fn selected_file_is_verified_and_unused_payloads_are_skipped() -> gen2::Result<()> {
    use gen2::{Runtime, planning::Task};
    use std::io::Read;
    let dir = tempfile::tempdir().unwrap();
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let mut file = fs::File::open(&path).unwrap();
    let mut hash = Sha256::new();
    let mut buf = [0; 65536];
    loop {
        let n = file.read(&mut buf).unwrap();
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    let digest = hash.finalize().into();
    let pin = CatalogIndex::install(dir.path(), [(&path, digest)])?;
    let index = CatalogIndex::open(dir.path(), pin)?;
    let invalid = dir.path().join("unused.gguf");
    fs::File::create(&invalid)
        .unwrap()
        .set_len(file.metadata().unwrap().len())
        .unwrap();
    let rt = Runtime::builder()
        .catalog([
            index
                .candidate("primary", &path, digest)?
                .quality(Task::Assistant, 100),
            index
                .candidate("unused", &invalid, digest)?
                .quality(Task::Assistant, 1),
        ])
        .build()?;
    let request = || rt.auto().task(Task::Assistant).context(2048);
    let plan = request().plan()?;
    let model = plan.load()?;
    assert_eq!(plan.load()?.id(), model.id());
    assert!(
        model
            .generate("Hello")
            .max_tokens(4)
            .greedy()
            .run()?
            .usage()
            .completion_tokens
            > 0
    );
    let later = request().explain()?;
    if cfg!(unix) {
        assert_eq!(
            later.candidates[0].verified_sha256,
            Some(hex::encode(digest))
        );
    }
    assert!(later.candidates[1].verified_sha256.is_none());
    assert_eq!(rt.models().len(), 1);
    Ok(())
}

#[test]
fn descriptors_distinguish_approval_from_native_placement() {
    use gen2::planning::Candidate;
    let dir = tempfile::tempdir().unwrap();
    let (path, digest) = fixture(dir.path());
    let candidate = Candidate::verified_local("fixture", &path, digest)
        .unwrap()
        .gpu_layers(12);
    let view = candidate.descriptor().unwrap();
    assert_eq!(view.file_bytes, Some(4096));
    assert_eq!(view.expected_sha256, Some(hex::encode(digest)));
    assert_eq!(view.requested_gpu_layers, Some(12));
    assert!(view.architecture.is_some());
    assert!(view.offloaded_layers.is_none() && !view.resident);
    fs::write(path, b"changed").unwrap();
    assert!(candidate.descriptor().is_err());
}
