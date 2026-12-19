#[path = "../examples/offline_bundle/store.rs"]
mod store;

use anyhow::Result;
use std::{
    fs,
    path::{Path, PathBuf},
};

fn prepare(root: &Path, label: &str) -> Result<(PathBuf, String)> {
    let source = root.join(label);
    fs::create_dir(&source)?;
    let model = source.join("input.gguf");
    let executable = source.join("host");
    fs::write(&model, label)?;
    fs::write(&executable, b"fixture runtime")?;
    let plan = serde_json::json!({
        "weights": store::pin(&model)?,
        "license": "synthetic fixture",
    });
    let bundle = source.join("bundle");
    let digest = store::prepare(
        &plan.to_string(),
        &model,
        None,
        &executable,
        &bundle,
        |_| {
            Ok(store::Embedded {
                tokenizer: "fixture".into(),
                vocab: 10,
                template_sha256: "a".repeat(64),
            })
        },
    )?;
    Ok((bundle, digest))
}

#[test]
fn interruption_retry_and_rollback_never_expose_partial_weights() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("store");
    let (a, old) = prepare(dir.path(), "one")?;
    let (b, next) = prepare(dir.path(), "two")?;
    store::stage(&root, &a, &old, u64::MAX)?;
    store::activate(&root, &old)?;
    store::stage(&root, &b, &next, u64::MAX)?;
    assert_eq!(fs::read(store::open(&root, &old)?.weights)?, b"one");
    assert!(store::open(&root, &next).is_err());
    store::stage(&root, &b, &next, u64::MAX)?;
    store::activate(&root, &next)?;
    assert_eq!(fs::read(store::open(&root, &next)?.weights)?, b"two");
    store::activate(&root, &old)?;
    assert_eq!(fs::read(store::open(&root, &old)?.weights)?, b"one");
    Ok(())
}

#[test]
fn incomplete_corrupt_and_over_budget_updates_preserve_the_active_release() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("store");
    let (a, old) = prepare(dir.path(), "one")?;
    let (b, next) = prepare(dir.path(), "two")?;
    store::stage(&root, &a, &old, u64::MAX)?;
    store::activate(&root, &old)?;
    let full = store::stage(&root, &b, &next, 1).unwrap_err();
    assert_eq!(
        full.downcast_ref::<std::io::Error>().unwrap().kind(),
        std::io::ErrorKind::StorageFull
    );
    assert!(store::stage(&root, &b, &old, u64::MAX).is_err());
    assert!(store::stage(&root, &b, "../invalid", u64::MAX).is_err());
    fs::write(b.join("weights.gguf"), b"bad")?;
    assert!(
        store::stage(&root, &b, &next, u64::MAX)
            .unwrap_err()
            .to_string()
            .contains("checksum mismatch")
    );
    fs::write(b.join("weights.gguf"), b"two")?;
    fs::remove_file(b.join("runtime"))?;
    assert!(store::stage(&root, &b, &next, u64::MAX).is_err());
    assert!(store::activate(&root, &next).is_err());
    assert_eq!(fs::read(store::open(&root, &old)?.weights)?, b"one");
    Ok(())
}

#[test]
fn verify_before_open_and_rollback_including_runtime_and_metadata() -> Result<()> {
    for (file, bytes) in [
        ("weights.gguf", b"bad".as_slice()),
        ("runtime", b"fixture runtimX"),
        ("manifest.json", b"{}"),
    ] {
        let dir = tempfile::tempdir()?;
        let root = dir.path().join("store");
        let (bundle, pin) = prepare(dir.path(), "one")?;
        store::stage(&root, &bundle, &pin, u64::MAX)?;
        store::activate(&root, &pin)?;
        let installed = store::open(&root, &pin)?;
        assert_eq!(installed.runtime, store::pin(&bundle.join("runtime"))?);
        let release = installed.weights.parent().unwrap();
        fs::write(release.join(file), bytes)?;
        assert!(store::open(&root, &pin).is_err());
        assert!(store::activate(&root, &pin).is_err());
    }
    Ok(())
}

#[test]
fn optional_projector_and_draft_require_matching_pins_and_license_metadata() -> Result<()> {
    for kind in ["projector", "draft"] {
        let dir = tempfile::tempdir()?;
        let root = dir.path().join("store");
        let source = dir.path().join("weights.gguf");
        let companion = dir.path().join("extra.gguf");
        let bundle = dir.path().join("bundle");
        fs::write(&source, b"model")?;
        fs::write(&companion, b"extra")?;
        let mut metadata = serde_json::json!({
            "weights": store::pin(&source)?,
            "license": "fixture model",
            "companion": { "kind": kind, "pin": store::pin(&companion)?, "license": "" },
        });
        let release = |metadata: &serde_json::Value| {
            store::prepare(
                &metadata.to_string(),
                &source,
                Some(&companion),
                &source,
                &bundle,
                |_| {
                    Ok(store::Embedded {
                        tokenizer: "fixture".into(),
                        vocab: 10,
                        template_sha256: "b".repeat(64),
                    })
                },
            )
        };
        assert!(release(&metadata).is_err());
        metadata["companion"]["license"] = "fixture companion".into();
        fs::write(&companion, b"wrong")?;
        assert!(release(&metadata).is_err());
        fs::write(&companion, b"extra")?;
        let digest = release(&metadata)?;
        store::stage(&root, &bundle, &digest, u64::MAX)?;
        store::activate(&root, &digest)?;
        let (actual, path) = store::open(&root, &digest)?.companion.unwrap();
        assert!(matches!(
            (kind, actual),
            ("draft", store::Kind::Draft) | ("projector", store::Kind::Projector)
        ));
        fs::write(path, b"wrong")?;
        assert!(store::open(&root, &digest).is_err());
    }
    Ok(())
}

#[cfg(unix)]
#[test]
fn a_symlink_cannot_redirect_a_verified_weight() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("store");
    let (bundle, pin) = prepare(dir.path(), "one")?;
    store::stage(&root, &bundle, &pin, u64::MAX)?;
    store::activate(&root, &pin)?;
    let model = store::open(&root, &pin)?.weights;
    fs::remove_file(&model)?;
    std::os::unix::fs::symlink(bundle.join("weights.gguf"), model)?;
    assert!(store::open(&root, &pin).is_err());
    Ok(())
}
