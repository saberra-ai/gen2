use gen2::session::{SessionStore, SessionStoreError, SessionStoreLimits};

#[test]
fn a_stale_writer_cannot_overwrite_or_recreate_history() {
    let root = tempfile::tempdir().unwrap();
    let open = || SessionStore::open(root.path(), "alice", SessionStoreLimits::default()).unwrap();
    let first = open();
    let second = open();
    let mut a = first.session("thread").unwrap();
    let mut b = second.session("thread").unwrap();
    assert_ne!(a.session().id(), b.session().id());
    a.session_mut().push_user("first");
    b.session_mut().push_user("second");
    a.save().unwrap();
    let error = b.save().unwrap_err();
    assert_eq!(error.failure_kind(), gen2::FailureKind::Conflict);
    assert!(matches!(error, SessionStoreError::Conflict));
    assert_eq!(b.session().messages()[0].text(), "second");
    drop(a);
    let mut restored = second.session("thread").unwrap();
    assert_eq!(restored.session().messages()[0].text(), "first");
    first.clear().unwrap();
    assert!(matches!(restored.save(), Err(SessionStoreError::Conflict)));
    assert!(
        open()
            .session("thread")
            .unwrap()
            .session()
            .events()
            .is_empty()
    );
}

#[test]
fn only_one_live_handle_can_drive_a_persisted_session_id() {
    let root = tempfile::tempdir().unwrap();
    let open =
        || SessionStore::open(root.path(), "profile", SessionStoreLimits::default()).unwrap();
    let a = open();
    let b = open();
    let mut entry = a.session("thread").unwrap();
    entry.session_mut().push_user("saved");
    let id = entry.session().id().clone();
    entry.save().unwrap();
    assert!(matches!(b.session("thread"), Err(SessionStoreError::Busy)));
    entry.session_mut().push_user("discarded");
    drop(entry);
    let mut entry = b.session("thread").unwrap();
    assert_eq!(entry.session().id(), &id);
    assert_eq!(entry.session().messages().len(), 1);
    entry.session_mut().push_user("saved by b");
    entry.save().unwrap();
    drop(entry);
    let entry = a.session("thread").unwrap();
    assert_eq!(entry.session().messages()[1].text(), "saved by b");
}

#[test]
fn opaque_names_survive_reopen_and_clear_in_isolation() {
    let root = tempfile::tempdir().unwrap();
    let open = |scope: &str| {
        SessionStore::open(root.path(), scope, SessionStoreLimits::default()).unwrap()
    };
    for (scope, key) in [
        ("../a", "b/c"),
        ("../a/b", "c"),
        ("../A", "b/c"),
        ("../a", "B/C"),
    ] {
        let store = open(scope);
        let mut entry = store.session(key).unwrap();
        entry.session_mut().push_user(format!("{scope} {key}"));
        entry.save().unwrap();
    }
    let a = open("../a");
    assert_eq!(
        a.session("B/C").unwrap().session().messages()[0].text(),
        "../a B/C"
    );
    let mut pending = a.session("new").unwrap();
    open("../a").clear().unwrap();
    assert!(matches!(pending.save(), Err(SessionStoreError::Conflict)));
    assert!(a.session("b/c").unwrap().session().events().is_empty());
    assert_eq!(
        open("../A").session("b/c").unwrap().session().messages()[0].text(),
        "../A b/c"
    );
    assert_eq!(
        open("../a/b").session("c").unwrap().session().messages()[0].text(),
        "../a/b c"
    );
}

#[test]
fn hitting_either_limit_preserves_the_last_committed_history() {
    let root = tempfile::tempdir().unwrap();
    let limits = SessionStoreLimits {
        max_sessions: 1,
        max_snapshot_bytes: 2048,
        max_hot_sessions: 0,
    };
    let store = SessionStore::open(root.path(), "profile", limits).unwrap();
    let mut entry = store.session("saved").unwrap();
    entry.session_mut().push_user("small");
    entry.save().unwrap();
    entry.session_mut().push_user("x".repeat(4096));
    let error = entry.save().unwrap_err();
    assert_eq!(error.failure_kind(), gen2::FailureKind::ResourceLimit);
    assert!(matches!(error, SessionStoreError::TooLarge));
    drop(entry);
    assert!(matches!(
        store.session("another").unwrap().save(),
        Err(SessionStoreError::Full)
    ));
    assert_eq!(store.hot_len(), 0);
    let saved = store.session("saved").unwrap();
    assert_eq!(saved.session().revision().as_u64(), 1);
    assert_eq!(saved.session().messages()[0].text(), "small");
}

#[test]
fn hundreds_of_logical_sessions_reopen_after_eviction_and_restart() {
    for count in [100, 500] {
        let root = tempfile::tempdir().unwrap();
        let limits = SessionStoreLimits {
            max_hot_sessions: 3,
            ..Default::default()
        };
        let open = || SessionStore::open(root.path(), "profile", limits).unwrap();
        let store = open();
        let mut expected = Vec::new();
        for i in 0..count {
            let mut entry = store.session(&i.to_string()).unwrap();
            let session = entry.session_mut();
            session.push_user("archived");
            session.clear();
            session.push_user(i.to_string());
            expected.push((
                session.id().clone(),
                session.revision(),
                session.events().to_vec(),
            ));
            entry.save().unwrap();
            assert!(store.hot_len() <= 3);
        }
        assert_eq!(store.hot_len(), 3);
        drop(store);
        let reopened = open();
        for (i, (id, revision, events)) in expected.into_iter().enumerate() {
            let entry = reopened.session(&i.to_string()).unwrap();
            assert_eq!(entry.session().id(), &id);
            assert_eq!(entry.session().revision(), revision);
            assert_eq!(entry.session().events(), events);
            assert_eq!(entry.session().messages()[0].text(), i.to_string());
        }
    }
}

#[test]
fn concurrent_creators_commit_exactly_one_snapshot() {
    let root = tempfile::tempdir().unwrap();
    let barrier = std::sync::Barrier::new(8);
    let results = std::thread::scope(|scope| {
        let mut threads = vec![];
        for i in 0..8 {
            let barrier = &barrier;
            let path = root.path();
            threads.push(scope.spawn(move || {
                let store = SessionStore::open(path, "profile", Default::default()).unwrap();
                let mut entry = store.session("same").unwrap();
                entry.session_mut().push_user(i.to_string());
                barrier.wait();
                match entry.save() {
                    Ok(()) => Some(i),
                    Err(SessionStoreError::Conflict) => None,
                    Err(err) => panic!("{err}"),
                }
            }));
        }
        threads
            .into_iter()
            .filter_map(|t| t.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert_eq!(results.len(), 1);
    let store = SessionStore::open(root.path(), "profile", Default::default()).unwrap();
    let entry = store.session("same").unwrap();
    assert_eq!(entry.session().messages()[0].text(), results[0].to_string());
}

#[test]
fn a_late_inference_result_cannot_replace_another_process_commit() {
    const ROOT: &str = "GEN2_TEST_SESSION_CHILD_DIR";
    if let Some(dir) = std::env::var_os(ROOT) {
        let store = SessionStore::open(dir, "profile", Default::default()).unwrap();
        let mut entry = store.session("thread").unwrap();
        entry.session_mut().push_user("child");
        entry.save().unwrap();
        return;
    }

    let root = tempfile::tempdir().unwrap();
    let store = SessionStore::open(root.path(), "profile", Default::default()).unwrap();
    let mut entry = store.session("thread").unwrap();
    entry.session_mut().push_user("original");
    entry.save().unwrap();
    entry.session_mut().push_user("late");
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "a_late_inference_result_cannot_replace_another_process_commit",
        ])
        .env(ROOT, root.path())
        .output()
        .unwrap();
    assert!(child.status.success(), "{child:?}");
    assert!(matches!(entry.save(), Err(SessionStoreError::Conflict)));
    drop(entry);
    let restored = store.session("thread").unwrap();
    assert_eq!(restored.session().messages()[1].text(), "child");
}

#[test]
fn replacing_a_checked_out_session_cannot_rewrite_history() {
    let root = tempfile::tempdir().unwrap();
    let store = SessionStore::open(root.path(), "profile", Default::default()).unwrap();
    let mut entry = store.session("thread").unwrap();
    let before = serde_json::to_vec(entry.session()).unwrap();
    entry.session_mut().push_user("committed");
    entry.save().unwrap();
    *entry.session_mut() = serde_json::from_slice(&before).unwrap();
    entry
        .session_mut()
        .push_user("same revision, divergent history");
    assert!(matches!(entry.save(), Err(SessionStoreError::Conflict)));
    *entry.session_mut() = gen2::Session::new();
    assert!(matches!(entry.save(), Err(SessionStoreError::Conflict)));
    drop(entry);
    assert_eq!(
        store.session("thread").unwrap().session().messages()[0].text(),
        "committed"
    );
}

fn snapshot_paths(root: &std::path::Path) -> Vec<std::path::PathBuf> {
    std::fs::read_dir(root)
        .unwrap()
        .flat_map(|dir| std::fs::read_dir(dir.unwrap().path()).unwrap())
        .map(|file| file.unwrap().path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "session"))
        .collect()
}

#[test]
fn displaced_and_corrupt_snapshots_never_return_cached_or_foreign_history() {
    let root = tempfile::tempdir().unwrap();
    let store = SessionStore::open(root.path(), "profile", Default::default()).unwrap();
    for key in ["a", "b"] {
        let mut chat = store.session(key).unwrap();
        chat.session_mut().push_user(key);
        chat.save().unwrap();
    }
    let files = snapshot_paths(root.path());
    assert_eq!(files.len(), 2);
    let first = std::fs::read(&files[0]).unwrap();
    std::fs::copy(&files[1], &files[0]).unwrap();
    std::fs::write(&files[1], &first).unwrap();
    for key in ["a", "b"] {
        assert!(matches!(
            store.session(key),
            Err(SessionStoreError::Invalid)
        ));
    }
    for file in files {
        std::fs::write(file, b"torn").unwrap();
    }
    let error = store.session("a").err().unwrap();
    assert_eq!(error.failure_kind(), gen2::FailureKind::StorageFailed);
    assert!(matches!(error, SessionStoreError::Invalid));
}

#[test]
fn cold_history_has_no_wall_clock_expiration() {
    let root = tempfile::tempdir().unwrap();
    let open = || SessionStore::open(root.path(), "profile", Default::default()).unwrap();
    let store = open();
    let mut chat = store.session("thread").unwrap();
    chat.session_mut().push_user("before going offline");
    chat.save().unwrap();
    drop(chat);
    drop(store);
    let files = snapshot_paths(root.path());
    assert_eq!(files.len(), 1);
    let yesterday = std::time::SystemTime::now() - std::time::Duration::from_secs(86400);
    std::fs::File::options()
        .write(true)
        .open(&files[0])
        .unwrap()
        .set_modified(yesterday)
        .unwrap();
    let store = open();
    let mut resumed = store.session("thread").unwrap();
    assert_eq!(
        resumed.session().messages()[0].text(),
        "before going offline"
    );
    resumed.session_mut().push_user("back online");
    resumed.save().unwrap();
    drop(resumed);
    assert_eq!(
        open()
            .session("thread")
            .unwrap()
            .session()
            .revision()
            .as_u64(),
        2
    );
}

#[test]
fn cleanup_failure_after_clear_never_reauthorizes_old_writers() {
    let root = tempfile::tempdir().unwrap();
    let store = SessionStore::open(root.path(), "profile", Default::default()).unwrap();
    let mut unsaved = store.session("new").unwrap();
    store.session("saved").unwrap().save().unwrap();
    let file = snapshot_paths(root.path()).pop().unwrap();
    let blocker = file.with_extension("pending");
    // remove_file cannot delete a directory on any supported platform.
    std::fs::create_dir(&blocker).unwrap();
    assert!(matches!(store.clear(), Err(SessionStoreError::Io(_))));
    assert!(matches!(unsaved.save(), Err(SessionStoreError::Conflict)));
    std::fs::remove_dir(blocker).unwrap();
    store.clear().unwrap();
    assert_eq!(store.hot_len(), 0);
    assert!(snapshot_paths(root.path()).is_empty());
}

#[test]
fn priority_preparation_preserves_saved_history_and_limits_hot_slots() {
    let root = tempfile::tempdir().unwrap();
    let limits = SessionStoreLimits {
        max_hot_sessions: 1,
        ..Default::default()
    };
    let store = SessionStore::open(root.path(), "threads", limits).unwrap();
    for key in ["high", "low"] {
        let mut chat = store.session(key).unwrap();
        chat.session_mut().push_user(key);
        chat.save().unwrap();
    }
    store.trim_hot(0);
    assert!(!store.prewarm("unknown", 10).unwrap());
    assert_eq!(store.hot_len(), 0);
    assert!(store.prewarm("high", 10).unwrap());
    assert!(!store.prewarm("low", 1).unwrap());
    let mut active = store.session_with_priority("high", 10).unwrap();
    active.session_mut().push_user("not saved");
    assert_eq!(store.hot_len(), 1);
    assert!(!store.prewarm("low", 1).unwrap());
    drop(active);
    let saved = store.session_with_priority("high", 10).unwrap();
    assert_eq!(saved.session().messages().len(), 1);
    assert!(store.prewarm("low", 10).unwrap());
    store.trim_hot(0);
    assert_eq!(saved.session().messages()[0].text(), "high");
    assert_eq!(
        store.session("low").unwrap().session().messages()[0].text(),
        "low"
    );
}

#[test]
fn predictive_prewarm_requires_consistent_transitions_and_current_epoch() {
    let root = tempfile::tempdir().unwrap();
    let open = || SessionStore::open(root.path(), "alice", SessionStoreLimits::default()).unwrap();
    let store = open();
    for key in ["a", "b", "a"] {
        let mut entry = store.session(key).unwrap();
        entry.session_mut().push_user(key);
        entry.save().unwrap();
    }
    assert_eq!(store.prewarm_next(0).unwrap(), None);
    drop(store.session("b").unwrap());
    drop(store.session("a").unwrap());
    store.trim_hot(0);
    assert_eq!(store.prewarm_next(1).unwrap().as_deref(), Some("b"));
    assert_eq!(store.hot_len(), 1);
    open().clear().unwrap();
    assert_eq!(store.prewarm_next(0).unwrap(), None);
}
