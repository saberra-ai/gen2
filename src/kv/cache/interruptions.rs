use super::*;
use crate::{Runtime, planning::PrewarmStatus};
use std::{fs::File, io::Read, sync::mpsc, time::Duration};

struct PausedRead {
    file: File,
    pause: Option<(mpsc::Sender<usize>, mpsc::Receiver<()>)>,
}

impl Read for PausedRead {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.file.read(buf)?;
        if let Some((ready, resume)) = self.pause.take() {
            ready.send(n).unwrap();
            resume
                .recv_timeout(Duration::from_secs(180))
                .expect("foreground operation did not release the paused reader");
        }
        Ok(n)
    }
}

pub(super) fn during_read(hint: &Prewarm, action: impl FnOnce(usize)) -> PrewarmReport {
    paused_worker(hint, |n, resume| {
        action(n);
        resume.send(()).unwrap();
    })
}

fn paused_worker(hint: &Prewarm, action: impl FnOnce(usize, mpsc::Sender<()>)) -> PrewarmReport {
    std::thread::scope(|scope| {
        let (ready, reading) = mpsc::channel();
        let (resume, paused) = mpsc::channel();
        let worker = scope.spawn(move || {
            hint.prepare_using(|file| PausedRead {
                file,
                pause: Some((ready, paused)),
            })
        });
        let n = reading.recv_timeout(Duration::from_secs(30)).unwrap();
        action(n, resume);
        worker.join().unwrap()
    })
}

#[test]
fn foreground_restore_retires_only_the_matching_speculative_read() {
    let dir = tempfile::tempdir().unwrap();
    let model = [7; 32];
    let policy = KvCachePolicy::memory("scope", 4 << 20).with_disk(dir.path(), 4 << 20);
    let cache = Cache::new(Some(policy.clone())).unwrap();
    let key = Cache::key(&policy, model, "chat");
    let file = Directory::lock(dir.path(), "scope").unwrap().path(&key);
    let blob = super::tests::snapshot_with_size(800_000);
    std::fs::write(&file, &blob).unwrap();
    let hint = Prewarm::new(Runtime::new().unwrap(), cache.clone(), Some(model), "chat");
    let run = |id: &str| {
        during_read(&hint, |n| {
            assert_eq!(n, 256 * 1024);
            assert_eq!(cache.stats().memory_bytes, blob.len() as u64);
            let (found, miss) =
                cache.restore(Some(model), id, None, |v| (v.map(|s| s.0 == blob), false));
            assert_eq!(miss, None);
            assert_eq!(found, (id == "chat").then_some(true));
            assert_eq!(cache.stats().memory_bytes, blob.len() as u64);
        })
    };
    assert_eq!(run("chat").status, PrewarmStatus::Revoked);
    assert_eq!(cache.stats().memory_bytes, 0);
    assert_eq!(run("other").status, PrewarmStatus::Prepared);
    assert_eq!(cache.stats().memory_bytes, blob.len() as u64);
    hint.revoke();
    assert_eq!(cache.stats().memory_bytes, 0);
}

#[test]
fn a_newer_save_survives_an_older_open_reader_and_eviction() {
    let dir = tempfile::tempdir().unwrap();
    let policy = KvCachePolicy::memory("private", 4 << 20).with_disk(dir.path(), 4 << 20);
    let model = [4; 32];
    let path = Directory::lock(dir.path(), "private")
        .unwrap()
        .path(&Cache::key(&policy, model, "chat"));
    let cache = Cache::new(Some(policy)).unwrap();
    let older = super::tests::snapshot_with_size(800_000);
    let newer = super::tests::snapshot_with_size(700_000);
    std::fs::write(&path, &older).unwrap();
    let hint = Prewarm::new(Runtime::new().unwrap(), cache.clone(), Some(model), "chat");
    let report = during_read(&hint, |_| {
        cache.save(model, "chat", 0, newer.len(), |_| Some(newer.clone()));
        assert_eq!(cache.stats().saves, 1);
        cache.state.lock().discard(0);
    });
    assert_eq!(report.status, PrewarmStatus::Revoked);
    assert_eq!(cache.stats().memory_bytes, 0);
    assert_eq!(hint.prepare().status, PrewarmStatus::Prepared);
    std::fs::remove_file(&path).unwrap();
    let (valid, miss) = cache.restore(Some(model), "chat", None, |v| {
        (v.unwrap().0 == newer, false)
    });
    assert!(valid);
    assert!(miss.is_none());
    let stats = cache.stats().prewarm;
    assert_eq!(stats.started, 2);
    assert_eq!(stats.aborted, 1);
    assert_eq!(stats.prepared, 1);
    assert_eq!(stats.offered, 1);
    assert_eq!(stats.discarded, 0);
    assert_eq!(stats.unused_bytes, 256 * 1024);
    assert_eq!(stats.read_bytes, stats.unused_bytes + newer.len() as u64);
}

#[test]
fn clearing_or_disabling_during_a_read_keeps_the_charge_until_the_worker_exits() {
    let dir = tempfile::tempdir().unwrap();
    let policy = KvCachePolicy::memory("scope", 4 << 20).with_disk(dir.path(), 4 << 20);
    let model = [7; 32];
    let blob = super::tests::snapshot_with_size(800_000);
    let path = Directory::lock(dir.path(), "scope")
        .unwrap()
        .path(&Cache::key(&policy, model, "chat"));
    for disable in [false, true] {
        let cache = Cache::new(Some(policy.clone())).unwrap();
        std::fs::write(&path, &blob).unwrap();
        let hint = Prewarm::new(Runtime::new().unwrap(), cache.clone(), Some(model), "chat");
        let report = during_read(&hint, |_| {
            if disable {
                cache.disable();
                assert_eq!(cache.reserved_mb(), 1);
            } else {
                cache.clear().unwrap();
                assert!(!path.exists());
                let another =
                    Prewarm::new(Runtime::new().unwrap(), cache.clone(), Some(model), "next");
                assert_eq!(another.prepare().status, PrewarmStatus::CacheBusy);
            }
            assert_eq!(cache.stats().memory_bytes, blob.len() as u64);
        });
        assert_eq!(report.status, PrewarmStatus::Revoked);
        assert_eq!(cache.stats().memory_bytes, 0);
        assert_eq!(cache.stats().prewarm.unused_bytes, 256 * 1024);
        assert_eq!(cache.reserved_mb(), if disable { 0 } else { 4 });
    }
}

#[test]
fn waiting_for_the_publication_lock_cannot_extend_retention() {
    let dir = tempfile::tempdir().unwrap();
    let ttl = Duration::from_millis(120);
    let policy = KvCachePolicy::memory("tenant", 2 << 20)
        .with_disk(dir.path(), 2 << 20)
        .with_retention(ttl);
    let model = [7; 32];
    let key = Cache::key(&policy, model, "chat");
    let path = Directory::lock(dir.path(), "tenant").unwrap().path(&key);
    let cache = Cache::new(Some(policy)).unwrap();
    let hint = Prewarm::new(Runtime::new().unwrap(), cache.clone(), Some(model), "chat");
    let blob = super::tests::snapshot_with_size(4096);
    std::fs::write(&path, &blob).unwrap();
    let report = paused_worker(&hint, |n, resume| {
        assert_eq!(n, blob.len());
        let _busy = cache.state.lock();
        resume.send(()).unwrap();
        std::thread::sleep(ttl + Duration::from_millis(10));
    });
    assert_eq!(report.status, PrewarmStatus::Invalid);
    let stats = cache.stats();
    assert_eq!(stats.memory_bytes, 0);
    assert_eq!(stats.prewarm.prepared, 0);
    assert_eq!(stats.prewarm.unused_bytes, blob.len() as u64);
}

#[test]
fn cache_suspension_keeps_a_blocked_reader_charged_and_fences_old_writers() {
    let dir = tempfile::tempdir().unwrap();
    let model = [7; 32];
    let policy = KvCachePolicy::memory("scope", 4 << 20).with_disk(dir.path(), 4 << 20);
    let path = Directory::lock(dir.path(), "scope")
        .unwrap()
        .path(&Cache::key(&policy, model, "chat"));
    let blob = super::tests::snapshot_with_size(800_000);
    std::fs::write(&path, &blob).unwrap();
    let cache = Cache::new(Some(policy)).unwrap();
    let writer = cache.generation().unwrap();
    let hint = Prewarm::new(Runtime::new().unwrap(), cache.clone(), Some(model), "chat");
    let report = during_read(&hint, |_| {
        cache.suspend();
        assert_eq!(cache.reserved_mb(), 1);
        assert_eq!(cache.stats().memory_bytes, blob.len() as u64);
        assert!(cache.stats().suspended);
        assert!(cache.resume_charge_mb().is_none());
        assert!(!cache.resume());
        assert!(cache.generation().is_none());
        let (found, _) = cache.restore(Some(model), "chat", None, |v| (v.is_some(), false));
        assert!(!found);
    });
    assert_eq!(report.status, PrewarmStatus::Revoked);
    assert_eq!(cache.reserved_mb(), 0);
    assert_eq!(cache.resume_charge_mb(), Some(4));
    assert!(cache.resume());
    assert_eq!(cache.reserved_mb(), 4);
    assert_eq!(hint.prepare().status, PrewarmStatus::Revoked);
    cache.save(model, "chat", writer, 10, |_| panic!("stale save"));
    let (restored, _) = cache.restore(Some(model), "chat", None, |v| {
        (v.map(|s| s.0 == blob), false)
    });
    assert_eq!(restored, Some(true));
    cache.suspend();
    cache.clear().unwrap();
    assert!(!path.exists());
    assert!(cache.stats().suspended);
    cache.disable();
    assert!(!cache.resume());
}
