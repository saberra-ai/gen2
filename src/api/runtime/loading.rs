//! Serialize admission decisions and publication, never a backend load.
//! The lock order is admission, pending loads, then model registries.
//! Ledger readers only take the latter two, even during native teardown.
use super::{Error, ModelId, ModelSourceKind, Result, Runtime, RuntimeInner, planning::Binding};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, MutexGuard, OnceLock};
use std::time::Duration;

#[derive(Clone)]
pub(super) enum LoadKey {
    Planned(Box<Binding>),
    Local(PathBuf, Option<PathBuf>, ModelSourceKind),
    Restore(ModelId),
    Independent,
}

impl LoadKey {
    fn matches(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Planned(a), Self::Planned(b)) => a.matches(b),
            (Self::Local(a, p, s), Self::Local(b, q, t)) => a == b && p == q && s == t,
            (Self::Restore(a), Self::Restore(b)) => a == b,
            _ => false,
        }
    }
}

pub(super) struct Pending {
    key: LoadKey,
    victim: Option<LoadKey>,
    pub(super) mb: u64,
    published: OnceLock<ModelId>,
    finished: Condvar,
}

impl Pending {
    pub(super) fn matches(&self, key: &LoadKey) -> bool {
        self.key.matches(key) || self.victim.as_ref().is_some_and(|k| k.matches(key))
    }

    pub(super) fn binding(&self) -> Option<&Binding> {
        match &self.key {
            LoadKey::Planned(binding) if self.mb > 0 => Some(binding),
            _ => None,
        }
    }
}

pub(super) struct Admission<'a> {
    inner: &'a RuntimeInner,
    lock: Option<MutexGuard<'a, ()>>,
    key: LoadKey,
    pub(super) joined: Option<ModelId>,
}

impl Runtime {
    pub(super) fn start_load(
        &self,
        key: LoadKey,
        check: impl Fn() -> Result<()>,
    ) -> Result<Admission<'_>> {
        let mut joined = None;
        loop {
            check()?;
            let lock = self
                .inner
                .admission
                .lock()
                .map_err(|_| Error::Load("admission lock poisoned".into()))?;
            let mut pending = self
                .inner
                .pending
                .lock()
                .map_err(|_| Error::Load("pending load lock poisoned".into()))?;
            let Some(load) = pending.iter().find(|p| p.matches(&key)).cloned() else {
                return Ok(Admission {
                    inner: &self.inner,
                    lock: Some(lock),
                    key,
                    joined,
                });
            };
            drop(lock);
            // Cancellation and deadlines belong to each waiter, not the leader.
            while pending.iter().any(|p| Arc::ptr_eq(p, &load)) {
                check()?;
                pending = load
                    .finished
                    .wait_timeout(pending, Duration::from_millis(25))
                    .map_err(|_| Error::Load("pending load lock poisoned".into()))?
                    .0;
            }
            joined = load.published.get().copied();
        }
    }
}

impl<'a> Admission<'a> {
    /// Only after checking the ledger under this same admission guard.
    pub(super) fn reserve(self, mb: u64) -> Reservation<'a> {
        Self::mark(self.inner, self.key, None, mb)
    }

    /// The key remains exclusive while the controller answers. A victim's
    /// charge stays resident through teardown. Recheck capacity on return.
    pub(super) fn outside<T>(
        &mut self,
        victim: Option<LoadKey>,
        work: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        let _marker = Self::mark(self.inner, self.key.clone(), victim, 0);
        drop(self.lock.take());
        let result = work();
        self.lock = Some(
            self.inner
                .admission
                .lock()
                .map_err(|_| Error::Load("admission lock poisoned".into()))?,
        );
        result
    }

    pub(super) fn unload(
        &mut self,
        victim: &super::EvictionCandidate,
        allowed: impl FnOnce() -> bool,
    ) -> Result<()> {
        let key = victim.key();
        if self
            .inner
            .pending
            .lock()
            .map_err(|_| Error::Load("pending load lock poisoned".into()))?
            .iter()
            .any(|load| load.matches(&key))
        {
            return Err(Error::Busy);
        }
        self.outside(Some(key), || match victim {
            super::EvictionCandidate::Text(_, loaded) => Runtime::unload_if(loaded, allowed),
            super::EvictionCandidate::Image(_, image) if allowed() => {
                image.unload().map_err(Into::into)
            }
            _ => Err(Error::Busy),
        })
    }

    fn mark(
        inner: &'a RuntimeInner,
        key: LoadKey,
        victim: Option<LoadKey>,
        mb: u64,
    ) -> Reservation<'a> {
        let load = Arc::new(Pending {
            key,
            victim,
            mb,
            published: OnceLock::new(),
            finished: Condvar::new(),
        });
        inner
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(load.clone());
        Reservation { inner, load }
    }
}

pub(super) struct Reservation<'a> {
    inner: &'a RuntimeInner,
    load: Arc<Pending>,
}

impl Reservation<'_> {
    /// Transfer the charge from pending to resident in one ledger observation.
    pub(super) fn publish<T>(self, register: impl FnOnce() -> (ModelId, T)) -> T {
        let _lock = self
            .inner
            .admission
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut pending = self.inner.pending.lock().unwrap_or_else(|e| e.into_inner());
        let (id, result) = register();
        let _ = self.load.published.set(id);
        self.finish(&mut pending);
        result
    }

    fn finish(&self, pending: &mut Vec<Arc<Pending>>) {
        pending.retain(|p| !Arc::ptr_eq(p, &self.load));
        self.load.finished.notify_all();
    }
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        if self.load.published.get().is_none() {
            self.finish(&mut self.inner.pending.lock().unwrap_or_else(|e| e.into_inner()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        advanced::BackendPlugin,
        engine::{ExecError, Settings},
        test_support::Script,
    };
    use std::{
        sync::{
            Mutex,
            atomic::{AtomicUsize, Ordering},
            mpsc,
        },
        thread,
        time::Instant,
    };

    fn plugin(make: impl Fn() -> Script + Send + Sync + 'static) -> BackendPlugin {
        BackendPlugin {
            name: "fake",
            claims: |_| true,
            make: Box::new(move || Box::new(make().backend())),
        }
    }

    fn runtime(mb: u64, backend: BackendPlugin) -> Runtime {
        let mut settings = Settings::default();
        settings.system.gpu_layers = Some(0);
        Runtime::builder()
            .settings(settings)
            .backend(backend)
            .resident_memory_budget_mb(mb)
            .build()
            .unwrap()
    }

    #[test]
    fn teardown_keeps_the_charge_but_releases_unrelated_admission() {
        for explicit in [true, false] {
            let rt = runtime(512, plugin(Script::new));
            let gate = crate::test_support::Gate::new();
            let script = Script::new();
            let victim = rt.scripted_in(script.clone(), 384);
            script.block_next_unload(gate.clone());
            thread::scope(|scope| {
                let eviction = scope.spawn(|| {
                    if explicit {
                        rt.evict(&victim)
                    } else {
                        rt.reserve_working_memory(256).map(drop)
                    }
                });
                assert!(gate.wait_until_reached());
                let (send, recv) = mpsc::channel();
                let rt = &rt;
                scope.spawn(move || send.send(rt.reserve_working_memory(128)).unwrap());
                let reserved = recv.recv_timeout(Duration::from_secs(2));
                let ledger = rt.admission_ledger().unwrap();
                gate.open();
                let _hold = reserved.unwrap().unwrap();
                assert_eq!(ledger.total_mb, Some(512));
                assert_eq!(ledger.resident_models_mb, 384);
                eviction.join().unwrap().unwrap();
                assert_eq!(script.count("unload_model"), 1);
                assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(128));
            });
        }
    }

    #[test]
    fn concurrent_loads_share_one_charge_and_leave_other_backends_unblocked() {
        let (started, ready) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        let gate = Mutex::new(gate);
        let builds = Arc::new(AtomicUsize::new(0));
        let count = builds.clone();
        let rt = runtime(
            512,
            plugin(move || {
                if count.fetch_add(1, Ordering::SeqCst) == 0 {
                    started.send(()).unwrap();
                    gate.lock()
                        .unwrap()
                        .recv_timeout(Duration::from_secs(10))
                        .unwrap();
                }
                Script::new()
            }),
        );
        thread::scope(|scope| {
            let first = scope.spawn(|| rt.load("a.fake"));
            ready.recv_timeout(Duration::from_secs(5)).unwrap();
            let ledger = rt.admission_ledger().unwrap();
            assert_eq!(ledger.loading_mb, 256);
            assert_eq!(ledger.total_mb, Some(256));
            assert_eq!(ledger.resident_models_mb, 0);
            assert!(matches!(
                rt.reserve_working_memory(257),
                Err(Error::ResourceLimit { .. })
            ));
            let same = scope.spawn(|| rt.load("a.fake"));
            // Wait for the duplicate to enter the wait before publishing.
            let deadline = Instant::now() + Duration::from_secs(5);
            while !rt
                .inner
                .pending
                .lock()
                .unwrap()
                .iter()
                .any(|p| Arc::strong_count(p) > 2)
            {
                assert!(Instant::now() < deadline);
                thread::yield_now();
            }
            let other = rt.load("b.fake").unwrap();
            let ledger = rt.admission_ledger().unwrap();
            assert_eq!(ledger.loading_mb, 256);
            assert_eq!(ledger.resident_models_mb, 256);
            assert_eq!(ledger.total_mb, Some(512));
            release.send(()).unwrap();
            let id = first.join().unwrap().unwrap().id();
            assert_ne!(other.id(), id);
            assert_eq!(same.join().unwrap().unwrap().id(), id);
        });
        assert_eq!(builds.load(Ordering::SeqCst), 2);
        let ledger = rt.admission_ledger().unwrap();
        assert_eq!(ledger.loading_mb, 0);
        assert_eq!(ledger.total_mb, Some(512));
    }

    #[test]
    fn a_failed_load_releases_the_entire_reservation_and_allows_retry() {
        let builds = AtomicUsize::new(0);
        let rt = runtime(
            256,
            plugin(move || {
                if builds.fetch_add(1, Ordering::SeqCst) == 0 {
                    Script::new().failing_load(|| ExecError::OutOfMemory("injected".into()))
                } else {
                    Script::new()
                }
            }),
        );
        assert!(rt.load("retry.fake").is_err());
        assert!(rt.models().is_empty());
        assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(0));
        assert!(rt.load("retry.fake").is_ok());
        assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(256));
    }

    #[test]
    fn opt_in_eviction_uses_reload_cost_per_mib_and_defaults_to_recency() {
        for enabled in [false, true] {
            let rt = Runtime::builder()
                .resident_memory_budget_mb(600)
                .cost_based_eviction(enabled)
                .build()
                .unwrap();
            let a = Script::new();
            let b = Script::new();
            let first = rt.scripted_in(a.clone(), 200);
            let second = rt.scripted_in(b.clone(), 400);
            // Synthetic load durations. The larger model takes longer to
            // reload, but costs less per MiB to evict.
            first.loaded().load_ns.store(200_000, Ordering::Relaxed);
            second.loaded().load_ns.store(300_000, Ordering::Relaxed);
            let _hold = rt.reserve_working_memory(100).unwrap();
            assert_eq!(a.is_loaded(), enabled);
            assert_eq!(b.is_loaded(), !enabled);
        }
    }

    #[cfg(feature = "backend-llamacpp")]
    #[test]
    fn matching_preview_counts_inflight_weights_once_but_distinct_contexts_pay_again() {
        let dir = tempfile::tempdir().unwrap();
        let path = crate::test_support::local_gguf::hybrid_header(dir.path());
        let rt = Runtime::builder()
            .max_active_sessions(1)
            .resident_memory_budget_mb(8192)
            .build()
            .unwrap();
        let plan = rt.load_with(&path).context(2048).plan().unwrap();
        let mb = plan.explanation().candidates[0]
            .admission
            .as_ref()
            .unwrap()
            .snapshot
            .memory
            .total_mb;
        let load = rt
            .start_load(
                LoadKey::Planned(Box::new(plan.binding().clone())),
                || Ok(()),
            )
            .unwrap()
            .reserve(mb);
        let request = |n| rt.load_with(&path).context(n).memory_budget_mb(mb);
        assert!(request(2048).plan().is_ok());
        assert!(matches!(request(1024).plan(), Err(Error::Admission(_))));
        drop(load);
        assert!(request(1024).plan().is_ok());
    }
}
