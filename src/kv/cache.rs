//! Runtime-local snapshot ownership. Controllers share this bounded store.
//! It owns no runtime, model, session or native context.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use bytes::Bytes;
use parking_lot::Mutex;
use sha2::{Digest, Sha256};

use super::store::Directory;
use super::{KvCachePolicy, KvCacheStats, KvMiss, KvReuse, codec, store};

mod prewarm;
pub use prewarm::{Prewarm, PrewarmPlan, PrewarmReport, PrewarmStatus};

type Key = [u8; 32];

#[derive(Clone, Default)]
pub(crate) struct Cache {
    state: Arc<Mutex<State>>,
    model: Arc<Mutex<Option<Key>>>,
    interrupts: Arc<std::sync::atomic::AtomicU64>,
}

#[derive(Default)]
struct State {
    policy: Option<KvCachePolicy>,
    stats: KvCacheStats,
    entries: VecDeque<(Key, Instant, Bytes)>,
    generation: u64,
    staging: u64,
    prepared: Option<prewarm::Prepared>,
    last_read: Option<(u64, u64)>,
}

impl State {
    fn miss(&mut self, reason: KvMiss) {
        self.stats.misses += 1;
        self.stats.last_miss = Some(reason);
    }

    fn discard(&mut self, i: usize) {
        let (_, _, bytes) = self.entries.remove(i).unwrap();
        self.stats.memory_bytes -= bytes.len() as u64;
        self.stats.evictions += 1;
    }

    fn make_room(&mut self, bytes: u64, policy: &KvCachePolicy) -> bool {
        let Some(free) = policy
            .memory
            .checked_sub(self.staging)
            .and_then(|n| n.checked_sub(bytes))
        else {
            return false;
        };
        if self.stats.memory_bytes > free || self.prepared.as_ref().is_some_and(|p| p.expired()) {
            self.release_prepared();
        }
        while self.stats.memory_bytes > free
            || self
                .entries
                .front()
                .is_some_and(|(_, created, _)| created.elapsed() >= policy.retention)
        {
            self.discard(0);
        }
        true
    }

    fn load_disk(&mut self, policy: &KvCachePolicy, key: &Key) -> Result<Option<Bytes>, KvMiss> {
        use KvMiss::{Budget, Corrupt, Expired, Storage};
        let Some((root, limit)) = &policy.disk else {
            return Ok(None);
        };
        let dir = Directory::lock(root, &policy.namespace).map_err(|_| Storage)?;
        let path = dir.path(key);
        let (evicted, reason) = dir
            .trim(*limit, policy.retention, Some(&path))
            .map_err(|_| Storage)?;
        self.stats.evictions += evicted;
        if let Some(miss) = reason {
            return Err(miss);
        }
        if !path.try_exists().map_err(|_| Storage)? {
            return Ok(None);
        }
        let size = path.metadata().map_err(|_| Storage)?.len();
        if !self.make_room(size, policy) {
            return Err(Budget);
        }
        let bytes = codec::read_limited(&path, size).map_err(|_| Storage)?;
        let validate = || {
            #[cfg(feature = "snapshot-compression")]
            let bytes = super::compression::unpack(bytes, |peak| self.make_room(peak, policy))?;
            let (header, _) = codec::parse_blob(&bytes).map_err(|_| Corrupt)?;
            let age = chrono::Utc::now()
                .timestamp_micros()
                .checked_sub(header.meta.created_at_us)
                .and_then(|us| u64::try_from(us).ok())
                .ok_or(Corrupt)?;
            if u128::from(age) >= policy.retention.as_micros() {
                return Err(Expired);
            }
            Ok(Some(bytes))
        };
        let result = validate();
        if matches!(result, Err(Corrupt | Expired)) {
            std::fs::remove_file(path).map_err(|_| Storage)?;
        }
        result
    }
}

/// In-memory only. Exact continuation and shared input compete for the
/// same charged bytes. A profile clear fences captures already in flight.
#[cfg(feature = "backend-llamacpp")]
pub(crate) struct PromptCache {
    cache: Cache,
    generation: u64,
    pub(crate) identity: Sha256,
}

#[cfg(feature = "backend-llamacpp")]
impl std::fmt::Debug for PromptCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PromptCache")
    }
}

#[cfg(feature = "backend-llamacpp")]
impl PromptCache {
    pub(crate) fn restore(&self, key: Key, load: impl FnOnce(&[u8]) -> bool) -> bool {
        let mut state = self.cache.state.lock();
        if state.generation != self.generation {
            return false;
        }
        let Some(i) = state.entries.iter().position(|e| e.0 == key) else {
            return false;
        };
        if state.entries[i].1.elapsed() >= state.policy.as_ref().unwrap().retention {
            state.discard(i);
            state.miss(KvMiss::Expired);
            return false;
        }
        let start = Instant::now();
        let loaded = load(&state.entries[i].2);
        state.stats.copy_time += start.elapsed();
        if !loaded {
            state.discard(i);
            state.miss(KvMiss::Corrupt);
        }
        loaded
    }
    pub(crate) fn capture(
        &self,
        key: Key,
        size: usize,
        prefill: std::time::Duration,
        write: impl FnOnce(&mut [u8]) -> usize,
    ) {
        let mut state = self.cache.state.lock();
        if state.generation != self.generation || size == 0 {
            return;
        }
        let policy = state.policy.clone().unwrap();
        state.make_room(0, &policy);
        if state.entries.iter().any(|e| e.0 == key) {
            return;
        }
        if !state.make_room(size as u64, &policy) {
            state.miss(KvMiss::Budget);
            return;
        }
        let start = Instant::now();
        let mut buf = Vec::new();
        if buf.try_reserve_exact(size).is_err() {
            state.miss(KvMiss::Budget);
            return;
        }
        buf.resize(size, 0);
        let written = write(&mut buf);
        let elapsed = start.elapsed();
        state.stats.copy_time += elapsed;
        // One save and a comparable restore must beat the observed prefill.
        if written != size || elapsed.saturating_mul(2) >= prefill {
            return;
        }
        state.stats.memory_bytes += size as u64;
        state.stats.bytes_saved = state.stats.bytes_saved.saturating_add(size as u64);
        state.stats.saves += 1;
        state
            .entries
            .push_back((key, Instant::now(), Bytes::from(buf)));
    }
}

impl Cache {
    #[cfg(feature = "backend-llamacpp")]
    pub(crate) fn prompts(&self, model: Key) -> Option<PromptCache> {
        let state = self.state.lock();
        let p = state
            .policy
            .as_ref()
            .filter(|p| p.shared_prompts && !p.disabled)?;
        Some(PromptCache {
            cache: self.clone(),
            generation: state.generation,
            identity: Sha256::new()
                .chain_update(b"gen2-prompt-v1")
                .chain_update(model)
                .chain_update(Sha256::digest(p.namespace.as_bytes())),
        })
    }

    pub(crate) fn new(policy: Option<KvCachePolicy>) -> crate::Result<Self> {
        if let Some(p) = &policy
            && !p.disabled
            && (p.namespace.is_empty()
                || p.memory == 0
                || p.retention.is_zero()
                || p.disk
                    .as_ref()
                    .is_some_and(|(dir, bytes)| dir.as_os_str().is_empty() || *bytes == 0))
        {
            return Err(crate::Error::InvalidRequest(
                "KV cache requires a namespace, positive limits and nonzero retention".into(),
            ));
        }
        Ok(Self {
            state: Arc::new(Mutex::new(State {
                policy,
                ..Default::default()
            })),
            ..Default::default()
        })
    }

    pub(crate) fn environment(&self) -> bool {
        self.state.lock().policy.is_none() && store::keepwarm_enabled()
    }

    pub(crate) fn generation(&self) -> Option<u64> {
        let state = self.state.lock();
        state
            .policy
            .as_ref()
            .filter(|p| !p.disabled)
            .map(|_| state.generation)
    }

    pub(crate) fn reserved_mb(&self) -> u64 {
        let state = self.state.lock();
        state
            .policy
            .as_ref()
            .filter(|p| !p.disabled)
            .map_or(state.staging, |p| p.memory)
            .div_ceil(1024 * 1024)
    }

    pub(crate) fn stats(&self) -> KvCacheStats {
        let mut state = self.state.lock();
        if state.prepared.as_ref().is_some_and(|p| p.expired()) {
            state.release_prepared();
        }
        let mut stats = state.stats.clone();
        stats.memory_bytes += state.staging;
        stats.enabled = state
            .policy
            .as_ref()
            .map_or_else(store::keepwarm_enabled, |p| !p.disabled);
        stats
    }

    pub(crate) fn disable(&self) {
        let mut state = self.state.lock();
        state.prepared = None;
        state.last_read = None;
        state.entries.clear();
        state.stats.memory_bytes = 0;
        state.generation += 1;
        self.interrupt_prewarm();
        state
            .policy
            .get_or_insert_with(KvCachePolicy::disabled)
            .disabled = true;
    }

    pub(crate) fn clear(&self) -> std::io::Result<()> {
        let mut state = self.state.lock();
        state.generation += 1;
        self.interrupt_prewarm();
        state.prepared = None;
        state.last_read = None;
        state.entries.clear();
        state.stats.memory_bytes = 0;
        if let Some(policy) = &state.policy
            && let Some((dir, _)) = &policy.disk
        {
            Directory::lock(dir, &policy.namespace)?.trim(0, policy.retention, None)?;
        }
        Ok(())
    }

    pub(crate) fn record(
        &self,
        reuse: KvReuse,
        disk_miss: Option<KvMiss>,
        receiver: Option<&std::sync::Weak<std::sync::OnceLock<KvReuse>>>,
    ) {
        if let Some(receipt) = receiver.and_then(std::sync::Weak::upgrade) {
            let observed = match (reuse, disk_miss) {
                (KvReuse::Cold, Some(reason)) => KvReuse::Miss(reason),
                _ => reuse,
            };
            let _ = receipt.set(observed);
        }
        let mut state = self.state.lock();
        let stats = &mut state.stats;
        let tokens = match reuse {
            KvReuse::Cold => {
                stats.cold_starts += 1;
                return;
            }
            KvReuse::Miss(reason) => {
                stats.cold_starts += 1;
                state.miss(reason);
                return;
            }
            KvReuse::WarmAppend(n) => {
                stats.warm_appends += 1;
                n
            }
            KvReuse::ExactRestore(n) => {
                stats.exact_restores += 1;
                n
            }
            KvReuse::SharedPrompt(n) => {
                stats.shared_prompts += 1;
                n
            }
        };
        stats.tokens_skipped = stats.tokens_skipped.saturating_add(tokens as u64);
    }

    pub(crate) fn for_model(&self) -> Self {
        Self {
            model: Default::default(),
            ..self.clone()
        }
    }

    /// Hash the actual artifact once for an explicitly managed controller.
    /// The inexpensive legacy model UUID alone cannot identify same-size weights.
    pub(crate) fn model_key(&self, path: &Path) -> Option<Key> {
        let key = self
            .generation()
            .filter(|_| path.is_file())
            .and_then(|_| crate::planning::artifact_digest(path).ok());
        *self.model.lock() = key;
        key
    }

    fn key(policy: &KvCachePolicy, model: Key, id: &str) -> Key {
        Sha256::new()
            .chain_update(model)
            .chain_update(Sha256::digest(policy.namespace.as_bytes()))
            .chain_update(id.as_bytes())
            .finalize()
            .into()
    }

    pub(crate) fn save(
        &self,
        model: Key,
        id: &str,
        generation: u64,
        size: usize,
        capture: impl FnOnce(Key) -> Option<Bytes>,
    ) {
        let mut state = self.state.lock();
        let Some(policy) = state.policy.clone().filter(|p| !p.disabled) else {
            return;
        };
        if state.generation != generation {
            return;
        }
        let peak = (size as u64)
            .saturating_mul(2)
            .saturating_add(codec::FRAME_LIMIT as u64);
        if !state.make_room(peak, &policy) {
            state.miss(KvMiss::Budget);
            return;
        }
        let key = Self::key(&policy, model, id);
        if state.prepared.as_ref().is_some_and(|p| p.key == key) {
            state.release_prepared();
        }
        let start = Instant::now();
        let Some(bytes) = capture(key) else {
            state.miss(KvMiss::Unsupported);
            return;
        };
        state.stats.copy_time += start.elapsed();
        let size = bytes.len() as u64;
        if size > peak {
            state.miss(KvMiss::Budget);
            return;
        }
        if let Some((root, limit)) = &policy.disk {
            let stored = bytes.as_ref();
            #[cfg(feature = "snapshot-compression")]
            let packed = policy.compression.and_then(|costs| {
                let available = policy
                    .memory
                    .checked_sub(state.stats.memory_bytes)?
                    .checked_sub(state.staging)?
                    .checked_sub(size)?;
                let (report, packed) = costs.pack(stored, available);
                state.stats.last_compression = Some(report);
                packed
            });
            #[cfg(feature = "snapshot-compression")]
            let stored = packed.as_deref().unwrap_or(stored);
            let stored_size = stored.len() as u64;
            if let Some(space) = limit.checked_sub(stored_size) {
                let write = || -> anyhow::Result<u64> {
                    let dir = Directory::lock(root, &policy.namespace)?;
                    let (evicted, _) = dir.trim(space, policy.retention, None)?;
                    codec::write_to_path(&dir.path(&key), stored)?;
                    Ok(evicted)
                };
                match write() {
                    Ok(count) => {
                        state.stats.evictions += count;
                        state.stats.compressed_bytes_saved = state
                            .stats
                            .compressed_bytes_saved
                            .saturating_add(size - stored_size);
                    }
                    Err(_) => state.miss(KvMiss::Storage),
                }
            } else {
                state.miss(KvMiss::Budget);
            }
        }
        if let Some(i) = state.entries.iter().position(|e| e.0 == key) {
            let old = state.entries.remove(i).unwrap();
            state.stats.memory_bytes -= old.2.len() as u64;
        }
        state.stats.memory_bytes += size;
        state.stats.bytes_saved = state.stats.bytes_saved.saturating_add(size);
        state.stats.saves += 1;
        state.entries.push_back((key, Instant::now(), bytes));
    }

    /// Keep the buffer charged through native restore. The callback borrows
    /// the bytes only until the new, independent context owns the state.
    pub(crate) fn restore<T>(
        &self,
        model: Option<Key>,
        id: &str,
        start: impl FnOnce(Option<(&[u8], Key)>) -> (T, bool),
    ) -> (T, Option<KvMiss>) {
        let Some(model) = model else {
            return (start(None).0, None);
        };
        let mut state = self.state.lock();
        let Some(policy) = state.policy.clone().filter(|p| !p.disabled) else {
            drop(state);
            return (start(None).0, None);
        };
        let key = Self::key(&policy, model, id);
        state.make_room(0, &policy);
        let prepared = state.take_prepared(key);
        let prewarmed = prepared.is_some();
        let memory = state
            .entries
            .iter()
            .find(|e| e.0 == key)
            .map(|e| e.2.clone());
        let candidate = match memory.or(prepared) {
            Some(bytes) => Ok(Some(bytes)),
            None => state.load_disk(&policy, &key),
        };
        let bytes = match candidate {
            Ok(Some(bytes)) => bytes,
            other => {
                let miss = other.err();
                if let Some(reason) = miss {
                    state.miss(reason);
                }
                drop(state);
                return (start(None).0, miss);
            }
        };
        let started = Instant::now();
        let (result, stale) = start(Some((&bytes, key)));
        state.stats.copy_time += started.elapsed();
        if stale {
            if let Some(i) = state.entries.iter().position(|e| e.0 == key) {
                state.discard(i);
            }
            if !prewarmed && let Some((root, _)) = &policy.disk {
                let removed = Directory::lock(root, &policy.namespace)
                    .and_then(|dir| std::fs::remove_file(dir.path(&key)));
                match removed {
                    Ok(()) => state.stats.evictions += 1,
                    Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                        state.miss(KvMiss::Storage)
                    }
                    Err(_) => {}
                }
            }
        }
        (result, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn snapshot() -> Bytes {
        codec::build_blob(
            crate::kv::KvMeta {
                model_uuid: "test".into(),
                n_ctx: 1024,
                n_layer: 12,
                tokenizer_digest: [1; 32],
                template_fingerprint: [2; 32],
                created_at_us: chrono::Utc::now().timestamp_micros(),
                kv_token_count: 100,
                transcript_sha256: [3; 32],
            },
            &[7; 4096],
        )
        .unwrap()
    }

    #[test]
    fn prepared_bytes_are_consumed_once_and_revocation_cannot_remove_a_later_save() {
        use PrewarmStatus::*;
        let root = tempfile::tempdir().unwrap();
        let policy = KvCachePolicy::memory("scope", 128 * 1024).with_disk(root.path(), 128 * 1024);
        let key = Cache::key(&policy, [5; 32], "thread");
        let path = Directory::lock(root.path(), "scope").unwrap().path(&key);
        let blob = snapshot();
        fs::write(&path, &blob).unwrap();
        let cache = Cache::new(Some(policy.clone())).unwrap();
        let runtime = crate::Runtime::new().unwrap();
        let hint = || Prewarm::new(runtime.clone(), cache.clone(), Some([5; 32]), "thread");
        let first = hint();
        assert_eq!(first.prepare().status, Prepared);
        assert_eq!(first.explain().last_snapshot_bytes, Some(blob.len() as u64));
        assert_eq!(first.explain().status, Resident);
        let second = hint();
        assert_eq!(second.prepare().status, Resident);
        drop(second);
        assert_eq!(cache.stats().memory_bytes, blob.len() as u64);
        {
            let _busy = cache.state.lock();
            first.revoke();
        }
        assert_eq!(cache.stats().memory_bytes, 0);
        let first = hint();
        assert_eq!(first.prepare().status, Prepared);
        cache.interrupt_prewarm();
        assert_eq!(cache.stats().memory_bytes, 0);
        assert_eq!(first.prepare().status, Prepared);
        fs::remove_file(&path).unwrap();
        assert_eq!(read(&cache, "thread").as_deref(), Some(blob.as_ref()));
        assert_eq!(cache.stats().memory_bytes, 0);
        assert_eq!(first.prepare().status, Missing);
        fs::write(&path, &blob).unwrap();
        assert_eq!(first.prepare().status, Prepared);
        let newer = snapshot();
        cache.save([5; 32], "thread", 0, 4096, |_| Some(newer.clone()));
        first.revoke();
        assert_eq!(read(&cache, "thread").as_deref(), Some(newer.as_ref()));
        assert_eq!(cache.stats().memory_bytes, newer.len() as u64);
    }

    #[test]
    fn prewarm_obeys_the_remaining_budget_scope_and_clear_generation() {
        use PrewarmStatus::*;
        let root = tempfile::tempdir().unwrap();
        let policy = KvCachePolicy::memory("scope", 128 * 1024).with_disk(root.path(), 128 * 1024);
        let key = Cache::key(&policy, [5; 32], "thread");
        let path = Directory::lock(root.path(), "scope").unwrap().path(&key);
        let cache = Cache::new(Some(policy)).unwrap();
        let runtime = crate::Runtime::new().unwrap();
        let hint = Prewarm::new(runtime.clone(), cache.clone(), Some([5; 32]), "thread");
        let other = Prewarm::new(runtime, cache.clone(), Some([6; 32]), "thread");
        let saved = snapshot();
        cache.save([5; 32], "important", 0, 4096, |_| Some(saved.clone()));
        fs::write(&path, vec![1; 128 * 1024]).unwrap();
        assert_eq!(hint.prepare().status, Budget);
        assert_eq!(cache.stats().evictions, 0);
        assert_eq!(cache.stats().memory_bytes, saved.len() as u64);
        fs::write(&path, b"truncated").unwrap();
        assert_eq!(hint.prepare().status, Invalid);
        assert_eq!(cache.stats().memory_bytes, saved.len() as u64);
        fs::write(&path, &saved).unwrap();
        assert_eq!(other.prepare().status, Missing);
        assert_eq!(hint.prepare().status, Prepared);
        cache.clear().unwrap();
        assert_eq!(cache.stats().memory_bytes, 0);
        assert_eq!(hint.prepare().status, Revoked);
        assert_eq!(other.prepare().status, Revoked);
    }

    #[test]
    fn disk_miss_is_bound_to_the_cold_turn_and_does_not_mask_a_shared_prefix() {
        let dir = tempfile::tempdir().unwrap();
        let policy = KvCachePolicy::memory("scope", 4096).with_disk(dir.path(), 65536);
        let model = [5; 32];
        let cache = Cache::new(Some(policy.clone())).unwrap();
        let lookup = |id: &str| {
            let ((), miss) = cache.restore(Some(model), id, |candidate| {
                assert!(candidate.is_none());
                ((), false)
            });
            miss
        };
        let path = |id: &str| {
            let key = Cache::key(&policy, model, id);
            Directory::lock(dir.path(), "scope").unwrap().path(&key)
        };
        fs::write(path("large"), snapshot()).unwrap();
        fs::write(path("broken"), b"broken").unwrap();
        let large = lookup("large");
        let broken = lookup("broken");
        let absent = lookup("absent");
        assert_eq!(large, Some(KvMiss::Budget));
        assert_eq!(broken, Some(KvMiss::Corrupt));
        assert!(absent.is_none());
        assert!(path("large").exists());
        assert!(!path("broken").exists());

        let finish = |actual, miss| {
            let receipt = Arc::new(std::sync::OnceLock::new());
            cache.record(actual, miss, Some(&Arc::downgrade(&receipt)));
            *receipt.get().unwrap()
        };
        assert_eq!(finish(KvReuse::Cold, absent), KvReuse::Cold);
        assert_eq!(
            finish(KvReuse::SharedPrompt(8), broken),
            KvReuse::SharedPrompt(8)
        );
        assert_eq!(finish(KvReuse::Cold, large), KvReuse::Miss(KvMiss::Budget));
        let stats = cache.stats();
        assert_eq!(stats.misses, 2);
        assert_eq!(stats.cold_starts, 2);
        assert_eq!(stats.tokens_skipped, 8);
    }

    #[test]
    fn a_smaller_disk_budget_does_not_turn_a_fresh_entry_into_an_expired_one() {
        let dir = tempfile::tempdir().unwrap();
        let blob = snapshot();
        let model = [5; 32];
        let policy = KvCachePolicy::memory("user", 128 * 1024);
        let write = || {
            let cache = Cache::new(Some(policy.clone().with_disk(dir.path(), 65536))).unwrap();
            cache.save(model, "id", 0, 4096, |_| Some(blob.clone()));
            assert_eq!(cache.stats().saves, 1);
        };
        write();
        let path = Directory::snapshot(dir.path(), "user", &Cache::key(&policy, model, "id"));
        let reader = Cache::new(Some(
            policy.clone().with_disk(dir.path(), blob.len() as u64 - 1),
        ))
        .unwrap();
        let reason = || reader.restore(Some(model), "id", |v| (v.is_none(), false));
        assert_eq!(reason(), (true, Some(KvMiss::Budget)));
        assert!(!path.exists());
        write();
        fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(std::time::UNIX_EPOCH)
            .unwrap();
        assert_eq!(reason(), (true, Some(KvMiss::Expired)));
        assert_eq!(reason(), (true, None));
        assert_eq!(reader.stats().evictions, 2);
        assert_eq!(reader.stats().misses, 2);
    }

    fn read(cache: &Cache, id: &str) -> Option<Vec<u8>> {
        cache
            .restore(Some([5; 32]), id, |candidate| {
                (candidate.map(|(bytes, _)| bytes.to_vec()), false)
            })
            .0
    }

    #[cfg(feature = "backend-llamacpp")]
    #[test]
    fn prompt_capture_respects_opt_in_cost_expiry_budget_and_clear() {
        use std::time::Duration;
        let policy = KvCachePolicy::memory("profile", 16);
        let off = Cache::new(Some(policy.clone())).unwrap();
        assert!(off.prompts([1; 32]).is_none());
        let cache = Cache::new(Some(policy.with_shared_prompts())).unwrap();
        let prompt = cache.prompts([1; 32]).unwrap();
        let key = [2; 32];
        let slow = Duration::from_secs(60);
        prompt.capture(key, 17, slow, |_| panic!("over budget"));
        assert_eq!(cache.stats().last_miss, Some(KvMiss::Budget));
        prompt.capture(key, 16, Duration::ZERO, |buf| buf.len());
        assert_eq!(cache.stats().memory_bytes, 0);
        prompt.capture(key, 16, slow, |buf| {
            buf.fill(7);
            buf.len()
        });
        assert!(prompt.restore(key, |buf| buf == [7; 16]));
        cache.state.lock().entries[0].1 -= Duration::from_secs(3601);
        assert!(!prompt.restore(key, |_| panic!("expired")));
        assert_eq!(cache.stats().last_miss, Some(KvMiss::Expired));
        cache.clear().unwrap();
        prompt.capture(key, 16, slow, |_| panic!("cleared"));
        assert_eq!(cache.stats().memory_bytes, 0);
    }

    #[test]
    fn transient_cost_is_checked_before_copy_and_clear_fences_late_completion() {
        let cache = Cache::new(Some(KvCachePolicy::memory("a", 80 * 1024))).unwrap();
        cache.save([5; 32], "chat", 0, 9000, |_| {
            panic!("unbudgeted native copy")
        });
        assert_eq!(cache.stats().last_miss, Some(KvMiss::Budget));
        cache.save([5; 32], "chat", 0, 4096, |_| Some(snapshot()));
        assert!(read(&cache, "chat").is_some());
        cache.clear().unwrap();
        cache.save([5; 32], "late", 0, 4096, |_| panic!("stale write"));
        assert_eq!(cache.stats().memory_bytes, 0);
        assert!(read(&cache, "late").is_none());
        cache.disable();
        cache.save([5; 32], "disabled", 2, 4096, |_| panic!("disabled"));
        assert_eq!(cache.reserved_mb(), 0);
    }

    #[cfg(feature = "snapshot-compression")]
    #[test]
    fn cold_snapshot_reopens_losslessly_and_checks_both_buffers_before_expansion() {
        let root = tempfile::tempdir().unwrap();
        let policy = KvCachePolicy::memory("cold", 128 * 1024)
            .with_disk(root.path(), 2048)
            .with_compression(super::super::KvCompression {
                codec_us_per_mib: 100,
                storage_us_per_mib: 1000,
                estimated_savings_percent: 50,
            });
        let key = Cache::key(&policy, [5; 32], "id");
        let path = Directory::lock(root.path(), "cold").unwrap().path(&key);
        let cache = Cache::new(Some(policy.clone())).unwrap();
        let blob = snapshot();
        cache.save([5; 32], "id", 0, 4096, |_| Some(blob.clone()));
        let mut packed = fs::read(&path).unwrap();
        assert!(packed.len() < blob.len());
        assert_eq!(
            cache.stats().compressed_bytes_saved,
            (blob.len() - packed.len()) as u64
        );
        let open = || Cache::new(Some(policy.clone())).unwrap();
        assert_eq!(read(&open(), "id").as_deref(), Some(blob.as_ref()));
        let mut small = policy.clone();
        small.memory = (blob.len() + packed.len() - 1) as u64;
        let tight = Cache::new(Some(small)).unwrap();
        let runtime = crate::Runtime::new().unwrap();
        let hint = Prewarm::new(runtime.clone(), tight.clone(), Some([5; 32]), "id");
        assert_eq!(hint.prepare().status, PrewarmStatus::Budget);
        assert_eq!(tight.stats().memory_bytes, 0);
        let enough = open();
        let hint = Prewarm::new(runtime, enough.clone(), Some([5; 32]), "id");
        assert_eq!(hint.prepare().status, PrewarmStatus::Prepared);
        assert_eq!(enough.stats().memory_bytes, blob.len() as u64);
        drop(hint);
        assert_eq!(enough.stats().memory_bytes, 0);
        assert!(read(&tight, "id").is_none());
        assert_eq!(tight.stats().last_miss, Some(KvMiss::Budget));
        assert!(path.exists());
        packed[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        fs::write(&path, &packed).unwrap();
        assert!(read(&open(), "id").is_none());
        fs::write(&path, &packed[..10]).unwrap();
        assert!(read(&open(), "id").is_none());
        assert!(!path.exists());
    }

    #[test]
    fn scoped_disk_reopens_with_isolation_and_discards_damaged_files() {
        let root = tempfile::tempdir().unwrap();
        let policy = |name| KvCachePolicy::memory(name, 128 * 1024).with_disk(root.path(), 10000);
        let open = |name| Cache::new(Some(policy(name))).unwrap();
        let blob = snapshot();
        open("../a").save([5; 32], "id", 0, 4096, |_| Some(blob.clone()));
        let a = open("../a");
        assert_eq!(read(&a, "id").as_deref(), Some(blob.as_ref()));
        assert!(read(&open("../A"), "id").is_none());
        assert!(a.restore(Some([6; 32]), "id", |v| (v.is_none(), false)).0);
        open("../A").clear().unwrap();
        let key = Cache::key(&policy("../a"), [5; 32], "id");
        let path = Directory::lock(root.path(), "../a").unwrap().path(&key);
        let mut damaged = blob.to_vec();
        *damaged.last_mut().unwrap() ^= 1;
        fs::write(&path, damaged).unwrap();
        assert!(read(&a, "id").is_none());
        assert_eq!(a.stats().last_miss, Some(KvMiss::Corrupt));
        assert!(!path.exists());
    }

    #[test]
    fn incompatible_candidate_is_discarded_from_memory_and_disk() {
        let root = tempfile::tempdir().unwrap();
        let policy = KvCachePolicy::memory("a", 128 * 1024).with_disk(root.path(), 65536);
        let cache = Cache::new(Some(policy.clone())).unwrap();
        cache.save([5; 32], "bad", 0, 4096, |_| Some(snapshot()));
        assert!(
            cache
                .restore(Some([5; 32]), "bad", |v| (v.is_some(), true))
                .0
        );
        assert!(read(&cache, "bad").is_none());
        assert!(read(&Cache::new(Some(policy)).unwrap(), "bad").is_none());
    }

    #[test]
    fn failed_delete_blocks_new_disk_writes_but_keeps_an_admitted_memory_copy() {
        let root = tempfile::tempdir().unwrap();
        let blob = snapshot();
        let policy =
            KvCachePolicy::memory("a", 128 * 1024).with_disk(root.path(), blob.len() as u64);
        let old = Directory::lock(root.path(), "a").unwrap().path(&[0; 32]);
        let target = old.with_file_name(format!(
            "{}.piokv",
            hex::encode(Cache::key(&policy, [5; 32], "new"))
        ));
        fs::create_dir(&old).unwrap();
        let cache = Cache::new(Some(policy)).unwrap();
        cache.save([5; 32], "new", 0, 4096, |_| Some(blob.clone()));
        assert_eq!(cache.stats().last_miss, Some(KvMiss::Storage));
        assert!(!target.exists());
        assert_eq!(read(&cache, "new").as_deref(), Some(blob.as_ref()));
        assert!(cache.clear().is_err());
        fs::remove_dir(old).unwrap();
        cache.clear().unwrap();
    }

    #[test]
    fn disk_pressure_keeps_only_the_newest_snapshot_and_expires_after_restart() {
        let root = tempfile::tempdir().unwrap();
        let limit = snapshot().len() as u64 + 32;
        let policy = KvCachePolicy::memory("profile", 128 * 1024).with_disk(root.path(), limit);
        let open = || Cache::new(Some(policy.clone())).unwrap();
        let cache = open();
        for name in ["older", "newer"] {
            cache.save([5; 32], name, 0, 4096, |_| Some(snapshot()));
        }
        let cold = open();
        assert!(read(&cold, "older").is_none());
        assert!(read(&cold, "newer").is_some());
        let key = Cache::key(&policy, [5; 32], "newer");
        let path = Directory::lock(root.path(), "profile").unwrap().path(&key);
        fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(std::time::SystemTime::now() - std::time::Duration::from_secs(7200))
            .unwrap();
        assert!(read(&cold, "newer").is_none());
        assert_eq!(cold.stats().last_miss, Some(KvMiss::Expired));
        assert!(!path.exists());
    }
}
