//! Runtime-local snapshot ownership. Controllers share this bounded store.
//! It owns no runtime, model, session or native context.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use parking_lot::Mutex;
use sha2::{Digest, Sha256};

use super::store::Directory;
use super::types::{CacheMode, Snapshots};
use super::{KvCachePolicy, KvCacheStats, KvMiss, KvReuse, codec, store};
use crate::api::runtime::host::Signals;

#[cfg(test)]
mod interruptions;
mod prewarm;
#[cfg(feature = "backend-llamacpp")]
mod prompt;
#[cfg(feature = "backend-llamacpp")]
pub(crate) use prompt::PromptRequest;
#[cfg(feature = "backend-llamacpp")]
pub use prompt::{PromptReport, PromptStats, PromptStatus};
#[cfg(all(test, feature = "backend-llamacpp"))]
mod qualification;
pub use prewarm::{Prewarm, PrewarmPlan, PrewarmReport, PrewarmStats, PrewarmStatus};

type Key = [u8; 32];

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
pub struct SnapshotRelease {
    pub charge_mb: u64,
    #[serde(skip)]
    generation: u64,
}

#[derive(Clone, Default)]
pub(crate) struct Cache {
    state: Arc<Mutex<State>>,
    // Admission must not wait for a native checkpoint copy or a disk read.
    reserved_mb: Arc<std::sync::atomic::AtomicU64>,
    model: Arc<Mutex<Option<Key>>>,
    interrupts: Arc<std::sync::atomic::AtomicU64>,
    #[cfg(feature = "backend-llamacpp")]
    resident_invalidations: Arc<std::sync::atomic::AtomicU64>,
}

#[derive(Default)]
struct State {
    signals: Arc<Signals>,
    policy: Option<KvCachePolicy>,
    stats: KvCacheStats,
    entries: VecDeque<(Key, Instant, Bytes)>,
    generation: u64,
    reading: Option<Key>,
    staging: u64,
    prepared: Option<prewarm::Prepared>,
    observations: VecDeque<prewarm::Observation>,
    #[cfg(feature = "backend-llamacpp")]
    prompt_history: crate::planning::PromptHistory,
}

impl KvCachePolicy {
    fn remaining_at_restore(&self, created_at_us: i64) -> Result<Duration, KvMiss> {
        let age = chrono::Utc::now()
            .timestamp_micros()
            .checked_sub(created_at_us)
            .and_then(|us| u64::try_from(us).ok())
            .ok_or(KvMiss::Corrupt)?;
        self.retention
            .checked_sub(Duration::from_micros(age))
            .filter(|remaining| !remaining.is_zero())
            .ok_or(KvMiss::Expired)
    }
}

impl State {
    fn can_save(&mut self) -> bool {
        if self.signals.schedule().background_allowed {
            return true;
        }
        self.stats.skipped_saves = self.stats.skipped_saves.saturating_add(1);
        false
    }

    fn active(&self) -> Option<&KvCachePolicy> {
        self.policy
            .as_ref()
            .filter(|p| p.mode == CacheMode::Enabled)
    }

    fn continuations(&self) -> Option<&KvCachePolicy> {
        self.active().filter(|p| p.snapshots != Snapshots::Prompts)
    }

    #[cfg(feature = "backend-llamacpp")]
    fn shared_prompts(&self) -> Option<&KvCachePolicy> {
        self.active()
            .filter(|p| p.snapshots != Snapshots::Continuations)
    }

    fn reclaimable(&self) -> Option<SnapshotRelease> {
        let reserved = self.active()?.memory.div_ceil(1024 * 1024);
        Some(SnapshotRelease {
            charge_mb: reserved.checked_sub(self.staging.div_ceil(1024 * 1024))?,
            generation: self.generation,
        })
    }

    fn suspended(&self) -> bool {
        self.policy
            .as_ref()
            .is_some_and(|p| p.mode == CacheMode::Suspended)
    }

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
        if evicted > 0 {
            self.observations.clear();
        }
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
        let start = Instant::now();
        #[cfg(all(unix, feature = "backend-llamacpp"))]
        let bytes = if policy.mapped_disk && size > 0 {
            let file = std::fs::File::open(&path).map_err(|_| Storage)?;
            let metadata = file.metadata().map_err(|_| Storage)?;
            if !metadata.is_file() || metadata.len() != size {
                return Err(Storage);
            }
            let len = usize::try_from(size).map_err(|_| Budget)?;
            // SAFETY: with_mapped_disk requires immutable published files.
            // The namespace lock protects lookup, and Gen2 only replaces
            // whole files. The Bytes owner keeps the mapping alive.
            let map =
                unsafe { memmap2::MmapOptions::new().len(len).map(&file) }.map_err(|_| Storage)?;
            Bytes::from_owner(map)
        } else {
            codec::read_limited(&path, size).map_err(|_| Storage)?
        };
        #[cfg(not(all(unix, feature = "backend-llamacpp")))]
        let bytes = codec::read_limited(&path, size).map_err(|_| Storage)?;
        let validate = || {
            #[cfg(feature = "snapshot-compression")]
            let bytes = super::compression::unpack(bytes, |peak| self.make_room(peak, policy))?;
            let (header, _) = codec::parse_blob(&bytes).map_err(|_| Corrupt)?;
            let remaining = policy.remaining_at_restore(header.meta.created_at_us)?;
            self.observe(
                *key,
                bytes.len() as u64,
                size,
                Some(start.elapsed()),
                remaining,
            );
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
    pub(crate) prepared_tokens: Option<usize>,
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
        if let Some((bytes, tokens)) = state.take_prompt(key) {
            let start = Instant::now();
            let loaded = load(&bytes);
            state.stats.copy_time += start.elapsed();
            let stats = &mut state.stats.prompt;
            stats.offered += 1;
            if loaded {
                stats.skipped_tokens += tokens;
            } else {
                stats.unused_tokens += tokens;
                state.miss(KvMiss::Corrupt);
            }
            return loaded;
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
        if state.generation != self.generation || size == 0 || !state.can_save() {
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
        let Ok(mut buf) = codec::SnapshotBuffer::new(size) else {
            state.miss(KvMiss::Budget);
            return;
        };
        let written = write(buf.writable());
        let elapsed = start.elapsed();
        state.stats.copy_time += elapsed;
        // One save and a comparable restore must beat the observed prefill.
        if written != size || elapsed.saturating_mul(2) >= prefill || !state.can_save() {
            return;
        }
        state.stats.memory_bytes += size as u64;
        state.stats.bytes_saved = state.stats.bytes_saved.saturating_add(size as u64);
        state.stats.saves += 1;
        state.entries.push_back((key, Instant::now(), buf.freeze()));
    }
}

impl Cache {
    #[cfg(feature = "backend-llamacpp")]
    pub(crate) fn prompts(&self, model: Key) -> Option<PromptCache> {
        let state = self.state.lock();
        let p = state.shared_prompts()?;
        Some(PromptCache {
            cache: self.clone(),
            generation: state.generation,
            prepared_tokens: state.prepared.as_ref().and_then(|checkpoint| {
                match checkpoint.source {
                    prewarm::Source::Prompt { tokens } if !checkpoint.expired() => {
                        usize::try_from(tokens).ok()
                    }
                    _ => None,
                }
            }),
            identity: Sha256::new()
                .chain_update(b"gen2-prompt-v1")
                .chain_update(model)
                .chain_update(Sha256::digest(p.namespace.as_bytes())),
        })
    }

    #[cfg(test)]
    fn new(policy: Option<KvCachePolicy>) -> crate::Result<Self> {
        Self::for_runtime(policy, Arc::default())
    }

    pub(crate) fn for_runtime(
        policy: Option<KvCachePolicy>,
        signals: Arc<Signals>,
    ) -> crate::Result<Self> {
        if let Some(p) = &policy
            && p.snapshots == Snapshots::Prompts
            && p.disk.is_some()
        {
            return Err(crate::Error::InvalidRequest(
                "disk storage requires continuation snapshots".into(),
            ));
        }
        if let Some(p) = &policy
            && p.mode == CacheMode::Enabled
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
        let cache = Self {
            state: Arc::new(Mutex::new(State {
                policy,
                signals,
                ..Default::default()
            })),
            ..Default::default()
        };
        cache.publish_charge(&cache.state.lock());
        Ok(cache)
    }

    pub(crate) fn environment(&self) -> bool {
        self.state.lock().policy.is_none() && store::keepwarm_enabled()
    }

    pub(crate) fn generation(&self) -> Option<u64> {
        let state = self.state.lock();
        state.continuations().map(|_| state.generation)
    }

    pub(crate) fn reserved_mb(&self) -> u64 {
        self.reserved_mb.load(std::sync::atomic::Ordering::Acquire)
    }

    fn publish_charge(&self, state: &State) {
        let bytes = state.active().map_or(state.staging, |p| p.memory);
        self.reserved_mb.store(
            bytes.div_ceil(1024 * 1024),
            std::sync::atomic::Ordering::Release,
        );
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
            .map_or_else(store::keepwarm_enabled, |p| p.mode == CacheMode::Enabled);
        stats.suspended = state.suspended();
        stats
    }

    fn reset_memory(&self, state: &mut State) {
        state.generation += 1;
        self.interrupt_prewarm();
        state.release_prepared();
        state.observations.clear();
        #[cfg(feature = "backend-llamacpp")]
        {
            state.prompt_history = Default::default();
        }
        state.entries.clear();
        state.stats.memory_bytes = 0;
    }

    pub(crate) fn reclaimable(&self) -> Option<SnapshotRelease> {
        self.state.try_lock()?.reclaimable()
    }

    pub(crate) fn suspend_if(
        &self,
        allowed: impl FnOnce(SnapshotRelease) -> bool,
    ) -> Option<SnapshotRelease> {
        let mut state = self.state.lock();
        let release = state.reclaimable().filter(|r| allowed(*r))?;
        self.reset_memory(&mut state);
        state.policy.as_mut().unwrap().mode = CacheMode::Suspended;
        self.publish_charge(&state);
        Some(release)
    }

    pub(crate) fn suspend(&self) {
        self.suspend_if(|_| true);
    }

    pub(crate) fn resume_charge_mb(&self) -> Option<u64> {
        let state = self.state.try_lock()?;
        let p = state.policy.as_ref()?;
        (state.suspended() && state.reading.is_none()).then(|| p.memory.div_ceil(1024 * 1024))
    }

    pub(crate) fn resume(&self) -> bool {
        let mut state = self.state.lock();
        if !state.suspended() || state.reading.is_some() {
            return false;
        }
        state.policy.as_mut().unwrap().mode = CacheMode::Enabled;
        self.publish_charge(&state);
        true
    }

    pub(crate) fn disable(&self) {
        let mut state = self.state.lock();
        self.reset_memory(&mut state);
        state
            .policy
            .get_or_insert_with(KvCachePolicy::disabled)
            .mode = CacheMode::Disabled;
        self.publish_charge(&state);
    }

    pub(crate) fn clear(&self) -> std::io::Result<()> {
        let mut state = self.state.lock();
        self.reset_memory(&mut state);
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
            KvReuse::WarmAppend(n) | KvReuse::PreparedMessage(n) => {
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
        let managed = self
            .state
            .lock()
            .policy
            .as_ref()
            .is_some_and(|p| p.mode != CacheMode::Disabled);
        let key = (managed && path.is_file())
            .then(|| crate::planning::artifact_digest(path).ok())
            .flatten();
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
        let Some(policy) = state.continuations().cloned() else {
            return;
        };
        if state.generation != generation || !state.can_save() {
            return;
        }
        let key = Self::key(&policy, model, id);
        if state.reading == Some(key) {
            self.interrupt_prewarm();
        }
        let peak = codec::capture_peak(size);
        if !state.make_room(peak, &policy) {
            state.miss(KvMiss::Budget);
            return;
        }
        if state.prepared.as_ref().is_some_and(|p| p.key == key) {
            state.release_prepared();
        }
        let start = Instant::now();
        let Some(bytes) = capture(key) else {
            state.miss(KvMiss::Unsupported);
            return;
        };
        state.stats.copy_time += start.elapsed();
        if !state.can_save() {
            return;
        }
        let size = bytes.len() as u64;
        if size > peak {
            state.miss(KvMiss::Budget);
            return;
        }
        if let Some(i) = state.entries.iter().position(|e| e.0 == key) {
            let old = state.entries.remove(i).unwrap();
            state.stats.memory_bytes -= old.2.len() as u64;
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
            #[cfg(feature = "snapshot-compression")]
            if policy.compression.is_some() && !state.can_save() {
                return;
            }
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
                        if count > 0 {
                            state.observations.clear();
                        }
                        state.observe(
                            key,
                            size,
                            stored_size,
                            None,
                            policy.retention.saturating_sub(start.elapsed()),
                        );
                        state.stats.compressed_bytes_saved = state
                            .stats
                            .compressed_bytes_saved
                            .saturating_add(size - stored_size);
                    }
                    Err(_) => {
                        state.observations.clear();
                        state.miss(KvMiss::Storage);
                    }
                }
            } else {
                state.forget(key);
                state.miss(KvMiss::Budget);
            }
        }
        state.stats.memory_bytes += size;
        state.stats.bytes_saved = state.stats.bytes_saved.saturating_add(size);
        state.stats.saves += 1;
        state.entries.push_back((key, start, bytes));
    }

    /// Keep the buffer charged through native restore. The callback borrows
    /// the bytes only until the new, independent context owns the state.
    pub(crate) fn restore<T>(
        &self,
        model: Option<Key>,
        id: &str,
        resume: Option<&crate::planning::ResumeRequest>,
        start: impl FnOnce(Option<(&[u8], Key)>) -> (T, bool),
    ) -> (T, Option<KvMiss>) {
        let Some(model) = model else {
            return (start(None).0, None);
        };
        let mut state = self.state.lock();
        let Some(policy) = state.continuations().cloned() else {
            drop(state);
            return (start(None).0, None);
        };
        let key = Self::key(&policy, model, id);
        if state.reading == Some(key) {
            self.interrupt_prewarm();
        }
        state.make_room(0, &policy);
        if let Some(request) = resume {
            let plan = state.resume_plan(Some(key), request.costs, 0, Ok(()));
            let _ = request.plan.set(plan);
            if let Some(reason) = plan.skip_reason {
                if state.prepared.as_ref().is_some_and(|p| p.key == key) {
                    state.release_prepared();
                }
                state.miss(reason);
                drop(state);
                return (start(None).0, Some(reason));
            }
        }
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
                if !matches!(miss, Some(KvMiss::Budget | KvMiss::Storage)) {
                    state.forget(key);
                }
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
            state.forget(key);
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
        snapshot_with_size(4096)
    }

    pub(super) fn snapshot_with_size(size: usize) -> Bytes {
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
            &vec![7; size],
        )
        .unwrap()
    }

    #[cfg(all(unix, feature = "backend-llamacpp"))]
    #[test]
    fn mapped_disk_restore_validates_data_and_survives_atomic_replacement() {
        let root = tempfile::tempdir().unwrap();
        // SAFETY: only this test writes to the private directory via atomic rename.
        let policy = unsafe {
            KvCachePolicy::memory("scope", 128 << 10).with_mapped_disk(root.path(), 128 << 10)
        };
        let key = [4; 32];
        let path = Directory::snapshot(root.path(), "scope", &key);
        let cache = Cache::new(Some(policy.clone())).unwrap();
        let original = snapshot();
        codec::write_to_path(&path, &original).unwrap();
        let mut state = cache.state.lock();
        let bytes = state.load_disk(&policy, &key).unwrap().unwrap();
        codec::write_to_path(&path, b"invalid").unwrap();
        assert_eq!(bytes, original);
        assert_eq!(state.load_disk(&policy, &key), Err(KvMiss::Corrupt));
        assert!(!path.exists());
    }

    #[test]
    fn resume_uses_local_evidence_and_only_stages_when_the_work_fits() {
        use crate::planning::{ResumeChoice, ResumeCosts};
        let root = tempfile::tempdir().unwrap();
        let policy = KvCachePolicy::memory("scope", 128 * 1024).with_disk(root.path(), 128 * 1024);
        let model = [5; 32];
        let cache = Cache::new(Some(policy)).unwrap();
        let runtime = crate::Runtime::new().unwrap();
        let hint = |id| Prewarm::new(runtime.clone(), cache.clone(), Some(model), id);
        let costs = ResumeCosts {
            cold_prefill_us: 100,
            restore_us: 20,
            prepare_us: Some(80),
        };
        let blob = snapshot();
        let size = blob.len() as u64;
        cache.save(model, "a", 0, 4096, |_| Some(blob.clone()));
        let a = hint("a");
        let resident = a.plan_resume(costs, 80);
        assert_eq!(resident.choice, ResumeChoice::Exact);
        assert_eq!(resident.exact_on_demand_us, Some(20));
        assert_eq!(resident.peak_extra_bytes, Some(0));
        cache.state.lock().discard(0);
        let before = cache.stats();
        let disk = a.plan_resume(costs, 80);
        assert_eq!(disk.choice, ResumeChoice::Prewarm);
        assert_eq!(disk.exact_on_demand_us, Some(100));
        assert_eq!(disk.peak_extra_bytes, Some(size));
        assert_eq!(a.plan_resume(costs, 79).choice, ResumeChoice::Cold);
        assert!(a.prepare_if_faster(costs, 79).is_none());
        assert_eq!(cache.stats(), before);
        let cheaper = ResumeCosts {
            prepare_us: Some(79),
            ..costs
        };
        assert_eq!(a.plan_resume(cheaper, 0).choice, ResumeChoice::Exact);
        let huge = ResumeCosts {
            prepare_us: Some(u64::MAX),
            ..costs
        };
        assert_eq!(a.plan_resume(huge, 0).choice, ResumeChoice::Cold);
        let other = hint("b");
        assert_eq!(other.plan_resume(cheaper, 90).choice, ResumeChoice::Probe);
        assert!(other.prepare_if_faster(cheaper, 90).is_none());
        assert_eq!(
            a.prepare_if_faster(costs, 80).unwrap().status,
            PrewarmStatus::Prepared
        );
        assert_eq!(cache.stats().memory_bytes, size);
        let read = a.explain().last_prepare_us.unwrap();
        a.revoke();
        assert_eq!(
            a.plan_resume(costs, 80).prewarm_status,
            PrewarmStatus::Revoked
        );
        assert_eq!(cache.stats().memory_bytes, 0);
        let fresh = hint("a");
        assert_eq!(fresh.plan_resume(costs, 80).prepare_us, Some(read));
        cache.save(model, "a", 0, 4096, |_| Some(blob.clone()));
        assert_eq!(fresh.explain().last_prepare_us, None);
        cache.clear().unwrap();
        assert_eq!(fresh.plan_resume(costs, 80).snapshot_bytes, None);
        assert!(fresh.prepare_if_faster(costs, 80).is_none());
        assert_eq!(
            hint("a").plan_resume(cheaper, 90).choice,
            ResumeChoice::Probe
        );
    }

    #[cfg(feature = "snapshot-compression")]
    #[test]
    fn prewarm_estimate_counts_packed_and_expanded_buffers_together() {
        use crate::planning::{ResumeChoice, ResumeCosts};
        let dir = tempfile::tempdir().unwrap();
        let policy = KvCachePolicy::memory("scope", 256 * 1024)
            .with_disk(dir.path(), 256 * 1024)
            .with_compression(crate::kv::KvCompression {
                codec_us_per_mib: 1,
                storage_us_per_mib: 1000,
                estimated_savings_percent: 50,
            });
        let model = [7; 32];
        let key = Cache::key(&policy, model, "a");
        let file = Directory::snapshot(dir.path(), "scope", &key);
        let cache = Cache::new(Some(policy)).unwrap();
        let blob = snapshot();
        cache.save(model, "a", 0, 4096, |_| Some(blob.clone()));
        let packed = file.metadata().unwrap().len();
        let raw = blob.len() as u64;
        assert!(packed < raw);
        let peak = raw + packed;
        let hint = Prewarm::new(
            crate::Runtime::new().unwrap(),
            cache.clone(),
            Some(model),
            "a",
        );
        let set_budget = |bytes| cache.state.lock().policy.as_mut().unwrap().memory = bytes;
        cache.state.lock().discard(0);
        let costs = ResumeCosts {
            cold_prefill_us: 100,
            restore_us: 20,
            prepare_us: Some(30),
        };
        set_budget(peak - 1);
        let refused = hint.plan_resume(costs, 30);
        assert_eq!(refused.peak_extra_bytes, Some(peak));
        assert_eq!(refused.prewarm_status, PrewarmStatus::Budget);
        assert_eq!(refused.choice, ResumeChoice::Cold);
        assert_eq!(refused.skip_reason, Some(KvMiss::Budget));
        let request = crate::planning::ResumeRequest {
            costs,
            plan: Default::default(),
        };
        let (_, miss) = cache.restore(Some(model), "a", Some(&request), |v| {
            assert!(v.is_none());
            ((), false)
        });
        assert_eq!(miss, Some(KvMiss::Budget));
        assert!(hint.prepare_if_faster(costs, 30).is_none());
        assert_eq!(cache.stats().memory_bytes, 0);
        set_budget(256 * 1024);
        cache.save(model, "b", 0, 4096, |_| Some(blob.clone()));
        set_budget(peak);
        let reclaim = hint.plan_resume(costs, 30);
        assert_eq!(reclaim.prewarm_status, PrewarmStatus::Budget);
        assert_eq!(reclaim.choice, ResumeChoice::Exact);
        assert_eq!(reclaim.reclaimable_limit_bytes, peak);
        assert!(reclaim.available_bytes < peak);
        assert!(hint.prepare_if_faster(costs, 30).is_none());
        assert_eq!(cache.stats().memory_bytes, raw);
        cache.state.lock().discard(0);
        assert_eq!(hint.plan_resume(costs, 30).choice, ResumeChoice::Prewarm);
        assert_eq!(hint.prepare_if_faster(costs, 30).unwrap().bytes, raw);
        assert_eq!(cache.stats().memory_bytes, raw);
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
        let other = Prewarm::new(runtime.clone(), cache.clone(), Some([5; 32]), "other");
        assert_eq!(other.explain().last_snapshot_bytes, None);
        assert_eq!(other.explain().last_prepare_us, None);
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
        assert_eq!(first.explain().last_prepare_us, None);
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
            let ((), miss) = cache.restore(Some(model), id, None, |candidate| {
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
        let reason = || reader.restore(Some(model), "id", None, |v| (v.is_none(), false));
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
            .restore(Some([5; 32]), id, None, |candidate| {
                (candidate.map(|(bytes, _)| bytes.to_vec()), false)
            })
            .0
    }

    #[cfg(feature = "backend-llamacpp")]
    #[test]
    fn prompts_only_keeps_prefixes_without_checkpointing_replies() {
        let policy = KvCachePolicy::prompts_only("scope", 64).with_shared_prompts();
        assert!(Cache::new(Some(policy.clone().with_disk("unused", 64))).is_err());
        let cache = Cache::new(Some(policy)).unwrap();
        assert!(cache.generation().is_none());
        assert_eq!(cache.reserved_mb(), 1);
        let prompts = cache.prompts([1; 32]).unwrap();
        let key = [2; 32];
        prompts.capture(key, 16, Duration::from_secs(60), |bytes| bytes.len());
        let generation = cache.state.lock().generation;
        cache.save([5; 32], "chat", generation, 16, |_| panic!("checkpoint"));
        assert!(read(&cache, "chat").is_none());
        assert!(prompts.restore(key, |bytes| bytes.len() == 16));
        assert_eq!(cache.stats().saves, 1);
        cache.suspend();
        assert_eq!(cache.reserved_mb(), 0);
        assert!(cache.prompts([1; 32]).is_none());
        assert!(cache.resume());
        assert!(cache.generation().is_none());
        assert!(!prompts.restore(key, |_| panic!("stale prefix")));
        assert!(cache.prompts([1; 32]).is_some());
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

    #[cfg(feature = "backend-llamacpp")]
    #[test]
    fn native_checkpoint_copy_does_not_block_ledger_reads() {
        let policy = KvCachePolicy::memory("copy", 7 << 20).with_shared_prompts();
        let cache = Cache::new(Some(policy)).unwrap();
        let prompt = cache.prompts([1; 32]).unwrap();
        let (entered, ready) = std::sync::mpsc::channel();
        let (release, wait) = std::sync::mpsc::channel();
        let (send, recv) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let cache = &cache;
            scope.spawn(move || {
                prompt.capture([2; 32], 8, Duration::from_secs(60), |bytes| {
                    entered.send(()).unwrap();
                    wait.recv_timeout(Duration::from_secs(5)).unwrap();
                    bytes.len()
                })
            });
            ready.recv_timeout(Duration::from_secs(5)).unwrap();
            scope.spawn(move || send.send(cache.reserved_mb()).unwrap());
            let during = recv.recv_timeout(Duration::from_secs(2));
            release.send(()).unwrap();
            assert_eq!(during.unwrap(), 7);
        });
        cache.disable();
        assert_eq!(cache.reserved_mb(), 0);
    }

    #[cfg(all(target_os = "macos", feature = "backend-llamacpp"))]
    #[test]
    #[ignore = "run alone to isolate process allocator counters"]
    fn prompt_snapshot_churn_releases_pages_without_large_heap_buffers() {
        use crate::advanced::runtime::MemoryUsage;
        const MIB: usize = 1 << 20;
        let cache = Cache::new(Some(
            KvCachePolicy::memory("churn", (32 * MIB) as u64).with_shared_prompts(),
        ))
        .unwrap();
        let prompt = cache.prompts([1; 32]).unwrap();
        let heap = || MemoryUsage::read().heap_used_bytes.unwrap();
        let before = heap();
        for n in [21, 25, 17, 32, 19] {
            let size = n * MIB;
            let key = [n as u8; 32];
            prompt.capture(key, size, Duration::from_secs(60), |bytes| {
                bytes.fill(n as u8);
                bytes.len()
            });
            assert_eq!(cache.stats().memory_bytes, size as u64);
            let heap_delta = heap().saturating_sub(before);
            assert!(
                heap_delta < MIB as u64,
                "heap grew {heap_delta} bytes for a {size}-byte snapshot"
            );
            assert!(prompt.restore(key, |bytes| bytes.len() == size
                && bytes.iter().all(|&b| b == n as u8)));
        }
        assert_eq!(cache.stats().evictions, 4);
        cache.suspend();
        assert_eq!(cache.stats().memory_bytes, 0);
        assert_eq!(cache.reserved_mb(), 0);
    }

    #[cfg(all(unix, feature = "backend-llamacpp"))]
    #[test]
    fn one_large_snapshot_fits_at_payload_plus_frame_limit() {
        let size = 4 << 20;
        let limit = (size + codec::FRAME_LIMIT) as u64;
        let model = [5; 32];
        let cache = Cache::new(Some(KvCachePolicy::memory("room", limit - 1))).unwrap();
        cache.save(model, "chat", 0, size, |_| panic!("unbudgeted capture"));
        assert_eq!(cache.stats().last_miss, Some(KvMiss::Budget));
        let cache = Cache::new(Some(KvCachePolicy::memory("room", limit))).unwrap();
        let expected = snapshot_with_size(size);
        let (header, payload) = codec::parse_blob(&expected).unwrap();
        cache.save(model, "chat", 0, size, |_| {
            Some(
                codec::capture_blob(header.meta, size, |dest| {
                    dest.copy_from_slice(payload);
                    Ok(size)
                })
                .unwrap(),
            )
        });
        assert_eq!(cache.stats().memory_bytes, expected.len() as u64);
        assert!(read(&cache, "chat").unwrap() == expected.as_ref());
        cache.suspend();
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
        assert!(
            a.restore(Some([6; 32]), "id", None, |v| (v.is_none(), false))
                .0
        );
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
                .restore(Some([5; 32]), "bad", None, |v| (v.is_some(), true))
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
