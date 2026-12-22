use super::{Cache, Directory, Key, State, codec};
use crate::planning::{ResumeChoice, ResumeCosts, ResumePlan, Snapshot};
use crate::{Model, Runtime, Session};
use bytes::Bytes;
use serde::Serialize;
use std::{
    io::{ErrorKind, Read},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub enum PrewarmStatus {
    Eligible,
    Disabled,
    HostBusy,
    CacheBusy,
    Resident,
    Missing,
    Budget,
    Invalid,
    Storage,
    Revoked,
    Prepared,
}

/// Preview uses only local observations for this scoped model and session.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct PrewarmPlan {
    pub status: PrewarmStatus,
    pub available_bytes: u64,
    pub last_snapshot_bytes: Option<u64>,
    pub last_prepare_us: Option<u64>,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct PrewarmReport {
    pub status: PrewarmStatus,
    /// Uncompressed bytes retained on successful preparation.
    pub bytes: u64,
    pub elapsed_us: u64,
}

/// Lifetime counters for the runtime's one speculative read slot.
/// Bytes count completed input chunks, before any decompression.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct PrewarmStats {
    /// Slot acquisitions, including files later found missing or invalid.
    pub started: u64,
    pub aborted: u64,
    pub prepared: u64,
    /// Handed to the backend for validation. Actual hits appear in KV reuse.
    pub offered: u64,
    /// Published but never offered, including withdrawals and expiry.
    pub discarded: u64,
    /// Input bytes from finished attempts, including aborted reads.
    pub read_bytes: u64,
    /// Aborted input plus discarded input. Excludes rejected backend offers.
    pub unused_bytes: u64,
}

/// Scope for one speculative disk read. Keep it alive until the next turn
/// consumes the snapshot. Drop or revoke to withdraw an unused hint.
#[must_use]
pub struct Prewarm {
    runtime: Runtime,
    cache: Cache,
    target: Option<(Key, u64)>,
    revoked: Arc<AtomicBool>,
}

pub(super) enum Source {
    Disk {
        stored: u64,
    },
    #[cfg(feature = "backend-llamacpp")]
    Prompt {
        tokens: u64,
    },
}

pub(super) struct Prepared {
    pub(super) key: Key,
    pub(super) owner: Arc<AtomicBool>,
    pub(super) interrupts: Arc<std::sync::atomic::AtomicU64>,
    pub(super) started_at: u64,
    pub(super) bytes: Bytes,
    pub(super) source: Source,
    pub(super) since: Instant,
    pub(super) remaining: Duration,
}

impl Prepared {
    pub(super) fn expired(&self) -> bool {
        self.owner.load(Ordering::Acquire)
            || self.started_at != self.interrupts.load(Ordering::Acquire)
            || self.since.elapsed() >= self.remaining
    }
}

pub(super) struct Observation {
    key: Key,
    bytes: u64,
    peak: u64,
    elapsed_us: Option<u64>,
    since: Instant,
    remaining: Duration,
}

impl State {
    pub(super) fn forget(&mut self, key: Key) {
        if let Some(i) = self.observations.iter().position(|o| o.key == key) {
            self.observations.remove(i);
        }
    }

    pub(super) fn observe(
        &mut self,
        key: Key,
        bytes: u64,
        stored: u64,
        elapsed: Option<Duration>,
        remaining: Duration,
    ) {
        self.forget(key);
        if self.observations.len() == 512 {
            self.observations.pop_front();
        }
        self.observations.push_back(Observation {
            key,
            bytes,
            peak: if stored == bytes {
                bytes
            } else {
                stored.saturating_add(bytes)
            },
            elapsed_us: elapsed.map(|t| u64::try_from(t.as_micros()).unwrap_or(u64::MAX)),
            since: Instant::now(),
            remaining,
        });
    }

    fn observation(&self, key: Key) -> Option<&Observation> {
        self.observations
            .iter()
            .rev()
            .find(|o| o.key == key && o.since.elapsed() < o.remaining)
    }

    pub(super) fn available(&self) -> u64 {
        let expired = self
            .prepared
            .as_ref()
            .filter(|p| p.expired())
            .map_or(0, |p| p.bytes.len() as u64);
        self.active().map_or(0, |p| {
            p.memory
                .saturating_sub(self.stats.memory_bytes - expired + self.staging)
        })
    }

    pub(super) fn resume_plan(
        &self,
        key: Option<Key>,
        costs: ResumeCosts,
        lead_us: u64,
        permission: Result<(), PrewarmStatus>,
    ) -> ResumePlan {
        use PrewarmStatus::*;
        let available = self.available();
        let (Some(key), Some(policy)) = (key, self.continuations()) else {
            return Snapshot::default().evaluate(
                costs,
                lead_us,
                available,
                permission.err().unwrap_or(Disabled),
            );
        };
        let prepared = self.prepared.as_ref().filter(|p| !p.expired());
        let resident = self
            .entries
            .iter()
            .find(|e| e.0 == key && e.1.elapsed() < policy.retention)
            .map(|e| e.2.len() as u64)
            .or_else(|| {
                prepared
                    .filter(|p| p.key == key && matches!(p.source, Source::Disk { .. }))
                    .map(|p| p.bytes.len() as u64)
            });
        let status = match permission {
            Err(reason) => reason,
            _ if policy.disk.is_none() => Disabled,
            _ if resident.is_some() => Resident,
            _ if prepared.is_some() || self.reading.is_some() => CacheBusy,
            _ if available == 0 => Budget,
            _ => Eligible,
        };
        let sample = self.observation(key);
        Snapshot {
            resident,
            disk_enabled: policy.disk.is_some(),
            reclaimable_limit_bytes: policy.memory.saturating_sub(self.staging),
            bytes: sample.map(|s| s.bytes),
            peak: sample.map(|s| s.peak),
            measured_us: sample.and_then(|s| s.elapsed_us),
        }
        .evaluate(costs, lead_us, available, status)
    }

    pub(super) fn release_prepared(&mut self) {
        if let Some(p) = self.prepared.take() {
            self.stats.memory_bytes -= p.bytes.len() as u64;
            match p.source {
                Source::Disk { stored } => {
                    let stats = &mut self.stats.prewarm;
                    stats.discarded += 1;
                    stats.unused_bytes = stats.unused_bytes.saturating_add(stored);
                }
                #[cfg(feature = "backend-llamacpp")]
                Source::Prompt { tokens } => {
                    self.stats.prompt.discarded += 1;
                    self.stats.prompt.unused_tokens += tokens;
                }
            }
        }
    }

    pub(super) fn take_prepared(&mut self, key: Key) -> Option<Bytes> {
        if self.prepared.as_ref()?.key != key
            || !matches!(self.prepared.as_ref()?.source, Source::Disk { .. })
        {
            return None;
        }
        if self.prepared.as_ref()?.expired() {
            self.release_prepared();
            return None;
        }
        let p = self.prepared.take()?;
        self.stats.prewarm.offered += 1;
        // The cache lock stays held until native restore releases the borrow.
        self.stats.memory_bytes -= p.bytes.len() as u64;
        Some(p.bytes)
    }
}

impl Cache {
    #[cfg(feature = "backend-llamacpp")]
    pub(crate) fn prewarm_generation(&self) -> u64 {
        self.interrupts.load(Ordering::Acquire)
    }

    pub(crate) fn interrupt_prewarm(&self) {
        #[cfg(feature = "backend-llamacpp")]
        self.resident_invalidations.fetch_add(1, Ordering::AcqRel);
        self.defer_prewarm();
    }

    pub(crate) fn defer_prewarm(&self) {
        self.interrupts.fetch_add(1, Ordering::AcqRel);
    }
}

impl Model {
    /// Offer one persisted conversation for background preparation. This
    /// captures identity without reading disk or changing model residency.
    pub fn prewarm(&self, session: &Session) -> Prewarm {
        let cache = self.loaded().session_cache.clone().unwrap_or_default();
        let model = *cache.model.lock();
        Prewarm::new(self.runtime(), cache, model, session.id().as_ref())
    }
}

impl Drop for Prewarm {
    fn drop(&mut self) {
        self.revoke();
    }
}

struct Staging<'a> {
    cache: Option<&'a Cache>,
    read_bytes: u64,
}

impl Staging<'_> {
    fn finish(&mut self, state: &mut State) {
        state.reading = None;
        state.staging = 0;
        if let Some(cache) = self.cache.take() {
            cache.publish_charge(state);
        }
        let stats = &mut state.stats.prewarm;
        stats.read_bytes = stats.read_bytes.saturating_add(self.read_bytes);
    }
}

impl Drop for Staging<'_> {
    fn drop(&mut self) {
        if let Some(cache) = self.cache {
            let mut state = cache.state.lock();
            self.finish(&mut state);
            let stats = &mut state.stats.prewarm;
            stats.aborted += 1;
            stats.unused_bytes = stats.unused_bytes.saturating_add(self.read_bytes);
        }
    }
}

impl Prewarm {
    pub(super) fn new(runtime: Runtime, cache: Cache, model: Option<Key>, id: &str) -> Self {
        let target = model.and_then(|model| {
            let state = cache.state.lock();
            let policy = state.continuations()?;
            Some((Cache::key(policy, model, id), state.generation))
        });
        Self {
            runtime,
            cache,
            target,
            revoked: Arc::default(),
        }
    }

    /// Signal withdrawal without waiting for a running restore. A busy
    /// cache reclaims the bytes on its next access.
    pub fn revoke(&self) {
        self.revoked.store(true, Ordering::Release);
        let Some(mut state) = self.cache.state.try_lock() else {
            return;
        };
        if state
            .prepared
            .as_ref()
            .is_some_and(|p| Arc::ptr_eq(&p.owner, &self.revoked))
        {
            state.release_prepared();
        }
    }

    fn check(&self) -> Result<(), PrewarmStatus> {
        if self.revoked.load(Ordering::Acquire) {
            return Err(PrewarmStatus::Revoked);
        }
        if !self.runtime.host_schedule().prewarm_allowed {
            return Err(PrewarmStatus::HostBusy);
        }
        Ok(())
    }

    fn eligible(&self, state: &State) -> Result<Key, PrewarmStatus> {
        self.check()?;
        let (key, generation) = self.target.ok_or(PrewarmStatus::Disabled)?;
        if state.generation != generation {
            return Err(PrewarmStatus::Revoked);
        }
        let policy = state
            .active()
            .filter(|p| p.disk.is_some())
            .ok_or(PrewarmStatus::Disabled)?;
        if state
            .entries
            .iter()
            .any(|e| e.0 == key && e.1.elapsed() < policy.retention)
        {
            return Err(PrewarmStatus::Resident);
        }
        if let Some(p) = state.prepared.as_ref().filter(|p| !p.expired()) {
            return Err(if p.key == key && matches!(p.source, Source::Disk { .. }) {
                PrewarmStatus::Resident
            } else {
                PrewarmStatus::CacheBusy
            });
        }
        Ok(key)
    }

    pub fn explain(&self) -> PrewarmPlan {
        let state = self.cache.state.lock();
        let available_bytes = state.available();
        let read = self
            .key(&state)
            .and_then(|key| state.observation(key))
            .filter(|o| o.elapsed_us.is_some());
        let status = match self.eligible(&state) {
            Err(reason) => reason,
            Ok(_) if state.reading.is_some() => PrewarmStatus::CacheBusy,
            Ok(_) if available_bytes == 0 => PrewarmStatus::Budget,
            Ok(_) => PrewarmStatus::Eligible,
        };
        PrewarmPlan {
            status,
            available_bytes,
            last_snapshot_bytes: read.map(|o| o.bytes),
            last_prepare_us: read.and_then(|o| o.elapsed_us),
        }
    }

    fn key(&self, state: &State) -> Option<Key> {
        let (key, generation) = self.target?;
        (generation == state.generation && !self.revoked.load(Ordering::Acquire)).then_some(key)
    }

    /// Compare reconstruction paths without opening a file or reserving space.
    /// Lead time is the work window before the next turn is expected.
    pub fn plan_resume(&self, costs: ResumeCosts, lead_us: u64) -> ResumePlan {
        let state = self.cache.state.lock();
        let key = self.key(&state);
        let permission = if key.is_none() && self.target.is_some() {
            Err(PrewarmStatus::Revoked)
        } else {
            self.check()
        };
        state.resume_plan(key, costs, lead_us, permission)
    }

    /// Replan on the worker. Only a predicted win with sufficient lead time
    /// starts I/O. The read still requires a valid permit and available space.
    pub fn prepare_if_faster(&self, costs: ResumeCosts, lead_us: u64) -> Option<PrewarmReport> {
        (self.plan_resume(costs, lead_us).choice == ResumeChoice::Prewarm).then(|| self.prepare())
    }

    /// Blocking. Run on a worker. Preparation never samples tokens or
    /// evicts existing entries. Exact restore still validates the transcript.
    pub fn prepare(&self) -> PrewarmReport {
        self.prepare_using(std::convert::identity)
    }

    pub(super) fn prepare_using<R: Read>(
        &self,
        reader: impl FnOnce(std::fs::File) -> R,
    ) -> PrewarmReport {
        let start = Instant::now();
        let result = self.read(reader);
        if matches!(result, Err(PrewarmStatus::Missing | PrewarmStatus::Invalid))
            && let Some(mut state) = self.cache.state.try_lock()
            && let Some(key) = self.key(&state)
            && state.observation(key).is_some_and(|o| o.since < start)
        {
            state.forget(key);
        }
        PrewarmReport {
            status: result
                .as_ref()
                .err()
                .copied()
                .unwrap_or(PrewarmStatus::Prepared),
            bytes: result.unwrap_or(0),
            elapsed_us: start.elapsed().as_micros() as u64,
        }
    }

    fn check_interrupt(&self, started_at: u64) -> Result<(), PrewarmStatus> {
        if started_at != self.cache.interrupts.load(Ordering::Acquire) {
            return Err(PrewarmStatus::Revoked);
        }
        self.check()
    }

    fn begin(&self) -> Result<(Key, super::KvCachePolicy, Staging<'_>), PrewarmStatus> {
        use PrewarmStatus::*;
        let mut state = self.cache.state.try_lock().ok_or(CacheBusy)?;
        let key = self.eligible(&state)?;
        if state.reading.is_some() {
            return Err(CacheBusy);
        }
        let policy = state.policy.clone().ok_or(Disabled)?;
        state.release_prepared();
        state.reading = Some(key);
        state.stats.prewarm.started += 1;
        Ok((
            key,
            policy,
            Staging {
                cache: Some(&self.cache),
                read_bytes: 0,
            },
        ))
    }

    fn stage(&self, size: u64, started_at: u64) -> Result<(), PrewarmStatus> {
        use PrewarmStatus::*;
        let mut state = self.cache.state.try_lock().ok_or(CacheBusy)?;
        self.check_interrupt(started_at)?;
        self.eligible(&state)?;
        let limit = state.policy.as_ref().ok_or(Disabled)?.memory;
        if size > limit.saturating_sub(state.stats.memory_bytes) {
            return Err(Budget);
        }
        state.staging = size;
        Ok(())
    }

    #[cfg(feature = "snapshot-compression")]
    fn unpack(&self, bytes: Bytes, started_at: u64) -> Result<Bytes, PrewarmStatus> {
        use PrewarmStatus::*;
        let mut denied = Budget;
        crate::kv::compression::unpack(bytes, |peak| {
            let mut state = self.cache.state.lock();
            if let Err(reason) = self
                .check_interrupt(started_at)
                .and_then(|_| self.eligible(&state))
            {
                denied = reason;
                return false;
            }
            let Some(policy) = state.active() else {
                denied = Revoked;
                return false;
            };
            if peak > policy.memory.saturating_sub(state.stats.memory_bytes) {
                return false;
            }
            state.staging = peak;
            true
        })
        .map_err(|e| {
            if e == crate::kv::KvMiss::Budget {
                denied
            } else {
                Invalid
            }
        })
    }

    fn read<R: Read>(&self, reader: impl FnOnce(std::fs::File) -> R) -> Result<u64, PrewarmStatus> {
        use PrewarmStatus::*;
        let started_at = self.cache.interrupts.load(Ordering::Acquire);
        let (key, policy, mut charge) = self.begin()?;
        self.check_interrupt(started_at)?;
        let (root, limit) = policy.disk.as_ref().ok_or(Disabled)?;
        let path = Directory::snapshot(root, &policy.namespace, &key);
        let start = Instant::now();
        let file = std::fs::File::open(path).map_err(|e| {
            if e.kind() == ErrorKind::NotFound {
                Missing
            } else {
                Storage
            }
        })?;
        let meta = file.metadata().map_err(|_| Storage)?;
        let size = meta.len();
        if !meta.is_file() || size == 0 {
            return Err(Invalid);
        }
        if size > *limit {
            return Err(Budget);
        }
        self.stage(size, started_at)?;
        let mut file = reader(file);
        let len = usize::try_from(size).map_err(|_| Budget)?;
        let mut buf = codec::SnapshotBuffer::new(len).map_err(|_| Budget)?;
        for chunk in buf.writable().chunks_mut(256 * 1024) {
            self.check_interrupt(started_at)?;
            file.read_exact(chunk).map_err(|_| Storage)?;
            charge.read_bytes += chunk.len() as u64;
        }
        self.check_interrupt(started_at)?;
        if file.read(&mut [0]).map_err(|_| Storage)? != 0 {
            return Err(Invalid);
        }
        self.check_interrupt(started_at)?;
        let bytes = buf.freeze();
        #[cfg(feature = "snapshot-compression")]
        let bytes = self.unpack(bytes, started_at)?;
        let (header, _) = codec::parse_blob(&bytes).map_err(|_| Invalid)?;
        let elapsed = start.elapsed();
        let mut state = self.cache.state.lock();
        self.check_interrupt(started_at)?;
        self.eligible(&state)?;
        let since = Instant::now();
        let remaining = policy
            .remaining_at_restore(header.meta.created_at_us)
            .map_err(|_| Invalid)?;
        let stored = size;
        let size = bytes.len() as u64;
        charge.finish(&mut state);
        state.stats.prewarm.prepared += 1;
        state.prepared = Some(self::Prepared {
            key,
            owner: self.revoked.clone(),
            interrupts: self.cache.interrupts.clone(),
            started_at,
            bytes,
            source: Source::Disk { stored },
            since,
            remaining,
        });
        state.stats.memory_bytes += size;
        state.observe(
            key,
            size,
            stored,
            Some(elapsed),
            remaining.saturating_sub(since.elapsed()),
        );
        Ok(size)
    }
}

#[cfg(all(test, feature = "snapshot-compression"))]
#[test]
fn disabling_between_file_read_and_expansion_cannot_reclaim_released_budget() {
    use crate::kv::{KvCachePolicy, KvCompression};
    let mib = 1024 * 1024;
    let root = tempfile::tempdir().unwrap();
    let policy = KvCachePolicy::memory("user", 8 * mib).with_disk(root.path(), 8 * mib);
    let cache = Cache::new(Some(policy)).unwrap();
    let hint = Prewarm::new(
        Runtime::new().unwrap(),
        cache.clone(),
        Some([5; 32]),
        "chat",
    );
    let packed = KvCompression {
        codec_us_per_mib: 100,
        storage_us_per_mib: 1000,
        estimated_savings_percent: 50,
    }
    .pack(&vec![7; 4 * mib as usize], 8 * mib)
    .1
    .unwrap();
    let size = packed.len() as u64;
    let (_, _, charge) = hint.begin().unwrap();
    hint.stage(size, 0).unwrap();
    assert_eq!(cache.reserved_mb(), 8);
    cache.disable();
    assert_eq!(cache.reserved_mb(), 1);
    assert_eq!(hint.unpack(packed.into(), 0), Err(PrewarmStatus::Revoked));
    assert_eq!(cache.stats().memory_bytes, size);
    drop(charge);
    assert_eq!(cache.reserved_mb(), 0);
    assert_eq!(cache.stats().memory_bytes, 0);
}

#[cfg(all(test, feature = "snapshot-compression"))]
#[test]
fn a_staged_read_cannot_lend_its_last_byte_to_the_encoder() {
    use crate::kv::{KvCachePolicy, KvCompression, KvCompressionDecision};
    let costs = KvCompression {
        codec_us_per_mib: 100,
        storage_us_per_mib: 1000,
        estimated_savings_percent: 50,
    };
    let raw = Bytes::from(vec![7; 1024 * 1024]);
    let n = raw.len() as u64;
    let scratch = costs.explain(n, u64::MAX).scratch_bytes.unwrap();
    let root = tempfile::tempdir().unwrap();
    let policy = KvCachePolicy::memory("scope", n + scratch)
        .with_disk(root.path(), 2 * n)
        .with_compression(costs);
    let key = Cache::key(&policy, [5; 32], "writer");
    let file = Directory::snapshot(root.path(), "scope", &key);
    let cache = Cache::new(Some(policy)).unwrap();
    let hint = Prewarm::new(
        Runtime::new().unwrap(),
        cache.clone(),
        Some([5; 32]),
        "reader",
    );
    let (_, _, read) = hint.begin().unwrap();
    hint.stage(1, 0).unwrap();
    let save = || cache.save([5; 32], "writer", 0, raw.len(), |_| Some(raw.clone()));
    save();
    let refused = cache.stats();
    assert_eq!(refused.memory_bytes, n + 1);
    let report = refused.last_compression.unwrap();
    assert_eq!(report, costs.explain(n, scratch - 1));
    assert_eq!(report.decision, KvCompressionDecision::InsufficientMemory);
    assert_eq!(std::fs::read(&file).unwrap(), raw);
    drop(read);
    save();
    let accepted = cache.stats();
    assert_eq!(accepted.memory_bytes, n);
    let report = accepted.last_compression.unwrap();
    assert_eq!(report.decision, KvCompressionDecision::UseCompressed);
    assert_eq!(report.available_scratch_bytes, scratch);
    let stored = std::fs::metadata(&file).unwrap().len();
    assert_eq!(report.encoded_bytes, Some(stored));
    assert_eq!(accepted.compressed_bytes_saved, n - stored);
}
