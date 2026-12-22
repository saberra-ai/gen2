use super::prewarm::{self, Source};
use super::{Cache, Key, PromptCache, State};
use crate::planning::{PromptExecution, PromptInput};
use bytes::Bytes;
use serde::Serialize;
use std::sync::{
    Arc, OnceLock, Weak,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub enum PromptStatus {
    Eligible,
    Disabled,
    Revoked,
    HostBusy,
    CacheBusy,
    Budget,
    Resident,
    Ineligible,
    Busy,
    Prepared,
    Failed,
    /// The publication deadline was reached.
    DeadlineExceeded,
    /// Both measurement windows predicted a substantial deadline overrun.
    PredictedLate,
    /// A matching checkpoint previously needed more than the spare cache.
    PredictedBudget,
}

/// Terminal preparation result. Withdrawal does not rewrite this history.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct PromptReport {
    pub status: PromptStatus,
    /// Prefix tokens retained at publication.
    pub tokens: usize,
    pub bytes: u64,
}

/// Lifetime counters for speculative in-memory prompt checkpoints.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct PromptStats {
    pub prepared: u64,
    /// Sum of published prefix lengths, including inherited tokens.
    pub prepared_tokens: u64,
    /// Replaced after a successor restored the exact checkpoint.
    pub extended: u64,
    /// Parent tokens included in those published successors.
    pub extended_tokens: u64,
    /// Handed to the foreground backend for validation.
    pub offered: u64,
    /// Tokens accepted by the backend.
    pub skipped_tokens: u64,
    /// Released without an offer or a published extension.
    pub discarded: u64,
    /// Tokens discarded or rejected by the backend.
    pub unused_tokens: u64,
}

pub(crate) struct PromptRequest {
    cache: Cache,
    generation: u64,
    started_at: u64,
    resident_generation: u64,
    revoked: Arc<AtomicBool>,
    pub(crate) resident_policy: Option<crate::planning::PrefillPolicy>,
    suffix: parking_lot::Mutex<Option<Vec<i32>>>,
    parent: Option<Weak<Self>>,
    restored: OnceLock<usize>,
    pub(crate) input: OnceLock<PromptInput<usize>>,
    pub(crate) deadline: OnceLock<crate::planning::PromptDeadline>,
    report: OnceLock<PromptReport>,
}

impl Cache {
    #[cfg(test)]
    pub(crate) fn prompt_request(&self) -> Arc<PromptRequest> {
        self.new_prompt_request(None)
    }

    pub(crate) fn new_prompt_request(
        &self,
        resident_policy: Option<crate::planning::PrefillPolicy>,
    ) -> Arc<PromptRequest> {
        let state = self.state.lock();
        Arc::new(PromptRequest {
            cache: self.clone(),
            generation: state.generation,
            started_at: self.interrupts.load(Ordering::Acquire),
            resident_generation: self.resident_invalidations.load(Ordering::Acquire),
            revoked: Arc::default(),
            resident_policy,
            suffix: Default::default(),
            parent: None,
            restored: OnceLock::new(),
            input: OnceLock::new(),
            deadline: OnceLock::new(),
            report: OnceLock::new(),
        })
    }
}

impl PromptRequest {
    pub(crate) fn successor(self: &Arc<Self>) -> Arc<Self> {
        Arc::new(Self {
            cache: self.cache.clone(),
            generation: self.generation,
            started_at: self.started_at,
            resident_generation: self.resident_generation,
            revoked: Arc::default(),
            resident_policy: self.resident_policy,
            suffix: Default::default(),
            parent: Some(Arc::downgrade(self)),
            restored: OnceLock::new(),
            input: OnceLock::new(),
            deadline: OnceLock::new(),
            report: OnceLock::new(),
        })
    }

    pub(crate) fn extending(&self) -> bool {
        self.parent.is_some()
    }

    pub(crate) fn check_growth(&self, input: PromptInput<usize>) -> Result<(), PromptStatus> {
        if let Some(parent) = &self.parent {
            let parent = parent.upgrade().ok_or(PromptStatus::Revoked)?;
            match (parent.input.get(), input) {
                (Some(PromptInput::Opening), PromptInput::Prefix(_) | PromptInput::Message(_)) => {}
                (Some(PromptInput::Prefix(old)), PromptInput::Prefix(new)) if new > *old => {}
                (Some(PromptInput::Prefix(old)), PromptInput::Message(new)) if new >= *old => {}
                _ => return Err(PromptStatus::Ineligible),
            }
        }
        Ok(())
    }

    pub(crate) fn extension_boundary(
        &self,
        owner: &Arc<Self>,
        base: usize,
        suffix: impl Iterator<Item = i32>,
    ) -> Result<usize, PromptStatus> {
        use PromptStatus::*;
        if !self
            .parent
            .as_ref()
            .is_some_and(|p| p.ptr_eq(&Arc::downgrade(owner)))
        {
            return Err(Revoked);
        }
        let tokens = owner
            .report()
            .filter(|r| r.status == Prepared)
            .ok_or(Revoked)?
            .tokens;
        let guard = owner.suffix.lock();
        let previous = guard.as_ref().ok_or(Revoked)?;
        if base + previous.len() != tokens
            || !suffix.take(previous.len()).eq(previous.iter().copied())
        {
            return Err(Ineligible);
        }
        Ok(tokens)
    }

    pub(crate) fn restored(&self) -> usize {
        self.restored.get().copied().unwrap_or_default()
    }

    pub(crate) fn cancel(&self) -> Arc<AtomicBool> {
        self.revoked.clone()
    }

    pub(crate) fn revoke(&self) {
        self.revoked.store(true, Ordering::Release);
        self.finish(PromptStatus::Revoked);
        self.suffix.lock().take();
        if let Some(mut state) = self.cache.state.try_lock()
            && state
                .prepared
                .as_ref()
                .is_some_and(|p| Arc::ptr_eq(&p.owner, &self.revoked))
        {
            state.release_prepared();
        }
    }

    pub(crate) fn report(&self) -> Option<PromptReport> {
        self.report.get().copied()
    }

    pub(crate) fn stage(&self, restored: usize, tokens: Vec<i32>) {
        let _ = self.restored.set(restored);
        let mut suffix = self.suffix.lock();
        if !self.revoked.load(Ordering::Acquire) {
            *suffix = Some(tokens);
        }
    }

    pub(crate) fn owns_suffix(&self) -> bool {
        self.report()
            .is_some_and(|r| r.status == PromptStatus::Prepared)
            && matches!(
                self.status(),
                PromptStatus::Eligible | PromptStatus::CacheBusy
            )
            && self.suffix.lock().is_some()
    }

    pub(crate) fn take_suffix(&self) -> Option<Vec<i32>> {
        let tokens = self.suffix.lock().take()?;
        (self.report()?.status == PromptStatus::Prepared && self.status() == PromptStatus::Eligible)
            .then_some(tokens)
    }

    pub(crate) fn plan_resident(
        &self,
        identity: [u8; 32],
        boundary: usize,
        retained: usize,
        rewind: usize,
    ) -> Result<(), PromptStatus> {
        let mut state = self.cache.state.try_lock().ok_or(PromptStatus::CacheBusy)?;
        let status = self.check(&state);
        if status != PromptStatus::Eligible {
            return Err(status);
        }
        let Some(deadline) = self.deadline.get() else {
            return Ok(());
        };
        let retention = state
            .policy
            .as_ref()
            .map_or(crate::kv::KvCachePolicy::DEFAULT_RETENTION, |p| p.retention);
        deadline.evaluate(
            PromptExecution::Resident {
                identity,
                rewind,
                policy: self.resident_policy.ok_or(PromptStatus::Ineligible)?,
            },
            (boundary, retained),
            state.signals.schedule().host,
            &mut state.prompt_history,
            0,
            retention,
        )
    }

    pub(crate) fn publish_resident(&self) {
        let Some(state) = self.cache.state.try_lock() else {
            return self.finish(PromptStatus::CacheBusy);
        };
        let status = self.check(&state);
        if status != PromptStatus::Eligible {
            self.finish(status);
            return;
        }
        let parent;
        let mut inherited = if let Some(origin) = &self.parent {
            let Some(owner) = origin.upgrade() else {
                return self.finish(PromptStatus::Revoked);
            };
            parent = owner;
            let buffer = parent.suffix.lock();
            if buffer.is_none()
                || parent.revoked.load(Ordering::Acquire)
                || !parent.report().is_some_and(|r| {
                    r.status == PromptStatus::Prepared && r.tokens == self.restored()
                })
            {
                return self.finish(PromptStatus::Revoked);
            }
            Some(buffer)
        } else {
            None
        };
        let mut suffix = self.suffix.lock();
        let Some(delta) = suffix.as_mut() else {
            self.finish(PromptStatus::Failed);
            return;
        };
        let at = Instant::now();
        if self.deadline.get().is_some_and(|d| at >= d.at) {
            return self.finish(PromptStatus::DeadlineExceeded);
        }
        if self
            .report
            .set(PromptReport {
                status: PromptStatus::Prepared,
                tokens: self.restored() + delta.len(),
                bytes: 0,
            })
            .is_ok()
        {
            if let Some(mut previous) = inherited.as_mut().and_then(|guard| guard.take()) {
                previous.append(delta);
                *delta = previous;
            }
            if let Some(deadline) = self.deadline.get() {
                deadline.published(state.signals.schedule().host, 0, at);
            }
        }
    }

    pub(crate) fn finish(&self, status: PromptStatus) {
        let _ = self.report.set(PromptReport {
            status,
            tokens: 0,
            bytes: 0,
        });
    }

    pub(crate) fn status(&self) -> PromptStatus {
        if self.revoked.load(Ordering::Acquire) {
            return PromptStatus::Revoked;
        }
        self.cache
            .state
            .try_lock()
            .map_or(PromptStatus::CacheBusy, |state| self.check(&state))
    }

    fn check(&self, state: &State) -> PromptStatus {
        use PromptStatus::*;
        if self.revoked.load(Ordering::Acquire) || self.generation != state.generation {
            return Revoked;
        }
        if self.resident_policy.is_some() && self.report().is_some_and(|r| r.status == Prepared) {
            if self.resident_generation != self.cache.resident_invalidations.load(Ordering::Acquire)
            {
                return Revoked;
            }
            return if state.signals.allows_resident_reuse() {
                Eligible
            } else {
                HostBusy
            };
        }
        if self.started_at != self.cache.interrupts.load(Ordering::Acquire) {
            return Revoked;
        }
        if (self.resident_policy.is_none() || self.report.get().is_none())
            && self.deadline.get().is_some_and(|d| Instant::now() >= d.at)
        {
            return DeadlineExceeded;
        }
        if self.resident_policy.is_some() {
            if self.report.get().is_none()
                && self.parent.as_ref().is_some_and(|p| {
                    p.upgrade().is_none_or(|parent| {
                        parent.revoked.load(Ordering::Acquire) || parent.suffix.lock().is_none()
                    })
                })
            {
                return Revoked;
            }
            return if state.signals.schedule().prewarm_allowed {
                Eligible
            } else {
                HostBusy
            };
        }
        let Some(policy) = state.shared_prompts() else {
            return Disabled;
        };
        if !state.signals.schedule().prewarm_allowed {
            return HostBusy;
        }
        let live = state.prepared.as_ref().filter(|p| !p.expired());
        if let Some(parent) = &self.parent {
            if !parent
                .upgrade()
                .is_some_and(|r| live.is_some_and(|p| Arc::ptr_eq(&r.revoked, &p.owner)))
            {
                return Revoked;
            }
        } else if live.is_some() {
            return CacheBusy;
        }
        if state.reading.is_some() {
            return CacheBusy;
        }
        if state.available() == 0
            && !state
                .entries
                .front()
                .is_some_and(|(_, since, _)| since.elapsed() >= policy.retention)
        {
            return Budget;
        }
        Eligible
    }
}

impl State {
    fn resident(&self, key: Key) -> bool {
        self.active().is_some_and(|p| {
            self.entries
                .iter()
                .any(|e| e.0 == key && e.1.elapsed() < p.retention)
        }) || self.prepared.as_ref().is_some_and(|p| {
            p.key == key && !p.expired() && matches!(p.source, Source::Prompt { .. })
        })
    }

    pub(super) fn take_prompt(&mut self, key: Key) -> Option<(Bytes, u64)> {
        let p = self.prepared.as_ref()?;
        if p.expired() {
            self.release_prepared();
            return None;
        }
        let Source::Prompt { tokens } = p.source else {
            return None;
        };
        if p.key != key {
            return None;
        }
        let p = self.prepared.take()?;
        self.stats.memory_bytes -= p.bytes.len() as u64;
        Some((p.bytes, tokens))
    }
}

impl PromptCache {
    pub(crate) fn resident(&self, key: Key) -> bool {
        let state = self.cache.state.lock();
        state.generation == self.generation && state.resident(key)
    }

    pub(crate) fn plan_capture(
        &self,
        request: &PromptRequest,
        tokens: usize,
    ) -> Result<(), PromptStatus> {
        if request.deadline.get().is_none() {
            return Ok(());
        }
        let mut state = self.cache.state.try_lock().ok_or(PromptStatus::CacheBusy)?;
        let status = request.check(&state);
        if status != PromptStatus::Eligible {
            return Err(status);
        }
        self.evaluate(&mut state, request, tokens, 0)
    }

    fn evaluate(
        &self,
        state: &mut State,
        request: &PromptRequest,
        tokens: usize,
        parent: usize,
    ) -> Result<(), PromptStatus> {
        use sha2::Digest;
        let Some(deadline) = request.deadline.get() else {
            return Ok(());
        };
        if self.generation != request.generation
            || !Arc::ptr_eq(&self.cache.state, &request.cache.state)
        {
            return Err(PromptStatus::Revoked);
        }
        let retention = state.active().ok_or(PromptStatus::Disabled)?.retention;
        let expired: u64 = state
            .entries
            .iter()
            .take_while(|e| e.1.elapsed() >= retention)
            .map(|e| e.2.len() as u64)
            .sum();
        let available = state.available().saturating_add(expired);
        deadline.evaluate(
            PromptExecution::Checkpoint(self.identity.clone().finalize().into()),
            (tokens, parent),
            state.signals.schedule().host,
            &mut state.prompt_history,
            available,
            retention,
        )
    }

    /// Borrow the parent in place. A real request can still consume it
    /// between batches, which invalidates the unfinished successor.
    pub(crate) fn restore_parent(
        &self,
        request: &PromptRequest,
        key: Key,
        count: usize,
        boundary: usize,
        load: impl FnOnce(&[u8]) -> bool,
    ) -> Result<(), PromptStatus> {
        use PromptStatus::*;
        if !request.extending()
            || !Arc::ptr_eq(&self.cache.state, &request.cache.state)
            || self.generation != request.generation
        {
            return Err(Revoked);
        }
        let mut state = self.cache.state.try_lock().ok_or(CacheBusy)?;
        let status = request.check(&state);
        if status != Eligible {
            return Err(status);
        }
        let parent = state.prepared.as_ref().ok_or(Revoked)?;
        if parent.key != key
            || !matches!(parent.source, Source::Prompt { tokens } if tokens == count as u64)
        {
            return Err(Ineligible);
        }
        self.evaluate(&mut state, request, boundary, count)?;
        let parent = state.prepared.as_ref().ok_or(Revoked)?;
        let start = Instant::now();
        let loaded = load(&parent.bytes);
        state.stats.copy_time += start.elapsed();
        if !loaded {
            return Err(Failed);
        }
        request.restored.set(count).map_err(|_| Failed)
    }

    /// Prefill is complete before entry. Only copy a finished native state
    /// while holding the cache lock, as in ordinary prompt capture.
    pub(crate) fn prepare(
        &self,
        request: &PromptRequest,
        key: Key,
        tokens: usize,
        size: usize,
        prefill: Duration,
        write: impl FnOnce(&mut [u8]) -> usize,
    ) {
        use PromptStatus::*;
        if self.generation != request.generation
            || !Arc::ptr_eq(&self.cache.state, &request.cache.state)
        {
            return request.finish(Revoked);
        }
        let Some(mut state) = self.cache.state.try_lock() else {
            return request.finish(CacheBusy);
        };
        let status = request.check(&state);
        if status != Eligible {
            return request.finish(status);
        }
        if state.resident(key) {
            return request.finish(Resident);
        }
        let restored = request.restored();
        if request.extending() != (restored > 0) || tokens <= restored || size == 0 {
            return request.finish(Ineligible);
        }
        let policy = state.active().unwrap().clone();
        state.make_room(0, &policy);
        let start = Instant::now();
        // Even a parent revoked during this copy occupies memory until release.
        let spare = policy
            .memory
            .saturating_sub(state.stats.memory_bytes)
            .saturating_sub(state.staging);
        if size as u64 > spare {
            return request.finish(Budget);
        }
        let Ok(mut buf) = super::codec::SnapshotBuffer::new(size) else {
            return request.finish(Budget);
        };
        let written = write(buf.writable());
        let elapsed = start.elapsed();
        state.stats.copy_time += elapsed;
        let status = request.check(&state);
        if status != Eligible {
            return request.finish(status);
        }
        if written != size {
            return request.finish(Failed);
        }
        if elapsed.saturating_mul(2) >= prefill {
            return request.finish(Ineligible);
        }
        let publication = request.deadline.get().map(|d| (d, Instant::now()));
        if publication.is_some_and(|(d, at)| at >= d.at) {
            return request.finish(DeadlineExceeded);
        }
        if request
            .report
            .set(PromptReport {
                status: Prepared,
                tokens,
                bytes: size as u64,
            })
            .is_err()
        {
            return;
        }
        if let Some(parent) = state.prepared.take() {
            state.stats.memory_bytes -= parent.bytes.len() as u64;
            state.stats.prompt.extended += 1;
            state.stats.prompt.extended_tokens += restored as u64;
        }
        state.prepared = Some(prewarm::Prepared {
            key,
            owner: request.cancel(),
            interrupts: self.cache.interrupts.clone(),
            started_at: request.started_at,
            bytes: buf.freeze(),
            source: Source::Prompt {
                tokens: tokens as u64,
            },
            since: Instant::now(),
            remaining: policy.retention,
        });
        state.stats.memory_bytes += size as u64;
        state.stats.prompt.prepared += 1;
        state.stats.prompt.prepared_tokens += tokens as u64;
        if let Some((deadline, at)) = publication {
            let host = state.signals.schedule().host;
            deadline.published(host, size as u64, at);
        }
    }
}

impl std::fmt::Debug for PromptRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PromptRequest")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv::KvCachePolicy;

    const PREFIX: Key = [1; 32];
    const OTHER: Key = [2; 32];
    const PREFILL: Duration = Duration::from_secs(60);

    fn fixture() -> (Cache, PromptCache) {
        let cache = Cache::new(Some(
            KvCachePolicy::memory("prompt", 8).with_shared_prompts(),
        ))
        .unwrap();
        let prompts = cache.prompts([0; 32]).unwrap();
        (cache, prompts)
    }

    fn prepare(prompts: &PromptCache, request: &PromptRequest) {
        prompts.prepare(request, PREFIX, 32, 4, PREFILL, |buf| {
            buf.copy_from_slice(b"test");
            buf.len()
        });
    }

    #[test]
    fn resident_work_observes_actual_publications_and_honors_cache_clear() {
        for policy in [None, Some(KvCachePolicy::disabled())] {
            let cache = Cache::new(policy).unwrap();
            let start = |rewind| {
                let request = cache.new_prompt_request(Some(Default::default()));
                assert!(
                    request
                        .deadline
                        .set(crate::planning::PromptDeadline::new(
                            Instant::now() + Duration::from_secs(60),
                            1,
                            1
                        ))
                        .is_ok()
                );
                request.plan_resident(PREFIX, 103, 100, rewind).unwrap();
                request
            };
            let first = start(3);
            first.stage(100, vec![1, 2, 3]);
            first.publish_resident();
            let deadline = first.deadline.get().unwrap();
            assert!(deadline.measured_us().is_some());
            assert_eq!(deadline.plan().unwrap().rewind_tokens, Some(3));
            let separate = start(0);
            assert_eq!(
                separate
                    .deadline
                    .get()
                    .unwrap()
                    .plan()
                    .unwrap()
                    .observations,
                0
            );
            let stopped = start(3);
            stopped.stage(100, vec![1, 2, 3]);
            stopped.finish(PromptStatus::Busy);
            stopped.publish_resident();
            assert_eq!(stopped.deadline.get().unwrap().measured_us(), None);
            let next = start(3);
            let plan = next.deadline.get().unwrap().plan().unwrap();
            assert_eq!(
                (plan.observations, plan.incomplete, plan.available_bytes),
                (1, 1, 0)
            );
            assert_eq!(plan.p95_us, None);
            assert_eq!(deadline.plan().unwrap().observations, 0);
            cache.clear().unwrap();
            let clean = start(3);
            let plan = clean.deadline.get().unwrap().plan().unwrap();
            assert_eq!((plan.observations, plan.incomplete), (0, 0));
        }
    }

    #[test]
    fn deferring_work_preserves_only_published_resident_tokens() {
        let cache = Cache::new(Some(KvCachePolicy::disabled())).unwrap();
        let ready = cache.new_prompt_request(Some(Default::default()));
        let pending = cache.new_prompt_request(Some(Default::default()));
        let shared = cache.prompt_request();
        ready.stage(100, vec![7, 8]);
        ready.publish_resident();
        pending.stage(100, vec![9]);
        cache.defer_prewarm();
        pending.publish_resident();
        assert_eq!(pending.report().unwrap().status, PromptStatus::Revoked);
        assert_eq!(shared.status(), PromptStatus::Revoked);
        assert!(ready.owns_suffix());
        assert_eq!(ready.take_suffix(), Some(vec![7, 8]));
        assert_eq!(ready.take_suffix(), None);
    }

    #[test]
    fn resident_tokens_are_single_use_and_not_shared_checkpoints() {
        let cache = Cache::new(Some(KvCachePolicy::disabled())).unwrap();
        for action in ["submit", "revoke", "clear", "interrupt"] {
            let r = cache.new_prompt_request(Some(Default::default()));
            assert_eq!(r.status(), PromptStatus::Eligible);
            r.stage(100, vec![1, 2, 3]);
            r.publish_resident();
            let ready = r.report().unwrap();
            assert_eq!(ready.status, PromptStatus::Prepared);
            assert_eq!((ready.tokens, ready.bytes), (103, 0));
            assert!(r.owns_suffix());
            match action {
                "submit" => assert_eq!(r.take_suffix().unwrap(), [1, 2, 3]),
                "revoke" => r.revoke(),
                "clear" => cache.clear().unwrap(),
                _ => cache.interrupt_prewarm(),
            }
            assert!(r.take_suffix().is_none());
            assert_eq!(r.report(), Some(ready));
            assert_eq!(cache.stats().prompt, PromptStats::default());
            assert_eq!(cache.stats().memory_bytes, 0);
        }
    }

    #[test]
    fn resident_extensions_transfer_only_the_exact_parent_once() {
        use PromptStatus::*;
        let cache = Cache::new(Some(KvCachePolicy::disabled())).unwrap();
        let parent = cache.new_prompt_request(Some(Default::default()));
        parent.stage(100, vec![1, 2]);
        parent.publish_resident();
        let original = parent.report();
        let next = parent.successor();
        let sibling = parent.successor();
        let boundary =
            |owner, base, ids: [i32; 3]| next.extension_boundary(owner, base, ids.into_iter());
        assert_eq!(boundary(&sibling, 100, [1, 2, 3]), Err(Revoked));
        assert_eq!(boundary(&parent, 99, [1, 2, 3]), Err(Ineligible));
        assert_eq!(boundary(&parent, 100, [1, 4, 3]), Err(Ineligible));
        assert_eq!(boundary(&parent, 100, [1, 2, 3]), Ok(102));
        next.stage(102, vec![3]);
        sibling.stage(102, vec![4]);
        next.publish_resident();
        sibling.publish_resident();
        assert_eq!(sibling.report().unwrap().status, Revoked);
        assert_eq!(parent.report(), original);
        assert!(!parent.owns_suffix());
        parent.revoke();
        drop(parent);
        assert!(next.owns_suffix());
        let third = next.successor();
        third.stage(103, vec![5]);
        third.publish_resident();
        assert!(next.take_suffix().is_none());
        assert_eq!(third.take_suffix().unwrap(), [1, 2, 3, 5]);
        assert!(!third.owns_suffix());
    }

    #[test]
    fn an_opening_can_only_grow_into_user_input() {
        use PromptInput::{History, Message, Opening, Prefix};
        let cache = Cache::new(Some(KvCachePolicy::disabled())).unwrap();
        let opening = cache.new_prompt_request(Some(Default::default()));
        opening.input.set(Opening).unwrap();
        let next = opening.successor();
        for input in [History, Opening] {
            assert_eq!(next.check_growth(input), Err(PromptStatus::Ineligible));
        }
        for input in [Prefix(1), Message(1)] {
            assert_eq!(next.check_growth(input), Ok(()));
            let parent = opening.successor();
            parent.input.set(input).unwrap();
            assert_eq!(
                parent.successor().check_growth(Opening),
                Err(PromptStatus::Ineligible)
            );
        }
    }

    #[test]
    fn a_resident_draft_can_be_finalized_once_at_the_same_length() {
        use PromptInput::{Message, Prefix};
        let cache = Cache::new(Some(KvCachePolicy::disabled())).unwrap();
        let parent = cache.new_prompt_request(Some(Default::default()));
        parent.input.set(Prefix(20)).unwrap();
        let next = parent.successor();
        assert_eq!(next.check_growth(Prefix(20)), Err(PromptStatus::Ineligible));
        assert_eq!(
            next.check_growth(Message(19)),
            Err(PromptStatus::Ineligible)
        );
        assert_eq!(next.check_growth(Prefix(21)), Ok(()));
        assert_eq!(next.check_growth(Message(20)), Ok(()));
        next.input.set(Message(20)).unwrap();
        for input in [Prefix(21), Message(21)] {
            assert_eq!(
                next.successor().check_growth(input),
                Err(PromptStatus::Ineligible)
            );
        }
        drop(parent);
        assert_eq!(next.check_growth(Message(21)), Err(PromptStatus::Revoked));
    }

    #[test]
    fn interrupted_resident_extensions_never_steal_or_resurrect_the_parent() {
        let cache = Cache::new(Some(KvCachePolicy::disabled())).unwrap();
        for action in ["cancel", "revoke", "clear"] {
            let parent = cache.new_prompt_request(Some(Default::default()));
            parent.stage(100, vec![1, 2]);
            parent.publish_resident();
            let child = parent.successor();
            child.stage(102, vec![3]);
            match action {
                "cancel" => child.revoke(),
                "revoke" => parent.revoke(),
                _ => cache.clear().unwrap(),
            }
            child.publish_resident();
            assert_eq!(child.report().unwrap().status, PromptStatus::Revoked);
            assert!(child.take_suffix().is_none());
            assert_eq!(
                parent.take_suffix(),
                (action == "cancel").then(|| vec![1, 2])
            );
        }
    }

    #[test]
    fn resident_preparation_fences_late_and_interrupted_publication() {
        let (cache, _) = fixture();
        for (status, late) in [
            (PromptStatus::Revoked, false),
            (PromptStatus::DeadlineExceeded, true),
        ] {
            let r = cache.new_prompt_request(Some(Default::default()));
            r.stage(100, vec![7, 8]);
            if late {
                assert!(
                    r.deadline
                        .set(crate::planning::PromptDeadline::new(Instant::now(), 1, 1))
                        .is_ok()
                );
            } else {
                cache.interrupt_prewarm();
            }
            r.publish_resident();
            assert_eq!(r.report().unwrap().status, status);
            assert!(!r.owns_suffix());
            assert!(r.take_suffix().is_none());
        }
    }

    #[test]
    fn only_matching_prompt_can_consume_once() {
        let (cache, prompts) = fixture();
        let request = cache.prompt_request();
        prepare(&prompts, &request);
        assert_eq!(
            request.report().unwrap(),
            PromptReport {
                status: PromptStatus::Prepared,
                tokens: 32,
                bytes: 4
            }
        );
        assert!(prompts.resident(PREFIX));
        assert_eq!(cache.prompt_request().status(), PromptStatus::CacheBusy);
        assert!(!prompts.restore(OTHER, |_| panic!()));
        assert!(prompts.restore(PREFIX, |bytes| bytes == b"test"));
        assert!(!prompts.restore(PREFIX, |_| panic!()));
        request.revoke();
        let stats = cache.stats();
        assert_eq!(stats.memory_bytes, 0);
        assert_eq!(stats.prompt.offered, 1);
        assert_eq!(stats.prompt.skipped_tokens, 32);
        assert_eq!(stats.prompt.discarded, 0);
        assert_eq!(stats.prewarm, Default::default());
    }

    #[test]
    fn expired_ordinary_entries_can_fund_a_hint_without_preview_mutation() {
        let (cache, prompts) = fixture();
        prompts.capture(OTHER, 8, PREFILL, |buf| buf.len());
        assert_eq!(cache.prompt_request().status(), PromptStatus::Budget);
        {
            let mut state = cache.state.lock();
            let ttl = state.active().unwrap().retention;
            state.entries[0].1 -= ttl;
        }
        let request = cache.prompt_request();
        assert_eq!(request.status(), PromptStatus::Eligible);
        assert_eq!(cache.stats().memory_bytes, 8);
        prepare(&prompts, &request);
        assert_eq!(request.report().unwrap().status, PromptStatus::Prepared);
        assert_eq!(cache.stats().memory_bytes, 4);
        assert_eq!(cache.stats().evictions, 1);
    }

    #[test]
    fn over_budget_does_not_evict_live_entries() {
        let (cache, prompts) = fixture();
        prompts.capture(OTHER, 5, PREFILL, |buf| buf.len());
        let request = cache.prompt_request();
        prompts.prepare(&request, PREFIX, 32, 4, PREFILL, |_| panic!());
        assert_eq!(request.report().unwrap().status, PromptStatus::Budget);
        assert_eq!(cache.stats().evictions, 0);
        assert!(prompts.restore(OTHER, |bytes| bytes.len() == 5));
    }

    #[test]
    fn revocation_interrupt_and_clear_withdraw_published_bytes() {
        for action in 0..3 {
            let (cache, prompts) = fixture();
            let request = cache.prompt_request();
            prepare(&prompts, &request);
            match action {
                0 => request.revoke(),
                1 => cache.interrupt_prewarm(),
                _ => cache.clear().unwrap(),
            }
            assert_eq!(request.status(), PromptStatus::Revoked);
            assert_eq!(request.report().unwrap().status, PromptStatus::Prepared);
            assert!(!prompts.restore(PREFIX, |_| panic!()));
            let stats = cache.stats();
            assert_eq!(stats.memory_bytes, 0);
            assert_eq!(stats.prompt.discarded, 1);
            assert_eq!(stats.prompt.unused_tokens, 32);
            assert_eq!(stats.prewarm, Default::default());
        }
    }

    #[test]
    fn interrupted_copy_and_stale_generation_cannot_publish() {
        let (cache, prompts) = fixture();
        let request = cache.prompt_request();
        prompts.prepare(&request, PREFIX, 32, 4, PREFILL, |buf| {
            cache.interrupt_prewarm();
            buf.len()
        });
        assert_eq!(request.report().unwrap().status, PromptStatus::Revoked);
        let request = cache.prompt_request();
        cache.clear().unwrap();
        prepare(&prompts, &request);
        assert_eq!(request.report().unwrap().status, PromptStatus::Revoked);
        assert_eq!(cache.stats().prompt.prepared, 0);
    }

    #[test]
    fn disabled_resident_and_expensive_copies_do_not_publish() {
        let cache = Cache::new(Some(KvCachePolicy::memory("private", 8))).unwrap();
        assert_eq!(cache.prompt_request().status(), PromptStatus::Disabled);

        let (cache, prompts) = fixture();
        prompts.capture(OTHER, 4, PREFILL, |buf| buf.len());
        assert!(prompts.resident(OTHER));
        let request = cache.prompt_request();
        prompts.prepare(&request, OTHER, 32, 4, PREFILL, |_| panic!());
        assert_eq!(request.report().unwrap().status, PromptStatus::Resident);
        let request = cache.prompt_request();
        prompts.prepare(&request, PREFIX, 32, 4, Duration::ZERO, |buf| buf.len());
        assert_eq!(request.report().unwrap().status, PromptStatus::Ineligible);
        assert_eq!(cache.stats().prompt.prepared, 0);
        assert_eq!(cache.stats().memory_bytes, 4);
    }

    #[test]
    fn rejected_offer_does_not_count_skipped_tokens() {
        let (cache, prompts) = fixture();
        prepare(&prompts, &cache.prompt_request());
        assert!(!prompts.restore(PREFIX, |_| false));
        let stats = cache.stats();
        assert_eq!(stats.prompt.offered, 1);
        assert_eq!(stats.prompt.skipped_tokens, 0);
        assert_eq!(stats.prompt.unused_tokens, 32);
        assert_eq!(stats.memory_bytes, 0);
    }

    #[test]
    fn successor_requires_exact_live_parent_and_replaces_it_once() {
        let (cache, prompts) = fixture();
        let parent = cache.prompt_request();
        prepare(&prompts, &parent);
        let next = parent.successor();
        let other = parent.successor();
        assert_eq!(next.status(), PromptStatus::Eligible);
        assert_eq!(
            prompts.restore_parent(&next, OTHER, 32, 96, |_| panic!()),
            Err(PromptStatus::Ineligible)
        );
        assert_eq!(
            prompts.restore_parent(&next, PREFIX, 64, 96, |_| panic!()),
            Err(PromptStatus::Ineligible)
        );
        assert_eq!(
            prompts.restore_parent(&next, PREFIX, 32, 96, |bytes| bytes == b"test"),
            Ok(())
        );
        assert_eq!(next.restored(), 32);
        prompts.prepare(&next, OTHER, 64, 4, PREFILL, |buf| {
            buf.copy_from_slice(b"next");
            4
        });
        assert_eq!(next.report().unwrap().status, PromptStatus::Prepared);
        parent.revoke();
        assert_eq!(other.status(), PromptStatus::Revoked);
        assert_eq!(cache.stats().memory_bytes, 4);
        let stats = cache.stats().prompt;
        assert_eq!(
            (stats.prepared, stats.extended, stats.extended_tokens),
            (2, 1, 32)
        );
        assert_eq!(
            (stats.offered, stats.discarded, stats.unused_tokens),
            (0, 0, 0)
        );
        assert!(prompts.restore(OTHER, |bytes| bytes == b"next"));
        assert_eq!(cache.stats().memory_bytes, 0);
        assert_eq!(next.successor().status(), PromptStatus::Revoked);
    }

    #[test]
    fn rejected_successor_keeps_parent_and_never_borrows_its_budget() {
        let (cache, prompts) = fixture();
        let parent = cache.prompt_request();
        prepare(&prompts, &parent);
        let unverified = parent.successor();
        prompts.prepare(&unverified, OTHER, 64, 4, PREFILL, |_| panic!());
        assert_eq!(
            unverified.report().unwrap().status,
            PromptStatus::Ineligible
        );
        for (size, status) in [(5, PromptStatus::Budget), (4, PromptStatus::Failed)] {
            let next = parent.successor();
            prompts
                .restore_parent(&next, PREFIX, 32, 96, |_| true)
                .unwrap();
            prompts.prepare(&next, OTHER, 64, size, PREFILL, |_| {
                assert_eq!(size, 4);
                0
            });
            assert_eq!(next.report().unwrap().status, status);
            assert_eq!(cache.stats().memory_bytes, 4);
        }
        assert!(prompts.restore(PREFIX, |bytes| bytes == b"test"));
        let stats = cache.stats().prompt;
        assert_eq!(
            (stats.extended, stats.discarded, stats.skipped_tokens),
            (0, 0, 32)
        );
    }

    #[test]
    fn consuming_or_revoking_the_parent_fences_publication() {
        for revoke in [false, true] {
            let (cache, prompts) = fixture();
            let parent = cache.prompt_request();
            prepare(&prompts, &parent);
            let next = parent.successor();
            prompts
                .restore_parent(&next, PREFIX, 32, 96, |_| true)
                .unwrap();
            if !revoke {
                assert!(prompts.restore(PREFIX, |bytes| bytes == b"test"));
            }
            prompts.prepare(&next, OTHER, 64, 4, PREFILL, |buf| {
                assert!(revoke);
                parent.revoke();
                buf.len()
            });
            assert_eq!(next.report().unwrap().status, PromptStatus::Revoked);
            let stats = cache.stats();
            assert_eq!(stats.memory_bytes, 0);
            assert_eq!(stats.prompt.prepared, 1);
            assert_eq!(stats.prompt.extended, 0);
            assert_eq!(stats.prompt.discarded, u64::from(revoke));
            assert_eq!(stats.prompt.offered, u64::from(!revoke));
        }
    }

    #[test]
    fn a_matching_key_does_not_transfer_an_extension_to_a_new_owner() {
        for clear in [false, true] {
            let (cache, prompts) = fixture();
            let parent = cache.prompt_request();
            prepare(&prompts, &parent);
            let stale = parent.successor();
            prompts
                .restore_parent(&stale, PREFIX, 32, 96, |_| true)
                .unwrap();
            if clear {
                cache.clear().unwrap();
            } else {
                parent.revoke();
            }
            let current = cache.prompts([0; 32]).unwrap();
            let replacement = cache.prompt_request();
            prepare(&current, &replacement);
            assert_eq!(stale.status(), PromptStatus::Revoked);
            prompts.prepare(&stale, OTHER, 64, 4, PREFILL, |_| panic!());
            assert_eq!(stale.report().unwrap().status, PromptStatus::Revoked);
            assert!(current.restore(PREFIX, |bytes| bytes == b"test"));
            assert_eq!(cache.stats().memory_bytes, 0);
        }
    }

    #[test]
    fn failed_parent_restore_neither_publishes_nor_consumes_the_foreground_offer() {
        let (cache, prompts) = fixture();
        let parent = cache.prompt_request();
        prepare(&prompts, &parent);
        let next = parent.successor();
        let (_, unrelated) = fixture();
        assert_eq!(
            unrelated.restore_parent(&next, PREFIX, 32, 96, |_| panic!()),
            Err(PromptStatus::Revoked)
        );
        assert_eq!(
            prompts.restore_parent(&next, PREFIX, 32, 96, |_| false),
            Err(PromptStatus::Failed)
        );
        assert_eq!(next.restored(), 0);
        assert_eq!(cache.stats().prompt.offered, 0);
        assert!(prompts.restore(PREFIX, |bytes| bytes == b"test"));
    }

    fn timed(request: &PromptRequest) {
        assert!(
            request
                .deadline
                .set(crate::planning::PromptDeadline::new(
                    Instant::now() + PREFILL,
                    1,
                    1
                ))
                .is_ok()
        );
    }

    #[test]
    fn measured_update_that_exceeds_spare_space_skips_even_the_parent_copy() {
        let (cache, prompts) = fixture();
        let learn = || {
            let parent = cache.prompt_request();
            prepare(&prompts, &parent);
            let update = parent.successor();
            timed(&update);
            (parent, update)
        };
        for _ in 0..60 {
            let (_parent, update) = learn();
            prompts
                .restore_parent(&update, PREFIX, 32, 64, |_| true)
                .unwrap();
            prompts.prepare(&update, OTHER, 64, 4, PREFILL, |buf| buf.len());
            assert_eq!(update.report().unwrap().status, PromptStatus::Prepared);
            update.revoke();
        }
        let key = [3; 32];
        prompts.capture(key, 1, PREFILL, |buf| buf.len());
        let (_parent, update) = learn();
        assert_eq!(
            prompts.restore_parent(&update, PREFIX, 32, 64, |_| panic!()),
            Err(PromptStatus::PredictedBudget)
        );
        let plan = update.deadline.get().unwrap().plan().unwrap();
        assert_eq!((plan.available_bytes, plan.checkpoint_bytes), (3, Some(4)));
        assert_eq!(plan.observations, 60);
        assert_eq!(cache.stats().memory_bytes, 5);
        assert!(prompts.restore(PREFIX, |bytes| bytes == b"test"));
        assert!(prompts.restore(key, |bytes| bytes.len() == 1));
        assert_eq!(cache.stats().evictions, 0);
    }

    #[test]
    fn untimed_publications_do_not_train_and_profile_clear_forgets_every_shape() {
        let (cache, prompts) = fixture();
        let plain = cache.prompt_request();
        prepare(&prompts, &plain);
        plain.revoke();
        let attempt = |prompts: &PromptCache| {
            let r = cache.prompt_request();
            timed(&r);
            prompts.plan_capture(&r, 32).unwrap();
            let n = r.deadline.get().unwrap().plan().unwrap().observations;
            prepare(prompts, &r);
            assert_eq!(r.report().unwrap().status, PromptStatus::Prepared);
            r.revoke();
            n
        };
        assert_eq!(attempt(&prompts), 0);
        assert_eq!(attempt(&prompts), 1);
        cache.clear().unwrap();
        assert_eq!(attempt(&cache.prompts([0; 32]).unwrap()), 0);
    }
}
