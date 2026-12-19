use super::prewarm::{self, Source};
use super::{Cache, Key, PromptCache, State};
use bytes::Bytes;
use serde::Serialize;
use std::sync::{
    Arc, OnceLock,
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
    pub prepared_tokens: u64,
    /// Handed to the backend for validation.
    pub offered: u64,
    /// Tokens accepted by the backend.
    pub skipped_tokens: u64,
    /// Published but never offered.
    pub discarded: u64,
    /// Tokens discarded or rejected by the backend.
    pub unused_tokens: u64,
}

pub(crate) struct PromptRequest {
    cache: Cache,
    generation: u64,
    started_at: u64,
    revoked: Arc<AtomicBool>,
    report: OnceLock<PromptReport>,
}

impl Cache {
    pub(crate) fn prompt_request(&self) -> Arc<PromptRequest> {
        let state = self.state.lock();
        Arc::new(PromptRequest {
            cache: self.clone(),
            generation: state.generation,
            started_at: self.interrupts.load(Ordering::Acquire),
            revoked: Arc::default(),
            report: OnceLock::new(),
        })
    }
}

impl PromptRequest {
    pub(crate) fn cancel(&self) -> Arc<AtomicBool> {
        self.revoked.clone()
    }

    pub(crate) fn revoke(&self) {
        self.revoked.store(true, Ordering::Release);
        self.finish(PromptStatus::Revoked);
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
        if self.revoked.load(Ordering::Acquire)
            || self.started_at != self.cache.interrupts.load(Ordering::Acquire)
            || self.generation != state.generation
        {
            return Revoked;
        }
        let Some(policy) = state.active().filter(|p| p.shared_prompts) else {
            return Disabled;
        };
        if !state.signals.schedule().prewarm_allowed {
            return HostBusy;
        }
        if state.reading.is_some() || state.prepared.as_ref().is_some_and(|p| !p.expired()) {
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
        if tokens == 0 || size == 0 {
            return request.finish(Ineligible);
        }
        let policy = state.active().unwrap().clone();
        state.make_room(0, &policy);
        let start = Instant::now();
        let mut buf = Vec::new();
        if size as u64 > state.available() || buf.try_reserve_exact(size).is_err() {
            return request.finish(Budget);
        }
        buf.resize(size, 0);
        let written = write(&mut buf);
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
        state.prepared = Some(prewarm::Prepared {
            key,
            owner: request.cancel(),
            interrupts: self.cache.interrupts.clone(),
            started_at: request.started_at,
            bytes: Bytes::from(buf),
            source: Source::Prompt {
                tokens: tokens as u64,
            },
            since: Instant::now(),
            remaining: policy.retention,
        });
        state.stats.memory_bytes += size as u64;
        state.stats.prompt.prepared += 1;
        state.stats.prompt.prepared_tokens += tokens as u64;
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
}
