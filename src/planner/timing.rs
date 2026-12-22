use serde::Serialize;
use std::{
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::Instant,
};

/// Lifetime totals for the optional shared GPU permit, across this runtime's controllers.
/// Waits start at the first denied poll. Hold times cover completed permits only.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct GpuPermitStats {
    pub busy: bool,
    pub waiters: usize,
    pub peak_waiters: usize,
    pub grants: u64,
    /// Grants used for managed embedding batches and ranking documents.
    pub retrieval_grants: u64,
    pub contended_grants: u64,
    /// Sum of waits that ended in a grant.
    pub wait_us: u64,
    pub max_wait_us: u64,
    pub withdrawals: u64,
    /// Sum of waits that ended without taking the permit.
    pub withdrawn_wait_us: u64,
    pub held_us: u64,
    pub max_held_us: u64,
}

/// A fresh view of controller work for a retained report. All offsets use
/// the report's dispatch origin. The receiver may finish before teardown.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct ControllerTiming {
    pub started_us: Option<u64>,
    pub cooperative_steps: u64,
    pub cooperative_prefill_us: u64,
    pub slot_released_us: Option<u64>,
    pub cancel_to_release_us: Option<u64>,
}

#[derive(Default, Debug)]
#[doc(hidden)]
pub struct ControllerClock {
    #[cfg(feature = "backend-llamacpp")]
    pub(crate) retained: OnceLock<Arc<super::RetainedWatch>>,
    pub(crate) session_owner: OnceLock<std::sync::Weak<()>>,
    pub(crate) output_slots: OnceLock<Arc<AtomicUsize>>,
    #[cfg(feature = "validation")]
    pub(crate) validation: OnceLock<Arc<super::ValidationTrace>>,
    pub(crate) native: OnceLock<super::NativeRecorder>,
    pub(crate) decode: OnceLock<Box<super::DecodeStats>>,
    pub(crate) yields: OnceLock<YieldStats>,
    pub(crate) priority: OnceLock<super::PriorityHandle>,
    pub(crate) refused_start: OnceLock<()>,
    pub(crate) emergency_action: OnceLock<super::EmergencyAction>,
    #[cfg(feature = "backend-llamacpp")]
    pub(crate) prompt: OnceLock<Arc<crate::kv::PromptRequest>>,
    pub(crate) resume: OnceLock<Box<super::ResumeRequest>>,
    pub(crate) dispatch: OnceLock<Instant>,
    pub(crate) queue_delay: OnceLock<u64>,
    pub(crate) cancel: OnceLock<Instant>,
    pub(crate) prefill_policy: OnceLock<super::PrefillRequest>,
    pub(crate) schedule: OnceLock<super::SchedulePlan>,
    #[cfg(feature = "llama-prompt-lookup")]
    pub(crate) lookup_profile: OnceLock<Arc<super::LookupSnapshot>>,
    pub(crate) draft: OnceLock<Box<super::DraftRequest>>,
    pub(crate) prefill: OnceLock<Box<super::PrefillStats>>,
    started: OnceLock<Instant>,
    steps: AtomicU64,
    prefill_us: AtomicU64,
    released: OnceLock<Instant>,
}

pub(super) fn zero(value: &u64) -> bool {
    *value == 0
}

fn micros(start: Instant, end: Instant) -> Option<u64> {
    end.checked_duration_since(start)?
        .as_micros()
        .try_into()
        .ok()
}

impl ControllerClock {
    pub(crate) fn acquire(self: Arc<Self>) -> Option<Slot> {
        if self.dispatch.get().is_none()
            && self.draft.get().is_none()
            && self.resume.get().is_none()
            && self.priority.get().is_none()
            && self.prefill_policy.get().is_none()
            && !self
                .schedule
                .get()
                .is_some_and(super::SchedulePlan::needs_controller_slot)
        {
            return None;
        }
        self.started.get_or_init(Instant::now);
        Some(Slot {
            #[cfg(feature = "backend-llamacpp")]
            reusable_context: None,
            clock: self,
            prefill: Default::default(),
            decode: None,
            waiting: None,
            yields: Default::default(),
        })
    }

    pub(crate) fn snapshot(&self) -> ControllerTiming {
        let offset = |at: &OnceLock<Instant>| micros(*self.dispatch.get()?, *at.get()?);
        let released = self.released.get();
        ControllerTiming {
            started_us: offset(&self.started),
            cooperative_steps: self.steps.load(Ordering::Relaxed),
            cooperative_prefill_us: self.prefill_us.load(Ordering::Relaxed),
            slot_released_us: released.and_then(|end| micros(*self.dispatch.get()?, *end)),
            cancel_to_release_us: self
                .cancel
                .get()
                .zip(released)
                .and_then(|(&start, &end)| micros(start, end)),
        }
    }
}

/// Disjoint wall time between controller scheduling decisions for one
/// admitted invocation. Excludes time in the admission queue. Each interval
/// retains its last observed reason until the next transition or teardown.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct YieldStats {
    /// The stream reader had yet to consume a queued data event.
    pub consumer_us: u64,
    /// Host policy deferred this background invocation.
    pub host_us: u64,
    /// The controller could not acquire the shared GPU permit.
    pub gpu_permit_us: u64,
    /// The controller dispatched or stepped another eligible job.
    pub other_turn_us: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum YieldReason {
    Consumer,
    Host,
    GpuPermit,
    OtherTurn,
}

#[cfg(feature = "backend-llamacpp")]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ContextLease {
    pub(crate) settings_version: u64,
    pub(crate) prewarm_generation: u64,
}

#[derive(Debug)]
pub(crate) struct Slot {
    #[cfg(feature = "backend-llamacpp")]
    pub(crate) reusable_context: Option<ContextLease>,
    clock: Arc<ControllerClock>,
    prefill: super::PrefillStats,
    decode: Option<Box<super::DecodeStats>>,
    waiting: Option<(YieldReason, Instant)>,
    yields: YieldStats,
}

#[cfg(feature = "llama-prompt-lookup")]
pub(crate) struct LookupConfig {
    pub(crate) width: Option<super::LookupWidth>,
    pub(crate) block_budget_us: Option<u64>,
}

impl Slot {
    #[cfg(feature = "backend-llamacpp")]
    pub(crate) fn observe_append(
        &self,
        window: impl FnOnce() -> Option<(usize, usize)>,
    ) -> Option<()> {
        let watch = self.clock.retained.get()?;
        let plan = self.clock.schedule.get()?;
        if plan.host != watch.host
            || plan.prefill_policy != watch.policy
            || self
                .priority()
                .is_some_and(|p| p != crate::Priority::Foreground)
        {
            return None;
        }
        let (retained, pending) = window()?;
        if retained == 0 {
            return None;
        }
        let input = super::RetainedInput {
            retained_tokens: retained.try_into().ok()?,
            prompt_tokens: retained.checked_add(pending)?.try_into().ok()?,
            max_tokens: watch.max_tokens,
            prefill_policy: plan.prefill_policy,
        };
        let observed_us = micros(*self.clock.dispatch.get()?, Instant::now())?;
        watch
            .boundary
            .set(super::RetainedBoundary { input, observed_us })
            .ok()
    }

    pub(crate) fn context_budget(&self, max_tokens: Option<usize>) -> crate::kv::ContextBudget {
        if let Some(output) = max_tokens
            && output > 0
            && self.clock.schedule.get().is_some_and(|plan| {
                plan.one_shot && plan.context_policy == Some(super::ContextPolicy::DemandSized)
            })
        {
            return crate::kv::ContextBudget::Demand(output);
        }
        crate::kv::ContextBudget::Fixed(max_tokens)
    }

    pub(crate) fn one_shot(&self) -> bool {
        self.clock.schedule.get().is_some_and(|plan| plan.one_shot)
    }

    #[cfg(feature = "llama-prompt-lookup")]
    pub(crate) fn lookup_at_decode(
        &mut self,
        reuse: impl FnOnce() -> crate::kv::KvReuse,
    ) -> Option<LookupConfig> {
        let plan = self.lookup_plan()?;
        let mut config = LookupConfig {
            width: plan.lookup_trial,
            block_budget_us: plan.lookup_block_budget_us,
        };
        if plan.lookup_selection.is_some() {
            let decision = match (self.clock.lookup_profile.get(), self.clock.native.get()) {
                (Some(profile), Some(recorder)) => {
                    profile.check_execution(&self.prefill, &recorder.snapshot(), reuse())
                }
                _ => Err(super::LookupFallback::Context),
            };
            match decision {
                Ok(width) => {
                    self.prefill.lookup_width = Some(width);
                    config.width = Some(width);
                }
                Err(why) => {
                    self.prefill.lookup_fallback = Some(why);
                    return None;
                }
            }
        }
        Some(config)
    }

    #[cfg(feature = "llama-prompt-lookup")]
    pub(crate) fn lookup_plan(&self) -> Option<&super::SchedulePlan> {
        self.clock.schedule.get().filter(|plan| {
            self.prefill.lookup_fallback.is_none()
                && plan.prompt_lookup == Some(super::PromptLookupPolicy::TryLookup)
        })
    }

    #[cfg(feature = "backend-llamacpp")]
    pub(crate) fn may_reuse_context(&self) -> bool {
        self.clock.schedule.get().is_some_and(|plan| {
            plan.one_shot && plan.context_policy == Some(super::ContextPolicy::TryReuse)
        })
    }

    pub(crate) fn wait_for(&mut self, reason: Option<YieldReason>, now: impl FnOnce() -> Instant) {
        if self.waiting.map(|(why, _)| why) == reason {
            return;
        }
        let now = now();
        if let Some((why, since)) = self.waiting {
            let total = match why {
                YieldReason::Consumer => &mut self.yields.consumer_us,
                YieldReason::Host => &mut self.yields.host_us,
                YieldReason::GpuPermit => &mut self.yields.gpu_permit_us,
                YieldReason::OtherTurn => &mut self.yields.other_turn_us,
            };
            *total = total.saturating_add(micros(since, now).unwrap_or(0));
        }
        self.waiting = reason.map(|why| (why, now));
    }

    #[cfg(feature = "llama-dflash2")]
    pub(crate) fn draft_baseline(&self) -> Option<std::time::Duration> {
        self.clock.draft.get()?.decision().ordinary_baseline()
    }

    pub(crate) fn native_scope(&self) -> Option<super::NativeScope> {
        self.clock.native.get().map(super::NativeRecorder::enter)
    }

    pub(crate) fn observed(&self) -> bool {
        self.clock.dispatch.get().is_some()
    }

    pub(crate) fn decode(&mut self) -> Option<&mut super::DecodeStats> {
        if !self.observed() {
            return None;
        }
        Some(self.decode.get_or_insert_default().as_mut())
    }

    pub(crate) fn prefill_policy(&self) -> super::PrefillRequest {
        self.clock.prefill_policy.get().copied().unwrap_or_default()
    }

    fn generation_context(&self) -> Option<super::GenerationContext> {
        self.clock
            .native
            .get()?
            .generation_context(self.clock.schedule.get()?)
    }

    pub(crate) fn prefill_schedule(
        &self,
        plan: super::SchedulePlan,
        quiet: bool,
        window: impl FnOnce() -> Option<(usize, usize)>,
    ) -> super::SchedulePlan {
        #[cfg(feature = "backend-llamacpp")]
        if let Some(policy) = self.prompt().and_then(|r| r.resident_policy) {
            let mut background = plan;
            background.adaptive_prefill_limit = std::num::NonZeroUsize::new(super::PROBE_TOKENS);
            return background.for_prefill(policy, crate::Priority::Background);
        }
        let request = self.prefill_policy();
        let mut next = self.prefill.at_boundary(plan, request, quiet, window);
        if self.prefill.steps == 0
            && next.prefill_fallback.is_none()
            && let super::PrefillRequest::Calibrated(review, _) = request
            && let Some(expected) = review.generation_context
            && self.generation_context() != Some(expected)
        {
            next.prefill_fallback = Some(super::PrefillFallback::Incompatible);
            next.prefill_policy = super::PrefillPolicy::Responsive;
        }
        next
    }

    pub(crate) fn note_emergency_cancellation(&self) {
        let _ = self
            .clock
            .emergency_action
            .set(super::EmergencyAction::CancelledBackground);
    }

    pub(crate) fn paused(&self) -> bool {
        self.clock
            .priority
            .get()
            .is_some_and(super::PriorityHandle::is_paused)
    }

    pub(crate) fn priority(&self) -> Option<crate::Priority> {
        self.clock.priority.get().map(super::PriorityHandle::get)
    }

    #[cfg(feature = "backend-llamacpp")]
    pub(crate) fn prompt(&self) -> Option<&Arc<crate::kv::PromptRequest>> {
        self.clock.prompt.get()
    }

    pub(crate) fn resume(&self) -> Option<&super::ResumeRequest> {
        self.clock.resume.get().map(Box::as_ref)
    }

    pub(crate) fn step(
        &mut self,
        start: Instant,
        plan: super::SchedulePlan,
        tokens: Option<usize>,
        overlap_us: u64,
    ) {
        self.prefill.deferral_overlap_us =
            self.prefill.deferral_overlap_us.saturating_add(overlap_us);
        let elapsed = micros(start, Instant::now()).unwrap_or(0);
        self.prefill.observe(plan, elapsed, tokens);
        self.clock.prefill_us.fetch_add(elapsed, Ordering::Relaxed);
        self.clock.steps.fetch_add(1, Ordering::Relaxed);
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        let released = Instant::now();
        if self.prefill != super::PrefillStats::default() {
            let _ = self.clock.prefill.set(Box::new(self.prefill));
        }
        if let Some(stats) = self.decode.take() {
            let _ = self.clock.decode.set(stats);
        }
        if self.observed() {
            self.wait_for(None, || released);
            let _ = self.clock.yields.set(self.yields);
        }
        let _ = self.clock.released.set(released);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[cfg(feature = "backend-llamacpp")]
    #[test]
    fn only_a_tracked_compatible_append_observes_the_native_input() {
        use crate::{
            Priority,
            planning::{HostState, PrefillPolicy, PriorityHandle, RetainedWatch},
        };
        let clock = Arc::new(ControllerClock::default());
        clock.dispatch.set(Instant::now()).unwrap();
        let slot = clock.clone().acquire().unwrap();
        assert!(slot.observe_append(|| panic!("untracked")).is_none());
        let host = HostState::default();
        let watch = Arc::new(RetainedWatch {
            host,
            policy: PrefillPolicy::Responsive,
            max_tokens: 16,
            boundary: OnceLock::new(),
        });
        clock.retained.set(watch.clone()).unwrap();
        assert!(slot.observe_append(|| panic!("no schedule")).is_none());
        clock.schedule.set(host.schedule()).unwrap();
        let priority = PriorityHandle::new(Priority::Background);
        clock.priority.set(priority.clone()).unwrap();
        assert!(slot.observe_append(|| panic!("demoted")).is_none());
        priority.set(Priority::Foreground);
        for window in [None, Some((0, 12)), Some((1, usize::MAX))] {
            assert!(slot.observe_append(|| window).is_none());
            assert!(watch.boundary.get().is_none());
        }
        slot.observe_append(|| Some((178, 12))).unwrap();
        assert!(slot.observe_append(|| Some((90, 100))).is_none());
        let input = watch.boundary.get().unwrap().input;
        assert_eq!(
            (input.retained_tokens, input.prompt_tokens, input.max_tokens),
            (178, 190, 16)
        );

        for mut schedule in [
            host.schedule(),
            host.schedule()
                .for_prefill(PrefillPolicy::FirstText, Priority::Foreground),
        ] {
            if schedule.prefill_policy == PrefillPolicy::Responsive {
                schedule.host.paused = true;
            }
            let clock = Arc::new(ControllerClock::default());
            clock.dispatch.set(Instant::now()).unwrap();
            clock.schedule.set(schedule).unwrap();
            clock.retained.set(watch.clone()).unwrap();
            assert!(
                clock
                    .acquire()
                    .unwrap()
                    .observe_append(|| panic!("stale"))
                    .is_none()
            );
        }
    }

    #[cfg(feature = "backend-llamacpp")]
    #[test]
    fn context_policy_requires_explicit_permission_even_without_history() {
        use crate::planning::{ContextPolicy, HostState};
        for policy in [
            None,
            Some(ContextPolicy::Host),
            Some(ContextPolicy::TryReuse),
        ] {
            let clock = Arc::new(ControllerClock::default());
            let mut plan = HostState::default().schedule();
            plan.one_shot = true;
            plan.context_policy = policy;
            clock.schedule.set(plan).unwrap();
            let slot = clock.acquire().unwrap();
            assert!(!slot.observed());
            assert_eq!(
                slot.may_reuse_context(),
                policy == Some(ContextPolicy::TryReuse)
            );
        }
    }

    #[test]
    #[cfg(feature = "llama-prompt-lookup")]
    fn lookup_verdicts_survive_release_without_a_prompt_step() {
        use crate::planning::{LookupFallback, LookupWidth};
        for (width, fallback) in [
            (Some(LookupWidth::Two), None),
            (None, Some(LookupFallback::Context)),
            (None, None),
        ] {
            let clock = Arc::new(ControllerClock::default());
            clock.dispatch.set(Instant::now()).unwrap();
            let mut slot = clock.clone().acquire().unwrap();
            slot.prefill.lookup_width = width;
            slot.prefill.lookup_fallback = fallback;
            assert!(clock.prefill.get().is_none());
            drop(slot);
            let observed = clock.prefill.get();
            assert_eq!(observed.is_some(), width.is_some() || fallback.is_some());
            if let Some(stats) = observed {
                assert_eq!(
                    (stats.lookup_width, stats.lookup_fallback),
                    (width, fallback)
                );
                assert_eq!(stats.steps, 0);
                assert!(stats.batch_tokens().is_empty());
            }
        }
    }

    #[test]
    fn decode_publishes_once_at_release_only_for_observed_pulls() {
        let clock = Arc::new(ControllerClock::default());
        clock.dispatch.set(Instant::now()).unwrap();
        let mut slot = clock.clone().acquire().unwrap();
        for us in [0, 23, 7] {
            slot.decode().unwrap().observe(us);
        }
        assert!(clock.decode.get().is_none());
        drop(slot);
        let stats = clock.decode.get().unwrap();
        assert_eq!(
            (stats.pulls, stats.first_us, stats.max_us, stats.total_us),
            (3, 0, 23, 30)
        );
        assert_eq!(stats.draft, None);

        let clock = Arc::new(ControllerClock::default());
        clock.prefill_policy.set(Default::default()).unwrap();
        let mut slot = clock.clone().acquire().unwrap();
        assert!(slot.decode().is_none());
        drop(slot);
        assert!(clock.decode.get().is_none());
    }

    #[test]
    fn yield_stats_bill_each_interval_once_even_after_repeated_polls() {
        let start = Instant::now();
        let clock = Arc::new(ControllerClock::default());
        clock.dispatch.set(start).unwrap();
        let mut slot = clock.clone().acquire().unwrap();
        let at = |us| start + Duration::from_micros(us);
        slot.wait_for(Some(YieldReason::GpuPermit), || at(1));
        slot.wait_for(Some(YieldReason::GpuPermit), || panic!("unchanged"));
        slot.wait_for(Some(YieldReason::Host), || at(11));
        slot.wait_for(Some(YieldReason::OtherTurn), || at(34));
        slot.wait_for(None, || at(71));
        slot.wait_for(Some(YieldReason::Host), || at(100));
        slot.wait_for(None, || at(110));
        assert!(clock.yields.get().is_none());
        drop(slot);
        assert_eq!(
            clock.yields.get(),
            Some(&YieldStats {
                consumer_us: 0,
                host_us: 33,
                gpu_permit_us: 10,
                other_turn_us: 37,
            })
        );
    }
}
