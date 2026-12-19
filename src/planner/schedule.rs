use super::{HostState, Thermal};
use crate::Priority;
use serde::Serialize;
use std::num::NonZeroUsize;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

/// A last-value update for exactly one invocation. Clones address the same
/// turn. Keeping a handle alive retains no model, session or controller.
#[derive(Clone, Debug)]
pub struct PriorityHandle {
    background: Arc<AtomicBool>,
}

impl PriorityHandle {
    pub(crate) fn new(priority: Priority) -> Self {
        Self {
            background: Arc::new(AtomicBool::new(priority == Priority::Background)),
        }
    }

    /// Replace the requested priority without waiting for the backend.
    /// The local controller samples this at scheduling boundaries.
    pub fn set(&self, priority: Priority) {
        self.background
            .store(priority == Priority::Background, Ordering::Release);
    }

    /// The latest request. A native call may still be running.
    pub fn get(&self) -> Priority {
        if self.background.load(Ordering::Acquire) {
            Priority::Background
        } else {
            Priority::Foreground
        }
    }
}

pub(crate) const PREFILL_TARGET_US: u64 = 16_000;
pub(crate) const PROBE_TOKENS: usize = 8;

/// Tradeoff for cooperative text prompt processing.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub enum PrefillPolicy {
    /// Adapt batch size toward the cancellation and scheduling target.
    #[default]
    Responsive,
    /// Favor earlier text on an uncontended foreground turn. Adaptive Metal
    /// batches can use up to 64 tokens even when that exceeds the step target.
    FirstText,
}

/// Scheduling advice for the next safe boundary. The host observation is
/// frozen in EXPLAIN and sampled again by the controller between steps.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct SchedulePlan {
    pub host: HostState,
    pub prewarm_allowed: bool,
    pub background_allowed: bool,
    /// Advisory for adaptive prompt batches. Fixed and aligned batches keep
    /// their existing shape. None leaves batch sizing to the backend.
    pub adaptive_prefill_limit: Option<NonZeroUsize>,
    /// Requested behavior. Backend support and batch alignment determine actual use.
    pub prefill_policy: PrefillPolicy,
    pub target_step_us: u64,
}

impl HostState {
    pub fn schedule(self) -> SchedulePlan {
        let background_allowed = self.allows_background();
        let prewarm_allowed = background_allowed && self.thermal < Some(Thermal::Fair);
        SchedulePlan {
            host: self,
            prewarm_allowed,
            background_allowed,
            adaptive_prefill_limit: if prewarm_allowed {
                None
            } else {
                NonZeroUsize::new(PROBE_TOKENS)
            },
            prefill_policy: PrefillPolicy::Responsive,
            target_step_us: PREFILL_TARGET_US,
        }
    }
}

impl SchedulePlan {
    pub(crate) fn for_prefill(mut self, policy: PrefillPolicy, priority: Priority) -> Self {
        self.prefill_policy =
            if priority == Priority::Foreground && self.adaptive_prefill_limit.is_none() {
                policy
            } else {
                PrefillPolicy::Responsive
            };
        self
    }
}

/// Aggregate only completed controller calls for one request, including
/// calls returning errors. No prompt text or per-token trace is retained.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct PrefillStats {
    pub steps: u64,
    pub max_step_us: u64,
    pub over_target_steps: u64,
    pub limited_requests: u64,
    /// Calls sent with FirstText advice, regardless of backend support.
    pub first_text_requests: u64,
    /// Successful adaptive batches for which token counts were supplied.
    pub adaptive_steps: u64,
    pub max_adaptive_tokens: usize,
    /// Adaptive batches with token counts while a limit was requested.
    pub limited_steps: u64,
    pub max_limited_tokens: usize,
}

impl PrefillStats {
    pub(crate) fn observe(&mut self, plan: SchedulePlan, elapsed_us: u64, tokens: Option<usize>) {
        self.steps += 1;
        self.max_step_us = self.max_step_us.max(elapsed_us);
        self.over_target_steps += u64::from(elapsed_us > plan.target_step_us);
        self.first_text_requests += u64::from(plan.prefill_policy == PrefillPolicy::FirstText);
        let limited = plan.adaptive_prefill_limit.is_some();
        self.limited_requests += u64::from(limited);
        if let Some(tokens) = tokens {
            self.adaptive_steps += 1;
            self.max_adaptive_tokens = self.max_adaptive_tokens.max(tokens);
            if limited {
                self.limited_steps += 1;
                self.max_limited_tokens = self.max_limited_tokens.max(tokens);
            }
        }
    }
}

#[test]
fn first_text_keeps_the_step_target_and_yields_to_pressure() {
    let normal = HostState::default().schedule();
    let fast = normal.for_prefill(PrefillPolicy::FirstText, Priority::Foreground);
    assert_eq!(normal.prefill_policy, PrefillPolicy::Responsive);
    assert_eq!(fast.target_step_us, 16_000);
    let hot = HostState {
        thermal: Some(Thermal::Fair),
        ..Default::default()
    }
    .schedule()
    .for_prefill(PrefillPolicy::FirstText, Priority::Foreground);
    assert_eq!(hot.prefill_policy, PrefillPolicy::Responsive);
    let mut stats = PrefillStats::default();
    stats.observe(fast, 16_001, Some(64));
    stats.observe(hot, 15_000, Some(8));
    assert_eq!(stats.first_text_requests, 1);
    assert_eq!(stats.over_target_steps, 1);
    assert_eq!(stats.limited_requests, 1);
    assert_eq!(stats.max_limited_tokens, 8);
}

#[test]
fn a_prefill_limit_request_is_distinct_from_measured_batches() {
    let mut stats = PrefillStats::default();
    let normal = HostState::default().schedule();
    let hot = HostState {
        thermal: Some(Thermal::Serious),
        ..Default::default()
    }
    .schedule();
    stats.observe(normal, 16_000, Some(32));
    stats.observe(hot, 16_001, None);
    stats.observe(hot, 4_000, Some(7));
    assert_eq!(stats.steps, 3);
    assert_eq!(stats.max_step_us, 16_001);
    assert_eq!(stats.over_target_steps, 1);
    assert_eq!(stats.limited_requests, 2);
    assert_eq!(stats.adaptive_steps, 2);
    assert_eq!(stats.limited_steps, 1);
    assert_eq!(stats.max_adaptive_tokens, 32);
    assert_eq!(stats.max_limited_tokens, 7);
}
