use super::{HostState, PrefillRecommendation, PrefillReview, Thermal};
use crate::Priority;
use serde::Serialize;
use std::num::NonZeroUsize;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};

/// GPU work serialized within one runtime. A grant covers one native step.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub enum GpuPermitScope {
    /// Allow independent execution.
    #[default]
    Off,
    /// Coordinate GPU generation controllers.
    Generation,
    /// Also schedule managed GPU embedding batches and reranking documents.
    GenerationAndRetrieval,
    /// Also serialize complete diffusion calls with generation and retrieval.
    /// A running image job yields only at native completion or cancellation.
    Multimodal,
}

/// A last-value update for exactly one invocation. Clones address the same
/// turn. Keeping a handle alive retains no model, session or controller.
#[derive(Clone, Debug)]
pub struct PriorityHandle {
    background: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
}

impl PriorityHandle {
    pub(crate) fn new(priority: Priority) -> Self {
        Self {
            background: Arc::new(AtomicBool::new(priority == Priority::Background)),
            paused: Arc::default(),
        }
    }

    /// Suspend this turn at its next scheduling boundary. This preserves
    /// the session, sampling state and priority. Already queued output may
    /// still arrive. Cancellation and queue deadlines remain active.
    pub fn pause(&self) {
        self.paused.store(true, Ordering::Release);
    }

    /// Allow this invocation to proceed under normal scheduling policy.
    pub fn resume(&self) {
        self.paused.store(false, Ordering::Release);
    }

    /// Whether the caller requested a pause, independent of host pressure.
    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Acquire)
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
pub(crate) const FIRST_TEXT_BATCH: usize = 64;

pub(super) fn warm_split(retained: usize, remaining: usize) -> Option<[usize; 2]> {
    const TILE_ROWS: usize = 32;
    const MAX_TAIL_ROWS: usize = 16;
    let tail = remaining.checked_sub(TILE_ROWS)?;
    (retained > 0 && (1..=MAX_TAIL_ROWS).contains(&tail)).then_some([TILE_ROWS, tail])
}

/// Tradeoff for cooperative text prompt processing.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub enum PrefillPolicy {
    /// Adapt batch size toward the cancellation and scheduling target.
    #[default]
    Responsive,
    /// Favor earlier text on an uncontended foreground turn. Adaptive Metal
    /// batches can use up to 64 tokens even when that exceeds the step target.
    /// CPU-only inference requires a trial or calibrated profile for this sizing.
    FirstText,
    /// Process up to 512 prompt tokens per call on uncontended foreground Metal.
    /// A large call can hold the device for hundreds of milliseconds. Use
    /// Responsive or Interruptible when a prompt must yield quickly.
    Throughput,
    /// Ask adaptive text backends to yield after at most four prompt tokens,
    /// even on short warm turns. This can delay the first token. Native calls
    /// and fixed batches have no wall-time guarantee.
    Interruptible,
    /// Request cancellation checks inside ordinary Metal prompt batches on
    /// supported macOS builds. This adds synchronization. Adaptive batch
    /// sizes stay responsive and each GPU section can still overrun a deadline.
    GraphCheckpoints,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PrefillRequest {
    Fixed(PrefillPolicy),
    Trial(PrefillPolicy),
    Calibrated(PrefillReview, Duration),
}

impl PrefillPolicy {
    pub(crate) fn requires_metal(self) -> bool {
        matches!(self, Self::Throughput | Self::GraphCheckpoints)
    }
}

impl PrefillRequest {
    pub(crate) fn blocking() -> Self {
        if cfg!(all(feature = "backend-llamacpp", target_os = "macos")) {
            Self::Fixed(PrefillPolicy::Throughput)
        } else {
            Self::default()
        }
    }
}

impl Default for PrefillRequest {
    fn default() -> Self {
        Self::Fixed(PrefillPolicy::Responsive)
    }
}

/// Why an explicit trial or measured batch plan yielded to responsive sizing.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub enum PrefillFallback {
    Incompatible,
    Unqualified,
    StepBudget,
    Host,
    Contention,
    Unsupported,
    PromptShape,
}

/// Maximum proposals per verification block in a prompt lookup trial.
#[cfg(feature = "llama-prompt-lookup")]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub enum LookupWidth {
    /// Propose up to two tokens.
    Two,
    /// Propose up to four tokens.
    Four,
}

#[cfg(feature = "llama-prompt-lookup")]
impl LookupWidth {
    /// Number of proposals, excluding the anchor token.
    pub fn proposals(self) -> usize {
        match self {
            Self::Two => 2,
            Self::Four => 4,
        }
    }
}

/// Permission to try a cleared allocation for a fresh generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub enum ContextPolicy {
    /// Allow a smaller native allocation for this bounded, independent prompt.
    DemandSized,
    /// The runtime did not opt in.
    Disabled,
    /// The controller may reuse or retain a context if its live checks pass.
    TryReuse,
    /// Host signals prohibit retaining a spare.
    Host,
    /// Sampling is not known to be greedy.
    NonGreedy,
    /// The model or request is incompatible with cleared context reuse.
    Incompatible,
}

/// Permission to try target-verified prompt lookup on a text request.
#[cfg(feature = "llama-prompt-lookup")]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub enum PromptLookupPolicy {
    /// The backend may propose tokens when no other work is waiting.
    TryLookup,
    /// Host signals prohibit extra work.
    Host,
    /// The model or request is incompatible with prompt lookup.
    Incompatible,
    /// Sampling is not known to be greedy.
    NonGreedy,
    /// The request needs an explicit output cap of 4 through 4096 tokens.
    OutputLimit,
    /// The requested block limit is less than one microsecond.
    StepBudget,
    /// The request did not qualify for the measured width. See lookup_selection.
    Unqualified,
}

#[cfg(feature = "llama-prompt-lookup")]
impl PromptLookupPolicy {
    pub(crate) fn with_block_budget(self, budget_us: Option<u64>) -> Self {
        match (self, budget_us) {
            (Self::TryLookup, Some(0)) => Self::StepBudget,
            _ => self,
        }
    }

    pub(crate) fn for_spec(
        spec: &crate::generation::GenSpec,
        explicit_cap: Option<usize>,
        prewarm_allowed: bool,
    ) -> Self {
        if spec.require_full_context
            || spec.grammar.is_some()
            || spec.output_mode != crate::generation::OutputMode::Text
            || spec.speculative.is_some()
        {
            Self::Incompatible
        } else if spec.temperature != Some(0.0) {
            Self::NonGreedy
        } else if !matches!(explicit_cap, Some(4..=4096)) {
            Self::OutputLimit
        } else if !prewarm_allowed {
            Self::Host
        } else {
            Self::TryLookup
        }
    }
}

#[cfg(feature = "llama-prompt-lookup")]
#[test]
fn prompt_lookup_respects_explicit_speculation_modes() {
    use crate::backend::common::speculative::SpeculativeMode;
    for mode in [
        SpeculativeMode::Off,
        SpeculativeMode::Pld,
        SpeculativeMode::Ngram,
    ] {
        let spec = crate::generation::GenSpec {
            temperature: Some(0.0),
            max_tokens: Some(4),
            speculative: Some(mode),
            ..Default::default()
        };
        assert_eq!(
            PromptLookupPolicy::for_spec(&spec, spec.max_tokens, true),
            PromptLookupPolicy::Incompatible
        );
    }
}

/// How the caller receives a one-shot generation, independent of the executor.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub enum Delivery {
    /// Return a response or text once generation finishes.
    Complete,
    /// Deliver events as the model produces them.
    Stream,
}

/// Scheduling advice for the next safe boundary. The host observation is
/// frozen in EXPLAIN and sampled again by the controller between steps.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct SchedulePlan {
    pub host: HostState,
    /// Release the session when this invocation finishes.
    pub one_shot: bool,
    /// Delivery selected for an ordinary one-shot generation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delivery: Option<Delivery>,
    /// A checked one-shot request rebuilds the prompt and its JSON contract.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub checked_json: bool,
    /// One-shot permission at dispatch. Native timings record actual operations.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_policy: Option<ContextPolicy>,
    /// Present only for an explicit lookup request. See [`super::DecodeStats::draft`]
    /// for completed verification work.
    #[cfg(feature = "llama-prompt-lookup")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_lookup: Option<PromptLookupPolicy>,
    /// Requested proposal ceiling for an explicit width trial, even if declined.
    #[cfg(feature = "llama-prompt-lookup")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lookup_trial: Option<LookupWidth>,
    #[cfg(feature = "llama-prompt-lookup")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lookup_selection: Option<super::LookupSelection>,
    /// Second measured path for a longer prepared prefix of the same task.
    #[cfg(feature = "llama-prompt-lookup")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lookup_prepared: Option<super::LookupSelection>,
    /// Requested soft limit for proposing and verifying one lookup block,
    /// in whole microseconds. Zero declines lookup.
    #[cfg(feature = "llama-prompt-lookup")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lookup_block_budget_us: Option<u64>,
    /// Advisory allocation snapshot for eligible one-shot requests. The spare
    /// can change before dispatch. See [`super::ExecutionAnalysis::generation_context`]
    /// for the observed outcome.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_context: Option<super::GenerationContext>,
    pub prewarm_allowed: bool,
    pub background_allowed: bool,
    /// A timed request from the host defers background work in this snapshot.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub background_deferred: bool,
    /// Time until the next announced pause at the time of this snapshot.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub background_window_us: Option<u64>,
    #[serde(skip)]
    pub(crate) next_deferral: Option<Instant>,
    #[serde(skip)]
    spaced_prefill: bool,
    /// Advisory for adaptive prompt batches. Fixed and aligned batches keep
    /// their existing shape. None leaves batch sizing to the backend.
    pub adaptive_prefill_limit: Option<NonZeroUsize>,
    /// Requested behavior. Backend support and batch alignment determine actual use.
    pub prefill_policy: PrefillPolicy,
    pub target_step_us: u64,
    /// Whether this is an explicit comparison arm.
    pub prefill_trial: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_review: Option<PrefillReview>,
    /// App tolerance for measured batch wall time. This is not a deadline.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_budget_us: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_fallback: Option<PrefillFallback>,
    #[serde(skip)]
    requested: PrefillPolicy,
    #[serde(skip)]
    pub(crate) runtime_prefill: PrefillPolicy,
    #[serde(skip)]
    pub(crate) first_text_batch: usize,
    #[serde(skip)]
    pub(crate) cpu_prefill: bool,
    #[serde(skip)]
    pub(crate) calibration_variant: Option<super::CalibrationVariant>,
    #[serde(skip)]
    pub(crate) residency_generation: u64,
}

impl HostState {
    pub fn schedule(self) -> SchedulePlan {
        let background_allowed = self.allows_background();
        let prewarm_allowed = background_allowed && self.thermal < Some(Thermal::Fair);
        SchedulePlan {
            host: self,
            one_shot: false,
            delivery: None,
            checked_json: false,
            context_policy: None,
            #[cfg(feature = "llama-prompt-lookup")]
            prompt_lookup: None,
            #[cfg(feature = "llama-prompt-lookup")]
            lookup_trial: None,
            #[cfg(feature = "llama-prompt-lookup")]
            lookup_selection: None,
            #[cfg(feature = "llama-prompt-lookup")]
            lookup_prepared: None,
            #[cfg(feature = "llama-prompt-lookup")]
            lookup_block_budget_us: None,
            expected_context: None,
            prewarm_allowed,
            background_allowed,
            background_deferred: false,
            background_window_us: None,
            next_deferral: None,
            spaced_prefill: false,
            adaptive_prefill_limit: if prewarm_allowed {
                None
            } else {
                NonZeroUsize::new(PROBE_TOKENS)
            },
            prefill_policy: PrefillPolicy::Responsive,
            target_step_us: PREFILL_TARGET_US,
            prefill_trial: false,
            prefill_review: None,
            prefill_budget_us: None,
            prefill_fallback: None,
            requested: PrefillPolicy::Responsive,
            runtime_prefill: PrefillPolicy::Responsive,
            first_text_batch: FIRST_TEXT_BATCH,
            cpu_prefill: false,
            calibration_variant: None,
            residency_generation: 0,
        }
    }
}

pub(crate) const BACKGROUND_AGE: Duration = Duration::from_millis(64);
const MAX_SPACED_PROBES: u8 = 8;

#[derive(Clone, Copy, Default)]
pub(crate) enum PrefillWindows {
    #[default]
    Fresh,
    Measured(usize, u64),
    Miss(u64),
    Spaced {
        single_us: u64,
        last: Instant,
        probes: u8,
    },
}

impl PrefillWindows {
    pub(crate) fn should_wait(&self, plan: &SchedulePlan) -> bool {
        matches!(*self, Self::Spaced { single_us, last, .. }
            if plan.background_window_us.is_some_and(|us| us < single_us)
                && plan.final_background_window().is_some_and(|next|
                    next.saturating_duration_since(last) < BACKGROUND_AGE))
    }

    pub(crate) fn plan(&self, mut plan: SchedulePlan) -> SchedulePlan {
        let sample = match *self {
            Self::Fresh => None,
            Self::Measured(tokens, us) => Some((tokens, us)),
            Self::Miss(us) => Some((1, us)),
            Self::Spaced { single_us, .. } => {
                if plan.final_background_window().is_none() {
                    return plan;
                }
                if plan.background_window_us.is_some_and(|us| us < single_us) {
                    plan.spaced_prefill = true;
                    None
                } else {
                    Some((1, single_us))
                }
            }
        };
        plan.for_background_step(sample)
    }

    pub(crate) fn observe(&mut self, plan: &SchedulePlan, tokens: usize, elapsed_us: u64) {
        let Some(last) = plan.final_background_window() else {
            *self = Self::Fresh;
            return;
        };
        let missed = plan.background_window_us.is_some_and(|us| elapsed_us > us);
        *self = match *self {
            Self::Spaced {
                single_us, probes, ..
            } if plan.spaced_prefill && missed && probes + 1 < MAX_SPACED_PROBES => Self::Spaced {
                single_us,
                last,
                probes: probes + 1,
            },
            Self::Miss(previous) if tokens == 1 && missed => Self::Spaced {
                single_us: previous.min(elapsed_us),
                last,
                probes: 0,
            },
            _ if tokens == 1 && missed => Self::Miss(elapsed_us),
            _ => Self::Measured(tokens, elapsed_us),
        }
    }
}

impl SchedulePlan {
    /// Synthetic prefill size for optional GPU preparation, before native limits.
    /// Returns `None` when the schedule disallows context reuse.
    pub fn preparation_tokens(&self) -> Option<usize> {
        if self.context_policy != Some(ContextPolicy::TryReuse) {
            return None;
        }
        Some(match (self.prefill_policy, self.adaptive_prefill_limit) {
            (PrefillPolicy::FirstText, None) => self.first_text_batch,
            (_, limit) => limit.map_or(PROBE_TOKENS, |n| n.get().min(PROBE_TOKENS)),
        })
    }

    pub(crate) fn final_background_window(&self) -> Option<Instant> {
        self.next_deferral.filter(|_| {
            self.background_window_us
                .is_some_and(|us| us <= PREFILL_TARGET_US)
        })
    }

    pub(crate) fn for_controller(mut self, spent: Option<Instant>) -> Self {
        if let (Some(previous), Some(next)) = (spent, self.final_background_window())
            && next <= previous
        {
            self.background_allowed = false;
        }
        self
    }

    pub(crate) fn for_background_step(mut self, sample: Option<(usize, u64)>) -> Self {
        let Some(remaining) = self
            .background_window_us
            .filter(|us| *us <= PREFILL_TARGET_US)
        else {
            return self;
        };
        let estimate = match sample {
            Some((count, elapsed)) if count > 0 && elapsed > 0 => {
                (count as u128 * remaining as u128 / elapsed as u128)
                    .clamp(1, count.saturating_mul(2) as u128) as usize
            }
            _ => PROBE_TOKENS,
        };
        let limit = NonZeroUsize::new(estimate).unwrap();
        self.adaptive_prefill_limit =
            Some(self.adaptive_prefill_limit.map_or(limit, |n| n.min(limit)));
        self.target_step_us = remaining;
        self
    }

    pub(crate) fn needs_controller_slot(&self) -> bool {
        self.one_shot || self.lookup_requested()
    }

    pub(crate) fn lookup_requested(&self) -> bool {
        #[cfg(feature = "llama-prompt-lookup")]
        return self.prompt_lookup.is_some();
        #[cfg(not(feature = "llama-prompt-lookup"))]
        false
    }

    pub(crate) fn projected_context(&self) -> Option<super::GenerationContext> {
        self.one_shot.then_some(
            self.expected_context
                .unwrap_or(super::GenerationContext::Created),
        )
    }

    pub(crate) fn for_generation(
        mut self,
        enabled: bool,
        eligible: bool,
        greedy: bool,
        delivery: Option<Delivery>,
    ) -> Self {
        self.one_shot = true;
        self.delivery = delivery;
        self.context_policy = Some(if !enabled {
            ContextPolicy::Disabled
        } else if !eligible {
            ContextPolicy::Incompatible
        } else if !greedy {
            ContextPolicy::NonGreedy
        } else if !self.prewarm_allowed {
            ContextPolicy::Host
        } else {
            ContextPolicy::TryReuse
        });
        self
    }

    pub(crate) fn for_prefill(mut self, policy: PrefillPolicy, priority: Priority) -> Self {
        self.requested = policy;
        if policy.requires_metal() {
            self.prefill_fallback = if policy == PrefillPolicy::GraphCheckpoints
                && option_env!("GEN2_METAL_CHECKPOINTS").is_none()
            {
                Some(PrefillFallback::Unsupported)
            } else if priority != Priority::Foreground || self.adaptive_prefill_limit.is_some() {
                Some(PrefillFallback::Host)
            } else {
                None
            };
            if self.prefill_fallback.is_some() {
                self.prefill_policy = PrefillPolicy::Responsive;
                return self;
            }
        }
        if policy == PrefillPolicy::Interruptible {
            self.prefill_policy = policy;
            let limit = NonZeroUsize::new(4).unwrap();
            self.adaptive_prefill_limit =
                Some(self.adaptive_prefill_limit.map_or(limit, |v| v.min(limit)));
            return self;
        }
        self.prefill_policy =
            if priority == Priority::Foreground && self.adaptive_prefill_limit.is_none() {
                policy
            } else {
                PrefillPolicy::Responsive
            };
        self
    }

    pub(crate) fn for_request(
        mut self,
        request: PrefillRequest,
        priority: Priority,
        eligible: bool,
        cap: Option<usize>,
    ) -> Self {
        use PrefillFallback::*;
        let policy = match request {
            PrefillRequest::Fixed(policy) => {
                return if eligible {
                    self.for_prefill(policy, priority)
                } else {
                    self
                };
            }
            PrefillRequest::Trial(policy) => {
                self.prefill_trial = true;
                policy
            }
            PrefillRequest::Calibrated(review, budget) => {
                self.prefill_review = Some(review);
                self.prefill_budget_us = Some(budget.as_micros().try_into().unwrap_or(u64::MAX));
                PrefillPolicy::FirstText
            }
        };
        self.prefill_fallback = if !eligible
            || !matches!(policy, PrefillPolicy::Responsive | PrefillPolicy::FirstText)
        {
            Some(Incompatible)
        } else if priority != Priority::Foreground || self.adaptive_prefill_limit.is_some() {
            Some(Host)
        } else if let PrefillRequest::Calibrated(r, budget) = request {
            if r.recommendation != PrefillRecommendation::Candidate {
                Some(Unqualified)
            } else if r.output_cap != cap {
                Some(Incompatible)
            } else if r.power_saving != self.host.power_saving {
                Some(Host)
            } else if r.max_step_us == 0 || Duration::from_micros(r.max_step_us) > budget {
                Some(StepBudget)
            } else {
                None
            }
        } else {
            None
        };
        if self.prefill_fallback.is_none() {
            self = self.for_prefill(policy, priority);
        }
        self
    }

    pub(crate) fn prefill_request(&self) -> PrefillRequest {
        if self.prefill_fallback.is_some() {
            return PrefillRequest::default();
        }
        if let (Some(r), Some(us)) = (self.prefill_review, self.prefill_budget_us) {
            PrefillRequest::Calibrated(r, Duration::from_micros(us))
        } else if self.prefill_trial {
            PrefillRequest::Trial(self.requested)
        } else {
            PrefillRequest::Fixed(self.requested)
        }
    }

    pub(crate) fn uses_prefill_calibration(&self) -> bool {
        self.prefill_trial || self.prefill_review.is_some()
    }

    pub(crate) fn measuring(&self) -> bool {
        self.uses_prefill_calibration() && self.prefill_fallback.is_none()
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct BatchSizes {
    counts: [usize; 8],
    len: usize,
}

impl BatchSizes {
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn push(&mut self, count: usize) -> Option<usize> {
        if let Some(slot) = self.counts.get_mut(self.len) {
            *slot = count;
            self.len += 1;
            None
        } else {
            Some(count)
        }
    }

    fn as_slice(&self) -> &[usize] {
        &self.counts[..self.len]
    }
}

impl Serialize for BatchSizes {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.as_slice().serialize(serializer)
    }
}

/// Aggregate only completed controller calls for one request, including
/// calls returning errors. No prompt text or per-token trace is retained.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct PrefillStats {
    /// Background call time inside timed host deferrals, excluding time yielded.
    #[serde(skip_serializing_if = "super::timing::zero")]
    pub deferral_overlap_us: u64,
    /// Adaptive background batches spaced out after repeated one-token overruns.
    #[serde(skip_serializing_if = "super::timing::zero")]
    pub spaced_steps: u64,
    pub steps: u64,
    pub max_step_us: u64,
    pub over_target_steps: u64,
    pub limited_requests: u64,
    /// Calls sent with FirstText advice, regardless of backend support.
    pub first_text_requests: u64,
    /// Successful adaptive batches for which token counts were supplied.
    pub adaptive_steps: u64,
    #[serde(skip_serializing_if = "BatchSizes::is_empty")]
    pub(super) batch_tokens: BatchSizes,
    #[serde(rename = "last_batch_tokens", skip_serializing_if = "Option::is_none")]
    pub(super) overflow_batch_tokens: Option<usize>,
    pub max_adaptive_tokens: usize,
    /// Adaptive batches with token counts while a limit was requested.
    pub limited_steps: u64,
    pub max_limited_tokens: usize,
    /// At least one synchronized batch ran on a CPU-only placement.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub measured_on_cpu: bool,
    /// Adaptive steps with synchronization through the final batch.
    pub measured_steps: u64,
    pub measured_tokens: usize,
    /// First live veto. Subsequent batches stay responsive.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fallback: Option<PrefillFallback>,
    #[cfg(feature = "llama-prompt-lookup")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lookup_fallback: Option<super::LookupFallback>,
    /// Measured width matched after checking native prefix and prefill work.
    #[cfg(feature = "llama-prompt-lookup")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lookup_width: Option<LookupWidth>,
}

impl PrefillStats {
    /// Sizes of the first eight reported adaptive batches in execution order.
    /// Compare the length with `adaptive_steps` to detect truncation.
    pub fn batch_tokens(&self) -> &[usize] {
        self.batch_tokens.as_slice()
    }

    /// Most recent reported adaptive batch size, even when [`Self::batch_tokens()`]
    /// is truncated. Returns `None` if no batch reported a token count.
    pub fn last_batch_tokens(&self) -> Option<usize> {
        self.overflow_batch_tokens
            .or_else(|| self.batch_tokens().last().copied())
    }

    fn matches_prompt(&self, review: PrefillReview, position: usize, remaining: usize) -> bool {
        self.measured_steps == self.steps
            && (review.retained_tokens as usize).checked_add(self.measured_tokens) == Some(position)
            && position.checked_add(remaining) == Some(review.prompt_tokens as usize)
    }

    pub(super) fn at_boundary(
        &self,
        plan: SchedulePlan,
        request: PrefillRequest,
        quiet: bool,
        window: impl FnOnce() -> Option<(usize, usize)>,
    ) -> SchedulePlan {
        use PrefillFallback::*;
        if let PrefillRequest::Fixed(policy) = request {
            if policy.requires_metal() {
                let mut step = plan.for_prefill(policy, Priority::Foreground);
                step.prefill_fallback = self.fallback.or(step.prefill_fallback).or_else(|| {
                    if !quiet {
                        Some(Contention)
                    } else if plan.cpu_prefill || window().is_none() {
                        Some(Unsupported)
                    } else {
                        None
                    }
                });
                if step.prefill_fallback.is_some() {
                    step.prefill_policy = PrefillPolicy::Responsive;
                }
                return step;
            }
            return if quiet || policy == PrefillPolicy::Interruptible {
                plan.for_prefill(policy, Priority::Foreground)
            } else {
                plan
            };
        }
        let cap = match request {
            PrefillRequest::Calibrated(r, _) => r.output_cap,
            _ => None,
        };
        let mut next = plan.for_request(request, Priority::Foreground, true, cap);
        next.prefill_fallback = self.fallback.or(next.prefill_fallback).or_else(|| {
            if !quiet {
                return Some(Contention);
            }
            let Some((position, remaining)) = window() else {
                return Some(Unsupported);
            };
            if self.measured_steps > 0 && self.measured_on_cpu != plan.cpu_prefill {
                return Some(Incompatible);
            }
            if let PrefillRequest::Calibrated(r, budget) = request {
                if r.measured_on_cpu != plan.cpu_prefill {
                    return Some(Incompatible);
                }
                if Duration::from_micros(self.max_step_us) > budget {
                    return Some(StepBudget);
                }
                if !self.matches_prompt(r, position, remaining) {
                    return Some(PromptShape);
                }
            }
            if self.steps == 0
                && next.prefill_policy == PrefillPolicy::FirstText
                && !next.cpu_prefill
                && let Some([first, _]) = warm_split(position, remaining)
            {
                next.first_text_batch = first;
            }
            None
        });
        if next.prefill_fallback.is_some() {
            next.prefill_policy = PrefillPolicy::Responsive;
        }
        next
    }

    pub(crate) fn observe(&mut self, plan: SchedulePlan, elapsed_us: u64, tokens: Option<usize>) {
        self.steps += 1;
        self.fallback = self.fallback.or(plan.prefill_fallback);
        if let Some(count) = tokens
            && plan.measuring()
        {
            self.measured_on_cpu |= plan.cpu_prefill;
            self.measured_steps += 1;
            self.measured_tokens = self.measured_tokens.saturating_add(count);
        }
        self.max_step_us = self.max_step_us.max(elapsed_us);
        self.over_target_steps += u64::from(elapsed_us > plan.target_step_us);
        self.first_text_requests += u64::from(plan.prefill_policy == PrefillPolicy::FirstText);
        let limited = plan.adaptive_prefill_limit.is_some();
        self.limited_requests += u64::from(limited);
        if let Some(tokens) = tokens {
            self.adaptive_steps += 1;
            self.spaced_steps += u64::from(plan.spaced_prefill);
            self.overflow_batch_tokens = self.batch_tokens.push(tokens);
            self.max_adaptive_tokens = self.max_adaptive_tokens.max(tokens);
            if limited {
                self.limited_steps += 1;
                self.max_limited_tokens = self.max_limited_tokens.max(tokens);
            }
        }
    }
}

#[test]
fn metal_policies_require_a_supported_uncontended_foreground_batch() {
    for policy in [PrefillPolicy::GraphCheckpoints, PrefillPolicy::Throughput] {
        check_metal_policy(policy);
    }
}

#[cfg(test)]
fn check_metal_policy(policy: PrefillPolicy) {
    use PrefillFallback::*;
    use PrefillPolicy::*;
    let normal = HostState::default().schedule();
    let request = PrefillRequest::Fixed(policy);
    let available = policy == Throughput || option_env!("GEN2_METAL_CHECKPOINTS").is_some();
    let stats = PrefillStats::default();
    let step = |plan, quiet, window| stats.at_boundary(plan, request, quiet, || window);
    let warm = Some((2048, 42));
    let live = step(normal, true, warm);
    assert_eq!(
        live.prefill_policy,
        if available { policy } else { Responsive }
    );
    assert_eq!(live.prefill_fallback, (!available).then_some(Unsupported));
    let mut interrupted = stats;
    interrupted.observe(step(normal, false, warm), 1, Some(8));
    let resumed = interrupted.at_boundary(normal, request, true, || warm);
    assert_eq!(resumed.prefill_policy, Responsive);
    assert_eq!(resumed.prefill_fallback, interrupted.fallback);
    assert_eq!(
        normal
            .for_request(
                PrefillRequest::Trial(policy),
                Priority::Foreground,
                true,
                Some(4)
            )
            .prefill_fallback,
        Some(Incompatible)
    );
    let mut cpu = normal;
    cpu.cpu_prefill = true;
    let restricted = HostState {
        thermal: Some(Thermal::Fair),
        ..Default::default()
    }
    .schedule();
    for (plan, reason) in [
        (step(cpu, true, warm), Unsupported),
        (step(normal, true, None), Unsupported),
        (step(normal, false, warm), Contention),
        (step(restricted, true, warm), Host),
        (normal.for_prefill(policy, Priority::Background), Host),
    ] {
        assert_eq!(plan.prefill_policy, Responsive);
        assert_eq!(
            plan.prefill_fallback,
            Some(if available { reason } else { Unsupported })
        );
        assert_eq!(plan.prefill_request(), PrefillRequest::default());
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
fn prefill_batch_history_is_bounded_and_keeps_the_first_split() {
    let mut stats = PrefillStats::default();
    let plan = HostState::default().schedule();
    assert!(
        serde_json::to_value(stats)
            .unwrap()
            .get("batch_tokens")
            .is_none()
    );
    for count in [8, 16, 18, 6, 7, 6, 5, 4, 3, 2, 1] {
        stats.observe(plan, 500, Some(count));
    }
    assert_eq!(stats.adaptive_steps, 11);
    assert_eq!(stats.batch_tokens(), &[8, 16, 18, 6, 7, 6, 5, 4]);
    assert_eq!(
        serde_json::to_value(stats).unwrap()["batch_tokens"],
        serde_json::json!(stats.batch_tokens())
    );
}

#[test]
fn last_adaptive_batch_uses_the_history_until_it_overflows() {
    let mut stats = PrefillStats::default();
    let plan = HostState::default().schedule();
    for count in std::iter::once(None).chain((1..=8).map(Some)) {
        stats.observe(plan, 500, count);
        stats.observe(plan, 500, None);
        assert_eq!(stats.last_batch_tokens(), count);
        assert!(
            serde_json::to_value(stats)
                .unwrap()
                .get("last_batch_tokens")
                .is_none()
        );
    }
    for count in [2, 1, 0] {
        stats.observe(plan, 500, Some(count));
        stats.observe(plan, 500, None);
        assert_eq!(stats.last_batch_tokens(), Some(count));
        assert_eq!(
            serde_json::to_value(stats).unwrap()["last_batch_tokens"],
            count
        );
    }
    assert_eq!(stats.batch_tokens(), &[1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(stats.adaptive_steps, 11);
    assert_eq!(stats.max_adaptive_tokens, 8);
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
    assert_eq!(stats.batch_tokens(), &[32, 7]);
    assert_eq!(stats.limited_steps, 1);
    assert_eq!(stats.max_adaptive_tokens, 32);
    assert_eq!(stats.max_limited_tokens, 7);
}

#[cfg(test)]
mod measured {
    use super::*;

    fn eligible_for(prompt_tokens: u32) -> PrefillRequest {
        let profile = PrefillReview {
            objective: crate::planning::PrefillObjective::Completion,
            recommendation: PrefillRecommendation::Candidate,
            pairs: 60,
            measured_on_cpu: false,
            generation_context: None,
            delivery: None,
            residency_generation: 0,
            power_saving: None,
            prompt_tokens,
            retained_tokens: 2048,
            output_cap: Some(4),
            max_step_us: 20_000,
        };
        PrefillRequest::Calibrated(profile, Duration::from_millis(20))
    }

    #[test]
    fn a_lost_spare_declines_the_measured_batch_before_the_first_step() {
        use crate::planning::{ControllerClock, GenerationContext, NativePhase, NativeRecorder};
        use std::{sync::Arc, time::Instant};

        let PrefillRequest::Calibrated(mut review, budget) = eligible_for(80) else {
            unreachable!()
        };
        review.retained_tokens = 0;
        review.generation_context = Some(GenerationContext::Reused);
        let request = PrefillRequest::Calibrated(review, budget);
        let host = HostState::default().schedule();
        let mut dispatch =
            host.for_generation(true, true, true, Some(crate::planning::Delivery::Stream));
        dispatch.expected_context = review.generation_context;
        for phase in [
            Some(NativePhase::ContextReuse),
            Some(NativePhase::ContextCreate),
            None,
        ] {
            let clock = Arc::new(ControllerClock::default());
            clock.schedule.set(dispatch).unwrap();
            clock.prefill_policy.set(request).unwrap();
            let mut slot = clock.clone().acquire().unwrap();
            if let Some(phase) = phase {
                let _scope = clock.native.get_or_init(Default::default).enter();
                NativeRecorder::observe(phase, 10, None);
            }
            let first = slot.prefill_schedule(host, true, || Some((0, 80)));
            if phase == Some(NativePhase::ContextReuse) {
                assert_eq!(first.prefill_policy, PrefillPolicy::FirstText);
                assert_eq!(first.prefill_fallback, None);
            } else {
                assert_eq!(first.prefill_policy, PrefillPolicy::Responsive);
                assert_eq!(first.prefill_fallback, Some(PrefillFallback::Incompatible));
                slot.step(Instant::now(), first, Some(16), 0);
                let next = slot.prefill_schedule(host, true, || Some((16, 64)));
                assert_eq!(next.prefill_fallback, first.prefill_fallback);
            }
        }
    }

    #[test]
    fn match_both_depth_and_remaining_tokens_at_every_boundary() {
        let plan = HostState::default().schedule();
        let preview = plan.for_request(eligible_for(2155), Priority::Foreground, true, Some(4));
        assert_eq!(preview.prefill_policy, PrefillPolicy::FirstText);
        let request = preview.prefill_request();
        let mut stats = PrefillStats::default();
        let first = stats.at_boundary(plan, request, true, || Some((2048, 107)));
        assert!(first.measuring());
        assert_eq!(first.prefill_review, preview.prefill_review);
        stats.observe(first, 20_000, Some(64));
        for window in [(2111, 44), (2112, 42), (2048, 107)] {
            let next = stats.at_boundary(plan, request, true, || Some(window));
            assert_eq!(next.prefill_policy, PrefillPolicy::Responsive);
            assert_eq!(next.prefill_fallback, Some(PrefillFallback::PromptShape));
        }
        let next = stats.at_boundary(plan, request, true, || Some((2112, 43)));
        assert_eq!(next.prefill_policy, PrefillPolicy::FirstText);
        stats.observe(next, 17_000, Some(43));
        assert_eq!((stats.measured_steps, stats.measured_tokens), (2, 107));
        assert_eq!(stats.fallback, None);
    }

    #[test]
    fn calibrated_warm_split_rechecks_elapsed_time_before_the_tail() {
        let plan = HostState::default().schedule();
        let request = eligible_for(2090);
        let mut stats = PrefillStats::default();
        let first = stats.at_boundary(plan, request, true, || Some((2048, 42)));
        assert_eq!(first.first_text_batch, 32);
        let mut slow = stats;
        slow.observe(first, 20_001, Some(32));
        let veto = slow.at_boundary(plan, request, true, || Some((2080, 10)));
        assert_eq!(veto.prefill_fallback, Some(PrefillFallback::StepBudget));
        assert_eq!(veto.prefill_policy, PrefillPolicy::Responsive);
        stats.observe(first, 20_000, Some(32));
        let tail = stats.at_boundary(plan, request, true, || Some((2080, 10)));
        assert_eq!(tail.prefill_policy, PrefillPolicy::FirstText);
        stats.observe(tail, 12_000, Some(10));
        assert_eq!(stats.measured_tokens, 42);
        assert_eq!(stats.batch_tokens(), [32, 10]);
    }

    #[test]
    fn cpu_evidence_tracks_placement_and_does_not_use_the_metal_split() {
        let metal = HostState::default().schedule();
        let mut cpu = metal;
        cpu.cpu_prefill = true;
        let mut request = eligible_for(2090);
        let PrefillRequest::Calibrated(ref mut review, _) = request else {
            unreachable!()
        };
        review.measured_on_cpu = true;
        let mut stats = PrefillStats::default();
        let next = |plan, quiet| stats.at_boundary(plan, request, quiet, || Some((2048, 42)));
        assert_eq!(
            next(metal, true).prefill_fallback,
            Some(PrefillFallback::Incompatible)
        );
        assert_eq!(
            next(cpu, false).prefill_fallback,
            Some(PrefillFallback::Contention)
        );
        let accepted = next(cpu, true);
        assert_eq!(accepted.prefill_policy, PrefillPolicy::FirstText);
        assert_eq!(accepted.first_text_batch, FIRST_TEXT_BATCH);
        stats.observe(accepted, 18_000, Some(42));
        assert!(stats.measured_on_cpu);
        assert_eq!(stats.batch_tokens(), [42]);
    }

    #[test]
    fn cpu_trial_reverts_to_responsive_on_a_placement_change() {
        let metal = HostState::default().schedule();
        let mut cpu = metal;
        cpu.cpu_prefill = true;
        let trial = PrefillRequest::Trial(PrefillPolicy::FirstText);
        let mut stats = PrefillStats::default();
        let first = stats.at_boundary(cpu, trial, true, || Some((0, 96)));
        stats.observe(first, 18_000, Some(64));
        let second = stats.at_boundary(metal, trial, true, || Some((64, 32)));
        assert_eq!(second.prefill_fallback, Some(PrefillFallback::Incompatible));
        assert_eq!(second.prefill_policy, PrefillPolicy::Responsive);
    }

    #[test]
    fn live_veto_cannot_restart_measured_sizing() {
        use PrefillFallback::*;
        let normal = HostState::default().schedule();
        let request = eligible_for(2155);
        let hot = HostState {
            thermal: Some(Thermal::Fair),
            ..Default::default()
        }
        .schedule();
        let power = HostState {
            power_saving: Some(false),
            ..Default::default()
        }
        .schedule();
        let stats = PrefillStats::default();
        let first = stats.at_boundary(normal, request, true, || Some((2048, 107)));
        let mut over = stats;
        over.observe(first, 20_001, Some(64));
        for (mut stats, veto, reason) in [
            (
                stats,
                stats.at_boundary(normal, request, false, || panic!()),
                Contention,
            ),
            (
                stats,
                stats.at_boundary(hot, request, true, || panic!()),
                Host,
            ),
            (
                stats,
                stats.at_boundary(power, request, true, || panic!()),
                Host,
            ),
            (
                stats,
                stats.at_boundary(normal, request, true, || None),
                Unsupported,
            ),
            (
                over,
                over.at_boundary(normal, request, true, || Some((2112, 43))),
                StepBudget,
            ),
        ] {
            assert_eq!(veto.prefill_fallback, Some(reason));
            assert_eq!(veto.prefill_policy, PrefillPolicy::Responsive);
            assert!(!veto.measuring());
            stats.observe(veto, 5_000, Some(8));
            let next = stats.at_boundary(normal, request, true, || panic!());
            assert_eq!(next.prefill_fallback, Some(reason));
            assert_eq!(next.prefill_policy, PrefillPolicy::Responsive);
        }
        let denied = normal.for_request(request, Priority::Foreground, true, Some(5));
        assert_eq!(denied.prefill_fallback, Some(Incompatible));
        assert_eq!(denied.prefill_request(), PrefillRequest::default());
    }

    #[test]
    fn measured_warm_append_checks_the_tail_and_yields_between_batches() {
        let plan = HostState::default().schedule();
        let request = PrefillRequest::Trial(PrefillPolicy::FirstText);
        let mut stats = PrefillStats::default();
        for (retained, remaining, expected) in [
            (0, 42, 64),
            (2048, 32, 64),
            (2048, 33, 32),
            (2048, 42, 32),
            (2043, 47, 32),
            (2048, 48, 32),
            (2048, 49, 64),
        ] {
            let step = stats.at_boundary(plan, request, true, || Some((retained, remaining)));
            assert_eq!(step.first_text_batch, expected);
        }
        let fixed = PrefillRequest::Fixed(PrefillPolicy::FirstText);
        assert_eq!(
            stats
                .at_boundary(plan, fixed, true, || unreachable!())
                .first_text_batch,
            64
        );
        let first = stats.at_boundary(plan, request, true, || Some((2048, 42)));
        stats.observe(first, 10_000, Some(32));
        let tail = stats.at_boundary(plan, request, true, || Some((2080, 10)));
        assert_eq!(tail.prefill_policy, PrefillPolicy::FirstText);
        let busy = stats.at_boundary(plan, request, false, || unreachable!());
        assert_eq!(busy.prefill_fallback, Some(PrefillFallback::Contention));
        assert_eq!(busy.prefill_policy, PrefillPolicy::Responsive);
    }
}

#[test]
fn upcoming_pause_only_limits_the_final_background_step() {
    let now = std::time::Instant::now();
    let next = now + Duration::from_millis(8);
    let mut plan = HostState::default().schedule();
    assert_eq!(plan.for_background_step(None), plan);
    plan.next_deferral = Some(next);
    plan.background_window_us = Some(PREFILL_TARGET_US + 1);
    assert_eq!(plan.for_background_step(None), plan);
    assert!(plan.for_controller(Some(next)).background_allowed);
    plan.background_window_us = Some(8_000);
    assert!(plan.for_controller(None).background_allowed);
    assert!(plan.for_controller(Some(now)).background_allowed);
    assert!(!plan.for_controller(Some(next)).background_allowed);
    let merged = next + Duration::from_millis(1);
    assert!(!plan.for_controller(Some(merged)).background_allowed);
    let size = |sample| {
        plan.for_background_step(sample)
            .adaptive_prefill_limit
            .unwrap()
            .get()
    };
    assert_eq!(size(None), PROBE_TOKENS);
    assert_eq!(size(Some((8, 16_000))), 4);
    assert_eq!(size(Some((8, 160_000))), 1);
    assert_eq!(size(Some((8, 1))), 16);
    let short = plan.for_prefill(PrefillPolicy::Interruptible, Priority::Background);
    assert_eq!(
        short
            .for_background_step(Some((8, 100)))
            .adaptive_prefill_limit
            .unwrap()
            .get(),
        4
    );
    assert!(!plan.background_deferred);
    assert!(plan.adaptive_prefill_limit.is_none());
}

#[test]
fn recurring_single_token_misses_yield_to_the_host_but_keep_making_progress() {
    let start = Instant::now();
    let at = |ms, us| {
        let mut p = HostState::default().schedule();
        p.next_deferral = Some(start + Duration::from_millis(ms));
        p.background_window_us = Some(us);
        p
    };
    let mut windows = PrefillWindows::default();
    windows.observe(&at(0, 8000), 1, 12000);
    assert!(!windows.should_wait(&at(16, 8000)));
    windows.observe(&at(16, 8000), 1, 10000);
    assert!(windows.should_wait(&at(32, 8000)));
    assert!(!windows.should_wait(&at(32, 10000)));
    assert!(!windows.should_wait(&HostState::default().schedule()));
    assert!(windows.should_wait(&at(79, 8000)));
    assert!(!windows.should_wait(&at(80, 8000)));
    let probe = windows.plan(at(80, 8000));
    assert_eq!(probe.adaptive_prefill_limit.unwrap().get(), PROBE_TOKENS);
    let bounded =
        windows.plan(at(80, 8000).for_prefill(PrefillPolicy::Interruptible, Priority::Background));
    assert_eq!(bounded.adaptive_prefill_limit.unwrap().get(), 4);
    let mut stats = PrefillStats::default();
    stats.observe(probe, 21000, Some(8));
    assert_eq!(stats.spaced_steps, 1);
    windows.observe(&probe, 8, 21000);
    assert!(windows.should_wait(&at(96, 8000)));
    let wider = windows.plan(at(112, 12000));
    assert_eq!(wider.adaptive_prefill_limit.unwrap().get(), 1);
    windows.observe(&wider, 1, 6000);
    assert!(!windows.should_wait(&at(128, 8000)));
}

#[test]
fn one_fast_step_breaks_the_miss_streak_and_repeated_probes_expire() {
    let mut plan = HostState::default().schedule();
    plan.background_window_us = Some(8000);
    let mut windows = PrefillWindows::default();
    let start = Instant::now();
    for (i, elapsed) in [10000, 7500, 11000, 12000].into_iter().enumerate() {
        plan.next_deferral = Some(start + Duration::from_millis(i as u64 * 16));
        assert!(!windows.should_wait(&plan));
        windows.observe(&plan, 1, elapsed);
    }
    for i in 1..=8 {
        plan.next_deferral = Some(start + Duration::from_millis(48 + i * 64));
        assert!(!windows.should_wait(&plan));
        let probe = windows.plan(plan);
        assert!(probe.spaced_prefill);
        windows.observe(&probe, 8, 18000);
    }
    plan.next_deferral = Some(start + Duration::from_millis(580));
    assert!(!windows.should_wait(&plan));
    assert!(!windows.plan(plan).spaced_prefill);
}
