//! Local shadow comparisons. The host supplies qualified outcomes and owns persistence.
mod evidence;
mod input_size;
pub use input_size::InputSizeEstimate;
mod retained;
use super::{Costs, Delivery, ExecutionReport, Outcome, SchedulePlan};
use crate::{Error, Result};
pub use evidence::{CalibrationEvidence, CalibrationWindow, CostChange, WindowCosts};
#[cfg(feature = "backend-llamacpp")]
pub use retained::RetainedForecast;
#[cfg(feature = "backend-llamacpp")]
pub(crate) use retained::RetainedWatch;
pub use retained::{RetainedBoundary, RetainedInput};
use serde::{Deserialize, Serialize};
use std::{collections::VecDeque, num::NonZeroU32, time::Duration};

pub(super) const WINDOW: usize = 30;
pub(super) const HISTORY: usize = 2 * WINDOW;
const MAX_PROFILES: usize = 256;

/// Host-defined fingerprints avoid saving prompts, filesystem paths or device IDs.
/// Environment covers device, driver, runtime, backend and native revision.
/// Workload covers task, template and sampling. Variant covers artifact digests,
/// quantization, draft pair, placement and KV layout.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CalibrationKey {
    pub environment: [u8; 32],
    pub workload: [u8; 32],
    pub variant: [u8; 32],
    pub context_tokens: u32,
    pub output_tokens: u32,
    pub warm: bool,
    pub power_saving: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CalibrationVariant {
    pub digest: [u8; 32],
    pub context_tokens: u32,
}

/// Native context allocation expected or observed for a one-shot generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum GenerationContext {
    Created,
    Reused,
    /// Missing or inconsistent evidence. Only failures and cancellations qualify.
    Unobserved,
}

impl super::ExecutionAnalysis {
    /// Classify a one-shot invocation independently of KV and weight residency.
    pub fn generation_context(&self) -> Option<GenerationContext> {
        GenerationContext::observed(self.schedule.as_ref()?, &self.native)
    }
}

impl GenerationContext {
    pub(super) fn observed(
        schedule: &super::SchedulePlan,
        native: &super::NativeTimings,
    ) -> Option<Self> {
        use super::{ContextPolicy, NativePhase};
        if !schedule.one_shot {
            return None;
        }
        let calls = |phase| native.get(&phase).map(|timing| timing.calls);
        Some(
            match (
                calls(NativePhase::ContextCreate),
                calls(NativePhase::ContextReuse),
            ) {
                (Some(1), None) => GenerationContext::Created,
                (None, Some(1)) if schedule.context_policy == Some(ContextPolicy::TryReuse) => {
                    GenerationContext::Reused
                }
                _ => GenerationContext::Unobserved,
            },
        )
    }
}

impl super::PrefillPolicy {
    fn tag(self) -> u8 {
        match self {
            Self::Responsive => 1,
            Self::FirstText => 2,
            Self::Interruptible => 3,
            Self::GraphCheckpoints => 4,
            Self::Throughput => 5,
        }
    }
}

/// Why a one-shot request has no applicable forecast. The request can still run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub enum ForecastMiss {
    /// A whole-reply forecast needs a positive explicit token limit.
    OutputLimit,
    NoContextPlan,
    CheckedJson,
    PromptLookup,
    MeasuredPrefill,
    ResidencyMismatch,
    ContextMismatch,
    VariantMismatch,
    PowerMismatch,
    InsufficientEvidence {
        successes: usize,
        required: usize,
    },
}

/// A one-shot preview. It holds no model, prompt or runtime handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GenerationPlan {
    schedule: SchedulePlan,
    max_tokens: Option<usize>,
    input_bucket: Option<NonZeroU32>,
}

impl GenerationPlan {
    pub(crate) fn new(
        schedule: SchedulePlan,
        max_tokens: Option<usize>,
        input_bucket: Option<NonZeroU32>,
    ) -> Self {
        Self {
            schedule,
            max_tokens,
            input_bucket,
        }
    }

    /// The scheduling decision at preview time.
    pub fn schedule(&self) -> &SchedulePlan {
        &self.schedule
    }

    /// Forecast a whole reply using only this snapshot and the supplied table.
    /// Supply the original trial key before any profile derivation.
    pub fn forecast(&self, table: &Calibration, base: CalibrationKey) -> GenerationForecast {
        self.schedule
            .explain_reply_forecast(table, base, self.max_tokens, self.input_bucket)
    }
}

/// Frozen decision from a schedule and the caller's calibration table.
/// No artifact, device or workload fingerprints are included.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct GenerationForecast {
    pub version: u8,
    /// False means the host is responsible for matching the loaded variant.
    pub verified_load: bool,
    pub expected_context: Option<GenerationContext>,
    /// Requested output limit for a whole-reply forecast.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
    pub outcome: std::result::Result<ReplyForecast, ForecastMiss>,
    /// Additional whole-reply estimate from trials with input sizes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size_estimate: Option<InputSizeEstimate>,
}

impl GenerationForecast {
    /// Prefer a size estimate validated in both windows, otherwise use the
    /// observed median. A forecast miss has no completion estimate.
    pub fn estimated_completion(&self) -> Option<Duration> {
        let median = self.outcome.ok()?.completion_p50;
        Some(
            self.size_estimate
                .filter(|e| e.applied)
                .map_or(median, |e| e.completion),
        )
    }
}

impl std::fmt::Display for GenerationForecast {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let source = if self.verified_load {
            "verified load"
        } else {
            "host supplied"
        };
        writeln!(f, "Variant  {source}")?;
        if let Some(context) = self.expected_context {
            writeln!(f, "Expected context  {context:?}")?;
        }
        if let Some(cap) = self.max_tokens {
            writeln!(f, "Max tokens  {cap}")?;
        }
        if let Some(e) = self.size_estimate {
            writeln!(
                f,
                "Input size estimate  {:?} ({} samples, applied {})",
                e.completion, e.samples, e.applied
            )?;
            writeln!(
                f,
                "Median error (bps)  baseline {:?}, local {:?}",
                e.baseline_error_bps, e.local_error_bps
            )?;
            match e.forward_error_bps {
                Some(bps) => writeln!(f, "Forward error  {bps} bps")?,
                None => writeln!(f, "Forward error  insufficient coverage")?,
            }
        }
        match self.outcome {
            Ok(cost) => write!(
                f,
                "First visible p95  {:?}\nCompletion p95  {:?}\nSuccessful trials  {}",
                cost.first_visible_p95, cost.completion_p95, cost.successes
            ),
            Err(reason) => write!(f, "Forecast unavailable  {reason:?}"),
        }
    }
}

impl super::SchedulePlan {
    pub(crate) fn check_calibration(
        &self,
        base: &CalibrationKey,
    ) -> std::result::Result<(), ForecastMiss> {
        if let Some(variant) = self.calibration_variant {
            if variant.context_tokens != base.context_tokens {
                return Err(ForecastMiss::ContextMismatch);
            }
            if variant.digest != base.variant {
                return Err(ForecastMiss::VariantMismatch);
            }
        }
        if self
            .host
            .power_saving
            .is_some_and(|saving| saving != base.power_saving)
        {
            return Err(ForecastMiss::PowerMismatch);
        }
        Ok(())
    }

    pub(crate) fn prefill_key(&self, mut base: CalibrationKey) -> CalibrationKey {
        use sha2::{Digest, Sha256};
        if self.prefill_policy != self.runtime_prefill {
            base.workload = Sha256::new()
                .chain_update(b"gen2.prefill.override.v1")
                .chain_update([self.prefill_policy.tag()])
                .chain_update(base.workload)
                .finalize()
                .into();
        }
        base
    }

    /// Forecast using only the expected one-shot allocation profile. Supply
    /// the exact original calibration key (before [`CalibrationKey::for_generation`]),
    /// including workload, token counts, weight residency and power mode.
    /// Verified loads reject a different model variant or context size.
    /// This advisory snapshot reserves nothing and may race with dispatch.
    pub fn generation_forecast(
        &self,
        table: &Calibration,
        base: CalibrationKey,
    ) -> Option<ReplyForecast> {
        self.explain_generation_forecast(table, base).outcome.ok()
    }

    /// Explain the same estimate as [Self::generation_forecast] without updating
    /// the table, loading a model or starting inference.
    pub fn explain_generation_forecast(
        &self,
        table: &Calibration,
        base: CalibrationKey,
    ) -> GenerationForecast {
        self.explain_profile(table, None, self.generation_key(base))
    }

    pub(crate) fn explain_reply_forecast(
        &self,
        table: &Calibration,
        base: CalibrationKey,
        max_tokens: Option<usize>,
        input_bucket: Option<NonZeroU32>,
    ) -> GenerationForecast {
        let key = match max_tokens {
            Some(cap) if cap > 0 => self.generation_key(base).map(|key| key.for_reply(cap)),
            _ => Err(ForecastMiss::OutputLimit),
        };
        let mut forecast = self.explain_profile(table, max_tokens, key);
        if forecast.outcome.is_ok()
            && let (Ok(key), Some(bucket)) = (key, input_bucket)
        {
            forecast.size_estimate = table.input_size_estimate(key, bucket);
        }
        forecast
    }

    fn explain_profile(
        &self,
        table: &Calibration,
        max_tokens: Option<usize>,
        key: std::result::Result<CalibrationKey, ForecastMiss>,
    ) -> GenerationForecast {
        GenerationForecast {
            version: 1,
            verified_load: self.calibration_variant.is_some(),
            expected_context: self.expected_context,
            max_tokens,
            size_estimate: None,
            outcome: key.and_then(|key| {
                let samples = table.samples(key).unwrap_or_default();
                samples
                    .forecast()
                    .ok_or(ForecastMiss::InsufficientEvidence {
                        successes: samples.rows.len(),
                        required: WINDOW,
                    })
            }),
        }
    }

    fn generation_key(
        &self,
        base: CalibrationKey,
    ) -> std::result::Result<CalibrationKey, ForecastMiss> {
        if self.checked_json {
            return Err(ForecastMiss::CheckedJson);
        }
        #[cfg(feature = "llama-prompt-lookup")]
        if self.prompt_lookup.is_some() {
            return Err(ForecastMiss::PromptLookup);
        }
        if self.uses_prefill_calibration() {
            return Err(ForecastMiss::MeasuredPrefill);
        }
        let context = self
            .expected_context
            .filter(|c| *c != GenerationContext::Unobserved)
            .ok_or(ForecastMiss::NoContextPlan)?;
        if context == GenerationContext::Reused && !base.warm {
            return Err(ForecastMiss::ResidencyMismatch);
        }
        self.check_calibration(&base)?;
        Ok(self
            .prefill_key(base)
            .for_generation_delivery(context, self.delivery.ok_or(ForecastMiss::NoContextPlan)?))
    }
}

impl CalibrationKey {
    /// Profile for a complete text reply at this output limit, with no token-rate model.
    pub fn for_reply(mut self, max_tokens: usize) -> Self {
        use sha2::{Digest, Sha256};
        self.workload = Sha256::new()
            .chain_update(b"gen2.reply.v1")
            .chain_update((max_tokens as u64).to_le_bytes())
            .chain_update(self.workload)
            .finalize()
            .into();
        self
    }

    /// Derive the streaming one-shot workload from the original planning key.
    pub fn for_generation(self, context: GenerationContext) -> Self {
        self.for_generation_delivery(context, Delivery::Stream)
    }

    /// Separate one-shot samples even when both delivery modes use identical
    /// prefill settings. Older profiles lack a reliable delivery label.
    pub fn for_generation_delivery(
        mut self,
        context: GenerationContext,
        delivery: Delivery,
    ) -> Self {
        use sha2::{Digest, Sha256};
        let tag = match context {
            GenerationContext::Created => 1,
            GenerationContext::Reused => 2,
            GenerationContext::Unobserved => 0,
        };
        self.workload = Sha256::new()
            .chain_update(b"gen2.generation.v2")
            .chain_update([
                tag,
                match delivery {
                    Delivery::Stream => 1,
                    Delivery::Complete => 2,
                },
            ])
            .chain_update(self.workload)
            .finalize()
            .into();
        self
    }
}

/// Disjoint intervals. Setup includes load or restore. The visible interval starts
/// after both setup and queueing. Only count token intervals after first delivery.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CostSample {
    pub setup_us: u64,
    pub queue_us: u64,
    pub first_visible_us: u64,
    pub remaining_decode_us: u64,
    pub decode_intervals: u32,
    pub validation_us: u64,
    /// Caller-defined legacy peak. Use `Calibration::record_with_memory`
    /// for observations that can disqualify a promotion.
    pub peak_bytes: u64,
    pub energy_microjoules: Option<u64>,
}

impl CostSample {
    fn visible(&self) -> Option<u64> {
        self.setup_us
            .checked_add(self.queue_us)?
            .checked_add(self.first_visible_us)
    }
    fn duration(&self) -> Option<u64> {
        self.visible()?.checked_add(self.after_first()?)
    }

    fn after_first(&self) -> Option<u64> {
        self.remaining_decode_us.checked_add(self.validation_us)
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Measurement {
    Success(CostSample),
    Failed,
    Cancelled,
}

impl Measurement {
    /// For strict JSON with one token per text delivery. Supply task acceptance
    /// separately from structural validity. Setup excludes schema preparation
    /// and any work already timed in the turn.
    #[cfg(feature = "validation")]
    pub fn validated_json(
        analysis: &super::ExecutionAnalysis,
        accepted: bool,
        setup_us: u64,
        peak_bytes: u64,
        energy_microjoules: Option<u64>,
    ) -> Option<Self> {
        use super::{ValidationKind, ValidationOutcome};
        let validation = analysis.validation?;
        if validation.kind != ValidationKind::Json {
            return None;
        }
        match analysis.report.outcome {
            Outcome::Cancelled | Outcome::Dropped => return Some(Self::Cancelled),
            Outcome::Stop => {}
            _ => return Some(Self::Failed),
        }
        match validation.outcome {
            ValidationOutcome::Pending | ValidationOutcome::Skipped => return None,
            ValidationOutcome::Rejected(_) => return Some(Self::Failed),
            ValidationOutcome::Accepted if !accepted => return Some(Self::Failed),
            ValidationOutcome::Accepted => {}
        }
        let mut sample = Self::visible_text(
            &analysis.report,
            accepted,
            setup_us.checked_add(validation.prepare_us)?,
            peak_bytes,
            energy_microjoules,
        )?;
        if let Self::Success(cost) = &mut sample {
            cost.validation_us = validation.check_us?;
            cost.duration()?;
        }
        Some(sample)
    }

    /// Only for ordinary visible text with one token per delivery. Supplying
    /// task success is required even when the backend reports a normal stop.
    pub fn visible_text(
        report: &ExecutionReport,
        accepted: bool,
        setup_us: u64,
        peak_bytes: u64,
        energy_microjoules: Option<u64>,
    ) -> Option<Self> {
        if let Some(outcome) = Self::unsuccessful(report, accepted) {
            return Some(outcome);
        }
        if report.first_reasoning_us.is_some()
            || report.first_tool_call_us.is_some()
            || report.text_events != u64::from(report.completion_tokens?)
        {
            return None;
        }
        Self::text_timing(
            report,
            report.completion_tokens?.checked_sub(1)?,
            setup_us,
            peak_bytes,
            energy_microjoules,
        )
    }

    pub(crate) fn whole_reply(
        report: &ExecutionReport,
        accepted: bool,
        setup_us: u64,
        energy_microjoules: Option<u64>,
    ) -> Option<Self> {
        if let Some(outcome) = Self::unsuccessful(report, accepted) {
            return Some(outcome);
        }
        if report.text_events == 0
            || report.first_tool_call_us.is_some()
            || report.completion_tokens? == 0
        {
            return None;
        }
        Self::text_timing(report, 0, setup_us, 0, energy_microjoules)
    }

    fn unsuccessful(report: &ExecutionReport, accepted: bool) -> Option<Self> {
        if matches!(report.outcome, Outcome::Cancelled | Outcome::Dropped) {
            return Some(Self::Cancelled);
        }
        if !accepted || !matches!(report.outcome, Outcome::Stop | Outcome::Length) {
            return Some(Self::Failed);
        }
        None
    }

    fn text_timing(
        report: &ExecutionReport,
        decode_intervals: u32,
        setup_us: u64,
        peak_bytes: u64,
        energy_microjoules: Option<u64>,
    ) -> Option<Self> {
        let queue_us = report.queue_delay_us?;
        let first = report.first_visible_us?;
        Some(Self::Success(CostSample {
            setup_us,
            queue_us,
            first_visible_us: first.checked_sub(queue_us)?,
            remaining_decode_us: report.elapsed_us.checked_sub(first)?,
            decode_intervals,
            validation_us: 0,
            peak_bytes,
            energy_microjoules,
        }))
    }
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub struct Estimate {
    pub costs: Costs,
    pub validation: Duration,
    pub p95_us: u64,
    pub peak_bytes: u64,
    pub successes: usize,
    pub failures: usize,
    pub cancellations: usize,
}

impl Estimate {
    /// Linear forecast including one terminal validation. At one token this
    /// omits any work between first text and stream completion. For the same
    /// workload use [`Calibration::reply_forecast`] to include that interval.
    pub fn expected_duration(&self, tokens: u32) -> Option<Duration> {
        self.costs.completion(tokens, self.validation)
    }
}

/// Observed wall times for the same workload and output bucket. Each
/// percentile includes queueing. [Calibration::reply_forecast] also includes
/// setup. Completion includes terminal delivery and validation.
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[non_exhaustive]
pub struct ReplyForecast {
    pub first_visible_p50: Duration,
    pub first_visible_p95: Duration,
    /// Median elapsed time from first visible text through delivery and validation.
    pub after_first_p50: Duration,
    /// Measured on each reply before ranking, including one-token replies.
    pub after_first_p95: Duration,
    pub completion_p50: Duration,
    pub completion_p95: Duration,
    pub successes: usize,
    pub failures: usize,
    pub cancellations: usize,
}

/// Successful replies at or below each deadline. The first two counts
/// include replies that met both deadlines.
#[derive(Clone, Copy, Debug, Default, Serialize, PartialEq, Eq)]
#[non_exhaustive]
pub struct DeadlineHits {
    pub first_visible: usize,
    pub completion: usize,
    pub both: usize,
}

impl DeadlineHits {
    fn count(
        &mut self,
        cost: &CostSample,
        first_visible_target: Duration,
        completion_target: Duration,
    ) -> Option<()> {
        let first = Duration::from_micros(cost.visible()?) <= first_visible_target;
        let complete = Duration::from_micros(cost.duration()?) <= completion_target;
        self.first_visible += usize::from(first);
        self.completion += usize::from(complete);
        self.both += usize::from(first && complete);
        Some(())
    }
}

/// Same-turn deadline hits including setup for 30 successful replies per side.
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[non_exhaustive]
pub struct ReplyDeadlineWindow {
    pub control: DeadlineHits,
    pub challenger: DeadlineHits,
}

/// Observed deadline counts on one profile. Both clocks include queueing.
/// Failures and cancellations contribute no hits.
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[non_exhaustive]
pub struct DeadlineReport {
    pub first_visible_target: Duration,
    pub completion_target: Duration,
    pub with_setup: DeadlineHits,
    pub from_dispatch: DeadlineHits,
    /// Replies where the time after first text, including validation,
    /// already exceeded the whole completion target.
    pub after_first_over_budget: usize,
    pub successes: usize,
    pub failures: usize,
    pub cancellations: usize,
}

#[derive(Default)]
struct Samples {
    rows: Vec<CostSample>,
    failures: usize,
    cancellations: usize,
}

impl Samples {
    fn forecast(&self) -> Option<ReplyForecast> {
        if self.rows.len() < WINDOW {
            return None;
        }
        let mut scratch = [0; HISTORY];
        let mut timings = |project: fn(&CostSample) -> Option<u64>| {
            let values = &mut scratch[..self.rows.len()];
            for (value, sample) in values.iter_mut().zip(&self.rows) {
                *value = project(sample).unwrap();
            }
            values.sort_unstable();
            [50, 95].map(|p| Duration::from_micros(ranked(values, p)))
        };
        let [first_visible_p50, first_visible_p95] = timings(CostSample::visible);
        let [after_first_p50, after_first_p95] = timings(CostSample::after_first);
        let [completion_p50, completion_p95] = timings(CostSample::duration);
        Some(ReplyForecast {
            first_visible_p50,
            first_visible_p95,
            after_first_p50,
            after_first_p95,
            completion_p50,
            completion_p95,
            successes: self.rows.len(),
            failures: self.failures,
            cancellations: self.cancellations,
        })
    }

    fn visible(&self, p: usize) -> Duration {
        Duration::from_micros(percentile(&self.rows, |s| s.visible().unwrap(), p))
    }

    fn completion_us(&self, p: usize) -> u64 {
        percentile(&self.rows, |s| s.duration().unwrap(), p)
    }
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[non_exhaustive]
pub enum Recommendation {
    Incompatible,
    InsufficientEvidence,
    Unreliable,
    UnmeasuredEnergy,
    KeepControl,
    /// Each populated side crossed a current limit in a matched trial.
    MemoryLimit {
        control: Option<MemoryPeaks>,
        challenger: Option<MemoryPeaks>,
        managed_limit_mb: u64,
        process_limit_mb: u64,
    },
    Candidate,
    /// Qualified cold-KV replies pooled across both comparison windows.
    RankByReply {
        max_tokens: usize,
        samples_per_variant: usize,
        control: WindowCosts,
        challenger: WindowCosts,
    },
    /// Qualified paired costs. Rank by p95 lateness first, then use the
    /// ordinary quality and completion or energy criteria to break ties.
    RankByFirstVisible {
        target: Duration,
        control_p95: Duration,
        challenger_p95: Duration,
    },
}

/// Absolute high-water marks for the entire runtime ledger and host process
/// during one successful task. Neither is an incremental model charge.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryPeaks {
    pub managed_bytes: Option<u64>,
    pub process_bytes: Option<u64>,
}

impl MemoryPeaks {
    /// Sample the runtime ledger and live process RSS (working set on Windows).
    /// Start with a fresh accumulator per trial. No background polling occurs,
    /// so transient spikes between samples can be missed. A missing live
    /// process probe leaves that maximum unchanged. Ledger components are
    /// read separately and can change during a concurrent sample.
    pub fn sample(&mut self, runtime: &crate::Runtime) -> Result<()> {
        let managed_bytes = runtime
            .admission_ledger()?
            .total_mb
            .and_then(|mb| mb.checked_mul(1024 * 1024))
            .ok_or_else(|| Error::InvalidRequest("managed memory sample overflow".into()))?;
        self.include(Self {
            managed_bytes: Some(managed_bytes),
            process_bytes: crate::memory::runtime_memory::current_process_bytes(),
        });
        Ok(())
    }

    fn include(&mut self, other: Self) {
        self.managed_bytes = self.managed_bytes.max(other.managed_bytes);
        self.process_bytes = self.process_bytes.max(other.process_bytes);
    }

    pub(super) fn exceeds(self, limits: &super::LoadSnapshot) -> bool {
        const MIB: u64 = 1024 * 1024;
        self.managed_bytes
            .is_some_and(|n| n.div_ceil(MIB) > limits.quota_mb)
            || self
                .process_bytes
                .is_some_and(|n| n / MIB >= limits.process_limit_mb)
    }
}

// Preserve the version-one representation of observations without scoped peaks.
#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Record {
    Reply {
        reply: CostSample,
        peaks: MemoryPeaks,
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            deserialize_with = "input_size::deserialize_present_bucket"
        )]
        input_bucket: Option<NonZeroU32>,
    },
    Scoped {
        sample: CostSample,
        peaks: MemoryPeaks,
    },
    Plain(Measurement),
}

impl Record {
    fn measurement(self) -> Measurement {
        match self {
            Self::Scoped { sample, .. } | Self::Reply { reply: sample, .. } => {
                Measurement::Success(sample)
            }
            Self::Plain(m) => m,
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    key: CalibrationKey,
    observations: VecDeque<Record>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Archive<T> {
    version: u8,
    entries: T,
}

/// A bounded, host-owned table. Zero capacity disables collection.
/// It performs no hidden generations and never installs a recommendation.
pub struct Calibration {
    capacity: usize,
    entries: VecDeque<Profile>,
}

impl Calibration {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.min(MAX_PROFILES),
            entries: VecDeque::new(),
        }
    }

    pub(crate) fn enabled(&self) -> bool {
        self.capacity != 0
    }

    pub fn reset(&mut self) {
        self.entries.clear();
    }

    pub fn record(&mut self, key: CalibrationKey, sample: Measurement) -> Result<()> {
        self.push(key, Record::Plain(sample))
    }

    /// Record a qualified success with at least one measured memory peak.
    /// The host should use a matching workload and process baseline.
    pub fn record_with_memory(
        &mut self,
        key: CalibrationKey,
        sample: CostSample,
        peaks: MemoryPeaks,
    ) -> Result<()> {
        self.push(key, Record::Scoped { sample, peaks })
    }

    pub(crate) fn record_reply(
        &mut self,
        key: CalibrationKey,
        reply: CostSample,
        peaks: MemoryPeaks,
        input_bucket: Option<NonZeroU32>,
    ) -> Result<()> {
        self.push(
            key,
            Record::Reply {
                reply,
                peaks,
                input_bucket,
            },
        )
    }

    /// Independent maxima across the retained observations for this profile.
    pub fn memory_peaks(&self, key: CalibrationKey) -> Option<MemoryPeaks> {
        let mut high = MemoryPeaks::default();
        for record in self.observations(key)? {
            if let Record::Scoped { peaks, .. } | Record::Reply { peaks, .. } = record {
                high.include(*peaks);
            }
        }
        (high != MemoryPeaks::default()).then_some(high)
    }

    fn push(&mut self, key: CalibrationKey, record: Record) -> Result<()> {
        if !self.enabled() {
            return Ok(());
        }
        if key.context_tokens == 0
            || key.output_tokens == 0
            || matches!(record, Record::Reply { reply, .. } if reply.decode_intervals != 0)
            || matches!(record.measurement(),Measurement::Success(m) if m.duration().is_none_or(|v|v==0) || m.energy_microjoules==Some(0))
        {
            return Err(Error::InvalidRequest("invalid calibration sample".into()));
        }
        if let Record::Scoped { peaks, .. } = record
            && peaks == MemoryPeaks::default()
        {
            return Err(Error::InvalidRequest("missing memory peaks".into()));
        }
        let entries = &mut self.entries;
        let mut profile = if let Some(i) = entries.iter().position(|p| p.key == key) {
            entries.remove(i).expect("known profile")
        } else {
            if entries.len() == self.capacity {
                entries.pop_front();
            }
            Profile {
                key,
                observations: VecDeque::new(),
            }
        };
        if profile.observations.len() == HISTORY {
            profile.observations.pop_front();
        }
        profile.observations.push_back(record);
        entries.push_back(profile);
        Ok(())
    }

    fn observations(&self, key: CalibrationKey) -> Option<&VecDeque<Record>> {
        self.entries
            .iter()
            .find(|p| p.key == key)
            .map(|p| &p.observations)
    }

    /// Lower median of successful visible-text lengths in this profile.
    /// Requires at least 30 matched successes. Only use for profiles with
    /// one output token in the first delivery and one per subsequent interval.
    /// The profile's output bucket and the context reservation are unchanged.
    pub fn expected_visible_tokens(&self, key: CalibrationKey) -> Option<u32> {
        let mut lengths = Vec::new();
        for observation in self.observations(key)? {
            if matches!(observation, Record::Reply { .. }) {
                return None;
            }
            if let Measurement::Success(sample) = observation.measurement() {
                lengths.push(sample.decode_intervals.checked_add(1)?);
            }
        }
        if lengths.len() < WINDOW {
            return None;
        }
        lengths.sort_unstable();
        Some(lengths[(lengths.len() - 1) / 2])
    }

    fn samples(&self, key: CalibrationKey) -> Option<Samples> {
        let mut samples = Samples::default();
        for row in self.observations(key)? {
            match row.measurement() {
                Measurement::Success(s) => samples.rows.push(s),
                Measurement::Failed => samples.failures += 1,
                Measurement::Cancelled => samples.cancellations += 1,
            }
        }
        (!samples.rows.is_empty()).then_some(samples)
    }

    /// Forecast another turn from this profile without extrapolating to a
    /// different length. Requires 30 successes in the bounded history. Failures
    /// and cancellations are counted separately and never lower the timings.
    /// This observation alone does not qualify either side of a comparison.
    pub fn reply_forecast(&self, key: CalibrationKey) -> Option<ReplyForecast> {
        self.samples(key)?.forecast()
    }

    /// Predict the interval from dispatch on an already loaded model.
    /// Exclude each observation's setup time before computing percentiles.
    pub fn turn_forecast(&self, key: CalibrationKey) -> Option<ReplyForecast> {
        let mut samples = self.samples(key)?;
        for cost in &mut samples.rows {
            cost.setup_us = 0;
        }
        samples.forecast()
    }

    /// Count hits on the same replies used for [Self::reply_forecast] and
    /// [Self::turn_forecast]. Requires 30 successes. Check `both` when the
    /// application needs fast first text and a fast finished answer together.
    pub fn deadline_report(
        &self,
        key: CalibrationKey,
        first_visible_target: Duration,
        completion_target: Duration,
    ) -> Option<DeadlineReport> {
        let mut samples = self.samples(key)?;
        if samples.rows.len() < WINDOW {
            return None;
        }
        let mut with_setup = DeadlineHits::default();
        let mut from_dispatch = DeadlineHits::default();
        let mut after_first_over_budget = 0;
        for cost in &mut samples.rows {
            with_setup.count(cost, first_visible_target, completion_target)?;
            cost.setup_us = 0;
            from_dispatch.count(cost, first_visible_target, completion_target)?;
            let after = Duration::from_micros(cost.after_first()?);
            after_first_over_budget += usize::from(after > completion_target);
        }
        Some(DeadlineReport {
            first_visible_target,
            completion_target,
            with_setup,
            from_dispatch,
            after_first_over_budget,
            successes: samples.rows.len(),
            failures: samples.failures,
            cancellations: samples.cancellations,
        })
    }

    pub(super) fn reply_deadline_windows(
        &self,
        control: CalibrationKey,
        challenger: CalibrationKey,
        first_visible_target: Duration,
        completion_target: Duration,
    ) -> Option<[ReplyDeadlineWindow; 2]> {
        let count = |key| {
            let rows = self.observations(key)?;
            if rows.len() != HISTORY {
                return None;
            }
            let mut hits = [DeadlineHits::default(); 2];
            for (i, row) in rows.iter().enumerate() {
                let Record::Reply { reply, .. } = row else {
                    return None;
                };
                hits[i / WINDOW].count(reply, first_visible_target, completion_target)?;
            }
            Some(hits)
        };
        let control = count(control)?;
        let challenger = count(challenger)?;
        Some([0, 1].map(|i| ReplyDeadlineWindow {
            control: control[i],
            challenger: challenger[i],
        }))
    }

    pub(super) fn first_visible_p95(&self, key: CalibrationKey) -> Option<Duration> {
        Some(self.samples(key)?.visible(95))
    }

    pub(super) fn whole_reply_costs(&self, key: CalibrationKey) -> Option<Costs> {
        let samples = self.samples(key)?;
        Some(Costs {
            first_visible: samples.visible(50),
            per_token: Duration::ZERO,
            energy_microjoules: mean_energy(&samples.rows),
        })
    }

    /// Whole-reply observations cannot be extrapolated to different lengths.
    /// Use [`Self::reply_forecast`] for those profiles.
    pub fn estimate(&self, key: CalibrationKey) -> Option<Estimate> {
        if self
            .observations(key)?
            .iter()
            .any(|r| matches!(r, Record::Reply { .. }))
        {
            return None;
        }
        let profile = self.samples(key)?;
        let p95_us = profile.completion_us(95);
        let first_visible = profile.visible(50);
        let Samples {
            rows: samples,
            failures,
            cancellations,
        } = profile;
        let intervals: u128 = samples.iter().map(|s| u128::from(s.decode_intervals)).sum();
        let per_token = if intervals == 0 {
            if key.output_tokens > 1 {
                return None;
            }
            Duration::ZERO
        } else {
            let total: u128 = samples
                .iter()
                .filter(|s| s.decode_intervals > 0)
                .map(|s| u128::from(s.remaining_decode_us))
                .sum();
            Duration::from_micros(total.div_ceil(intervals) as u64)
        };
        Some(Estimate {
            costs: Costs {
                first_visible,
                per_token,
                energy_microjoules: mean_energy(&samples),
            },
            validation: Duration::from_micros(percentile(&samples, |s| s.validation_us, 50)),
            p95_us,
            peak_bytes: samples.iter().map(|s| s.peak_bytes).max()?,
            successes: samples.len(),
            failures,
            cancellations,
        })
    }

    /// A shadow recommendation on two held-out windows. The caller must
    /// independently check quality and availability before promoting a variant.
    pub fn compare(&self, control: CalibrationKey, candidate: CalibrationKey) -> Recommendation {
        self.matched_evidence(control, candidate)
            .map(|e| e.recommendation())
            .unwrap_or_else(|reason| reason)
    }

    pub(crate) fn matched_evidence(
        &self,
        control: CalibrationKey,
        candidate: CalibrationKey,
    ) -> std::result::Result<CalibrationEvidence, Recommendation> {
        if control.warm != candidate.warm {
            return Err(Recommendation::Incompatible);
        }
        self.placement_evidence(control, candidate)
    }

    fn reply_evidence(
        &self,
        control: CalibrationKey,
        challenger: CalibrationKey,
    ) -> std::result::Result<CalibrationEvidence, Recommendation> {
        for key in [control, challenger] {
            for row in self.observations(key).into_iter().flatten() {
                if !matches!(
                    row,
                    Record::Reply { .. }
                        | Record::Plain(Measurement::Failed | Measurement::Cancelled)
                ) {
                    return Err(Recommendation::Incompatible);
                }
            }
        }
        self.placement_evidence(control, challenger)
    }

    /// Compare distinct configurations at their respective load states. When
    /// one is resident, every successful cold trial must include its measured
    /// load cost. This only recommends a comparison. The request still checks
    /// the live state of each variant before applying it.
    pub fn compare_placement(
        &self,
        control: CalibrationKey,
        candidate: CalibrationKey,
    ) -> Recommendation {
        self.placement_evidence(control, candidate)
            .map(|e| e.recommendation())
            .unwrap_or_else(|reason| reason)
    }

    /// Inspect the two windows used by [Self::compare_placement]. Returns the
    /// reason the comparison was unavailable if either profile cannot qualify.
    pub fn placement_evidence(
        &self,
        control: CalibrationKey,
        candidate: CalibrationKey,
    ) -> std::result::Result<CalibrationEvidence, Recommendation> {
        use Recommendation::*;
        if control.variant == candidate.variant
            || (CalibrationKey {
                variant: candidate.variant,
                warm: candidate.warm,
                ..control
            }) != candidate
        {
            return Err(Incompatible);
        }
        let (Some(left), Some(right)) = (self.observations(control), self.observations(candidate))
        else {
            return Err(InsufficientEvidence);
        };
        if left.len() != HISTORY || right.len() != HISTORY {
            return Err(InsufficientEvidence);
        }
        let successes = |rows: &VecDeque<Record>| {
            rows.iter()
                .filter_map(|m| {
                    if let Measurement::Success(s) = m.measurement() {
                        Some(s)
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
        };
        let l = successes(left);
        let r = successes(right);
        if l.len() != HISTORY || r.len() != HISTORY {
            return Err(Unreliable);
        }
        if control.warm != candidate.warm {
            let cold = if control.warm { &r } else { &l };
            if cold.iter().any(|s| s.setup_us == 0) {
                return Err(InsufficientEvidence);
            }
        }
        Self::compare_samples(&l, &r)
    }

    pub(super) fn compare_samples(
        control: &[CostSample],
        candidate: &[CostSample],
    ) -> std::result::Result<CalibrationEvidence, Recommendation> {
        if control.len() != HISTORY || candidate.len() != HISTORY {
            return Err(Recommendation::InsufficientEvidence);
        }
        let (l1, l2) = control.split_at(WINDOW);
        let (r1, r2) = candidate.split_at(WINDOW);
        Ok(CalibrationEvidence::new([
            CalibrationWindow::measure(l1, r1)?,
            CalibrationWindow::measure(l2, r2)?,
        ]))
    }

    fn archive_version(&self) -> u8 {
        self.entries
            .iter()
            .flat_map(|p| &p.observations)
            .map(|row| match row {
                Record::Plain(_) => 1,
                Record::Scoped { .. } => 2,
                Record::Reply {
                    input_bucket: Some(_),
                    ..
                } => 4,
                Record::Reply { .. } => 3,
            })
            .max()
            .unwrap_or(1)
    }

    pub fn export(&self) -> Result<Vec<u8>> {
        let archive = Archive {
            version: self.archive_version(),
            entries: &self.entries,
        };
        serde_json::to_vec(&archive).map_err(|e| Error::InvalidRequest(e.to_string()))
    }

    pub fn import(data: &[u8], capacity: usize) -> Result<Self> {
        let mut table = Self::new(capacity);
        let invalid =
            || Error::InvalidRequest("incompatible or oversized calibration table".into());
        if data.len() > 1024 + table.capacity * HISTORY * 512 {
            return Err(invalid());
        }
        let archive: Archive<VecDeque<Profile>> =
            serde_json::from_slice(data).map_err(|_| invalid())?;
        if !matches!(archive.version, 1..=4) || archive.entries.len() > table.capacity {
            return Err(invalid());
        }
        for p in archive.entries {
            if p.observations.is_empty()
                || p.observations.len() > HISTORY
                || table.observations(p.key).is_some()
            {
                return Err(invalid());
            }
            for record in p.observations {
                table.push(p.key, record)?;
            }
        }
        if table.archive_version() != archive.version {
            return Err(invalid());
        }
        Ok(table)
    }
}

fn percentile(samples: &[CostSample], project: impl Fn(&CostSample) -> u64, p: usize) -> u64 {
    let mut values: Vec<_> = samples.iter().map(project).collect();
    values.sort_unstable();
    ranked(&values, p)
}

fn ranked(sorted: &[u64], p: usize) -> u64 {
    sorted[(sorted.len() * p).div_ceil(100) - 1]
}

fn total_energy(samples: &[CostSample]) -> Option<u128> {
    samples
        .iter()
        .map(|s| s.energy_microjoules.map(u128::from))
        .sum()
}

fn mean_energy(samples: &[CostSample]) -> Option<u64> {
    Some(total_energy(samples)?.div_ceil(samples.len() as u128) as u64)
}

/// Local evidence attached to a two-variant decision. Fingerprints stay private.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct CalibrationReview {
    pub control_id: String,
    pub challenger_id: String,
    pub control: Option<Estimate>,
    pub challenger: Option<Estimate>,
    pub recommendation: Recommendation,
    pub applied: bool,
}

impl CalibrationReview {
    fn applied_side<T>(&self, id: &str, control: T, challenger: T) -> Option<T> {
        if !self.applied {
            return None;
        }
        if id == self.control_id {
            Some(control)
        } else if id == self.challenger_id {
            Some(challenger)
        } else {
            None
        }
    }

    /// Pooled whole-reply measurements used to rank this variant.
    pub fn reply_costs(&self, id: &str) -> Option<WindowCosts> {
        match self.recommendation {
            Recommendation::RankByReply {
                control,
                challenger,
                ..
            } => self.applied_side(id, control, challenger),
            _ => None,
        }
    }

    pub(super) fn completion_p95(&self, id: &str) -> Option<Duration> {
        let micros = match self.reply_costs(id) {
            Some(reply) => reply.completion_p95_us,
            None => {
                self.applied_side(id, self.control.as_ref(), self.challenger.as_ref())
                    .flatten()?
                    .p95_us
            }
        };
        Some(Duration::from_micros(micros))
    }

    pub(super) fn visible_p95(&self, id: &str) -> Option<Duration> {
        match self.recommendation {
            Recommendation::RankByFirstVisible {
                control_p95,
                challenger_p95,
                ..
            } => self.applied_side(id, control_p95, challenger_p95),
            _ => Some(Duration::from_micros(
                self.reply_costs(id)?.first_visible_p95_us,
            )),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum PairMode {
    Matched,
    Placement,
    Replies { max_tokens: usize },
}

#[derive(Clone)]
pub(crate) struct Pair {
    mode: PairMode,
    control_key: CalibrationKey,
    challenger_warm: bool,
    control_peaks: Option<MemoryPeaks>,
    challenger_peaks: Option<MemoryPeaks>,
    evidence: Option<Box<CalibrationEvidence>>,
    review: CalibrationReview,
}

impl Pair {
    pub(crate) fn new(
        table: &Calibration,
        (control_id, control): (&str, CalibrationKey),
        (challenger_id, challenger): (&str, CalibrationKey),
        target: Option<Duration>,
        mode: PairMode,
    ) -> Self {
        let assessment = match mode {
            PairMode::Matched => table.matched_evidence(control, challenger),
            PairMode::Placement => table.placement_evidence(control, challenger),
            PairMode::Replies { .. } => table.reply_evidence(control, challenger),
        };
        let (mut recommendation, evidence) = match assessment {
            Ok(data) => (data.recommendation(), Some(Box::new(data))),
            Err(reason) => (reason, None),
        };
        if recommendation == Recommendation::Candidate
            && let PairMode::Replies { max_tokens } = mode
        {
            let pooled = |key| WindowCosts::measure(&table.samples(key)?.rows);
            recommendation = match (pooled(control), pooled(challenger)) {
                (Some(control), Some(challenger)) => Recommendation::RankByReply {
                    max_tokens,
                    samples_per_variant: HISTORY,
                    control,
                    challenger,
                },
                _ => Recommendation::UnmeasuredEnergy,
            };
        } else if recommendation == Recommendation::Candidate
            && let Some(target) = target
            && let Some((control_p95, challenger_p95)) = table
                .first_visible_p95(control)
                .zip(table.first_visible_p95(challenger))
        {
            recommendation = Recommendation::RankByFirstVisible {
                target,
                control_p95,
                challenger_p95,
            };
        }
        let [left, right] = match mode {
            PairMode::Replies { .. } => [None, None],
            _ => [control, challenger].map(|key| table.estimate(key)),
        };
        Self {
            evidence,
            mode,
            control_key: control,
            challenger_warm: challenger.warm,
            control_peaks: table.memory_peaks(control),
            challenger_peaks: table.memory_peaks(challenger),
            review: CalibrationReview {
                control_id: control_id.into(),
                challenger_id: challenger_id.into(),
                control: left,
                challenger: right,
                recommendation,
                applied: false,
            },
        }
    }

    pub(crate) fn supports_generation(&self) -> bool {
        !matches!(self.mode, PairMode::Replies { .. })
    }

    pub(crate) fn evidence_for(
        &self,
        plan: &super::Explanation,
    ) -> Option<Box<CalibrationEvidence>> {
        match plan.calibration.as_ref()?.recommendation {
            Recommendation::KeepControl
            | Recommendation::Candidate
            | Recommendation::RankByReply { .. }
            | Recommendation::RankByFirstVisible { .. } => self.evidence.clone(),
            _ => None,
        }
    }

    fn matches_profile(&self, variant: &super::Alternative) -> bool {
        let warm = if variant.id == self.review.control_id {
            self.control_key.warm
        } else if variant.id == self.review.challenger_id {
            self.challenger_warm
        } else {
            return false;
        };
        variant.resident == warm
            && variant.admission.as_ref().is_some_and(|p| {
                p.snapshot.memory.context_tokens == self.control_key.context_tokens
            })
    }

    fn matches_request(&self, plan: &super::Explanation) -> bool {
        let req = &plan.requirements;
        let saving = req.power == super::Power::Saving;
        let present = |id: &str| plan.candidates.iter().any(|v| v.id == id);
        self.review.recommendation != Recommendation::Incompatible
            && self.review.control_id != self.review.challenger_id
            && present(&self.review.control_id)
            && present(&self.review.challenger_id)
            && req.min_quality.is_some()
            && req.expected_output_tokens == Some(self.control_key.output_tokens)
            && saving == self.control_key.power_saving
            && plan.host.power_saving.is_none_or(|power| power == saving)
    }

    // A measured overrun still matters when only one variant fits live admission.
    fn memory_limit(&self, plan: &mut super::Explanation) -> Option<Recommendation> {
        let mut limits = None;
        let mut reject = |id: &str, peaks: Option<MemoryPeaks>| {
            let observed = peaks?;
            let variant = plan.candidates.iter_mut().find(|a| a.id == id)?;
            let snapshot = &variant.admission.as_ref()?.snapshot;
            if !self.matches_profile(variant) || !observed.exceeds(snapshot) {
                return None;
            }
            variant.reasons.push(super::Reason::MeasuredMemoryLimit);
            limits = Some((snapshot.quota_mb, snapshot.process_limit_mb));
            Some(observed)
        };
        let control = reject(&self.review.control_id, self.control_peaks);
        let challenger = reject(&self.review.challenger_id, self.challenger_peaks);
        let (managed_limit_mb, process_limit_mb) = limits?;
        Some(Recommendation::MemoryLimit {
            control,
            challenger,
            managed_limit_mb,
            process_limit_mb,
        })
    }

    fn can_compare(&self, plan: &super::Explanation, target: Option<Duration>) -> bool {
        let mut eligible = plan.candidates.iter().filter(|a| a.reasons.is_empty());
        plan.winner(target)
            .is_some_and(|a| a.id == self.review.control_id)
            && eligible.clone().count() == 2
            && eligible.all(|a| self.matches_profile(a))
    }

    pub(crate) fn evaluate(&self, plan: &mut super::Explanation, target: Option<Duration>) {
        let mut review = self.review.clone();
        if !self.matches_request(plan) {
            review.recommendation = Recommendation::Incompatible;
        } else if let Some(limit) = self.memory_limit(plan) {
            review.recommendation = limit;
        } else if !self.can_compare(plan, target) {
            review.recommendation = Recommendation::Incompatible;
        } else if matches!(review.recommendation, Recommendation::RankByReply { .. }) {
            for variant in plan.candidates.iter_mut().filter(|a| a.reasons.is_empty()) {
                variant.costs = None;
            }
            review.applied = true;
        } else if matches!(
            review.recommendation,
            Recommendation::Candidate | Recommendation::RankByFirstVisible { .. }
        ) && let (Some(left), Some(right)) = (review.control, review.challenger)
        {
            for variant in plan.candidates.iter_mut().filter(|a| a.reasons.is_empty()) {
                let estimate = if variant.id == review.control_id {
                    left
                } else {
                    right
                };
                variant.costs = Some(estimate.costs);
                variant.validation = estimate.validation;
            }
            review.applied = true;
        }
        plan.calibration = Some(review);
    }
}

#[test]
fn turn_percentiles_remove_setup_before_ranking_each_observation() {
    let base = CalibrationKey {
        environment: [1; 32],
        workload: [2; 32],
        variant: [3; 32],
        context_tokens: 100,
        output_tokens: 2,
        warm: true,
        power_saving: false,
    };
    let mut table = Calibration::new(1);
    for i in 0..WINDOW {
        assert_eq!(table.turn_forecast(base), None);
        let (setup_us, first_visible_us, remaining_decode_us) = match i % 3 {
            0 => (1000, 10, 20),
            1 => (5, 200, 50),
            _ => (100, 40, 300),
        };
        table
            .record(
                base,
                Measurement::Success(CostSample {
                    setup_us,
                    first_visible_us,
                    remaining_decode_us,
                    queue_us: 3,
                    decode_intervals: 1,
                    validation_us: 7,
                    peak_bytes: 0,
                    energy_microjoules: None,
                }),
            )
            .unwrap();
    }
    table.record(base, Measurement::Cancelled).unwrap();
    table.record(base, Measurement::Failed).unwrap();
    for (forecast, expected) in [
        (table.turn_forecast(base), [43, 203, 260, 350]),
        (table.reply_forecast(base), [208, 1013, 450, 1040]),
    ] {
        let f = forecast.unwrap();
        assert_eq!((f.successes, f.failures, f.cancellations), (WINDOW, 1, 1));
        assert_eq!(f.after_first_p50, Duration::from_micros(57));
        assert_eq!(f.after_first_p95, Duration::from_micros(307));
        assert_eq!(
            [
                f.first_visible_p50,
                f.first_visible_p95,
                f.completion_p50,
                f.completion_p95
            ],
            expected.map(Duration::from_micros)
        );
    }
}

#[test]
fn generation_forecast_requires_exact_context_and_environment() {
    use GenerationContext::*;
    let base = CalibrationKey {
        environment: [1; 32],
        workload: [2; 32],
        variant: [3; 32],
        context_tokens: 100,
        output_tokens: 1,
        warm: true,
        power_saving: false,
    };
    let mut table = Calibration::new(5);
    let fill = |table: &mut Calibration, key, first_visible_us| {
        let sample = Measurement::Success(CostSample {
            setup_us: 0,
            queue_us: 0,
            first_visible_us,
            remaining_decode_us: 0,
            decode_intervals: 0,
            validation_us: 0,
            peak_bytes: 0,
            energy_microjoules: None,
        });
        for _ in 0..WINDOW {
            table.record(key, sample).unwrap();
        }
    };
    fill(&mut table, base, 10);
    fill(&mut table, base.for_generation(Created), 20);
    let mut plan = super::HostState::default().schedule();
    assert_eq!(
        plan.explain_generation_forecast(&table, base).outcome,
        Err(ForecastMiss::NoContextPlan)
    );
    assert_eq!(plan.generation_forecast(&table, base), None);
    plan = plan.for_generation(true, true, true, Some(crate::planning::Delivery::Stream));
    plan.expected_context = Some(Created);
    assert_eq!(
        plan.generation_forecast(&table, base)
            .unwrap()
            .first_visible_p50,
        Duration::from_micros(20)
    );
    let mut checked = plan;
    checked.checked_json = true;
    assert_eq!(
        checked.explain_generation_forecast(&table, base).outcome,
        Err(ForecastMiss::CheckedJson)
    );
    #[cfg(feature = "llama-prompt-lookup")]
    for policy in [
        super::PromptLookupPolicy::TryLookup,
        super::PromptLookupPolicy::OutputLimit,
    ] {
        let mut lookup = plan;
        lookup.prompt_lookup = Some(policy);
        assert_eq!(lookup.generation_forecast(&table, base), None);
        assert_eq!(
            lookup.explain_generation_forecast(&table, base).outcome,
            Err(ForecastMiss::PromptLookup)
        );
    }
    plan.expected_context = Some(Reused);
    assert_eq!(plan.generation_forecast(&table, base), None);
    let before = table.export().unwrap();
    let missing = plan.explain_generation_forecast(&table, base);
    assert_eq!(
        missing.outcome,
        Err(ForecastMiss::InsufficientEvidence {
            successes: 0,
            required: WINDOW
        })
    );
    assert_eq!(table.export().unwrap(), before);
    fill(&mut table, base.for_generation(Reused), 30);
    assert!(missing.outcome.is_err());
    let verified = CalibrationVariant {
        digest: base.variant,
        context_tokens: base.context_tokens,
    };
    let public = serde_json::to_value(plan).unwrap();
    assert!(!plan.explain_generation_forecast(&table, base).verified_load);
    plan.calibration_variant = Some(verified);
    assert_eq!(serde_json::to_value(plan).unwrap(), public);
    let matched = plan.explain_generation_forecast(&table, base);
    assert!(matched.verified_load);
    assert_eq!(matched.outcome.ok(), plan.generation_forecast(&table, base));
    let mut changed = plan;
    changed.calibration_variant.as_mut().unwrap().digest[0] ^= 1;
    assert_eq!(changed.generation_forecast(&table, base), None);
    let mismatch = changed.explain_generation_forecast(&table, base);
    assert_eq!(
        serde_json::to_value(mismatch).unwrap(),
        serde_json::json!({
            "version": 1, "verified_load": true, "expected_context":"Reused", "outcome":{"Err":"VariantMismatch"}
        })
    );
    assert!(mismatch.to_string().contains("VariantMismatch"));
    changed = plan;
    changed.calibration_variant.as_mut().unwrap().context_tokens += 1;
    assert_eq!(
        changed.explain_generation_forecast(&table, base).outcome,
        Err(ForecastMiss::ContextMismatch)
    );
    assert_eq!(changed.generation_forecast(&table, base), None);
    assert_eq!(
        plan.generation_forecast(&table, base)
            .unwrap()
            .first_visible_p50,
        Duration::from_micros(30)
    );
    let cold = CalibrationKey {
        warm: false,
        ..base
    };
    fill(&mut table, cold.for_generation(Reused), 40);
    assert_eq!(plan.generation_forecast(&table, cold), None);
    assert_eq!(
        plan.explain_generation_forecast(&table, cold).outcome,
        Err(ForecastMiss::ResidencyMismatch)
    );
    plan.host.power_saving = Some(true);
    assert_eq!(
        plan.explain_generation_forecast(&table, base).outcome,
        Err(ForecastMiss::PowerMismatch)
    );
    assert_eq!(plan.generation_forecast(&table, base), None);
}
