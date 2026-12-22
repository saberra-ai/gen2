//! Read-only decisions and opt-in reports. A serialized decision grants no permission to load.
use crate::api::AdmissionChecks;
use crate::residency_policy::ModelMemoryPlan;
use serde::{Deserialize, Serialize};
use std::fmt;

pub use crate::kv::{
    Prewarm, PrewarmPlan, PrewarmReport, PrewarmStats, PrewarmStatus, SnapshotRelease,
};
#[cfg(feature = "backend-llamacpp")]
mod prompt;
#[cfg(feature = "backend-llamacpp")]
pub use crate::kv::{PromptReport, PromptStats, PromptStatus};
#[cfg(feature = "backend-llamacpp")]
pub(crate) use prompt::PromptInput;
#[cfg(feature = "backend-llamacpp")]
pub use prompt::{PromptHint, PromptPreparation, QueuedMessage};
#[cfg(feature = "backend-llamacpp")]
mod prompt_cost;
#[cfg(feature = "backend-llamacpp")]
pub use prompt_cost::PromptPlan;
#[cfg(feature = "backend-llamacpp")]
pub(crate) use prompt_cost::{PromptDeadline, PromptExecution, PromptHistory};
mod calibration;
#[cfg(feature = "backend-llamacpp")]
mod llama_profile;
mod profile;
#[cfg(feature = "backend-llamacpp")]
pub use calibration::RetainedForecast;
#[cfg(feature = "backend-llamacpp")]
pub(crate) use calibration::RetainedWatch;
pub use calibration::{
    Calibration, CalibrationEvidence, CalibrationKey, CalibrationReview, CalibrationWindow,
    CostChange, CostSample, DeadlineHits, DeadlineReport, Estimate, ForecastMiss,
    GenerationContext, GenerationForecast, GenerationPlan, InputSizeEstimate, Measurement,
    MemoryPeaks, Recommendation, ReplyDeadlineWindow, ReplyForecast, RetainedBoundary,
    RetainedInput, WindowCosts,
};
pub(crate) use calibration::{CalibrationVariant, Pair, PairMode};
#[cfg(feature = "backend-llamacpp")]
pub use llama_profile::llama_settings;
pub use profile::DeviceProfile;
mod decode;
#[cfg(feature = "llama-prompt-lookup")]
pub use decode::LookupFeedback;
pub use decode::{DecodeStats, DraftStats, FirstSample};
mod draft;
mod draft_calibration;
pub(crate) use draft::DraftRequest;
pub use draft::{DraftCosts, DraftPlan, DraftReason};
pub use draft_calibration::{DraftCalibration, DraftReview};
#[cfg(feature = "validation")]
mod validation;
#[cfg(feature = "validation")]
pub(crate) use validation::ValidationTrace;
#[cfg(feature = "validation")]
pub use validation::{ValidationKind, ValidationOutcome, ValidationReport};
mod prefill_calibration;
mod report;
pub use prefill_calibration::{
    PrefillCalibration, PrefillObjective, PrefillRecommendation, PrefillReview,
};
mod schedule;
pub use schedule::PrefillFallback;
#[cfg(feature = "llama-prompt-lookup")]
pub use schedule::{LookupWidth, PromptLookupPolicy};
#[cfg(feature = "llama-prompt-lookup")]
mod lookup_calibration;
#[cfg(feature = "llama-prompt-lookup")]
pub(crate) use lookup_calibration::LookupSnapshot;
#[cfg(feature = "llama-prompt-lookup")]
pub use lookup_calibration::{
    LookupCalibration, LookupComparison, LookupDecision, LookupDelivery, LookupFallback,
    LookupLimits, LookupReview, LookupSelection,
};
#[cfg(feature = "backend-llamacpp")]
pub(crate) use schedule::PROBE_TOKENS;
pub(crate) use schedule::{
    BACKGROUND_AGE, FIRST_TEXT_BATCH, PREFILL_TARGET_US, PrefillRequest, PrefillWindows,
};
pub use schedule::{
    ContextPolicy, Delivery, GpuPermitScope, PrefillPolicy, PrefillStats, PriorityHandle,
    SchedulePlan,
};
mod resume;
pub use resume::{ResumeChoice, ResumeCosts, ResumePlan};
pub(crate) use resume::{ResumeRequest, Snapshot};
mod native;
pub use native::{NativePhase, NativeTiming, NativeTimings};
pub(crate) use native::{NativeRecorder, NativeScope};
mod timing;
#[cfg(feature = "backend-llamacpp")]
pub(crate) use timing::ContextLease;
pub use timing::{ControllerClock, ControllerTiming, GpuPermitStats, YieldStats};
pub(crate) use timing::{Slot, YieldReason};
mod selection;
pub use crate::api::runtime::RuntimeMetrics;
pub use crate::api::runtime::host::{
    DeviceMonitor, DeviceStatus, HostSignals, HostState, Pressure, ProcessEnergy, Thermal,
};
pub use crate::api::runtime::planning::{
    CalibrationScope, CalibrationTrial, Candidate, CatalogIndex, Degradation, DegradationPolicy,
    IdleRelease, LoadAttempt, LoadPlan, LoadReport, LoadStatus, ModelDescriptor, ModelPrewarm,
    Request, TrialOutcome, TrialSkip,
};
pub use crate::api::runtime::resident::{ResidentEstimate, ResidentPlan};
pub use crate::api::runtime::route::{
    LocalRouter, LocalVariant, RouteEstimate, RouteSnapshot, RoutedReply,
};
pub use report::{
    EmergencyAction, ExecutionAnalysis, ExecutionReceipt, ExecutionReport, LoadCommit, LoadId,
    LoadTrace, Outcome, RequestId, TurnPlan,
};
pub(crate) use report::{History, Recording};
pub use selection::{
    Alternative, Backend, CompletionEstimate, CompletionRanking, ContextReservation, Costs,
    DetailedExplanation, Explanation, KvType, Power, Preference, ReplyCatalogReview,
    ReplyComparison, ReplyQualification, ReplyQualificationOutcome, Requirements, Speculation,
    Task,
};
pub(crate) use selection::{ContextScore, ReplyReview, TaskQuality};

/// Independent reasons a candidate cannot be admitted in the observed state.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub enum Reason {
    MemoryLimit,
    /// A matched calibration trial crossed a current memory limit.
    MeasuredMemoryLimit,
    ProcessLimit,
    MemoryPressure,
    ArithmeticOverflow,
    MissingArtifact,
    InvalidArtifact,
    InvalidSettings,
    /// Q8 value storage is incompatible with explicitly disabled flash attention.
    Q8RequiresFlashAttention,
    /// The host, catalog or model cannot honor the requested offload.
    GpuLayers,
    /// The KV format conflicts with the catalog or known attention head widths.
    KvType,
    UnsupportedBackend,
    MissingEvidence,
    /// A workload score requires verified target and, when used, draft weights.
    UnverifiedWorkload,
    BelowQualityFloor,
    /// The independent holdout score fell below the requested minimum.
    HoldoutBelowQualityFloor,
    /// The reviewed workload used a different model configuration.
    UnqualifiedVariant,
    /// The host supplied a window-specific scorecard without this context.
    UnqualifiedContext,
    Quantization,
    Context,
    IncompatibleDraft,
    Capability,
    StaleEvidence,
}

/// Bounded evidence for a refused selection. Use the request's explanation
/// to inspect the reasons for each individual alternative.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmissionRefusal {
    reasons: Vec<Reason>,
    preview: Option<LoadPreview>,
    missing_draft: bool,
}

impl AdmissionRefusal {
    pub(crate) fn from_explanation(explanation: &Explanation) -> Self {
        let mut reasons = Vec::new();
        for reason in explanation.candidates.iter().flat_map(|a| &a.reasons) {
            if !reasons.contains(reason) {
                reasons.push(*reason);
            }
        }
        let single = match explanation.candidates.as_slice() {
            [candidate] => Some(candidate),
            _ => None,
        };
        Self {
            preview: single.and_then(|candidate| candidate.admission.clone()),
            missing_draft: single.is_some_and(|a| a.speculation != Speculation::Off)
                && reasons.contains(&Reason::MissingArtifact),
            reasons,
        }
    }

    /// Distinct reasons in observation order. An empty catalog has no candidate reasons.
    pub fn reasons(&self) -> &[Reason] {
        &self.reasons
    }

    /// The memory check, when the planner inspected exactly one candidate and
    /// reached memory admission. Other requirements can still disqualify it.
    pub fn preview(&self) -> Option<&LoadPreview> {
        self.preview.as_ref()
    }

    pub(crate) fn failure_kind(&self) -> crate::FailureKind {
        use crate::FailureKind;
        use Reason::*;
        let mut kind = FailureKind::ResourceLimit;
        if self.reasons.is_empty() {
            return FailureKind::Unsupported;
        }
        for reason in &self.reasons {
            match reason {
                ArithmeticOverflow | InvalidSettings | Q8RequiresFlashAttention | StaleEvidence => {
                    return FailureKind::InvalidRequest;
                }
                MemoryLimit | MeasuredMemoryLimit | ProcessLimit | MemoryPressure => {}
                MissingArtifact | InvalidArtifact => {
                    if kind != FailureKind::Unsupported {
                        kind = FailureKind::LoadFailed;
                    }
                }
                GpuLayers
                | KvType
                | UnsupportedBackend
                | MissingEvidence
                | UnverifiedWorkload
                | BelowQualityFloor
                | HoldoutBelowQualityFloor
                | UnqualifiedVariant
                | UnqualifiedContext
                | Quantization
                | Context
                | IncompatibleDraft
                | Capability => kind = FailureKind::Unsupported,
            }
        }
        kind
    }
}

impl fmt::Display for AdmissionRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.reasons.is_empty() {
            return f
                .write_str("install an approved local GGUF with Runtime::builder().catalog(...)");
        }
        write!(f, "model admission denied: {:?}", self.reasons)?;
        if self.missing_draft {
            f.write_str(", cannot read the configured external draft")?;
        }
        if let Some(admission) = &self.preview {
            let m = &admission.snapshot.memory;
            write!(
                f,
                ", weights_mb={}, context_mb={}, working_mb={}, total_mb={}, available_for_model_mb={}, context_tokens={}",
                m.weights_mb,
                m.context_mb,
                m.working_mb,
                m.total_mb,
                m.admission_budget_mb,
                m.context_tokens
            )?;
        }
        Ok(())
    }
}

/// Eligibility for memory admission at preview time. Native compatibility remains pending.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub enum Decision {
    Eligible,
    Refused { reasons: Vec<Reason> },
}

/// The non-sensitive inputs needed to replay an admission decision.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadSnapshot {
    pub memory: ModelMemoryPlan,
    #[serde(default)]
    pub already_resident: bool,
    pub committed_mb: Option<u64>,
    pub quota_mb: u64,
    pub process_mb: u64,
    pub process_limit_mb: u64,
    pub pressure_allows: bool,
}

impl LoadSnapshot {
    pub(crate) fn capture(
        memory: ModelMemoryPlan,
        ledger: &crate::api::AdmissionLedger,
        governor: &crate::memory::MemoryGovernor,
    ) -> Self {
        Self {
            memory,
            already_resident: false,
            committed_mb: ledger.total_mb,
            quota_mb: governor.budgets().inference_resident_mb,
            process_mb: ledger.process_mb(governor),
            process_limit_mb: governor.budgets().process_soft_limit_mb,
            pressure_allows: governor.model_load_conditions(0).pressure_allows,
        }
    }

    pub fn evaluate(&self) -> Decision {
        let checks = AdmissionChecks::from_limits(
            self.committed_mb,
            if self.already_resident {
                0
            } else {
                self.memory.total_mb
            },
            self.quota_mb,
            self.process_mb,
            self.process_limit_mb,
            self.pressure_allows,
        );
        if checks.allows() {
            return Decision::Eligible;
        }
        let mut reasons = Vec::new();
        if checks.overflowed {
            reasons.push(Reason::ArithmeticOverflow);
        }
        if !checks.quota_allows {
            reasons.push(Reason::MemoryLimit);
        }
        if !checks.process_allows {
            reasons.push(Reason::ProcessLimit);
        }
        if !checks.pressure_allows {
            reasons.push(Reason::MemoryPressure);
        }
        Decision::Refused { reasons }
    }
}

/// A frozen local GGUF preview. All memory amounts are MiB.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct LoadPreview {
    pub version: u8,
    pub snapshot: LoadSnapshot,
    pub decision: Decision,
}

impl From<LoadSnapshot> for LoadPreview {
    fn from(snapshot: LoadSnapshot) -> Self {
        Self {
            version: 1,
            decision: snapshot.evaluate(),
            snapshot,
        }
    }
}

impl fmt::Display for LoadPreview {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let m = &self.snapshot.memory;
        write!(
            f,
            "GGUF admission {:?}\nContext {} tokens, {} sessions\nEstimate {} MiB (weights {}, context {}, working {})\nQuota {} MiB\nNative compatibility pending",
            self.decision,
            m.context_tokens,
            m.concurrent_sessions,
            m.total_mb,
            m.weights_mb,
            m.context_mb,
            m.working_mb,
            self.snapshot.quota_mb
        )
    }
}

#[cfg(all(test, feature = "backend-llamacpp", feature = "validation"))]
mod quality;

pub(crate) fn artifact_digest(path: &std::path::Path) -> std::io::Result<[u8; 32]> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut digest = Sha256::new();
    let mut file = std::fs::File::open(path)?;
    let mut buf = vec![0; 256 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            return Ok(digest.finalize().into());
        }
        digest.update(&buf[..n]);
    }
}
