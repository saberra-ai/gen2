use super::{Decision, LoadPreview, Reason};
use serde::Serialize;
use std::{cmp::Reverse, collections::BTreeMap, fmt, time::Duration};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize)]
#[non_exhaustive]
pub enum Task {
    Assistant,
    Extraction,
    Tools,
}

#[derive(Clone)]
pub(crate) enum TaskQuality {
    All(u8),
    ByContext(BTreeMap<u32, u8>),
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub enum Power {
    #[default]
    Balanced,
    Saving,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub enum Backend {
    LlamaCpp,
    Onnx,
    Mlx,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub enum KvType {
    F16,
    Q8,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub enum Speculation {
    Off,
    DFlash2,
}

/// Measurements for this local configuration, supplied by the host.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct Costs {
    pub first_visible: Duration,
    pub per_token: Duration,
    pub energy_microjoules: Option<u64>,
}

/// Host counts for the fully templated input and maximum output, including
/// reasoning, control tokens and tool definitions where applicable.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct ContextReservation {
    pub prompt_tokens: u32,
    pub output_tokens: u32,
}

impl ContextReservation {
    pub(crate) fn total(self) -> Option<u32> {
        if self.prompt_tokens == 0 || self.output_tokens == 0 {
            return None;
        }
        self.prompt_tokens.checked_add(self.output_tokens)
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize)]
pub struct Requirements {
    pub task: Option<Task>,
    pub required_capability_bits: u32,
    pub min_quality: Option<u8>,
    pub memory_budget_mb: Option<u64>,
    pub context: Option<u32>,
    pub context_at_least: Option<u32>,
    pub reservation: Option<ContextReservation>,
    pub backend: Option<Backend>,
    pub gpu_layers: Option<u32>,
    pub kv_type: Option<KvType>,
    pub quantization: Option<String>,
    pub speculation: Option<Speculation>,
    pub power: Power,
    pub expected_output_tokens: Option<u32>,
    pub first_visible_target: Option<Duration>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct Alternative {
    pub id: String,
    pub verified_sha256: Option<String>,
    pub quality: Option<u8>,
    pub costs: Option<Costs>,
    pub validation: Duration,
    pub quantization: Option<String>,
    pub gpu_layers: Option<u32>,
    pub kv_type: Option<KvType>,
    pub speculation: Speculation,
    pub admission: Option<LoadPreview>,
    pub resident: bool,
    pub capabilities_pending: bool,
    pub draft_width: Option<usize>,
    pub reasons: Vec<Reason>,
    pub outranked_by: Option<Preference>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub idle_releases: Vec<super::IdleRelease>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snapshot_release: Option<super::SnapshotRelease>,
}

/// First ranking field on which another eligible option won.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub enum Preference {
    FirstVisibleTarget,
    Quality,
    Duration,
    Energy,
    Residency,
    Memory,
    StableId,
}

#[derive(Eq, PartialEq, Ord, PartialOrd)]
struct Rank<'a> {
    late: Duration,
    quality: Reverse<Option<u8>>,
    cost: u128,
    cold: bool,
    memory: Option<u64>,
    id: &'a str,
}

impl Rank<'_> {
    fn difference(&self, other: &Self, power: Power) -> Preference {
        if self.late != other.late {
            Preference::FirstVisibleTarget
        } else if self.quality != other.quality {
            Preference::Quality
        } else if self.cost != other.cost {
            match power {
                Power::Balanced => Preference::Duration,
                Power::Saving => Preference::Energy,
            }
        } else if self.cold != other.cold {
            Preference::Residency
        } else if self.memory != other.memory {
            Preference::Memory
        } else {
            Preference::StableId
        }
    }
}

impl Costs {
    pub(super) fn completion(self, tokens: u32, validation: Duration) -> Option<Duration> {
        self.first_visible
            .checked_add(self.per_token.checked_mul(tokens.saturating_sub(1))?)?
            .checked_add(validation)
    }
}

impl Requirements {
    fn ranked_completion_p95(
        &self,
        review: Option<&super::CalibrationReview>,
        id: &str,
    ) -> Option<Duration> {
        let review = review?;
        if !review.applied || self.power != Power::Balanced {
            return None;
        }
        // Pair::evaluate checked the requested output bucket before applying
        // these measurements. Rank the same whole-turn clock used to qualify it.
        let estimate = if id == review.control_id {
            review.control?
        } else if id == review.challenger_id {
            review.challenger?
        } else {
            return None;
        };
        Some(Duration::from_micros(estimate.p95_us))
    }
}

impl Alternative {
    /// Linear estimate at an arbitrary length. For a qualified comparison,
    /// [`Explanation::ranked_completion_p95`] reports the measured ranking cost.
    pub fn expected_duration(&self, tokens: u32) -> Option<Duration> {
        self.costs?.completion(tokens, self.validation)
    }

    fn qualify(&mut self, req: &Requirements, evidence: Option<&TaskQuality>) {
        let context = self
            .admission
            .as_ref()
            .map(|p| p.snapshot.memory.context_tokens)
            .or(req.context);
        self.quality = match evidence {
            Some(TaskQuality::All(score)) => Some(*score),
            Some(TaskQuality::ByContext(scores)) => context.and_then(|n| scores.get(&n).copied()),
            None => None,
        };
        match (self.quality, req.min_quality) {
            (None, _)
                if matches!(evidence, Some(TaskQuality::ByContext(_))) && context.is_some() =>
            {
                self.reasons.push(Reason::UnqualifiedContext);
            }
            (None, Some(_)) => self.reasons.push(Reason::MissingEvidence),
            (Some(score), Some(floor)) if score < floor => {
                self.reasons.push(Reason::BelowQualityFloor)
            }
            _ => {}
        }
    }

    pub(crate) fn evaluate(&mut self, req: &Requirements, evidence: Option<&TaskQuality>) {
        self.qualify(req, evidence);
        if req.backend.is_some_and(|b| b != Backend::LlamaCpp) {
            self.reasons.push(Reason::UnsupportedBackend);
        }
        if req.quantization.is_some() && req.quantization != self.quantization {
            self.reasons.push(Reason::Quantization);
        }
        if let Some(preview) = &self.admission {
            if let Decision::Refused { reasons } = &preview.decision {
                self.reasons.extend(reasons);
            }
            let ctx = preview.snapshot.memory.context_tokens;
            if ctx == 0
                || req.context.is_some_and(|n| n != ctx)
                || req.context_at_least.is_some_and(|n| n > ctx)
            {
                self.reasons.push(Reason::Context);
            }
        }
    }

    pub(crate) fn compare_windows(&self, other: &Self, req: &Requirements) -> std::cmp::Ordering {
        let eligibility = |a: &Self| match a.reasons.as_slice() {
            [] => 0,
            [Reason::MemoryLimit] => 1,
            _ => 2,
        };
        eligibility(self)
            .cmp(&eligibility(other))
            .then_with(|| self.rank(req, None).cmp(&other.rank(req, None)))
    }

    fn rank(&self, req: &Requirements, review: Option<&super::CalibrationReview>) -> Rank<'_> {
        let lateness = match req.first_visible_target {
            None => Duration::ZERO,
            Some(t) => review
                .and_then(|r| r.visible_p95(&self.id))
                .or_else(|| self.costs.map(|c| c.first_visible))
                .map_or(Duration::MAX, |first| first.saturating_sub(t)),
        };
        let cost = match req.power {
            Power::Balanced => req
                .ranked_completion_p95(review, &self.id)
                .or_else(|| self.expected_duration(req.expected_output_tokens.unwrap_or(1)))
                .map(|t| t.as_nanos()),
            Power::Saving => self
                .costs
                .and_then(|c| c.energy_microjoules)
                .map(u128::from),
        };
        Rank {
            late: lateness,
            quality: Reverse(self.quality),
            cost: cost.unwrap_or(u128::MAX),
            cold: !self.resident,
            memory: self.admission.as_ref().map(|a| a.snapshot.memory.total_mb),
            id: self.id.as_str(),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Explanation {
    pub version: u8,
    pub pinned: bool,
    pub host: super::HostState,
    pub requirements: Requirements,
    pub candidates: Vec<Alternative>,
    pub calibration: Option<super::CalibrationReview>,
}

/// A preview of the same frozen decision with optional paired cost evidence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct DetailedExplanation {
    #[serde(flatten)]
    pub plan: Explanation,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibration_evidence: Option<Box<super::CalibrationEvidence>>,
}

impl fmt::Display for DetailedExplanation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.plan)?;
        if let Some(evidence) = &self.calibration_evidence {
            write!(f, "{evidence}")?;
        }
        Ok(())
    }
}

impl Serialize for Explanation {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let Self {
            version,
            pinned,
            host,
            requirements,
            candidates,
            calibration,
        } = self;
        let mut plan = serializer.serialize_struct("Explanation", 7)?;
        plan.serialize_field("version", version)?;
        plan.serialize_field("pinned", pinned)?;
        plan.serialize_field("host", host)?;
        plan.serialize_field("requirements", requirements)?;
        plan.serialize_field("candidates", candidates)?;
        plan.serialize_field("calibration", calibration)?;
        plan.serialize_field("selected", &self.selected())?;
        plan.end()
    }
}

impl Explanation {
    /// Whole-turn p95 used to rank a calibrated request in balanced mode.
    pub fn ranked_completion_p95(&self, id: &str) -> Option<Duration> {
        self.requirements
            .ranked_completion_p95(self.calibration.as_ref(), id)
    }

    pub(crate) fn explain_ranking(&mut self) {
        let Some(best) = self.winner().cloned() else {
            return;
        };
        let req = &self.requirements;
        let review = self.calibration.as_ref();
        for candidate in &mut self.candidates {
            if candidate.id != best.id
                && candidate.reasons.is_empty()
                && candidate.admission.is_some()
            {
                candidate.outranked_by = Some(
                    best.rank(req, review)
                        .difference(&candidate.rank(req, review), req.power),
                );
            }
        }
    }

    pub fn selected(&self) -> Option<&str> {
        self.winner().map(|a| a.id.as_str())
    }

    fn winner(&self) -> Option<&Alternative> {
        self.candidates
            .iter()
            .filter(|a| a.reasons.is_empty() && a.admission.is_some())
            .min_by_key(|a| a.rank(&self.requirements, self.calibration.as_ref()))
    }
}

impl fmt::Display for Explanation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Selected  {}", self.selected().unwrap_or("none"))?;
        if let Some(tokens) = self.requirements.expected_output_tokens {
            writeln!(f, "Expected output  {tokens} tokens")?;
        }
        if let Some(review) = &self.calibration {
            writeln!(
                f,
                "Calibration {:?}, applied {}, successful trials {} / {} (control {} -> challenger {})",
                review.recommendation,
                review.applied,
                review.control.map_or(0, |e| e.successes),
                review.challenger.map_or(0, |e| e.successes),
                review.control_id,
                review.challenger_id
            )?;
        }
        for a in &self.candidates {
            writeln!(
                f,
                "{}  llama.cpp  {:?}  {:?}  {:?}",
                a.id, a.quantization, a.speculation, a.reasons
            )?;
            if let Some(score) = a.quality {
                writeln!(f, "Quality  {score}/100")?;
            }
            if let Some(layers) = a.gpu_layers {
                writeln!(f, "GPU layers  {layers}")?;
            }
            if let Some(kv) = a.kv_type {
                writeln!(f, "KV storage  {kv:?}")?;
            }
            if let Some(snapshot) = a.snapshot_release {
                writeln!(f, "Would suspend snapshots ({} MiB)", snapshot.charge_mb)?;
            }
            for release in &a.idle_releases {
                writeln!(
                    f,
                    "Would release {} ({} MiB)",
                    release.model_id, release.charge_mb
                )?;
            }
            if let Some(field) = a.outranked_by {
                writeln!(f, "Outranked on {field:?}")?;
            }
            if let Some(cost) = a.costs {
                writeln!(
                    f,
                    "First visible {:?}, per token {:?}, energy (µJ) {:?}",
                    cost.first_visible, cost.per_token, cost.energy_microjoules
                )?;
            }
            if let Some(duration) = self.ranked_completion_p95(&a.id) {
                writeln!(f, "Measured completion p95 {duration:?}")?;
            } else if let Some(tokens) = self.requirements.expected_output_tokens
                && let Some(duration) = a.expected_duration(tokens)
            {
                writeln!(f, "Expected completion {duration:?}")?;
            }
            if let Some(p) = &a.admission {
                let state = if a.resident {
                    "resident"
                } else {
                    "load required"
                };
                writeln!(f, "Weights  {state}")?;
                writeln!(f, "{p}")?;
            }
        }
        Ok(())
    }
}
