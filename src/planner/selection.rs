use super::{
    Calibration, CalibrationEvidence, CalibrationKey, CalibrationReview, Decision, LoadPreview,
    Pair, PairMode, Reason, Recommendation, ReplyDeadlineWindow,
};
use serde::Serialize;
use std::{cmp::Reverse, collections::BTreeMap, fmt, time::Duration};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize)]
#[non_exhaustive]
pub enum Task {
    Assistant,
    Extraction,
    Tools,
    /// Host-defined, versioned task contract. Use a stable non-nil UUID per prompt,
    /// sampling policy and evaluator. Requires a verified model and an explicit score.
    Workload(uuid::Uuid),
}

#[derive(Clone)]
pub(crate) enum TaskQuality {
    All(u8),
    ByContext(BTreeMap<u32, ContextScore>),
}

#[derive(Clone, Copy)]
pub(crate) enum ContextScore {
    Host(u8),
    #[cfg(feature = "backend-llamacpp")]
    Reviewed {
        ranking: u8,
        holdout: u8,
        fingerprint: [u8; 32],
    },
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
    Standard,
    Mtp,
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
    /// Absent for unpinned files and indexed entries awaiting verification.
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
enum Lateness {
    Known(Duration),
    Unknown,
}

impl Lateness {
    fn against(target: Option<Duration>, predicted: Option<Duration>) -> Self {
        match (target, predicted) {
            (None, _) => Self::Known(Duration::ZERO),
            (Some(limit), Some(time)) => Self::Known(time.saturating_sub(limit)),
            (Some(_), None) => Self::Unknown,
        }
    }
}

#[derive(Eq, PartialEq, Ord, PartialOrd)]
struct Rank<'a> {
    first_visible: Lateness,
    completion: Lateness,
    quality: Reverse<Option<u8>>,
    cost: u128,
    cold: bool,
    memory: Option<u64>,
    id: &'a str,
}

impl Rank<'_> {
    fn difference(&self, other: &Self, power: Power) -> Preference {
        if self.first_visible != other.first_visible {
            Preference::FirstVisibleTarget
        } else if self.completion != other.completion {
            Preference::Duration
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
    pub(crate) fn completion(self, tokens: u32, validation: Duration) -> Option<Duration> {
        self.first_visible
            .checked_add(self.per_token.checked_mul(tokens.saturating_sub(1))?)?
            .checked_add(validation)
    }
}

impl Alternative {
    /// Linear estimate at an arbitrary length. For a qualified comparison,
    /// [`Explanation::ranked_completion_p95`] reports the measured ranking cost.
    pub fn expected_duration(&self, tokens: u32) -> Option<Duration> {
        self.costs?.completion(tokens, self.validation)
    }

    fn qualify(
        &mut self,
        req: &Requirements,
        evidence: Option<&TaskQuality>,
        #[cfg(feature = "backend-llamacpp")] profile: impl FnOnce() -> Option<[u8; 32]>,
    ) {
        let context = self
            .admission
            .as_ref()
            .map(|p| p.snapshot.memory.context_tokens)
            .or(req.context);
        let score = match evidence {
            Some(TaskQuality::All(score)) => Some(ContextScore::Host(*score)),
            Some(TaskQuality::ByContext(scores)) => context.and_then(|n| scores.get(&n).copied()),
            None => None,
        };
        self.quality = match score {
            Some(ContextScore::Host(score)) => Some(score),
            #[cfg(feature = "backend-llamacpp")]
            Some(ContextScore::Reviewed {
                ranking,
                holdout,
                fingerprint,
            }) => {
                if profile() != Some(fingerprint) {
                    self.quality = None;
                    self.reasons.push(Reason::UnqualifiedVariant);
                    return;
                }
                if req.min_quality.is_some_and(|floor| holdout < floor) {
                    self.reasons.push(Reason::HoldoutBelowQualityFloor);
                }
                Some(ranking)
            }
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

    pub(crate) fn evaluate(
        &mut self,
        req: &Requirements,
        evidence: Option<&TaskQuality>,
        #[cfg(feature = "backend-llamacpp")] profile: impl FnOnce() -> Option<[u8; 32]>,
    ) {
        self.qualify(
            req,
            evidence,
            #[cfg(feature = "backend-llamacpp")]
            profile,
        );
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

    fn completion_estimate(
        &self,
        tokens: Option<u32>,
        review: Option<&super::CalibrationReview>,
    ) -> CompletionEstimate {
        if let Some(p95) = review.and_then(|r| r.completion_p95(&self.id)) {
            return CompletionEstimate::MeasuredP95(p95);
        }
        tokens
            .filter(|&n| n > 0)
            .and_then(|tokens| self.expected_duration(tokens))
            .map_or(CompletionEstimate::Unknown, CompletionEstimate::Linear)
    }

    pub(crate) fn compare_windows(
        &self,
        other: &Self,
        req: &Requirements,
        target: Option<Duration>,
    ) -> std::cmp::Ordering {
        let eligibility = |a: &Self| match a.reasons.as_slice() {
            [] => 0,
            [Reason::MemoryLimit] => 1,
            _ => 2,
        };
        eligibility(self).cmp(&eligibility(other)).then_with(|| {
            self.rank(req, None, target)
                .cmp(&other.rank(req, None, target))
        })
    }

    fn rank(
        &self,
        req: &Requirements,
        review: Option<&super::CalibrationReview>,
        target: Option<Duration>,
    ) -> Rank<'_> {
        let first = review
            .and_then(|r| r.visible_p95(&self.id))
            .or_else(|| self.costs.map(|c| c.first_visible));
        let tokens = match target {
            Some(_) => req.expected_output_tokens,
            None => Some(req.expected_output_tokens.unwrap_or(1).max(1)),
        };
        let duration = self.completion_estimate(tokens, review).duration();
        let cost = match req.power {
            Power::Balanced => duration.map(|t| t.as_nanos()),
            Power::Saving => review
                .and_then(|r| r.reply_costs(&self.id))
                .map(|reply| reply.total_energy_microjoules)
                .or_else(|| {
                    self.costs
                        .and_then(|c| c.energy_microjoules)
                        .map(u128::from)
                }),
        };
        Rank {
            first_visible: Lateness::against(req.first_visible_target, first),
            completion: Lateness::against(target, duration),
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

/// Source of the duration compared with a requested completion target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub enum CompletionEstimate {
    MeasuredP95(Duration),
    Linear(Duration),
    Unknown,
}

impl CompletionEstimate {
    pub fn duration(self) -> Option<Duration> {
        match self {
            Self::MeasuredP95(d) | Self::Linear(d) => Some(d),
            Self::Unknown => None,
        }
    }
}

/// Only eligible candidates participate. Missing estimates rank after known times.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct CompletionRanking {
    pub target: Duration,
    pub estimates: BTreeMap<String, CompletionEstimate>,
}

/// A preview of the same frozen decision with optional paired cost evidence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct DetailedExplanation {
    #[serde(flatten)]
    pub plan: Explanation,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibration_evidence: Option<Box<super::CalibrationEvidence>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion: Option<CompletionRanking>,
    /// Training and holdout decisions for an opt-in fresh-session reply plan.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reply_qualification: Option<Box<ReplyQualification>>,
}

impl DetailedExplanation {
    pub(crate) fn new(
        plan: Explanation,
        calibration_evidence: Option<Box<super::CalibrationEvidence>>,
        target: Option<Duration>,
    ) -> Self {
        let completion = plan.completion_ranking(target);
        Self {
            plan,
            calibration_evidence,
            completion,
            reply_qualification: None,
        }
    }
}

impl fmt::Display for DetailedExplanation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.plan.format_preview(f, self.completion.as_ref())?;
        if let Some(evidence) = &self.calibration_evidence {
            write!(f, "{evidence}")?;
        }
        if let Some(gate) = &self.reply_qualification {
            write!(f, "{gate}")?;
        }
        Ok(())
    }
}

/// Advisory comparisons against the same static winner, in baseline candidate order.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct ReplyCatalogReview {
    /// Frozen request, including all rejected candidates and their reasons.
    pub baseline: DetailedExplanation,
    pub max_tokens: usize,
    pub comparisons: Vec<ReplyComparison>,
    /// Best qualified challenger that beat the control. None means no evidence
    /// for switching. Check memory refusals even when there is no suggestion.
    pub suggested_challenger: Option<String>,
}

/// One eligible challenger's result against the baseline winner.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct ReplyComparison {
    /// Applied means the comparison ranked the pair by measured costs.
    /// The original request keeps its static plan.
    pub review: CalibrationReview,
    pub evidence: Option<CalibrationEvidence>,
    /// Projected pair winner after memory checks. None if neither fits or the
    /// challenger lacks a usable key for this limit. A deadline regression
    /// can still veto switching to the projected winner.
    pub selected: Option<String>,
    /// Same windows as the cost evidence, oldest first. Present when the
    /// comparison has evidence and the request sets both deadlines.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deadline_windows: Option<[ReplyDeadlineWindow; 2]>,
}

/// The training review and the independent check of its single suggestion.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct ReplyQualification {
    pub max_tokens: usize,
    pub control_id: String,
    pub suggested_challenger: Option<String>,
    pub comparisons: Vec<ReplyComparison>,
    pub holdout: Option<ReplyComparison>,
    pub outcome: ReplyQualificationOutcome,
}

impl fmt::Display for ReplyQualification {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Reply qualification  {:?}, cap {} tokens, control {}, suggestion {}",
            self.outcome,
            self.max_tokens,
            self.control_id,
            self.suggested_challenger.as_deref().unwrap_or("none")
        )?;
        for row in &self.comparisons {
            row.format_deadlines(f, "Training")?;
        }
        if let Some(row) = &self.holdout {
            let selected = row.selected.as_deref().unwrap_or("none");
            match row.review.recommendation {
                Recommendation::RankByReply { .. } if row.deadline_regressed() => {
                    writeln!(f, "Holdout  RankByReply, projected {selected}")?
                }
                Recommendation::RankByReply { .. } => {
                    writeln!(f, "Holdout  RankByReply, selected {selected}")?
                }
                reason => writeln!(f, "Holdout  {reason:?}, selected {selected}")?,
            }
            row.format_deadlines(f, "Holdout")?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub enum ReplyQualificationOutcome {
    NoSuggestion,
    HoldoutRejected,
    Qualified,
}

pub(crate) struct ReplyReview {
    pub(crate) review: ReplyCatalogReview,
    control_key: CalibrationKey,
    suggestion: Option<DetailedExplanation>,
}

impl ReplyReview {
    pub(crate) fn new(
        baseline: DetailedExplanation,
        table: &Calibration,
        max_tokens: usize,
        target: Option<Duration>,
        key: impl Fn(&str) -> crate::Result<CalibrationKey>,
    ) -> crate::Result<Self> {
        let plan = &baseline.plan;
        let control = plan.winner(target).ok_or_else(|| {
            crate::Error::InvalidRequest("reply review needs an eligible control".into())
        })?;
        let control_key = key(&control.id)?;
        let mut comparisons = Vec::new();
        let mut best = None;
        let mut suggestion = None;
        for challenger in plan.eligible().filter(|a| a.id != control.id) {
            let Ok(challenger_key) = key(&challenger.id) else {
                comparisons.push(ReplyComparison::incompatible(control, challenger));
                continue;
            };
            let (comparison, projected) = ReplyComparison::project(
                table,
                plan,
                (control, control_key),
                (challenger, challenger_key),
                max_tokens,
                target,
            );
            if let Some(projected) = projected {
                let rank = challenger.rank(&plan.requirements, Some(&comparison.review), target);
                if best.as_ref().is_none_or(|prior| rank < *prior) {
                    best = Some(rank);
                    suggestion = Some(DetailedExplanation::new(
                        projected,
                        comparison.evidence.map(Box::new),
                        target,
                    ));
                }
            }
            comparisons.push(comparison);
        }
        let suggested_challenger = best.map(|rank| rank.id.to_owned());
        Ok(Self {
            review: ReplyCatalogReview {
                baseline,
                max_tokens,
                comparisons,
                suggested_challenger,
            },
            control_key,
            suggestion,
        })
    }

    pub(crate) fn qualify(
        self,
        table: &Calibration,
        key: impl Fn(&str) -> crate::Result<CalibrationKey>,
    ) -> crate::Result<DetailedExplanation> {
        use ReplyQualificationOutcome::*;
        let ReplyCatalogReview {
            baseline,
            max_tokens,
            comparisons,
            suggested_challenger,
        } = self.review;
        let target = baseline.completion.as_ref().map(|ranking| ranking.target);
        let control = baseline.plan.winner(target).expect("review has a control");
        let control_id = control.id.clone();
        let holdout_key = key(&control_id)?;
        let snapshot = &control
            .admission
            .as_ref()
            .expect("eligible control")
            .snapshot;
        if [self.control_key, holdout_key].into_iter().any(|k| {
            table
                .memory_peaks(k)
                .is_some_and(|peaks| peaks.exceeds(snapshot))
        }) {
            return Err(crate::Error::InvalidRequest(
                "reply control exceeds a measured memory limit".into(),
            ));
        }
        let (mut decision, holdout, outcome) = if let Some(training) = self.suggestion {
            let id = training.plan.selected().expect("suggestion has a winner");
            let challenger = baseline
                .plan
                .eligible()
                .find(|a| a.id == id)
                .expect("eligible suggestion");
            let (row, projected) = ReplyComparison::project(
                table,
                &baseline.plan,
                (control, holdout_key),
                (challenger, key(id)?),
                max_tokens,
                target,
            );
            if projected.is_some() {
                (training, Some(row), Qualified)
            } else {
                (baseline, Some(row), HoldoutRejected)
            }
        } else {
            (baseline, None, NoSuggestion)
        };
        decision.reply_qualification = Some(Box::new(ReplyQualification {
            max_tokens,
            control_id,
            suggested_challenger,
            comparisons,
            holdout,
            outcome,
        }));
        Ok(decision)
    }
}

impl ReplyComparison {
    /// Whether the challenger met both deadlines on fewer replies in either
    /// window. Returns false when there is no paired deadline evidence.
    pub fn deadline_regressed(&self) -> bool {
        self.deadline_windows
            .as_ref()
            .is_some_and(|windows| windows.iter().any(|w| w.challenger.both < w.control.both))
    }

    fn format_deadlines(&self, f: &mut fmt::Formatter<'_>, stage: &str) -> fmt::Result {
        let Some(windows) = &self.deadline_windows else {
            return Ok(());
        };
        writeln!(
            f,
            "{stage} deadline hits with setup ({} -> {})",
            self.review.control_id, self.review.challenger_id
        )?;
        for (i, w) in windows.iter().enumerate() {
            writeln!(
                f,
                "Window {}   first visible {} -> {}   completion {} -> {}   both {} -> {}",
                i + 1,
                w.control.first_visible,
                w.challenger.first_visible,
                w.control.completion,
                w.challenger.completion,
                w.control.both,
                w.challenger.both
            )?;
        }
        if self.challenger_won() && self.deadline_regressed() {
            writeln!(f, "{stage} veto   fewer replies met both deadlines")?;
        }
        Ok(())
    }

    fn challenger_won(&self) -> bool {
        self.review.applied && self.selected.as_ref() == Some(&self.review.challenger_id)
    }

    fn project(
        table: &Calibration,
        baseline: &Explanation,
        (control, control_key): (&Alternative, CalibrationKey),
        (challenger, challenger_key): (&Alternative, CalibrationKey),
        max_tokens: usize,
        target: Option<Duration>,
    ) -> (Self, Option<Explanation>) {
        let pair = Pair::new(
            table,
            (&control.id, control_key),
            (&challenger.id, challenger_key),
            baseline.requirements.first_visible_target,
            PairMode::Replies { max_tokens },
        );
        let mut plan = Explanation {
            version: baseline.version,
            pinned: baseline.pinned,
            host: baseline.host,
            requirements: baseline.requirements.clone(),
            candidates: vec![control.clone(), challenger.clone()],
            calibration: None,
        };
        for candidate in &mut plan.candidates {
            candidate.outranked_by = None;
        }
        pair.evaluate(&mut plan, target);
        plan.explain_ranking(target);
        let evidence = pair.evidence_for(&plan).map(|e| *e);
        let deadlines = baseline.requirements.first_visible_target.zip(target);
        let deadline_windows = match deadlines {
            Some((first, completion)) if evidence.is_some() => {
                table.reply_deadline_windows(control_key, challenger_key, first, completion)
            }
            _ => None,
        };
        let comparison = Self {
            selected: plan.selected().map(str::to_owned),
            evidence,
            deadline_windows,
            review: plan
                .calibration
                .clone()
                .expect("pair evaluation records a review"),
        };
        let qualified = comparison.challenger_won()
            && (deadlines.is_none() || comparison.deadline_windows.is_some())
            && !comparison.deadline_regressed();
        (comparison, qualified.then_some(plan))
    }

    fn incompatible(control: &Alternative, challenger: &Alternative) -> Self {
        Self {
            review: CalibrationReview {
                control_id: control.id.clone(),
                challenger_id: challenger.id.clone(),
                control: None,
                challenger: None,
                recommendation: Recommendation::Incompatible,
                applied: false,
            },
            evidence: None,
            selected: None,
            deadline_windows: None,
        }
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
    pub(crate) fn completion_ranking(&self, target: Option<Duration>) -> Option<CompletionRanking> {
        target.map(|target| CompletionRanking {
            target,
            estimates: self
                .eligible()
                .map(|a| {
                    (
                        a.id.clone(),
                        a.completion_estimate(
                            self.requirements.expected_output_tokens,
                            self.calibration.as_ref(),
                        ),
                    )
                })
                .collect(),
        })
    }

    /// Whole-turn p95 used to rank a calibrated request in balanced mode.
    pub fn ranked_completion_p95(&self, id: &str) -> Option<Duration> {
        if self.requirements.power == Power::Saving {
            return None;
        }
        self.calibration.as_ref()?.completion_p95(id)
    }

    pub(crate) fn explain_ranking(&mut self, target: Option<Duration>) {
        let Some(best) = self.winner(target).cloned() else {
            return;
        };
        let req = &self.requirements;
        let review = self.calibration.as_ref();
        let rank = best.rank(req, review, target);
        for candidate in &mut self.candidates {
            if candidate.id != best.id
                && candidate.reasons.is_empty()
                && candidate.admission.is_some()
            {
                candidate.outranked_by =
                    Some(rank.difference(&candidate.rank(req, review, target), req.power));
            }
        }
    }

    pub fn selected(&self) -> Option<&str> {
        let mut eligible = self.eligible().filter(|a| a.outranked_by.is_none());
        let best = eligible.next()?;
        if eligible.next().is_none() {
            return Some(&best.id);
        }
        self.winner(None).map(|a| a.id.as_str())
    }

    fn eligible(&self) -> impl Iterator<Item = &Alternative> {
        self.candidates
            .iter()
            .filter(|a| a.reasons.is_empty() && a.admission.is_some())
    }

    pub(super) fn winner(&self, target: Option<Duration>) -> Option<&Alternative> {
        self.eligible()
            .min_by_key(|a| a.rank(&self.requirements, self.calibration.as_ref(), target))
    }
}

impl fmt::Display for Explanation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.format_preview(f, None)
    }
}

impl Explanation {
    pub(super) fn format_preview(
        &self,
        f: &mut fmt::Formatter<'_>,
        completion: Option<&CompletionRanking>,
    ) -> fmt::Result {
        writeln!(f, "Selected  {}", self.selected().unwrap_or("none"))?;
        if let Some(Task::Workload(id)) = self.requirements.task {
            writeln!(f, "Workload  {id}")?;
        }
        if let Some(tokens) = self.requirements.expected_output_tokens {
            writeln!(f, "Expected output  {tokens} tokens")?;
        }
        if let Some(goal) = completion {
            if let Some(target) = self.requirements.first_visible_target {
                writeln!(f, "First visible target  {target:?}")?;
            }
            writeln!(f, "Completion target  {:?}", goal.target)?;
        }
        if let Some(review) = &self.calibration {
            if let super::Recommendation::RankByReply {
                max_tokens,
                samples_per_variant,
                ..
            } = review.recommendation
            {
                write!(
                    f,
                    "Calibration RankByReply, cap {max_tokens} tokens, applied {}, successful trials {samples_per_variant} / {samples_per_variant}",
                    review.applied
                )?;
            } else {
                write!(
                    f,
                    "Calibration {:?}, applied {}",
                    review.recommendation, review.applied
                )?;
                if review.control.is_some() || review.challenger.is_some() {
                    write!(
                        f,
                        ", successful trials {} / {}",
                        review.control.map_or(0, |e| e.successes),
                        review.challenger.map_or(0, |e| e.successes)
                    )?;
                }
            }
            writeln!(
                f,
                " (control {} -> challenger {})",
                review.control_id, review.challenger_id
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
            let reply = self.calibration.as_ref().and_then(|r| r.reply_costs(&a.id));
            if let Some(reply) = reply {
                writeln!(
                    f,
                    "Measured first visible p95 {:?}, total energy {} µJ",
                    Duration::from_micros(reply.first_visible_p95_us),
                    reply.total_energy_microjoules
                )?;
            } else if let Some(cost) = a.costs {
                writeln!(
                    f,
                    "First visible {:?}, per token {:?}, energy (µJ) {:?}",
                    cost.first_visible, cost.per_token, cost.energy_microjoules
                )?;
            }
            if let Some(goal) = completion {
                if let Some(estimate) = goal.estimates.get(&a.id) {
                    match estimate {
                        CompletionEstimate::MeasuredP95(d) => {
                            writeln!(f, "Measured completion p95 {d:?}")?
                        }
                        CompletionEstimate::Linear(d) => writeln!(f, "Expected completion {d:?}")?,
                        CompletionEstimate::Unknown => writeln!(f, "Completion unknown")?,
                    }
                    if let Some(d) = estimate.duration() {
                        writeln!(f, "Completion late by {:?}", d.saturating_sub(goal.target))?;
                    }
                }
            } else if let Some(duration) = reply
                .map(|r| Duration::from_micros(r.completion_p95_us))
                .or_else(|| self.ranked_completion_p95(&a.id))
            {
                writeln!(f, "Measured completion p95 {duration:?}")?;
            } else if let Some(tokens) = self.requirements.expected_output_tokens.filter(|n| *n > 0)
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
