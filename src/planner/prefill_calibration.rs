use super::{
    Calibration, CalibrationEvidence, CalibrationKey, ExecutionAnalysis, FIRST_TEXT_BATCH,
    GenerationContext, History, Measurement, Outcome, PrefillPolicy, PrefillStats, Recommendation,
    RequestId, calibration::HISTORY,
};
use crate::{Error, Model, Priority, Result, kv::KvReuse};
use serde::Serialize;
use std::{
    collections::VecDeque,
    sync::{Arc, Weak},
};

/// Latency metric compared alongside per-turn energy for adaptive prefill.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub enum PrefillObjective {
    /// Time to the first visible text delivery.
    #[default]
    FirstText,
    /// Elapsed time through the end of the turn, including decode.
    Completion,
}

/// Outcome of comparing the selected latency metric and per-turn energy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub enum PrefillRecommendation {
    Incompatible,
    InsufficientEvidence,
    Unreliable,
    UnmeasuredEnergy,
    KeepControl,
    Candidate,
}

/// Two rolling windows of matched, synchronized CPU or Metal prompt trials.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct PrefillReview {
    #[serde(skip)]
    pub(crate) residency_generation: u64,
    pub objective: PrefillObjective,
    pub pairs: usize,
    /// The accepted pairs used CPU-only contexts.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub measured_on_cpu: bool,
    /// Observed allocation for independent generations. Absent for conversations.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generation_context: Option<GenerationContext>,
    /// Delivery shared by all measured one-shot pairs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delivery: Option<super::Delivery>,
    pub recommendation: PrefillRecommendation,
    pub power_saving: Option<bool>,
    /// Full context at the start of decode, including retained tokens.
    pub prompt_tokens: u32,
    pub retained_tokens: u32,
    pub output_cap: Option<usize>,
    /// Longest FirstText batch across all retained trials.
    pub max_step_us: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Workload {
    delivery: Option<super::Delivery>,
    generation_context: Option<GenerationContext>,
    cpu: bool,
    prompt: u32,
    retained: u32,
    cap: u32,
}

/// Local to one resident model, power mode and workload. Recording never
/// submits a request or persists observations.
pub struct PrefillCalibration {
    history: Weak<History>,
    model_id: u64,
    residency_generation: u64,
    power_saving: Option<bool>,
    objective: PrefillObjective,
    workload: Option<Workload>,
    last: Option<RequestId>,
    table: Calibration,
    maxima: VecDeque<u64>,
}

fn invalid() -> Error {
    Error::InvalidRequest("expected fresh, matched adaptive CPU or Metal prefill trials".into())
}

impl PrefillCalibration {
    /// Enable execution history and retain both reports through slot release.
    pub fn new(model: &Model) -> Result<Self> {
        let history = model.history().ok_or_else(|| {
            Error::InvalidRequest("prefill calibration requires request history".into())
        })?;
        Ok(Self {
            history: Arc::downgrade(history),
            model_id: model.id().0,
            residency_generation: model.loaded().residency_generation(),
            power_saving: model.runtime().host_state().power_saving,
            objective: PrefillObjective::default(),
            workload: None,
            last: None,
            table: Calibration::new(2),
            maxima: VecDeque::new(),
        })
    }

    /// Select the latency metric for future reviews without discarding trials
    /// or changing reviews already captured by requests.
    pub fn set_objective(&mut self, objective: PrefillObjective) {
        self.objective = objective;
    }

    /// Discard evidence while keeping previously consumed IDs ineligible.
    pub fn reset(&mut self) {
        self.table.reset();
        self.maxima.clear();
        self.workload = None;
    }

    /// Record two explicit trials from this runtime in either execution order.
    /// Both IDs must follow all previously recorded IDs. Energy is per turn,
    /// in Responsive, FirstText order. Acceptance attests matching inputs,
    /// retained prefix and settings, equivalent output quality, and acceptable
    /// memory use. Reports contain token counts only. Rejection or failure
    /// clears prior evidence.
    pub fn record_pair(
        &mut self,
        responsive: RequestId,
        first_text: RequestId,
        accepted: bool,
        energy_microjoules: Option<[u64; 2]>,
    ) -> Result<()> {
        if !accepted {
            self.reset();
            self.last = self.last.max(Some(responsive.max(first_text)));
            return Err(invalid());
        }
        let history = self.history.upgrade().ok_or_else(invalid)?;
        let a = history.analysis(responsive).ok_or_else(invalid)?;
        let b = history.analysis(first_text).ok_or_else(invalid)?;
        self.record_trials(&a, &b, energy_microjoules)
    }

    fn record_trials(
        &mut self,
        a: &ExecutionAnalysis,
        b: &ExecutionAnalysis,
        energy_microjoules: Option<[u64; 2]>,
    ) -> Result<()> {
        let responsive = a.report.request_id;
        let first_text = b.report.request_id;
        if responsive == first_text || self.last.is_some_and(|id| responsive.min(first_text) <= id)
        {
            return Err(invalid());
        }
        let trials = [a, b];
        if trials.iter().any(|t| {
            t.report.plan.model_id != self.model_id
                || t.schedule
                    .is_none_or(|s| s.residency_generation != self.residency_generation)
        }) {
            return Err(invalid());
        }
        let last = Some(responsive.max(first_text));
        if trials.iter().any(|t| {
            t.failure_code.is_some() || !matches!(t.report.outcome, Outcome::Stop | Outcome::Length)
        }) {
            self.reset();
            self.last = last;
            return Err(invalid());
        }
        let prompt = a.report.prompt_tokens.ok_or_else(invalid)?;
        let retained = match a.report.kv_reuse {
            Some(KvReuse::Cold) => 0,
            Some(KvReuse::WarmAppend(n)) if n > 0 => u32::try_from(n).map_err(|_| invalid())?,
            _ => return Err(invalid()),
        };
        let cap = a
            .report
            .plan
            .max_tokens
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(invalid)?;
        let workload = Workload {
            generation_context: a.generation_context(),
            delivery: a.schedule.and_then(|s| s.delivery),
            cpu: a.prefill.ok_or_else(invalid)?.measured_on_cpu,
            prompt,
            retained,
            cap,
        };
        let remaining = prompt.checked_sub(retained).ok_or_else(invalid)?;
        if remaining == 0
            || cap == 0
            || self.workload.is_some_and(|w| w != workload)
            || b.generation_context() != workload.generation_context
            || b.schedule.and_then(|s| s.delivery) != workload.delivery
            || (workload.generation_context.is_some() && retained != 0)
            || b.report.prompt_tokens != Some(prompt)
            || b.report.kv_reuse != a.report.kv_reuse
            || workload.cpu != b.prefill.ok_or_else(invalid)?.measured_on_cpu
            || b.report.plan.max_tokens != Some(cap as usize)
            || a.report.completion_tokens.is_none_or(|n| n > cap)
            || a.schedule.map(|s| s.host) != b.schedule.map(|s| s.host)
            || energy_microjoules.is_some_and(|e| e.contains(&0))
        {
            return Err(invalid());
        }
        if b.report.outcome != a.report.outcome
            || b.report.completion_tokens != a.report.completion_tokens
        {
            self.reset();
            self.last = last;
            return Err(invalid());
        }
        let (left, _) = self.measure(
            a,
            PrefillPolicy::Responsive,
            remaining,
            energy_microjoules.map(|e| e[0]),
        )?;
        let (right, max) = self.measure(
            b,
            PrefillPolicy::FirstText,
            remaining,
            energy_microjoules.map(|e| e[1]),
        )?;
        self.workload = Some(workload);
        self.table.record(self.key(false), left)?;
        self.table.record(self.key(true), right)?;
        if self.maxima.len() == HISTORY {
            self.maxima.pop_front();
        }
        self.maxima.push_back(max);
        self.last = last;
        Ok(())
    }

    fn measure(
        &self,
        trial: &ExecutionAnalysis,
        policy: PrefillPolicy,
        remaining: u32,
        energy: Option<u64>,
    ) -> Result<(Measurement, u64)> {
        let r = &trial.report;
        let schedule = trial.schedule.ok_or_else(invalid)?;
        let stats = trial.prefill.ok_or_else(invalid)?;
        if !schedule.prefill_trial
            || schedule.checked_json
            || trial.generation_context() != schedule.projected_context()
            || schedule.lookup_requested()
            || schedule.prefill_fallback.is_some()
            || schedule.prefill_policy != policy
            || schedule.host.power_saving != self.power_saving
            || !schedule.prewarm_allowed
            || schedule.adaptive_prefill_limit.is_some()
            || r.plan.priority != Priority::Foreground
            || r.plan.requires_restore
            || r.plan.full_context
            || r.plan.grammar
            || trial.controller.slot_released_us.is_none()
            || trial
                .yields
                .is_none_or(|y| y.host_us != 0 || y.gpu_permit_us != 0 || y.other_turn_us != 0)
            || trial
                .decode
                .is_none_or(|d| d.pulls == 0 || d.draft.is_some())
            || !fully_measured(stats, policy, remaining, r.kv_reuse)
        {
            return Err(invalid());
        }
        if r.first_reasoning_us.is_some()
            || r.first_visible_us.is_none_or(|us| us < stats.max_step_us)
        {
            return Err(invalid());
        }
        let Some(measurement @ Measurement::Success(_)) =
            Measurement::whole_reply(r, true, 0, energy)
        else {
            return Err(invalid());
        };
        Ok((measurement, stats.max_step_us))
    }

    fn key(&self, first_text: bool) -> CalibrationKey {
        CalibrationKey {
            environment: [0; 32],
            workload: [0; 32],
            variant: [u8::from(first_text); 32],
            context_tokens: self.workload.map_or(0, |w| w.prompt),
            output_tokens: self.workload.map_or(0, |w| w.cap),
            warm: self.workload.is_some_and(|w| w.retained > 0),
            power_saving: self.power_saving == Some(true),
        }
    }

    /// Both latency metrics and energy for matched Responsive and FirstText
    /// trials, independent of the selected objective.
    pub fn evidence(&self) -> std::result::Result<CalibrationEvidence, Recommendation> {
        self.table.matched_evidence(self.key(false), self.key(true))
    }

    pub fn review(&self) -> PrefillReview {
        let recommendation = self
            .evidence()
            .map(|e| match self.objective {
                PrefillObjective::FirstText => e.first_visible_recommendation(),
                PrefillObjective::Completion => e.recommendation(),
            })
            .unwrap_or_else(|reason| reason);
        PrefillReview {
            residency_generation: self.residency_generation,
            objective: self.objective,
            pairs: self.maxima.len(),
            generation_context: self.workload.and_then(|w| w.generation_context),
            delivery: self.workload.and_then(|w| w.delivery),
            measured_on_cpu: self.workload.is_some_and(|w| w.cpu),
            recommendation: match recommendation {
                Recommendation::Incompatible => PrefillRecommendation::Incompatible,
                Recommendation::InsufficientEvidence => PrefillRecommendation::InsufficientEvidence,
                Recommendation::Unreliable | Recommendation::MemoryLimit { .. } => {
                    PrefillRecommendation::Unreliable
                }
                Recommendation::UnmeasuredEnergy => PrefillRecommendation::UnmeasuredEnergy,
                Recommendation::KeepControl => PrefillRecommendation::KeepControl,
                Recommendation::Candidate
                | Recommendation::RankByFirstVisible { .. }
                | Recommendation::RankByReply { .. } => PrefillRecommendation::Candidate,
            },
            power_saving: self.power_saving,
            prompt_tokens: self.workload.map_or(0, |w| w.prompt),
            retained_tokens: self.workload.map_or(0, |w| w.retained),
            output_cap: self.workload.map(|w| w.cap as usize),
            max_step_us: self.maxima.iter().copied().max().unwrap_or_default(),
        }
    }

    pub(crate) fn snapshot(&self, model: &Model) -> PrefillReview {
        let mut review = self.review();
        if model.id().0 != self.model_id
            || model.loaded().residency_generation() != self.residency_generation
            || model.runtime().host_state().power_saving != self.power_saving
            || model
                .history()
                .is_none_or(|h| !self.history.ptr_eq(&Arc::downgrade(h)))
        {
            review.recommendation = PrefillRecommendation::Incompatible;
        }
        review
    }
}

fn fully_measured(
    stats: PrefillStats,
    policy: PrefillPolicy,
    remaining: u32,
    reuse: Option<KvReuse>,
) -> bool {
    if stats.steps == 0
        || stats.max_step_us == 0
        || stats.fallback.is_some()
        || stats.limited_requests != 0
        || stats.adaptive_steps != stats.steps
        || stats.measured_steps != stats.steps
        || stats.measured_tokens != remaining as usize
    {
        return false;
    }
    let split = match reuse {
        Some(KvReuse::WarmAppend(n)) if !stats.measured_on_cpu => {
            super::schedule::warm_split(n, remaining as usize)
        }
        _ => None,
    };
    match policy {
        PrefillPolicy::Responsive if stats.first_text_requests == 0 => match split {
            Some(_) => stats.steps == 1 && stats.batch_tokens() == [remaining as usize],
            None => stats.steps > 1,
        },
        PrefillPolicy::FirstText if stats.first_text_requests == stats.steps => match split {
            Some(batches) => stats.steps == 2 && stats.batch_tokens() == batches,
            None => {
                stats.max_adaptive_tokens == (remaining as usize).min(FIRST_TEXT_BATCH)
                    && stats.steps == u64::from(remaining.div_ceil(FIRST_TEXT_BATCH as u32))
            }
        },
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planning::{ControllerTiming, DecodeStats, ExecutionReport, HostState, TurnPlan};

    fn trial(history: &History, policy: PrefillPolicy) -> ExecutionAnalysis {
        let fast = policy == PrefillPolicy::FirstText;
        let mut schedule = HostState::default()
            .schedule()
            .for_prefill(policy, Priority::Foreground);
        schedule.prefill_trial = true;
        let steps = if fast { 2 } else { 8 };
        ExecutionAnalysis {
            version: 1,
            report: ExecutionReport {
                version: 1,
                request_id: history.next(),
                plan: TurnPlan {
                    priority: Priority::Foreground,
                    has_start_deadline: false,
                    version: 1,
                    model_id: 1,
                    session_revision: 1,
                    active_messages: 2,
                    staged_messages: 1,
                    max_tokens: Some(4),
                    full_context: false,
                    grammar: false,
                    requires_restore: false,
                    load: None,
                },
                outcome: Outcome::Length,
                elapsed_us: if fast { 3000 } else { 2000 },
                queue_delay_us: Some(100),
                first_visible_us: Some(if fast { 900 } else { 1000 }),
                first_reasoning_us: None,
                first_tool_call_us: None,
                text_events: 4,
                longest_text_gap_us: None,
                backend_first_token_us: None,
                prompt_tokens: Some(1124),
                completion_tokens: Some(4),
                kv_reuse: Some(KvReuse::WarmAppend(1024)),
            },
            #[cfg(feature = "validation")]
            validation: None,
            failure_code: None,
            emergency_action: None,
            load: None,
            native: Default::default(),
            controller: ControllerTiming {
                slot_released_us: Some(3100),
                ..Default::default()
            },
            #[cfg(feature = "backend-llamacpp")]
            retained_boundary: None,
            schedule: Some(schedule),
            prefill: Some(PrefillStats {
                steps,
                max_step_us: 100,
                first_text_requests: if fast { steps } else { 0 },
                adaptive_steps: steps,
                max_adaptive_tokens: if fast { 64 } else { 16 },
                measured_steps: steps,
                measured_tokens: 100,
                ..Default::default()
            }),
            decode: Some(DecodeStats {
                pulls: 5,
                ..Default::default()
            }),
            yields: Some(Default::default()),
            resume: None,
            draft_at_dispatch: None,
            draft: None,
        }
    }

    fn profile(history: &Arc<History>) -> PrefillCalibration {
        PrefillCalibration {
            history: Arc::downgrade(history),
            model_id: 1,
            residency_generation: 0,
            power_saving: None,
            objective: PrefillObjective::default(),
            workload: None,
            last: None,
            table: Calibration::new(2),
            maxima: VecDeque::new(),
        }
    }

    #[test]
    fn both_windows_need_energy_and_compare_first_text_even_with_slower_decode() {
        use PrefillRecommendation::*;
        let history = History::new(2).unwrap();
        let mut calibration = profile(&history);
        for i in 0..=HISTORY {
            let mut b = trial(&history, PrefillPolicy::FirstText);
            let a = trial(&history, PrefillPolicy::Responsive);
            if i == 0 {
                b.prefill.as_mut().unwrap().max_step_us = 300;
            }
            calibration
                .record_trials(&a, &b, (i > 0).then_some([100, 105]))
                .unwrap();
            let review = calibration.review();
            if i + 1 < HISTORY {
                assert_eq!(review.recommendation, InsufficientEvidence);
            } else if i + 1 == HISTORY {
                assert_eq!(review.recommendation, UnmeasuredEnergy);
                assert_eq!(review.max_step_us, 300);
                assert_eq!(
                    calibration.evidence(),
                    Err(Recommendation::UnmeasuredEnergy)
                );
            } else {
                assert_eq!(review.recommendation, Candidate);
                assert_eq!(review.max_step_us, 100);
                assert_eq!(review.pairs, HISTORY);
            }
        }
        let a = trial(&history, PrefillPolicy::Responsive);
        let b = trial(&history, PrefillPolicy::FirstText);
        assert!(
            calibration
                .record_pair(a.report.request_id, b.report.request_id, false, None)
                .is_err()
        );
        assert_eq!(calibration.review().pairs, 0);
        assert!(calibration.record_trials(&a, &b, None).is_err());
    }

    #[test]
    fn merged_deliveries_count_for_prefill_but_hidden_work_does_not() {
        let history = History::new(2).unwrap();
        let mut calibration = profile(&history);
        for _ in 0..HISTORY {
            let mut a = trial(&history, PrefillPolicy::Responsive);
            let mut b = trial(&history, PrefillPolicy::FirstText);
            a.report.text_events = 2;
            b.report.text_events = 2;
            b.report.first_reasoning_us = Some(500);
            assert!(calibration.record_trials(&a, &b, None).is_err());
            b.report.first_reasoning_us = None;
            calibration.record_trials(&a, &b, Some([100, 100])).unwrap();
        }
        assert_eq!(
            calibration.review().recommendation,
            PrefillRecommendation::Candidate
        );
        calibration.set_objective(PrefillObjective::Completion);
        assert_eq!(
            calibration.review().recommendation,
            PrefillRecommendation::KeepControl
        );
    }

    #[test]
    fn switching_objectives_reuses_both_windows_and_preserves_frozen_review() {
        use crate::planning::PrefillRequest;
        use std::time::Duration;
        let history = History::new(2).unwrap();
        let mut calibration = profile(&history);
        for _ in 0..HISTORY {
            let a = trial(&history, PrefillPolicy::Responsive);
            let b = trial(&history, PrefillPolicy::FirstText);
            calibration.record_trials(&a, &b, Some([100, 105])).unwrap();
        }
        let evidence = calibration.evidence().unwrap();
        for window in evidence.windows {
            assert_eq!(window.control.first_visible_p95_us, 1000);
            assert_eq!(window.challenger.first_visible_p95_us, 900);
            assert_eq!(window.control.completion_p95_us, 2000);
            assert_eq!(window.challenger.completion_p95_us, 3000);
        }
        let initial = calibration.review();
        assert_eq!(initial.objective, PrefillObjective::FirstText);
        assert_eq!(initial.recommendation, PrefillRecommendation::Candidate);
        let plan = HostState::default().schedule().for_request(
            PrefillRequest::Calibrated(initial, Duration::from_micros(100)),
            Priority::Foreground,
            true,
            Some(4),
        );
        calibration.set_objective(PrefillObjective::Completion);
        let review = calibration.review();
        assert_eq!(review.objective, PrefillObjective::Completion);
        assert_eq!(review.recommendation, PrefillRecommendation::KeepControl);
        assert_eq!(calibration.evidence().unwrap(), evidence);
        assert_eq!(plan.prefill_review, Some(initial));
        assert_eq!(plan.prefill_policy, PrefillPolicy::FirstText);
    }

    #[test]
    fn energy_gain_allows_only_five_percent_regression_on_selected_latency() {
        let history = History::new(2).unwrap();
        let mut calibration = profile(&history);
        calibration.set_objective(PrefillObjective::Completion);
        for _ in 0..HISTORY {
            let a = trial(&history, PrefillPolicy::Responsive);
            let mut b = trial(&history, PrefillPolicy::FirstText);
            b.report.first_visible_us = Some(1051);
            b.report.elapsed_us = 2100;
            calibration.record_trials(&a, &b, Some([100, 90])).unwrap();
        }
        assert_eq!(
            calibration.review().recommendation,
            PrefillRecommendation::Candidate
        );
        calibration.set_objective(PrefillObjective::FirstText);
        assert_eq!(
            calibration.review().recommendation,
            PrefillRecommendation::KeepControl
        );
    }

    #[test]
    fn warm_split_requires_an_exact_control_and_both_measured_batches() {
        let history = History::new(2).unwrap();
        let mut profile = profile(&history);
        let make = |policy, counts: &[usize]| {
            let mut t = trial(&history, policy);
            t.report.prompt_tokens = Some(2090);
            t.report.kv_reuse = Some(KvReuse::WarmAppend(2048));
            let mut stats = PrefillStats::default();
            for &count in counts {
                stats.observe(t.schedule.unwrap(), 100, Some(count));
            }
            t.prefill = Some(stats);
            t
        };
        for (left, right) in [
            (&[42][..], &[42][..]),
            (&[42], &[10, 32]),
            (&[42], &[31, 11]),
            (&[32, 10], &[32, 10]),
            (&[42], &[32, 9]),
        ] {
            let a = make(PrefillPolicy::Responsive, left);
            let b = make(PrefillPolicy::FirstText, right);
            assert!(profile.record_trials(&a, &b, Some([100, 100])).is_err());
        }
        assert_eq!(profile.review().pairs, 0);
        let a = make(PrefillPolicy::Responsive, &[42]);
        let b = make(PrefillPolicy::FirstText, &[32, 10]);
        profile.record_trials(&a, &b, Some([100, 100])).unwrap();
        assert_eq!(profile.review().pairs, 1);
    }

    #[test]
    fn cpu_profile_rejects_mixed_pairs_and_later_metal_evidence() {
        let history = History::new(2).unwrap();
        let mut profile = profile(&history);
        let arm = |policy, cpu| {
            let mut t = trial(&history, policy);
            t.prefill.as_mut().unwrap().measured_on_cpu = cpu;
            t
        };
        for (left, right, accepted) in [
            (true, false, false),
            (true, true, true),
            (false, false, false),
        ] {
            let a = arm(PrefillPolicy::Responsive, left);
            let b = arm(PrefillPolicy::FirstText, right);
            assert_eq!(
                profile.record_trials(&a, &b, Some([100, 105])).is_ok(),
                accepted
            );
        }
        assert_eq!(profile.review().pairs, 1);
        assert!(profile.review().measured_on_cpu);
        profile.reset();
        assert!(!profile.review().measured_on_cpu);
    }

    #[test]
    fn short_prompt_needs_a_real_difference_in_measured_batches() {
        let history = History::new(2).unwrap();
        let mut profile = profile(&history);
        let pair = |retained: u32, remaining: u32, responsive_steps| {
            let make = |policy, steps| {
                let mut t = trial(&history, policy);
                t.report.prompt_tokens = Some(retained + remaining);
                t.report.kv_reuse = Some(if retained == 0 {
                    KvReuse::Cold
                } else {
                    KvReuse::WarmAppend(retained as usize)
                });
                let s = t.prefill.as_mut().unwrap();
                s.steps = steps;
                s.measured_steps = steps;
                s.adaptive_steps = steps;
                s.first_text_requests = if policy == PrefillPolicy::FirstText {
                    steps
                } else {
                    0
                };
                s.measured_tokens = remaining as usize;
                s.max_adaptive_tokens = if steps == 1 { remaining as usize } else { 24 };
                t
            };
            (
                make(PrefillPolicy::Responsive, responsive_steps),
                make(PrefillPolicy::FirstText, 1),
            )
        };
        for (retained, remaining) in [(0, 32), (1024, 48), (1024, 64)] {
            let (a, b) = pair(retained, remaining, 1);
            assert!(profile.record_trials(&a, &b, Some([100, 105])).is_err());
        }
        let (a, mut b) = pair(0, 48, 3);
        b.prefill.as_mut().unwrap().max_adaptive_tokens = 47;
        assert!(profile.record_trials(&a, &b, Some([100, 105])).is_err());
        for _ in 0..HISTORY {
            let (a, b) = pair(0, 48, 3);
            profile.record_trials(&a, &b, Some([100, 105])).unwrap();
        }
        let review = profile.review();
        assert_eq!(review.recommendation, PrefillRecommendation::Candidate);
        assert_eq!((review.retained_tokens, review.prompt_tokens), (0, 48));
    }

    #[test]
    fn outcome_mismatch_invalidates_prior_pairs() {
        let history = History::new(2).unwrap();
        let mut calibration = profile(&history);
        let mut pair = |outcome| {
            let a = trial(&history, PrefillPolicy::Responsive);
            let mut b = trial(&history, PrefillPolicy::FirstText);
            b.report.outcome = outcome;
            calibration.record_trials(&a, &b, None)
        };
        pair(Outcome::Length).unwrap();
        assert!(pair(Outcome::Stop).is_err());
        assert_eq!(calibration.review().pairs, 0);
    }

    #[test]
    fn require_matched_prefix_and_all_synchronized_batches() {
        let history = History::new(2).unwrap();
        let mut calibration = profile(&history);
        let a = trial(&history, PrefillPolicy::Responsive);
        let b = trial(&history, PrefillPolicy::FirstText);
        let changes: [fn(&mut ExecutionAnalysis); 8] = [
            |t| t.report.kv_reuse = Some(KvReuse::WarmAppend(1023)),
            |t| t.schedule.as_mut().unwrap().residency_generation += 1,
            |t| t.schedule.as_mut().unwrap().prefill_trial = false,
            |t| t.prefill.as_mut().unwrap().measured_steps -= 1,
            |t| t.prefill.as_mut().unwrap().measured_tokens -= 1,
            |t| t.prefill.as_mut().unwrap().first_text_requests -= 1,
            |t| t.prefill.as_mut().unwrap().max_adaptive_tokens = 63,
            |t| t.prefill.as_mut().unwrap().limited_requests = 1,
        ];
        for change in changes {
            let mut bad = b.clone();
            change(&mut bad);
            assert!(calibration.record_trials(&a, &bad, None).is_err());
        }
        assert_eq!(calibration.review().pairs, 0);
        calibration.record_trials(&a, &b, None).unwrap();
        calibration.reset();
        assert!(calibration.record_trials(&a, &b, None).is_err());
    }
}
