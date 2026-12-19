use super::{
    Calibration, CalibrationKey, Costs, DraftCosts, DraftReason, DraftStats, ExecutionAnalysis,
    History, Measurement, Outcome, Recommendation, RequestId, Speculation, YieldStats,
    calibration::{HISTORY, WINDOW},
};
use crate::{Error, Model, Result, kv::KvReuse};
use serde::Serialize;
use std::{
    collections::VecDeque,
    sync::{Arc, Weak},
    time::Duration,
};

/// Evidence for one resident pair. Block times are included in turn timings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct DraftReview {
    #[serde(skip)]
    pub(crate) residency_generation: u64,
    pub pairs: usize,
    pub recommendation: Recommendation,
    pub work: DraftStats,
    /// Longest full backend pull across the retained drafted turns.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub longest_drafted_pull: Option<Duration>,
    /// Per-turn admission limit for that observation, when requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_step_limit: Option<Duration>,
    pub drafted_first_visible_p95: Option<Duration>,
    pub power_saving: Option<bool>,
}

/// Rolling, in-memory comparison for a single model and fixed-length workload.
/// Collect ordinary and drafted turns explicitly. This profile never runs a turn.
pub struct DraftCalibration {
    history: Weak<History>,
    model_id: u64,
    residency_generation: u64,
    power_saving: Option<bool>,
    output_tokens: u32,
    workload: Option<(u32, Option<KvReuse>)>,
    last: Option<RequestId>,
    table: Calibration,
    work: VecDeque<(DraftStats, Duration)>,
}

fn invalid() -> Error {
    Error::InvalidRequest("expected fresh, matched resident draft trials".into())
}

impl DraftCalibration {
    /// Bind the current power class and model. Enable runtime execution
    /// history and retain both turns until recording the pair.
    pub fn new(model: &Model, output_tokens: u32) -> Result<Self> {
        if output_tokens == 0 {
            return Err(Error::InvalidRequest(
                "draft calibration needs a positive output cap".into(),
            ));
        }
        let history = model.history().ok_or_else(|| {
            Error::InvalidRequest("draft calibration requires request history".into())
        })?;
        Ok(Self {
            history: Arc::downgrade(history),
            model_id: model.id().0,
            residency_generation: model.loaded().residency_generation(),
            power_saving: model.runtime().host_state().power_saving,
            output_tokens,
            workload: None,
            last: None,
            table: Calibration::new(2),
            work: VecDeque::new(),
        })
    }

    /// Discard all evidence without allowing previously used IDs again.
    pub fn reset(&mut self) {
        self.table.reset();
        self.work.clear();
        self.workload = None;
    }

    fn key(&self, drafted: bool) -> CalibrationKey {
        CalibrationKey {
            environment: [0; 32],
            workload: [0; 32],
            variant: [u8::from(drafted); 32],
            context_tokens: self.workload.map_or(0, |w| w.0),
            output_tokens: self.output_tokens,
            warm: true,
            power_saving: self.power_saving == Some(true),
        }
    }

    /// Both IDs must belong to this runtime and follow every previously
    /// recorded ID. Within a pair either arm may run first. Supply energy in
    /// ordinary, drafted order. Acceptance attests identical workload, correct
    /// equivalent outputs and acceptable memory use on both arms. A failed
    /// turn or rejected pair clears prior evidence. Each turn must have the
    /// explicit output cap from construction and deliver that many tokens,
    /// one per text event. Wait for both controller slots to be released.
    pub fn record_pair(
        &mut self,
        ordinary: RequestId,
        drafted: RequestId,
        accepted: bool,
        energy_microjoules: Option<[u64; 2]>,
    ) -> Result<()> {
        if !accepted {
            self.reset();
            self.last = self.last.max(Some(ordinary.max(drafted)));
            return Err(invalid());
        }
        if ordinary == drafted || self.last.is_some_and(|id| ordinary.min(drafted) <= id) {
            return Err(invalid());
        }
        let history = self.history.upgrade().ok_or_else(invalid)?;
        let a = history.analysis(ordinary).ok_or_else(invalid)?;
        let b = history.analysis(drafted).ok_or_else(invalid)?;
        let trials = [&a, &b];
        if trials.iter().any(|t| {
            t.report.plan.model_id != self.model_id
                || t.schedule
                    .is_none_or(|s| s.residency_generation != self.residency_generation)
        }) {
            return Err(invalid());
        }
        if a.report.outcome != b.report.outcome
            || a.report.completion_tokens != b.report.completion_tokens
            || trials.iter().any(|t| {
                t.failure_code.is_some()
                    || !matches!(t.report.outcome, Outcome::Stop | Outcome::Length)
            })
        {
            self.reset();
            self.last = Some(ordinary.max(drafted));
            return Err(invalid());
        }
        let prompt = a
            .report
            .prompt_tokens
            .filter(|n| *n != 0)
            .ok_or_else(invalid)?;
        let scope = (prompt, a.report.kv_reuse);
        if self.workload.is_some_and(|w| w != scope)
            || (a.draft.ok_or_else(invalid)?.reason == DraftReason::Trial)
                != (b.draft.ok_or_else(invalid)?.reason == DraftReason::Trial)
            || b.report.prompt_tokens != Some(prompt)
            || b.report.kv_reuse != scope.1
            || matches!(scope.1, Some(KvReuse::ExactRestore(_)))
            || a.schedule.map(|s| s.host) != b.schedule.map(|s| s.host)
            || a.decode.is_none_or(|d| d.draft.is_some())
            || energy_microjoules.is_some_and(|e| e.contains(&0))
        {
            return Err(invalid());
        }
        let decode = b.decode.ok_or_else(invalid)?;
        let work = decode.draft.ok_or_else(invalid)?;
        let block_us = work
            .proposal_us
            .checked_add(work.verification_us)
            .ok_or_else(invalid)?;
        if work.blocks == 0
            || work.verified == 0
            || work.verified > work.proposed
            || work.accepted > work.verified
            || work.accepted > u64::from(self.output_tokens)
            || work.proposal_us == 0
            || work.verification_us == 0
            || work.max_block_us == 0
            || work.max_block_us > block_us
            || block_us > decode.total_us
            || work.max_block_us > decode.max_us
        {
            return Err(invalid());
        }
        let left = self.measure(&a, Speculation::Off, energy_microjoules.map(|e| e[0]))?;
        let right = self.measure(&b, Speculation::DFlash2, energy_microjoules.map(|e| e[1]))?;
        self.workload = Some(scope);
        self.table.record(self.key(false), left)?;
        self.table.record(self.key(true), right)?;
        if self.work.len() == HISTORY {
            self.work.pop_front();
        }
        self.work
            .push_back((work, Duration::from_micros(decode.max_us)));
        self.last = Some(ordinary.max(drafted));
        Ok(())
    }

    fn measure(
        &self,
        trial: &ExecutionAnalysis,
        choice: Speculation,
        energy: Option<u64>,
    ) -> Result<Measurement> {
        let r = &trial.report;
        let plan = trial.draft.ok_or_else(invalid)?;
        let host = trial.schedule.ok_or_else(invalid)?.host;
        if trial.draft_at_dispatch != Some(plan)
            || plan.choice != choice
            || !matches!(
                plan.reason,
                DraftReason::Trial
                    | DraftReason::Completion
                    | DraftReason::Energy
                    | DraftReason::FirstVisibleTarget
            )
            || host.power_saving != self.power_saving
            || r.plan.requires_restore
            || r.plan.full_context
            || r.plan.grammar
            || r.plan.max_tokens != Some(self.output_tokens as usize)
            || r.completion_tokens != Some(self.output_tokens)
            || r.elapsed_us == 0
            || trial.controller.slot_released_us.is_none()
            || trial.yields != Some(YieldStats::default())
            || trial.decode.is_none_or(|d| d.pulls == 0)
        {
            return Err(invalid());
        }
        Measurement::visible_text(r, true, 0, 0, energy).ok_or_else(invalid)
    }

    pub fn review(&self) -> DraftReview {
        let mut recommendation = self.table.compare(self.key(false), self.key(true));
        if recommendation == Recommendation::Candidate
            && [0, WINDOW].into_iter().any(|start| {
                self.work
                    .iter()
                    .skip(start)
                    .take(WINDOW)
                    .all(|(w, _)| w.accepted == 0)
            })
        {
            recommendation = Recommendation::KeepControl;
        }
        let mut work = DraftStats::default();
        for (w, _) in &self.work {
            work.blocks = work.blocks.saturating_add(w.blocks);
            work.proposed = work.proposed.saturating_add(w.proposed);
            work.verified = work.verified.saturating_add(w.verified);
            work.accepted = work.accepted.saturating_add(w.accepted);
            work.proposal_us = work.proposal_us.saturating_add(w.proposal_us);
            work.verification_us = work.verification_us.saturating_add(w.verification_us);
            work.max_block_us = work.max_block_us.max(w.max_block_us);
        }
        DraftReview {
            residency_generation: self.residency_generation,
            pairs: self.work.len(),
            recommendation,
            work,
            longest_drafted_pull: self.work.iter().map(|(_, duration)| *duration).max(),
            decode_step_limit: None,
            drafted_first_visible_p95: self.table.first_visible_p95(self.key(true)),
            power_saving: self.power_saving,
        }
    }

    pub(crate) fn snapshot(
        &self,
        model: &Model,
        first_visible_target: Option<Duration>,
    ) -> (DraftCosts, DraftReview) {
        let mut review = self.review();
        if model.id().0 != self.model_id
            || model.loaded().residency_generation() != self.residency_generation
            || model
                .history()
                .is_none_or(|h| !self.history.ptr_eq(&Arc::downgrade(h)))
        {
            review.recommendation = Recommendation::Incompatible;
        }
        let costs = |drafted| {
            self.table.estimate(self.key(drafted)).map_or(
                Costs {
                    first_visible: Duration::ZERO,
                    per_token: Duration::ZERO,
                    energy_microjoules: None,
                },
                |e| e.costs,
            )
        };
        (
            DraftCosts {
                ordinary: costs(false),
                drafted: costs(true),
                expected_output_tokens: self.output_tokens,
                first_visible_target,
            },
            review,
        )
    }
}
