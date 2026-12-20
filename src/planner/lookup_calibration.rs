use super::{
    Calibration, CalibrationEvidence, CostSample, ExecutionAnalysis, GenerationContext, History,
    HostState, LookupWidth, Measurement, Outcome, PrefillPolicy, PromptLookupPolicy,
    Recommendation, RequestId,
    calibration::{HISTORY, WINDOW},
};
use crate::{Error, Model, Priority, Result, kv::KvReuse};
use serde::Serialize;
use std::{
    collections::VecDeque,
    sync::{Arc, Weak},
    time::Duration,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub enum LookupDecision {
    Costs(Recommendation),
    NoAcceptance,
    FirstVisibleLimit,
    BlockLimit,
    Qualified,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct LookupComparison {
    pub width: LookupWidth,
    pub decision: LookupDecision,
    pub evidence: Option<CalibrationEvidence>,
    pub accepted: u64,
    pub verified: u64,
    pub longest_block_us: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct LookupReview {
    pub groups: usize,
    pub first_visible_limit: Duration,
    pub block_limit: Duration,
    pub comparisons: [LookupComparison; 2],
    /// Advisory only. None keeps ordinary decoding.
    pub preferred: Option<LookupWidth>,
}

#[derive(Clone, Copy)]
struct Observation {
    cost: CostSample,
    accepted: u64,
    verified: u64,
    block_us: u64,
}

#[derive(PartialEq)]
struct Scope {
    policy: PrefillPolicy,
    batches: Vec<usize>,
}

/// In-memory comparison of ordinary and two explicit lookup trials for one
/// resident model, fixed output length and reused empty context. Never runs a turn.
pub struct LookupCalibration {
    history: Weak<History>,
    model_id: u64,
    generation: u64,
    host: HostState,
    tokens: u32,
    scope: Option<Scope>,
    last: Option<RequestId>,
    groups: VecDeque<[Observation; 3]>,
}

fn invalid() -> Error {
    Error::InvalidRequest("expected three fresh, matched one-shot lookup trials".into())
}

impl LookupCalibration {
    pub fn new(model: &Model, tokens: u32) -> Result<Self> {
        if !(4..=4096).contains(&tokens) {
            return Err(Error::InvalidRequest(
                "lookup trials require 4 through 4096 output tokens".into(),
            ));
        }
        let history = model.history().ok_or_else(|| {
            Error::InvalidRequest("lookup trials require execution history".into())
        })?;
        Ok(Self {
            history: Arc::downgrade(history),
            model_id: model.id().0,
            generation: model.loaded().residency_generation(),
            host: model.runtime().host_state(),
            tokens,
            scope: None,
            last: None,
            groups: VecDeque::new(),
        })
    }

    /// Drop evidence while retaining the high-water mark for consumed request IDs.
    pub fn reset(&mut self) {
        self.groups.clear();
        self.scope = None;
    }

    /// Supply IDs and energy in ordinary, two, four order, regardless of run order.
    /// Wait for release of all three requests. Acceptance attests matching inputs
    /// and settings, equivalent correct output and acceptable memory use. Rejecting
    /// a group clears the window. Use a separate profile per task and device.
    pub fn record_trials(
        &mut self,
        ids: [RequestId; 3],
        accepted: bool,
        energy_microjoules: Option<[u64; 3]>,
    ) -> Result<()> {
        let mut sorted = ids;
        sorted.sort_unstable();
        if !accepted {
            self.reset();
            self.last = self.last.max(Some(sorted[2]));
            return Err(invalid());
        }
        if self.last.is_some_and(|last| sorted[0] <= last)
            || sorted[0] == sorted[1]
            || sorted[1] == sorted[2]
            || energy_microjoules.is_some_and(|energy| energy.contains(&0))
        {
            return Err(invalid());
        }
        let history = self.history.upgrade().ok_or_else(invalid)?;
        let [Some(a), Some(b), Some(c)] = ids.map(|id| history.analysis(id)) else {
            return Err(invalid());
        };
        let trials = [&a, &b, &c];
        if trials.iter().any(|t| {
            t.report.plan.model_id != self.model_id
                || t.schedule
                    .is_none_or(|s| s.residency_generation != self.generation)
        }) {
            return Err(invalid());
        }
        if trials.iter().any(|t| {
            t.failure_code.is_some()
                || t.report.outcome != Outcome::Length
                || t.report.completion_tokens != Some(self.tokens)
        }) {
            self.reset();
            self.last = Some(sorted[2]);
            return Err(invalid());
        }
        let scope = Scope {
            policy: a.schedule.ok_or_else(invalid)?.prefill_policy,
            batches: a.prefill.ok_or_else(invalid)?.batch_tokens().to_vec(),
        };
        if self.scope.as_ref().is_some_and(|prev| prev != &scope) {
            return Err(invalid());
        }
        let energy = |i: usize| energy_microjoules.map(|e| e[i]);
        let group = [
            self.observe(&a, &scope, None, energy(0))?,
            self.observe(&b, &scope, Some(LookupWidth::Two), energy(1))?,
            self.observe(&c, &scope, Some(LookupWidth::Four), energy(2))?,
        ];
        if self.groups.len() == HISTORY {
            self.groups.pop_front();
        }
        self.groups.push_back(group);
        self.scope = Some(scope);
        self.last = Some(sorted[2]);
        Ok(())
    }

    fn observe(
        &self,
        trial: &ExecutionAnalysis,
        scope: &Scope,
        width: Option<LookupWidth>,
        energy: Option<u64>,
    ) -> Result<Observation> {
        let r = &trial.report;
        let plan = trial.schedule.ok_or_else(invalid)?;
        let prefill = trial.prefill.ok_or_else(invalid)?;
        let decode = trial.decode.ok_or_else(invalid)?;
        let waits = trial.yields.ok_or_else(invalid)?;
        if plan.host != self.host
            || !plan.prewarm_allowed
            || plan.lookup_trial != width
            || plan.lookup_block_budget_us.is_some()
            || plan.prompt_lookup != width.map(|_| PromptLookupPolicy::TryLookup)
            || plan.prefill_policy != scope.policy
            || prefill.batch_tokens() != scope.batches
            || prefill.fallback.is_some()
            || scope.batches.is_empty()
            || r.prompt_tokens.map(|n| n as usize) != Some(scope.batches.iter().sum())
            || trial.generation_context() != Some(GenerationContext::Reused)
            || r.kv_reuse != Some(KvReuse::Cold)
            || r.plan.priority != Priority::Foreground
            || r.plan.max_tokens != Some(self.tokens as usize)
            || r.plan.requires_restore
            || r.plan.grammar
            || r.plan.full_context
            || r.elapsed_us == 0
            || trial.controller.slot_released_us.is_none()
            || decode.pulls == 0
            || waits.host_us != 0
            || waits.gpu_permit_us != 0
            || waits.other_turn_us != 0
        {
            return Err(invalid());
        }
        let work = decode.draft.unwrap_or_default();
        if (width.is_none() && decode.draft.is_some())
            || work.lookup.is_some()
            || work.accepted > work.verified
            || work.verified != work.proposed
            || work.verified
                > work
                    .blocks
                    .saturating_mul(width.map_or(0, |w| w.proposals() as u64))
            || work.max_block_us > decode.max_us
            || (work.blocks > 0 && work.max_block_us == 0)
        {
            return Err(invalid());
        }
        let Some(Measurement::Success(cost)) = Measurement::visible_text(r, true, 0, 0, energy)
        else {
            return Err(invalid());
        };
        Ok(Observation {
            cost,
            accepted: work.accepted,
            verified: work.verified,
            block_us: work.max_block_us,
        })
    }

    /// Assess the last 60 groups. Limits apply to each window's first visible
    /// p95 and the single longest completed verification block, respectively.
    pub fn review(&self, first_visible_limit: Duration, block_limit: Duration) -> LookupReview {
        review(&self.groups, first_visible_limit, block_limit)
    }
}

fn review(
    groups: &VecDeque<[Observation; 3]>,
    first_visible_limit: Duration,
    block_limit: Duration,
) -> LookupReview {
    let costs = |i: usize| groups.iter().map(|g| g[i].cost).collect::<Vec<_>>();
    let control = costs(0);
    let comparisons = [(1, LookupWidth::Two), (2, LookupWidth::Four)].map(|(i, width)| {
        let rows = || groups.iter().map(|g| g[i]);
        let longest_block_us = rows().map(|o| o.block_us).max().unwrap_or_default();
        let result = Calibration::compare_samples(&control, &costs(i));
        let decision = match result {
            Err(reason) => LookupDecision::Costs(reason),
            Ok(e) if e.recommendation() != Recommendation::Candidate => {
                LookupDecision::Costs(e.recommendation())
            }
            Ok(_)
                if [0, WINDOW]
                    .into_iter()
                    .any(|start| rows().skip(start).take(WINDOW).all(|o| o.accepted == 0)) =>
            {
                LookupDecision::NoAcceptance
            }
            Ok(e)
                if e.windows.iter().any(|w| {
                    Duration::from_micros(w.challenger.first_visible_p95_us) > first_visible_limit
                }) =>
            {
                LookupDecision::FirstVisibleLimit
            }
            Ok(_) if Duration::from_micros(longest_block_us) > block_limit => {
                LookupDecision::BlockLimit
            }
            Ok(_) => LookupDecision::Qualified,
        };
        LookupComparison {
            width,
            decision,
            evidence: result.ok(),
            accepted: rows().map(|o| o.accepted).sum(),
            verified: rows().map(|o| o.verified).sum(),
            longest_block_us,
        }
    });
    let preferred = comparisons
        .iter()
        .filter(|c| c.decision == LookupDecision::Qualified)
        .min_by_key(|c| {
            c.evidence
                .unwrap()
                .windows
                .map(|w| w.challenger.completion_p95_us)
                .into_iter()
                .max()
        })
        .map(|c| c.width);
    LookupReview {
        groups: groups.len(),
        first_visible_limit,
        block_limit,
        comparisons,
        preferred,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use LookupDecision::*;
    use LookupWidth::*;

    fn observation(total: u64, energy: u64) -> Observation {
        Observation {
            cost: CostSample {
                setup_us: 0,
                queue_us: 1,
                first_visible_us: 19,
                remaining_decode_us: total - 20,
                decode_intervals: 15,
                validation_us: 0,
                peak_bytes: 0,
                energy_microjoules: Some(energy),
            },
            accepted: 5,
            verified: 8,
            block_us: 10,
        }
    }

    fn summarize(rows: &VecDeque<[Observation; 3]>) -> LookupReview {
        review(rows, Duration::from_micros(20), Duration::from_micros(10))
    }

    #[test]
    fn both_windows_must_meet_the_same_gate() {
        let mut rows = VecDeque::from(
            [[
                observation(100, 100),
                observation(90, 105),
                observation(105, 90),
            ]; HISTORY],
        );
        let result = summarize(&rows);
        assert_eq!(result.preferred, Some(Two));
        assert!(result.comparisons.iter().all(|c| c.decision == Qualified));
        rows[0][1].cost.energy_microjoules = Some(106);
        assert_eq!(summarize(&rows).preferred, Some(Four));
        for row in rows.iter_mut().skip(WINDOW) {
            row[2] = observation(90, 105);
        }
        let result = summarize(&rows);
        assert!(
            result
                .comparisons
                .iter()
                .all(|c| c.decision == Costs(Recommendation::KeepControl))
        );
        assert_eq!(result.preferred, None);
    }

    #[test]
    fn width_selection_uses_the_slower_window_then_breaks_ties_toward_two() {
        let mut rows = VecDeque::from(
            [[
                observation(100, 100),
                observation(80, 100),
                observation(60, 100),
            ]; HISTORY],
        );
        assert_eq!(summarize(&rows).preferred, Some(Four));
        for row in rows.iter_mut().take(WINDOW) {
            row[2] = observation(80, 100);
        }
        assert_eq!(summarize(&rows).preferred, Some(Two));
        rows[0][2] = observation(81, 100);
        rows[1][2] = observation(81, 100);
        assert_eq!(summarize(&rows).preferred, Some(Two));
    }

    #[test]
    fn vetoes_do_not_leak_across_widths() {
        let mut rows = VecDeque::from(
            [[
                observation(100, 100),
                observation(80, 100),
                observation(60, 100),
            ]; HISTORY],
        );
        rows[59][2].block_us = 11;
        assert_eq!(summarize(&rows).preferred, Some(Two));
        for row in rows.iter_mut().take(WINDOW) {
            row[1].accepted = 0;
        }
        let result = summarize(&rows);
        assert_eq!(result.preferred, None);
        assert_eq!(result.comparisons[0].decision, NoAcceptance);
        assert_eq!(result.comparisons[1].decision, BlockLimit);
        rows[0][1].accepted = 2;
        for row in rows.iter_mut().skip(WINDOW) {
            row[1].cost.first_visible_us += 1;
        }
        assert_eq!(summarize(&rows).comparisons[0].decision, FirstVisibleLimit);
        rows[4][1].cost.energy_microjoules = None;
        assert_eq!(
            summarize(&rows).comparisons[0].decision,
            Costs(Recommendation::UnmeasuredEnergy)
        );
        rows.pop_back();
        assert!(
            summarize(&rows)
                .comparisons
                .iter()
                .all(|c| c.decision == Costs(Recommendation::InsufficientEvidence))
        );
    }
}
