use super::{
    Calibration, CalibrationEvidence, CostSample, ExecutionAnalysis, GenerationContext, History,
    HostState, LookupWidth, Measurement, Outcome, PrefillPolicy, PromptLookupPolicy,
    Recommendation, RequestId,
    calibration::{HISTORY, WINDOW},
    native::{prepared_message, retained_context},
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
    MissingCancellations,
    DeliveryGapLimit,
    CancellationLimit,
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
    /// Output cap when replies can stop at different lengths across groups.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reply_cap: Option<u32>,
    pub groups: usize,
    pub first_visible_limit: Duration,
    pub block_limit: Duration,
    pub comparisons: [LookupComparison; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delivery: Option<LookupDelivery>,
    /// Advisory only. None keeps ordinary decoding.
    pub preferred: Option<LookupWidth>,
}

/// Delivery measurements paired with completed trials. Each row is a
/// 30-group window, oldest first, in ordinary, two, four order.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct LookupDelivery {
    pub gap_limit: Duration,
    pub cancellation_limit: Duration,
    pub cancellation_groups: usize,
    pub gap_p95_us: Option<[[u64; 3]; 2]>,
    pub release_p95_us: Option<[[u64; 3]; 2]>,
}

#[derive(Clone, Copy)]
struct Observation {
    gap_us: u64,
    release_us: Option<u64>,
    cost: CostSample,
    accepted: u64,
    verified: u64,
    block_us: u64,
}

mod selection;
pub(crate) use selection::LookupSnapshot;
pub use selection::{LookupFallback, LookupLimits, LookupSelection};

#[derive(Debug, Clone, PartialEq)]
struct Scope {
    delivery: Option<super::Delivery>,
    policy: PrefillPolicy,
    batches: Vec<usize>,
    reuse: KvReuse,
}

impl Scope {
    fn retained(&self) -> usize {
        match self.reuse {
            KvReuse::WarmAppend(n) | KvReuse::PreparedMessage(n) => n,
            _ => 0,
        }
    }

    fn matches_prefill(&self, stats: &super::PrefillStats, native: &super::NativeTimings) -> bool {
        if matches!(self.reuse, KvReuse::PreparedMessage(_)) {
            return self.batches.is_empty()
                && *stats == super::PrefillStats::default()
                && prepared_message(native);
        }
        !self.batches.is_empty()
            && stats.fallback.is_none()
            && stats.batch_tokens() == self.batches
            && stats.adaptive_steps == self.batches.len() as u64
            && native
                .get(&super::NativePhase::Prefill)
                .and_then(|n| n.submitted_tokens)
                == Some(self.batches.iter().sum::<usize>() as u64)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Output {
    Fixed(u32),
    Replies(u32),
}

impl Output {
    fn cap(self) -> u32 {
        match self {
            Self::Fixed(n) | Self::Replies(n) => n,
        }
    }

    fn accepts(self, outcome: Outcome, tokens: Option<u32>) -> bool {
        match (self, outcome, tokens) {
            (_, Outcome::Length, Some(n)) => n == self.cap(),
            (Self::Replies(cap), Outcome::Stop, Some(n)) => (1..=cap).contains(&n),
            _ => false,
        }
    }
}

/// Compare ordinary decoding and two lookup widths on one resident model.
/// Recording and review never start inference.
pub struct LookupCalibration {
    history: Weak<History>,
    model_id: u64,
    generation: u64,
    host: HostState,
    output: Output,
    one_shot: bool,
    scope: Option<Scope>,
    last: Option<RequestId>,
    groups: VecDeque<[Observation; 3]>,
}

fn invalid() -> Error {
    Error::InvalidRequest("expected three fresh, matched lookup trials".into())
}

impl LookupCalibration {
    /// Measure independent generations that reuse an empty allocation.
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
            output: Output::Fixed(tokens),
            one_shot: true,
            scope: None,
            last: None,
            groups: VecDeque::new(),
        })
    }

    /// Measure retained turns. The first group fixes the number of tokens
    /// kept from the live context and whether the entire message was prepared.
    pub fn for_turns(model: &Model, tokens: u32) -> Result<Self> {
        Ok(Self {
            one_shot: false,
            ..Self::new(model, tokens)?
        })
    }

    /// Measure independent replies under one explicit cap. The three arms
    /// must agree on the stop reason and token count within each group.
    pub fn for_replies(model: &Model, max_tokens: u32) -> Result<Self> {
        Ok(Self {
            output: Output::Replies(max_tokens),
            ..Self::new(model, max_tokens)?
        })
    }

    /// Measure replies that can stop early on equivalent live conversations.
    pub fn for_turn_replies(model: &Model, max_tokens: u32) -> Result<Self> {
        Ok(Self {
            one_shot: false,
            ..Self::for_replies(model, max_tokens)?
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
        let ([a, b, c], newest) = self.fresh(ids, accepted)?;
        if energy_microjoules.is_some_and(|energy| energy.contains(&0)) {
            return Err(invalid());
        }
        let trials = [&a, &b, &c];
        if !self
            .output
            .accepts(a.report.outcome, a.report.completion_tokens)
            || trials.iter().any(|t| {
                t.failure_code.is_some()
                    || t.report.outcome != a.report.outcome
                    || t.report.completion_tokens != a.report.completion_tokens
            })
        {
            self.reset();
            self.last = Some(newest);
            return Err(invalid());
        }
        let schedule = a.schedule.ok_or_else(invalid)?;
        let scope = Scope {
            delivery: schedule.delivery,
            policy: schedule.prefill_policy,
            batches: a.prefill.unwrap_or_default().batch_tokens().to_vec(),
            reuse: self.reuse(&a)?,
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
        self.last = Some(newest);
        Ok(())
    }

    /// Attach three fresh cancellations to the most recent complete group,
    /// before recording another group. The caller attests matching inputs,
    /// interruption points and correct output prefixes in ordinary, two, four
    /// order. Rejecting an answer clears the profile. A normal completion
    /// racing cancellation cannot supply a release sample.
    pub fn record_cancellations(&mut self, ids: [RequestId; 3], accepted: bool) -> Result<()> {
        let ([a, b, c], newest) = self.fresh(ids, accepted)?;
        let scope = self.scope.as_ref().ok_or_else(invalid)?;
        let mut releases = [0; 3];
        for ((trial, width), release) in [
            (&a, None),
            (&b, Some(LookupWidth::Two)),
            (&c, Some(LookupWidth::Four)),
        ]
        .into_iter()
        .zip(&mut releases)
        {
            let r = &trial.report;
            if r.outcome != Outcome::Cancelled
                || trial.failure_code.is_some()
                || r.first_visible_us.is_none()
                || r.first_reasoning_us.is_some()
                || r.first_tool_call_us.is_some()
                || r.text_events == 0
                || trial.native.contains_key(&super::NativePhase::ContextReset)
            {
                return Err(invalid());
            }
            let work = self.check_arm(trial, scope, width)?;
            if width.is_some() && work.blocks == 0 {
                return Err(invalid());
            }
            *release = trial.controller.cancel_to_release_us.ok_or_else(invalid)?;
        }
        let latest = self.groups.back_mut().ok_or_else(invalid)?;
        if latest[0].release_us.is_some() {
            return Err(invalid());
        }
        for (arm, us) in latest.iter_mut().zip(releases) {
            arm.release_us = Some(us);
        }
        self.last = Some(newest);
        Ok(())
    }

    fn fresh(
        &mut self,
        ids: [RequestId; 3],
        accepted: bool,
    ) -> Result<([ExecutionAnalysis; 3], RequestId)> {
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
                || t.schedule.is_none_or(|s| {
                    s.residency_generation != self.generation || s.one_shot != self.one_shot
                })
        }) {
            return Err(invalid());
        }
        Ok(([a, b, c], sorted[2]))
    }

    fn observe(
        &self,
        trial: &ExecutionAnalysis,
        scope: &Scope,
        width: Option<LookupWidth>,
        energy: Option<u64>,
    ) -> Result<Observation> {
        let r = &trial.report;
        let work = self.check_arm(trial, scope, width)?;
        if r.prompt_tokens.is_none() {
            return Err(invalid());
        }
        let Some(Measurement::Success(cost)) = Measurement::visible_text(r, true, 0, 0, energy)
        else {
            return Err(invalid());
        };
        Ok(Observation {
            gap_us: r.longest_text_gap_us.ok_or_else(invalid)?,
            release_us: None,
            cost,
            accepted: work.accepted,
            verified: work.verified,
            block_us: work.max_block_us,
        })
    }

    fn reuse(&self, trial: &ExecutionAnalysis) -> Result<KvReuse> {
        let reuse = trial.report.kv_reuse.ok_or_else(invalid)?;
        match reuse {
            KvReuse::Cold
                if self.one_shot
                    && trial.generation_context() == Some(GenerationContext::Reused) =>
            {
                Ok(reuse)
            }
            KvReuse::WarmAppend(n) | KvReuse::PreparedMessage(n)
                if !self.one_shot && n > 0 && retained_context(&trial.native) =>
            {
                Ok(reuse)
            }
            _ => Err(invalid()),
        }
    }

    fn check_arm(
        &self,
        trial: &ExecutionAnalysis,
        scope: &Scope,
        width: Option<LookupWidth>,
    ) -> Result<super::DraftStats> {
        let r = &trial.report;
        let plan = trial.schedule.ok_or_else(invalid)?;
        let prefill = trial.prefill.unwrap_or_default();
        let decode = trial.decode.ok_or_else(invalid)?;
        let waits = trial.yields.ok_or_else(invalid)?;
        if plan.host != self.host
            || !plan.prewarm_allowed
            || plan.lookup_selection.is_some()
            || plan.lookup_trial != width
            || plan.lookup_block_budget_us.is_some()
            || plan.prompt_lookup != width.map(|_| PromptLookupPolicy::TryLookup)
            || plan.uses_prefill_calibration()
            || plan.prefill_policy != scope.policy
            || plan.delivery != scope.delivery
            || !scope.matches_prefill(&prefill, &trial.native)
            || r.prompt_tokens.is_some_and(|n| {
                (n as usize).checked_sub(scope.retained()) != Some(scope.batches.iter().sum())
            })
            || self.reuse(trial)? != scope.reuse
            || r.plan.priority != Priority::Foreground
            || r.plan.max_tokens != Some(self.output.cap() as usize)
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
        Ok(work)
    }

    /// Assess the last 60 groups. Limits apply to each window's first visible
    /// p95 and the single longest completed verification block, respectively.
    pub fn review(&self, first_visible_limit: Duration, block_limit: Duration) -> LookupReview {
        let mut result = review(&self.groups, first_visible_limit, block_limit);
        if let Output::Replies(cap) = self.output {
            result.reply_cap = Some(cap);
        }
        result
    }

    /// Also require a p95 longest gap at or below the limit and p95
    /// cancellation-to-release strictly below its limit in both windows.
    pub fn stream_review(
        &self,
        first_visible_limit: Duration,
        block_limit: Duration,
        gap_limit: Duration,
        cancellation_limit: Duration,
    ) -> LookupReview {
        let mut result = self.review(first_visible_limit, block_limit);
        result.check_delivery(&self.groups, gap_limit, cancellation_limit);
        result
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
    LookupReview {
        reply_cap: None,
        groups: groups.len(),
        first_visible_limit,
        block_limit,
        delivery: None,
        comparisons,
        preferred: preferred(&comparisons),
    }
}

fn preferred(comparisons: &[LookupComparison; 2]) -> Option<LookupWidth> {
    comparisons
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
        .map(|c| c.width)
}

impl LookupReview {
    fn check_delivery(
        &mut self,
        groups: &VecDeque<[Observation; 3]>,
        gap_limit: Duration,
        cancellation_limit: Duration,
    ) {
        let cancellation_groups = groups.iter().filter(|g| g[0].release_us.is_some()).count();
        let p95 = |metric: fn(Observation) -> u64| {
            [0, WINDOW].map(|start| {
                [0, 1, 2].map(|arm| {
                    let mut values: [u64; WINDOW] =
                        std::array::from_fn(|i| metric(groups[start + i][arm]));
                    values.sort_unstable();
                    values[(WINDOW * 95).div_ceil(100) - 1]
                })
            })
        };
        let gaps = (self.groups == HISTORY).then(|| p95(|o| o.gap_us));
        let releases = (cancellation_groups == HISTORY).then(|| p95(|o| o.release_us.unwrap()));
        self.delivery = Some(LookupDelivery {
            gap_limit,
            cancellation_limit,
            cancellation_groups,
            gap_p95_us: gaps,
            release_p95_us: releases,
        });
        for (i, candidate) in [1, 2].into_iter().zip(&mut self.comparisons) {
            if candidate.decision != LookupDecision::Qualified {
                continue;
            }
            let (Some(gaps), Some(releases)) = (gaps, releases) else {
                candidate.decision = LookupDecision::MissingCancellations;
                continue;
            };
            if gaps.iter().any(|w| Duration::from_micros(w[i]) > gap_limit) {
                candidate.decision = LookupDecision::DeliveryGapLimit;
            } else if releases
                .iter()
                .any(|w| Duration::from_micros(w[i]) >= cancellation_limit)
            {
                candidate.decision = LookupDecision::CancellationLimit;
            }
        }
        self.preferred = preferred(&self.comparisons);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use LookupDecision::*;
    use LookupWidth::*;

    #[test]
    fn only_matched_replies_allow_a_natural_stop_below_the_cap() {
        let replies = Output::Replies(24);
        let fixed = Output::Fixed(24);
        for output in [fixed, replies] {
            assert!(output.accepts(Outcome::Length, Some(24)));
            assert!(!output.accepts(Outcome::Length, Some(23)));
            assert!(!output.accepts(Outcome::Cancelled, Some(16)));
            for invalid in [None, Some(0), Some(25)] {
                assert!(!output.accepts(Outcome::Stop, invalid));
            }
        }
        for n in [1, 13, 24] {
            assert!(!fixed.accepts(Outcome::Stop, Some(n)));
            assert!(replies.accepts(Outcome::Stop, Some(n)));
        }
    }

    fn observation(total: u64, energy: u64) -> Observation {
        Observation {
            gap_us: 8,
            release_us: None,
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

    #[test]
    fn delivery_needs_paired_windows_and_strict_release() {
        let mut rows = VecDeque::from(
            [[
                observation(100, 100),
                observation(80, 100),
                observation(60, 100),
            ]; HISTORY],
        );
        let stream = |rows: &VecDeque<_>| {
            let mut r = summarize(rows);
            r.check_delivery(rows, Duration::from_micros(8), Duration::from_micros(20));
            r
        };
        for arm in rows.iter_mut().skip(1).flatten() {
            arm.release_us = Some(19);
        }
        let partial = stream(&rows);
        assert_eq!(partial.preferred, None);
        assert_eq!(partial.comparisons[0].decision, MissingCancellations);
        assert_eq!(partial.delivery.unwrap().release_p95_us, None);
        assert_eq!(summarize(&rows).preferred, Some(Four));
        for arm in &mut rows[0] {
            arm.release_us = Some(19);
        }
        rows[0][2].release_us = Some(20);
        rows[WINDOW][1].gap_us = 9;
        assert_eq!(stream(&rows).preferred, Some(Four));
        rows[1][2].release_us = Some(20);
        assert_eq!(stream(&rows).preferred, Some(Two));
        rows[WINDOW + 1][1].gap_us = 9;
        let r = stream(&rows);
        assert_eq!(r.preferred, None);
        assert_eq!(r.comparisons[0].decision, DeliveryGapLimit);
        assert_eq!(r.comparisons[1].decision, CancellationLimit);
    }
}
