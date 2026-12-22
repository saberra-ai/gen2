use super::{Costs, DraftReview, HostState, Pressure, Recommendation, Speculation, Thermal};
use serde::Serialize;
use std::time::Duration;

/// Matched trials on the same loaded pair, with pulls disabled and enabled.
/// Both paths already pay for the draft's residency. Omit shared setup costs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct DraftCosts {
    pub ordinary: Costs,
    pub drafted: Costs,
    pub expected_output_tokens: u32,
    pub first_visible_target: Option<Duration>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub enum DraftReason {
    /// Explicit comparison arm without a forecast.
    Trial,
    NoPair,
    ExplicitOff,
    Incompatible,
    NonGreedy,
    HostPressure,
    Unqualified,
    MissingEstimate,
    FirstVisibleTarget,
    /// A retained drafted pull exceeded the caller's step budget.
    DecodeStepLimit,
    Energy,
    Completion,
}

/// Decision for one turn. Native acceptance is measured separately by execution stats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct DraftPlan {
    pub choice: Speculation,
    pub reason: DraftReason,
    /// Trials use zero for unknown timings and expected length. The cap is in `output_tokens`.
    pub costs: DraftCosts,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub review: Option<DraftReview>,
    pub output_tokens: u32,
    pub ordinary_time: Option<Duration>,
    pub drafted_time: Option<Duration>,
}

fn host_veto(host: HostState) -> bool {
    host.paused
        || host.foreground == Some(false)
        || host.thermal >= Some(Thermal::Serious)
        || host.pressure >= Some(Pressure::Constrained)
}

impl DraftPlan {
    #[cfg(feature = "llama-dflash2")]
    pub(crate) fn ordinary_baseline(&self) -> Option<Duration> {
        // Whole-reply profiles don't isolate a token cost. Keep comparison
        // trials and decisions driven by other objectives at their fixed width.
        (self.choice == Speculation::DFlash2
            && self.reason == DraftReason::Completion
            && self.review.is_none_or(|review| review.reply_cap.is_none())
            && !self.costs.ordinary.per_token.is_zero())
        .then_some(self.costs.ordinary.per_token)
    }

    pub(crate) fn trial(
        choice: Speculation,
        host: HostState,
        cap: Option<usize>,
        refusal: Option<DraftReason>,
    ) -> Self {
        let output_tokens = cap.and_then(|n| u32::try_from(n).ok()).unwrap_or_default();
        let reason = refusal.unwrap_or_else(|| {
            if output_tokens == 0 {
                DraftReason::Incompatible
            } else if host_veto(host) {
                DraftReason::HostPressure
            } else {
                DraftReason::Trial
            }
        });
        let unknown = Costs {
            first_visible: Duration::ZERO,
            per_token: Duration::ZERO,
            energy_microjoules: None,
        };
        Self {
            choice: if reason == DraftReason::Trial {
                choice
            } else {
                Speculation::Off
            },
            reason,
            costs: DraftCosts {
                ordinary: unknown,
                drafted: unknown,
                expected_output_tokens: 0,
                first_visible_target: None,
            },
            review: None,
            output_tokens,
            ordinary_time: None,
            drafted_time: None,
        }
    }
}

#[derive(Debug)]
pub(crate) struct DraftRequest {
    pub(super) initial: DraftPlan,
    veto: std::sync::OnceLock<DraftReason>,
}

impl DraftRequest {
    pub(crate) fn new(initial: DraftPlan) -> Self {
        Self {
            initial,
            veto: Default::default(),
        }
    }

    /// A late constraint may disable proposals, never enable them.
    pub(crate) fn recheck(&self, host: HostState) -> bool {
        if self.initial.choice == Speculation::Off {
            return false;
        }
        if self.initial.reason == DraftReason::Trial {
            if host_veto(host) {
                let _ = self.veto.set(DraftReason::HostPressure);
            }
            return self.veto.get().is_some();
        }
        let current = self.initial.costs.plan(
            host,
            Some(
                self.initial
                    .review
                    .and_then(|r| r.reply_cap)
                    .unwrap_or(self.initial.output_tokens) as usize,
            ),
            None,
            self.initial.review,
        );
        if current.choice == Speculation::Off {
            let _ = self.veto.set(current.reason);
        }
        self.veto.get().is_some()
    }

    pub(crate) fn decision(&self) -> DraftPlan {
        match self.veto.get() {
            Some(&reason) => DraftPlan {
                choice: Speculation::Off,
                reason,
                ..self.initial
            },
            None => self.initial,
        }
    }
}

impl DraftCosts {
    /// First output length where the drafted linear forecast is strictly faster.
    /// Excludes power, latency targets and calibration eligibility.
    pub fn break_even_tokens(&self) -> Option<u32> {
        let (a, b) = (self.ordinary, self.drafted);
        if b.first_visible < a.first_visible {
            return Some(1);
        }
        let saving = a.per_token.checked_sub(b.per_token)?.as_nanos();
        let setup = (b.first_visible - a.first_visible).as_nanos();
        let tokens = u32::try_from(setup.checked_div(saving)?)
            .ok()?
            .checked_add(2)?;
        a.completion(tokens, Duration::ZERO)?;
        b.completion(tokens, Duration::ZERO)?;
        Some(tokens)
    }

    pub(crate) fn plan(
        self,
        host: HostState,
        cap: Option<usize>,
        refusal: Option<DraftReason>,
        review: Option<DraftReview>,
    ) -> DraftPlan {
        use DraftReason::*;
        let output_tokens = self
            .expected_output_tokens
            .min(cap.and_then(|n| n.try_into().ok()).unwrap_or(u32::MAX));
        let reply_cap = review.and_then(|r| r.reply_cap);
        let estimate = |cost: Costs, arm: usize| {
            if let Some(limit) = reply_cap {
                if cap != Some(limit as usize) {
                    return None;
                }
                return review?.completion_p95.map(|times| times[arm]);
            }
            if review.is_some_and(|r| r.pairs == 0) {
                None
            } else {
                cost.completion(output_tokens, Duration::ZERO)
            }
        };
        let ordinary_time = estimate(self.ordinary, 0);
        let drafted_time = estimate(self.drafted, 1);
        let (enable, reason) = if let Some(reason) = refusal {
            (false, reason)
        } else if host_veto(host) {
            (false, HostPressure)
        } else if review.is_some_and(|r| {
            r.recommendation != Recommendation::Candidate
                || r.power_saving != host.power_saving
                || cap != Some(reply_cap.unwrap_or(self.expected_output_tokens) as usize)
        }) {
            (false, Unqualified)
        } else if output_tokens == 0 || ordinary_time.is_none() || drafted_time.is_none() {
            (false, MissingEstimate)
        } else if let Some(r) = review
            && let Some(target) = self.first_visible_target
            && r.drafted_first_visible_p95.is_none_or(|d| d > target)
        {
            (false, FirstVisibleTarget)
        } else if let Some(r) = review
            && let Some(limit) = r.decode_step_limit
            && r.longest_drafted_pull.is_none_or(|elapsed| elapsed > limit)
        {
            (false, DecodeStepLimit)
        } else if review.is_none()
            && let Some(target) = self.first_visible_target
            && self.ordinary.first_visible.max(self.drafted.first_visible) > target
            && self.ordinary.first_visible != self.drafted.first_visible
        {
            (
                self.drafted.first_visible < self.ordinary.first_visible,
                FirstVisibleTarget,
            )
        } else if host.power_saving == Some(true) {
            match (
                self.ordinary.energy_microjoules,
                self.drafted.energy_microjoules,
            ) {
                (Some(a), Some(b)) if a > 0 && b > 0 => (b < a, Energy),
                _ => (false, MissingEstimate),
            }
        } else {
            (drafted_time < ordinary_time, Completion)
        };
        DraftPlan {
            choice: if enable {
                Speculation::DFlash2
            } else {
                Speculation::Off
            },
            reason,
            costs: self,
            review,
            output_tokens,
            ordinary_time,
            drafted_time,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resident_drafting_obeys_length_first_visibility_power_and_overflow() {
        let timing = |first, per, energy| Costs {
            first_visible: Duration::from_millis(first),
            per_token: Duration::from_millis(per),
            energy_microjoules: energy,
        };
        let costs = DraftCosts {
            ordinary: timing(20, 10, Some(10)),
            drafted: timing(40, 5, Some(12)),
            expected_output_tokens: 20,
            first_visible_target: None,
        };
        assert_eq!(costs.break_even_tokens(), Some(6));
        let mut flat = costs;
        flat.ordinary.per_token = flat.drafted.per_token;
        assert_eq!(flat.break_even_tokens(), None);
        flat.drafted.first_visible = Duration::ZERO;
        assert_eq!(flat.break_even_tokens(), Some(1));
        flat.drafted.first_visible = Duration::MAX;
        flat.drafted.per_token = Duration::ZERO;
        assert_eq!(flat.break_even_tokens(), None);
        let normal = HostState::default();
        #[cfg(feature = "llama-dflash2")]
        {
            let clock = std::sync::Arc::new(crate::planning::ControllerClock::default());
            let decision = costs.plan(normal, Some(6), None, None);
            clock
                .draft
                .set(Box::new(DraftRequest::new(decision)))
                .unwrap();
            let mut slot = clock.acquire().unwrap();
            assert_eq!(slot.draft_baseline(), Some(costs.ordinary.per_token));
            assert!(slot.decode().is_none());
            assert_eq!(
                costs.plan(normal, Some(5), None, None).ordinary_baseline(),
                None
            );
            assert_eq!(
                DraftPlan::trial(Speculation::DFlash2, normal, Some(6), None).ordinary_baseline(),
                None
            );
        }
        let plan = costs.plan(normal, Some(5), None, None);
        assert_eq!(plan.ordinary_time, plan.drafted_time);
        assert_eq!(plan.choice, Speculation::Off);
        assert_eq!(
            costs.plan(normal, Some(6), None, None).choice,
            Speculation::DFlash2
        );
        let visible = DraftCosts {
            first_visible_target: Some(Duration::from_millis(30)),
            ..costs
        };
        let plan = visible.plan(normal, None, None, None);
        assert_eq!(plan.choice, Speculation::Off);
        assert_eq!(plan.reason, DraftReason::FirstVisibleTarget);
        let saving = HostState {
            power_saving: Some(true),
            ..normal
        };
        let earlier = DraftCosts {
            ordinary: timing(40, 5, Some(10)),
            drafted: timing(20, 10, None),
            ..visible
        };
        let prioritised = earlier.plan(saving, None, None, None);
        assert_eq!(prioritised.reason, DraftReason::FirstVisibleTarget);
        assert_eq!(prioritised.choice, Speculation::DFlash2);
        let mut measured = costs;
        for (energy, choice, reason) in [
            (Some(12), Speculation::Off, DraftReason::Energy),
            (None, Speculation::Off, DraftReason::MissingEstimate),
            (Some(9), Speculation::DFlash2, DraftReason::Energy),
        ] {
            measured.drafted.energy_microjoules = energy;
            let plan = measured.plan(saving, None, None, None);
            assert_eq!((plan.choice, plan.reason), (choice, reason));
        }
        measured.drafted.per_token = Duration::MAX;
        assert_eq!(
            measured.plan(normal, None, None, None).reason,
            DraftReason::MissingEstimate
        );
        assert_eq!(
            costs.plan(normal, Some(0), None, None).choice,
            Speculation::Off
        );
    }
}
