use super::*;
use crate::planning::{NativePhase, NativeTimings, PrefillStats, SchedulePlan};

/// Streaming thresholds for one measured lookup request. Cancellation must
/// finish strictly below the limit. The other limits allow equality.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LookupLimits {
    pub first_visible: Duration,
    /// Maximum observed proposal and verification time. On a later overrun,
    /// the request finishes without making further proposals.
    pub block: Duration,
    pub gap: Duration,
    pub cancellation: Duration,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub enum LookupFallback {
    Ineligible,
    Model,
    Residency,
    Host,
    OutputLimit,
    Priority,
    Context,
    Prefill,
    NoQualifiedWidth,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct LookupSelection {
    /// Set when the profile permits natural stops below the output cap.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reply_cap: Option<u32>,
    pub groups: usize,
    pub cancellation_groups: usize,
    /// Required live prefix length for a retained conversation profile.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_retained_tokens: Option<usize>,
    /// Frozen streaming verdicts before checking dispatch eligibility.
    pub two_proposals: LookupDecision,
    pub four_proposals: LookupDecision,
    pub width: Option<LookupWidth>,
    pub fallback: Option<LookupFallback>,
}

#[derive(Debug, PartialEq)]
pub(crate) struct LookupSnapshot {
    same_model: bool,
    one_shot: bool,
    generation: u64,
    block_budget_us: u64,
    host: HostState,
    output: Output,
    scope: Option<Scope>,
    selection: LookupSelection,
    prepared: Option<(Scope, LookupSelection)>,
}

impl LookupCalibration {
    pub(crate) fn snapshot(&self, model: &Model, limits: LookupLimits) -> LookupSnapshot {
        let review = self.stream_review(
            limits.first_visible,
            limits.block,
            limits.gap,
            limits.cancellation,
        );
        LookupSnapshot {
            one_shot: self.one_shot,
            same_model: model.id().0 == self.model_id
                && model
                    .history()
                    .is_some_and(|h| self.history.ptr_eq(&Arc::downgrade(h))),
            generation: self.generation,
            block_budget_us: limits.block.as_micros().try_into().unwrap_or(u64::MAX),
            host: self.host,
            output: self.output,
            scope: self.scope.clone(),
            prepared: None,
            selection: LookupSelection {
                reply_cap: review.reply_cap,
                groups: review.groups,
                cancellation_groups: review.delivery.unwrap().cancellation_groups,
                two_proposals: review.comparisons[0].decision,
                four_proposals: review.comparisons[1].decision,
                expected_retained_tokens: self
                    .scope
                    .as_ref()
                    .map(Scope::retained)
                    .filter(|&n| n > 0),
                width: review.preferred,
                fallback: None,
            },
        }
    }
}

impl LookupSnapshot {
    pub(crate) fn with_prepared(mut self, other: Self) -> Result<Self> {
        let incompatible = || {
            Error::InvalidRequest(
                "expected matched lookup trials for ordinary and longer prepared prefixes".into(),
            )
        };
        let ordinary = self.scope.as_ref().ok_or_else(incompatible)?;
        let prepared = other.scope.ok_or_else(incompatible)?;
        let total = |s: &Scope| s.retained() + s.batches.iter().sum::<usize>();
        if self.one_shot
            || other.one_shot
            || !self.same_model
            || !other.same_model
            || self.generation != other.generation
            || self.block_budget_us != other.block_budget_us
            || self.host != other.host
            || self.output != other.output
            || ordinary.policy != prepared.policy
            || ordinary.retained() >= prepared.retained()
            || total(ordinary) != total(&prepared)
        {
            return Err(incompatible());
        }
        self.prepared = Some((prepared, other.selection));
        Ok(self)
    }

    pub(crate) fn apply(
        &self,
        plan: &mut SchedulePlan,
        priority: Priority,
        cap: Option<usize>,
        requires_restore: bool,
    ) {
        use LookupFallback::*;
        plan.lookup_block_budget_us = Some(self.block_budget_us);
        plan.prompt_lookup = plan
            .prompt_lookup
            .map(|policy| policy.with_block_budget(plan.lookup_block_budget_us));
        let veto = if plan.prompt_lookup != Some(PromptLookupPolicy::TryLookup) {
            Some(Ineligible)
        } else if !self.same_model {
            Some(Model)
        } else if plan.residency_generation != self.generation {
            Some(Residency)
        } else if plan.host != self.host {
            Some(Host)
        } else if cap != Some(self.output.cap() as usize) {
            Some(OutputLimit)
        } else if priority != crate::Priority::Foreground {
            Some(Priority)
        } else if requires_restore
            || self.one_shot != plan.one_shot
            || self
                .scope
                .as_ref()
                .is_some_and(|s| s.delivery != plan.delivery)
            || (self.one_shot && plan.expected_context != Some(GenerationContext::Reused))
        {
            Some(Context)
        } else if self
            .scope
            .as_ref()
            .is_none_or(|s| s.policy != plan.prefill_policy)
        {
            Some(Prefill)
        } else {
            None
        };
        let decide = |mut choice: LookupSelection| {
            choice.fallback = match (veto, choice.width) {
                (Some(Prefill) | None, None) => Some(NoQualifiedWidth),
                _ => veto,
            };
            if choice.fallback.is_some() {
                choice.width = None;
            }
            choice
        };
        let choice = decide(self.selection);
        plan.lookup_prepared = self.prepared.as_ref().map(|(_, other)| decide(*other));
        if choice.width.is_none()
            && plan.lookup_prepared.and_then(|p| p.width).is_none()
            && plan.prompt_lookup == Some(PromptLookupPolicy::TryLookup)
        {
            plan.prompt_lookup = Some(PromptLookupPolicy::Unqualified);
        }
        plan.lookup_selection = Some(choice);
    }

    pub(crate) fn check_execution(
        &self,
        stats: &PrefillStats,
        native: &NativeTimings,
        reuse: KvReuse,
    ) -> std::result::Result<LookupWidth, LookupFallback> {
        let (scope, choice) = match &self.prepared {
            Some((scope, choice)) if reuse == scope.reuse => (scope, choice),
            _ => (
                self.scope.as_ref().ok_or(LookupFallback::Context)?,
                &self.selection,
            ),
        };
        let matched = if self.one_shot {
            reuse == KvReuse::Cold
                && native.get(&NativePhase::ContextReuse).map(|n| n.calls) == Some(1)
                && !native.contains_key(&NativePhase::ContextCreate)
                && !native.contains_key(&NativePhase::ContextReset)
        } else {
            reuse == scope.reuse && retained_context(native)
        };
        if !matched {
            return Err(LookupFallback::Context);
        }
        if !scope.matches_prefill(stats, native) {
            return Err(LookupFallback::Prefill);
        }
        choice.width.ok_or(LookupFallback::NoQualifiedWidth)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qualified(plan: SchedulePlan, retained: usize) -> LookupSnapshot {
        LookupSnapshot {
            same_model: true,
            prepared: None,
            one_shot: plan.one_shot,
            generation: plan.residency_generation,
            block_budget_us: 20_000,
            host: plan.host,
            output: Output::Fixed(16),
            scope: Some(Scope {
                delivery: plan.delivery,
                policy: plan.prefill_policy,
                batches: vec![38],
                reuse: if plan.one_shot {
                    KvReuse::Cold
                } else {
                    KvReuse::WarmAppend(retained)
                },
            }),
            selection: LookupSelection {
                reply_cap: None,
                groups: 60,
                cancellation_groups: 60,
                two_proposals: LookupDecision::Qualified,
                four_proposals: LookupDecision::Qualified,
                expected_retained_tokens: (!plan.one_shot).then_some(retained),
                width: Some(LookupWidth::Four),
                fallback: None,
            },
        }
    }

    #[cfg(feature = "backend-llamacpp")]
    impl LookupSnapshot {
        pub(crate) fn with_test_budget(
            control: &crate::planning::ExecutionAnalysis,
            width: LookupWidth,
            budget_us: u64,
        ) -> Self {
            let mut profile = qualified(control.schedule.unwrap(), 0);
            profile.scope.as_mut().unwrap().batches =
                control.prefill.unwrap().batch_tokens().to_vec();
            profile.selection.width = Some(width);
            profile.block_budget_us = budget_us;
            profile
        }
    }

    #[test]
    fn prepared_width_depends_on_the_actual_prefix_and_its_own_evidence() {
        use crate::planning::NativeTiming;
        let mut plan = HostState::default().schedule();
        plan.prompt_lookup = Some(PromptLookupPolicy::TryLookup);
        for (short, long) in [
            (Some(LookupWidth::Two), Some(LookupWidth::Four)),
            (None, Some(LookupWidth::Two)),
            (Some(LookupWidth::Four), None),
            (None, None),
        ] {
            let mut ordinary = qualified(plan, 13);
            ordinary.selection.width = short;
            let mut prepared = qualified(plan, 45);
            prepared.selection.width = long;
            prepared.scope.as_mut().unwrap().batches = vec![6];
            let profile = ordinary.with_prepared(prepared).unwrap();
            let mut dispatch = plan;
            profile.apply(&mut dispatch, Priority::Foreground, Some(16), false);
            assert_eq!(dispatch.lookup_block_budget_us, Some(20_000));
            assert_eq!(dispatch.lookup_selection.unwrap().width, short);
            assert_eq!(dispatch.lookup_prepared.unwrap().width, long);
            assert_eq!(
                dispatch.prompt_lookup == Some(PromptLookupPolicy::TryLookup),
                short.or(long).is_some()
            );
            for (kept, pending, expected) in [
                (13, 38, short.ok_or(LookupFallback::NoQualifiedWidth)),
                (45, 6, long.ok_or(LookupFallback::NoQualifiedWidth)),
                (45, 38, Err(LookupFallback::Prefill)),
                (33, 18, Err(LookupFallback::Context)),
            ] {
                let mut stats = PrefillStats::default();
                stats.observe(dispatch, 100, Some(pending));
                let mut native = NativeTimings::new();
                native.insert(
                    NativePhase::Prefill,
                    NativeTiming {
                        calls: 1,
                        submitted_tokens: Some(pending as u64),
                        ..Default::default()
                    },
                );
                assert_eq!(
                    profile.check_execution(&stats, &native, KvReuse::WarmAppend(kept)),
                    expected
                );
            }
            profile.apply(&mut dispatch, Priority::Background, Some(16), false);
            assert!(dispatch.lookup_selection.unwrap().width.is_none());
            assert!(dispatch.lookup_prepared.unwrap().width.is_none());
        }
    }

    #[test]
    fn complete_message_requires_the_live_scores_and_no_foreground_batches() {
        use crate::planning::NativeTiming;
        let plan = HostState::default().schedule();
        let mut ordinary = qualified(plan, 13);
        ordinary.selection.width = Some(LookupWidth::Two);
        let mut complete = qualified(plan, 51);
        let reuse = KvReuse::PreparedMessage(51);
        let scope = complete.scope.as_mut().unwrap();
        scope.reuse = reuse;
        scope.batches.clear();
        let profile = ordinary.with_prepared(complete).unwrap();
        let stats = PrefillStats::default();
        let mut native = NativeTimings::new();
        let one = NativeTiming {
            calls: 1,
            ..Default::default()
        };
        let reject = Err(LookupFallback::Prefill);
        assert_eq!(profile.check_execution(&stats, &native, reuse), reject);
        native.insert(NativePhase::LogitsCheck, NativeTiming { calls: 2, ..one });
        assert_eq!(profile.check_execution(&stats, &native, reuse), reject);
        native.insert(NativePhase::LogitsCheck, one);
        assert_eq!(
            profile.check_execution(&stats, &native, reuse),
            Ok(LookupWidth::Four)
        );
        for other in [
            KvReuse::PreparedMessage(50),
            KvReuse::WarmAppend(51),
            KvReuse::Cold,
        ] {
            assert_eq!(
                profile.check_execution(&stats, &native, other),
                Err(LookupFallback::Context)
            );
        }
        let mut observed = stats;
        observed.observe(plan, 50, Some(1));
        assert_eq!(profile.check_execution(&observed, &native, reuse), reject);
        native.insert(NativePhase::Prefill, one);
        assert_eq!(profile.check_execution(&stats, &native, reuse), reject);
        native.remove(&NativePhase::Prefill);
        native.insert(NativePhase::Restore, one);
        assert_eq!(
            profile.check_execution(&stats, &native, reuse),
            Err(LookupFallback::Context)
        );
        let mut ordinary_stats = stats;
        ordinary_stats.observe(plan, 50, Some(38));
        let mut ordinary_native = NativeTimings::new();
        ordinary_native.insert(
            NativePhase::Prefill,
            NativeTiming {
                submitted_tokens: Some(38),
                ..one
            },
        );
        assert_eq!(
            profile.check_execution(&ordinary_stats, &ordinary_native, KvReuse::WarmAppend(13)),
            Ok(LookupWidth::Two)
        );
    }

    #[test]
    fn incompatible_prefix_profiles_cannot_be_combined() {
        let plan = HostState::default().schedule();
        let ordinary = || qualified(plan, 13);
        let prepared = || {
            let mut p = qualified(plan, 45);
            p.scope.as_mut().unwrap().batches = vec![6];
            p
        };
        assert!(ordinary().with_prepared(prepared()).is_ok());
        assert!(ordinary().with_prepared(ordinary()).is_err());
        assert!(prepared().with_prepared(ordinary()).is_err());
        for change in [
            |p: &mut LookupSnapshot| p.same_model = false,
            |p: &mut LookupSnapshot| p.generation += 1,
            |p: &mut LookupSnapshot| p.block_budget_us += 1,
            |p: &mut LookupSnapshot| p.host.paused = true,
            |p: &mut LookupSnapshot| p.one_shot = true,
            |p: &mut LookupSnapshot| p.output = Output::Fixed(17),
            |p: &mut LookupSnapshot| p.output = Output::Replies(16),
            |p: &mut LookupSnapshot| p.scope.as_mut().unwrap().batches[0] += 1,
            |p: &mut LookupSnapshot| p.scope.as_mut().unwrap().policy = PrefillPolicy::FirstText,
            |p: &mut LookupSnapshot| p.scope = None,
        ] {
            let mut p = prepared();
            change(&mut p);
            assert!(ordinary().with_prepared(p).is_err());
        }
    }

    #[test]
    fn measured_width_is_bound_to_the_dispatch_environment() {
        let mut plan = HostState::default().schedule().for_generation(
            true,
            true,
            true,
            Some(crate::planning::Delivery::Stream),
        );
        plan.expected_context = Some(GenerationContext::Reused);
        plan.prompt_lookup = Some(PromptLookupPolicy::TryLookup);
        let mut profile = qualified(plan, 0);
        let mut zero = qualified(plan, 0);
        zero.block_budget_us = 0;
        let mut disabled = plan;
        zero.apply(&mut disabled, Priority::Foreground, Some(16), false);
        assert_eq!(disabled.lookup_block_budget_us, Some(0));
        assert_eq!(disabled.prompt_lookup, Some(PromptLookupPolicy::StepBudget));
        assert_eq!(disabled.lookup_selection.unwrap().width, None);
        let choose = |profile: &LookupSnapshot, mut schedule: SchedulePlan| {
            profile.apply(&mut schedule, Priority::Foreground, Some(16), false);
            let choice = schedule.lookup_selection.unwrap();
            assert_eq!(
                choice.width.is_some(),
                schedule.prompt_lookup == Some(PromptLookupPolicy::TryLookup)
            );
            assert_eq!(choice.width.is_some(), choice.fallback.is_none());
            choice.fallback
        };
        assert_eq!(choose(&profile, plan), None);
        let mut changed = plan;
        changed.delivery = Some(crate::planning::Delivery::Complete);
        assert_eq!(choose(&profile, changed), Some(LookupFallback::Context));
        changed = plan;
        changed.expected_context = Some(GenerationContext::Created);
        assert_eq!(choose(&profile, changed), Some(LookupFallback::Context));
        changed = plan;
        changed.host.power_saving = Some(false);
        assert_eq!(choose(&profile, changed), Some(LookupFallback::Host));
        changed = plan;
        changed.residency_generation += 1;
        assert_eq!(choose(&profile, changed), Some(LookupFallback::Residency));
        changed = plan;
        changed.prompt_lookup = Some(PromptLookupPolicy::NonGreedy);
        assert_eq!(choose(&profile, changed), Some(LookupFallback::Ineligible));
        profile.same_model = false;
        assert_eq!(choose(&profile, plan), Some(LookupFallback::Model));
    }

    #[test]
    fn warm_lookup_requires_matching_native_work_before_the_first_proposal() {
        use crate::planning::NativeTiming;
        let mut plan = HostState::default().schedule();
        plan.prompt_lookup = Some(PromptLookupPolicy::TryLookup);
        let conversation = qualified(plan, 13);
        let mut generated =
            plan.for_generation(true, true, true, Some(crate::planning::Delivery::Stream));
        generated.expected_context = Some(GenerationContext::Reused);
        let independent = qualified(generated, 0);
        for (profile, mut dispatch, restore) in [
            (&conversation, generated, false),
            (&independent, plan, false),
            (&conversation, plan, true),
        ] {
            profile.apply(&mut dispatch, Priority::Foreground, Some(16), restore);
            assert_eq!(
                dispatch.lookup_selection.unwrap().fallback,
                Some(LookupFallback::Context)
            );
            assert_eq!(
                dispatch.prompt_lookup,
                Some(PromptLookupPolicy::Unqualified)
            );
        }
        conversation.apply(&mut plan, Priority::Foreground, Some(16), false);
        assert_eq!(
            plan.lookup_selection.unwrap().width,
            Some(LookupWidth::Four)
        );
        let mut stats = PrefillStats::default();
        stats.observe(plan, 200, Some(38));
        let mut native = NativeTimings::new();
        native.insert(
            NativePhase::Prefill,
            NativeTiming {
                calls: 1,
                submitted_tokens: Some(38),
                ..Default::default()
            },
        );
        let warm = KvReuse::WarmAppend(13);
        assert_eq!(
            conversation.check_execution(&stats, &native, warm),
            Ok(LookupWidth::Four)
        );
        for reuse in [
            KvReuse::Cold,
            KvReuse::WarmAppend(12),
            KvReuse::ExactRestore(13),
            KvReuse::SharedPrompt(13),
        ] {
            assert_eq!(
                conversation.check_execution(&stats, &native, reuse),
                Err(LookupFallback::Context)
            );
        }
        for phase in [
            NativePhase::ContextCreate,
            NativePhase::Restore,
            NativePhase::ContextReuse,
            NativePhase::ContextReset,
        ] {
            native.insert(phase, NativeTiming::default());
            assert_eq!(
                conversation.check_execution(&stats, &native, warm),
                Err(LookupFallback::Context)
            );
            native.remove(&phase);
        }
        let mut split = PrefillStats::default();
        split.observe(plan, 100, Some(19));
        split.observe(plan, 100, Some(19));
        assert_eq!(
            conversation.check_execution(&split, &native, warm),
            Err(LookupFallback::Prefill)
        );
        native.clear();
        assert_eq!(
            conversation.check_execution(&stats, &native, warm),
            Err(LookupFallback::Prefill)
        );
    }
}
