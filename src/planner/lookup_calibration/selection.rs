use super::*;
use crate::planning::{NativePhase, NativeTimings, PrefillStats, SchedulePlan};

/// Streaming thresholds for one measured lookup request. Cancellation must
/// finish strictly below the limit. The other limits allow equality.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LookupLimits {
    pub first_visible: Duration,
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
    pub groups: usize,
    pub cancellation_groups: usize,
    /// Required live prefix length for a retained conversation profile.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_retained_tokens: Option<usize>,
    pub width: Option<LookupWidth>,
    pub fallback: Option<LookupFallback>,
}

#[derive(Debug, PartialEq)]
pub(crate) struct LookupSnapshot {
    same_model: bool,
    one_shot: bool,
    generation: u64,
    host: HostState,
    tokens: usize,
    scope: Option<Scope>,
    selection: LookupSelection,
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
            host: self.host,
            tokens: self.tokens as usize,
            scope: self.scope.clone(),
            selection: LookupSelection {
                groups: review.groups,
                cancellation_groups: review.delivery.unwrap().cancellation_groups,
                expected_retained_tokens: self
                    .scope
                    .as_ref()
                    .map(|s| s.retained)
                    .filter(|&n| n > 0),
                width: review.preferred,
                fallback: None,
            },
        }
    }
}

impl LookupSnapshot {
    pub(crate) fn apply(
        &self,
        plan: &mut SchedulePlan,
        priority: Priority,
        cap: Option<usize>,
        requires_restore: bool,
    ) {
        use LookupFallback::*;
        let mut choice = self.selection;
        choice.fallback = if plan.prompt_lookup != Some(PromptLookupPolicy::TryLookup) {
            Some(Ineligible)
        } else if !self.same_model {
            Some(Model)
        } else if plan.residency_generation != self.generation {
            Some(Residency)
        } else if plan.host != self.host {
            Some(Host)
        } else if cap != Some(self.tokens) {
            Some(OutputLimit)
        } else if priority != crate::Priority::Foreground {
            Some(Priority)
        } else if requires_restore
            || self.one_shot != plan.one_shot
            || (self.one_shot && plan.expected_context != Some(GenerationContext::Reused))
        {
            Some(Context)
        } else if choice.width.is_none() {
            Some(NoQualifiedWidth)
        } else if self
            .scope
            .as_ref()
            .is_none_or(|s| s.policy != plan.prefill_policy)
        {
            Some(Prefill)
        } else {
            None
        };
        if choice.fallback.is_some() {
            choice.width = None;
            if plan.prompt_lookup == Some(PromptLookupPolicy::TryLookup) {
                plan.prompt_lookup = Some(PromptLookupPolicy::Unqualified);
            }
        }
        plan.lookup_selection = Some(choice);
    }

    pub(crate) fn check_execution(
        &self,
        stats: &PrefillStats,
        native: &NativeTimings,
        reuse: KvReuse,
    ) -> Option<LookupFallback> {
        let Some(scope) = &self.scope else {
            return Some(LookupFallback::Context);
        };
        let matched = if self.one_shot {
            reuse == KvReuse::Cold
                && native.get(&NativePhase::ContextReuse).map(|n| n.calls) == Some(1)
                && !native.contains_key(&NativePhase::ContextCreate)
                && !native.contains_key(&NativePhase::ContextReset)
        } else {
            reuse == KvReuse::WarmAppend(scope.retained) && retained_context(native)
        };
        if !matched {
            return Some(LookupFallback::Context);
        }
        if !scope.matches_prefill(stats, native) {
            return Some(LookupFallback::Prefill);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qualified(plan: SchedulePlan, retained: usize) -> LookupSnapshot {
        LookupSnapshot {
            same_model: true,
            one_shot: plan.one_shot,
            generation: plan.residency_generation,
            host: plan.host,
            tokens: 16,
            scope: Some(Scope {
                policy: plan.prefill_policy,
                batches: vec![38],
                retained,
            }),
            selection: LookupSelection {
                groups: 60,
                cancellation_groups: 60,
                expected_retained_tokens: (!plan.one_shot).then_some(retained),
                width: Some(LookupWidth::Four),
                fallback: None,
            },
        }
    }

    #[test]
    fn measured_width_is_bound_to_the_dispatch_environment() {
        let mut plan = HostState::default()
            .schedule()
            .for_generation(true, true, true);
        plan.expected_context = Some(GenerationContext::Reused);
        plan.prompt_lookup = Some(PromptLookupPolicy::TryLookup);
        let mut profile = qualified(plan, 0);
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
        let mut generated = plan.for_generation(true, true, true);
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
        assert_eq!(conversation.check_execution(&stats, &native, warm), None);
        for reuse in [
            KvReuse::Cold,
            KvReuse::WarmAppend(12),
            KvReuse::ExactRestore(13),
            KvReuse::SharedPrompt(13),
        ] {
            assert_eq!(
                conversation.check_execution(&stats, &native, reuse),
                Some(LookupFallback::Context)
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
                Some(LookupFallback::Context)
            );
            native.remove(&phase);
        }
        let mut split = PrefillStats::default();
        split.observe(plan, 100, Some(19));
        split.observe(plan, 100, Some(19));
        assert_eq!(
            conversation.check_execution(&split, &native, warm),
            Some(LookupFallback::Prefill)
        );
        native.clear();
        assert_eq!(
            conversation.check_execution(&stats, &native, warm),
            Some(LookupFallback::Prefill)
        );
    }
}
