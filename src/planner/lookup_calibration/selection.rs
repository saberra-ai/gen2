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
    pub width: Option<LookupWidth>,
    pub fallback: Option<LookupFallback>,
}

#[derive(Debug, PartialEq)]
pub(crate) struct LookupSnapshot {
    same_model: bool,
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
                width: review.preferred,
                fallback: None,
            },
        }
    }
}

impl LookupSnapshot {
    pub(crate) fn apply(&self, plan: &mut SchedulePlan, priority: Priority, cap: Option<usize>) {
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
        } else if plan.expected_context != Some(GenerationContext::Reused) {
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
    ) -> Option<LookupFallback> {
        if native.get(&NativePhase::ContextReuse).map(|n| n.calls) != Some(1)
            || native.contains_key(&NativePhase::ContextCreate)
            || native.contains_key(&NativePhase::ContextReset)
        {
            return Some(LookupFallback::Context);
        }
        if stats.fallback.is_some()
            || self
                .scope
                .as_ref()
                .is_none_or(|s| stats.batch_tokens() != s.batches)
            || stats.adaptive_steps != stats.batch_tokens().len() as u64
            || native
                .get(&NativePhase::Prefill)
                .and_then(|n| n.submitted_tokens)
                != Some(stats.batch_tokens().iter().sum::<usize>() as u64)
        {
            return Some(LookupFallback::Prefill);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measured_width_is_bound_to_the_dispatch_environment() {
        let host = HostState::default();
        let mut plan = host.schedule().for_generation(true, true, true);
        plan.expected_context = Some(GenerationContext::Reused);
        plan.prompt_lookup = Some(PromptLookupPolicy::TryLookup);
        let mut profile = LookupSnapshot {
            same_model: true,
            generation: plan.residency_generation,
            host,
            tokens: 16,
            scope: Some(Scope {
                policy: plan.prefill_policy,
                batches: vec![38],
            }),
            selection: LookupSelection {
                groups: 60,
                cancellation_groups: 60,
                width: Some(LookupWidth::Four),
                fallback: None,
            },
        };
        let choose = |profile: &LookupSnapshot, mut schedule: SchedulePlan| {
            profile.apply(&mut schedule, Priority::Foreground, Some(16));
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
}
