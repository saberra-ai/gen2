use crate::planning::{
    CalibrationKey, ExecutionAnalysis, NativePhase, PrefillPolicy, SchedulePlan, TurnPlan,
    native::retained_context,
};
use crate::{Priority, kv::KvReuse};
use sha2::{Digest, Sha256};

/// Observed input and output limit for a live text append. Includes template tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub struct RetainedInput {
    pub prompt_tokens: u32,
    pub retained_tokens: u32,
    pub max_tokens: u32,
    pub prefill_policy: PrefillPolicy,
}

impl RetainedInput {
    pub(crate) fn matches(&self, plan: &TurnPlan, schedule: &SchedulePlan) -> bool {
        #[cfg(feature = "llama-prompt-lookup")]
        if schedule.prompt_lookup.is_some() {
            return false;
        }
        !schedule.one_shot
            && !schedule.prefill_trial
            && schedule.prefill_review.is_none()
            && schedule.prefill_policy == self.prefill_policy
            && plan.priority == Priority::Foreground
            && !plan.requires_restore
            && !plan.grammar
            && !plan.full_context
            && plan.max_tokens == Some(self.max_tokens as usize)
            && self.max_tokens > 0
            && self.retained_tokens > 0
            && self.retained_tokens < self.prompt_tokens
    }
}

impl ExecutionAnalysis {
    /// Identify a retained append only when the native prefill accounts for
    /// exactly the remaining input. Preparing a draft alone is insufficient.
    pub fn retained_input(&self) -> Option<RetainedInput> {
        let Some(KvReuse::WarmAppend(n)) = self.report.kv_reuse else {
            return None;
        };
        let schedule = self.schedule?;
        let plan = &self.report.plan;
        let input = RetainedInput {
            prompt_tokens: self.report.prompt_tokens?,
            retained_tokens: n.try_into().ok()?,
            max_tokens: plan.max_tokens?.try_into().ok()?,
            prefill_policy: schedule.prefill_policy,
        };
        if !input.matches(plan, &schedule)
            || self.resume.is_some()
            || self.draft_at_dispatch.is_some()
            || self.draft.is_some()
            || !retained_context(&self.native)
            || self.native.contains_key(&NativePhase::GrammarSetup)
            || self.native.contains_key(&NativePhase::Draft)
        {
            return None;
        }
        let prefill = self.native.get(&NativePhase::Prefill)?;
        (prefill.calls > 0
            && prefill.submitted_tokens
                == Some(u64::from(input.prompt_tokens - input.retained_tokens)))
        .then_some(input)
    }
}

impl CalibrationKey {
    pub(crate) fn retained_key(mut self, input: Option<RetainedInput>) -> Self {
        let mut hash = Sha256::new()
            .chain_update(b"gen2.retained.v1")
            .chain_update(self.workload);
        if let Some(input) = input {
            hash.update(input.prompt_tokens.to_le_bytes());
            hash.update(input.retained_tokens.to_le_bytes());
            hash.update(input.max_tokens.to_le_bytes());
            hash.update([match input.prefill_policy {
                PrefillPolicy::Responsive => 1,
                PrefillPolicy::FirstText => 2,
            }]);
        }
        self.workload = hash.finalize().into();
        self
    }
}
