use crate::planning::{
    CalibrationKey, ExecutionAnalysis, NativePhase, PrefillPolicy, SchedulePlan, TurnPlan,
    native::retained_context,
};
use crate::{Priority, kv::KvReuse};
use sha2::{Digest, Sha256};
#[cfg(feature = "backend-llamacpp")]
use std::sync::{Arc, OnceLock};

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
        Self::eligible(plan, schedule)
            && schedule.prefill_policy == self.prefill_policy
            && plan.max_tokens == Some(self.max_tokens as usize)
            && self.retained_tokens > 0
            && self.retained_tokens <= self.prompt_tokens
    }

    pub(crate) fn eligible(plan: &TurnPlan, schedule: &SchedulePlan) -> bool {
        #[cfg(feature = "llama-prompt-lookup")]
        if schedule.prompt_lookup.is_some() {
            return false;
        }
        !schedule.one_shot
            && !schedule.prefill_trial
            && schedule.prefill_review.is_none()
            && plan.priority == Priority::Foreground
            && !plan.requires_restore
            && !plan.grammar
            && !plan.full_context
            && plan
                .max_tokens
                .is_some_and(|n| n > 0 && u32::try_from(n).is_ok())
    }
}

/// Native prefix decision before the first prompt batch on a tracked stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub struct RetainedBoundary {
    pub input: RetainedInput,
    /// Offset from the dispatch origin used by the execution report.
    pub observed_us: u64,
}

#[cfg(feature = "backend-llamacpp")]
#[derive(Debug)]
pub(crate) struct RetainedWatch {
    pub(crate) host: crate::planning::HostState,
    pub(crate) policy: PrefillPolicy,
    pub(crate) max_tokens: u32,
    pub(crate) boundary: OnceLock<RetainedBoundary>,
}

/// Nonblocking view of one streamed turn. The table stays frozen while borrowed.
#[cfg(feature = "backend-llamacpp")]
pub struct RetainedForecast<'a> {
    pub(crate) watch: Arc<RetainedWatch>,
    pub(crate) table: &'a super::Calibration,
    pub(crate) base: CalibrationKey,
}

#[cfg(feature = "backend-llamacpp")]
impl RetainedForecast<'_> {
    /// Available once the backend has retained a matching live prefix.
    pub fn boundary(&self) -> Option<RetainedBoundary> {
        self.watch.boundary.get().copied()
    }

    /// Estimate from dispatch, including time already spent. Missing until
    /// the boundary is known or if its profile has too few observations.
    pub fn get(&self) -> Option<super::ReplyForecast> {
        let input = self.boundary()?.input;
        if input.prompt_tokens > self.base.context_tokens {
            return None;
        }
        self.table
            .turn_forecast(self.base.retained_key(Some(input)))
    }
}

impl ExecutionAnalysis {
    /// Identify a retained append only when the native prefill accounts for
    /// exactly the remaining input. Preparing a draft alone is insufficient.
    pub fn retained_input(&self) -> Option<RetainedInput> {
        let n = match self.report.kv_reuse? {
            KvReuse::WarmAppend(n) | KvReuse::PreparedMessage(n) => n,
            _ => return None,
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
        if let Some(KvReuse::PreparedMessage(_)) = self.report.kv_reuse {
            return (input.prompt_tokens == input.retained_tokens
                && self.native.get(&NativePhase::LogitsCheck)?.calls == 1
                && !self.native.contains_key(&NativePhase::Prefill))
            .then_some(input);
        }
        let prefill = self.native.get(&NativePhase::Prefill)?;
        (prefill.calls > 0
            && input.prompt_tokens > input.retained_tokens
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
            hash.update([input.prefill_policy.tag()]);
        }
        self.workload = hash.finalize().into();
        self
    }
}
