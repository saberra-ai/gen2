use serde::Serialize;

/// Wall time in backend iterator calls, including terminal and failed pulls.
/// A pull can return a buffered event or perform work for several tokens.
/// Scheduling waits and controller delivery are outside these intervals.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct DecodeStats {
    pub pulls: u64,
    pub total_us: u64,
    /// Duration of the first pull, measured from entry into that call.
    pub first_us: u64,
    pub max_us: u64,
    /// First completed ordinary text sample, which need not yield visible text.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_sample: Option<FirstSample>,
    /// Work within the pulls for completed DFlash2 or prompt lookup blocks.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draft: Option<DraftStats>,
}

/// Wall time inside a backend pull. Both intervals are included in total_us.
/// A backend can submit asynchronous work. Neither interval measures GPU time.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct FirstSample {
    /// Includes waiting for the final prompt logits, masking and selecting a token.
    pub sample_us: u64,
    /// Submitting that token to advance the context. Absent for an end token
    /// or when a one-shot turn skips its final context advance.
    pub advance_us: Option<u64>,
}

/// Aggregate work for completed DFlash2 or prompt lookup blocks in one turn.
/// Prompt lookup counts proposed tokens copied from the context and verified
/// by the target model.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct DraftStats {
    pub blocks: u64,
    /// Draft tokens before applying the remaining output budget.
    pub proposed: u64,
    /// Proposed tokens retained for target verification after the output cap.
    pub verified: u64,
    /// Verified draft tokens accepted by the target, excluding bonus tokens.
    pub accepted: u64,
    pub proposal_us: u64,
    pub verification_us: u64,
    pub max_block_us: u64,
    #[cfg(feature = "llama-prompt-lookup")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lookup: Option<LookupFeedback>,
}

/// State after the last completed block of a time-limited prompt lookup.
#[cfg(feature = "llama-prompt-lookup")]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct LookupFeedback {
    pub overruns: u8,
    /// Ceiling for subsequent proposals. Zero leaves only ordinary decoding.
    pub proposal_limit: usize,
}

#[cfg(feature = "llama-prompt-lookup")]
impl LookupFeedback {
    pub(crate) fn new(proposal_limit: usize) -> Self {
        Self {
            overruns: 0,
            proposal_limit,
        }
    }

    pub(crate) fn observe(&mut self, proposed: usize, elapsed_us: u64, budget_us: u64) {
        if self.proposal_limit > 0 && elapsed_us > budget_us {
            self.overruns += 1;
            self.proposal_limit = if proposed > 2 { 2 } else { 0 };
        }
    }
}

#[cfg(all(test, feature = "llama-prompt-lookup"))]
#[test]
fn prompt_lookup_only_shrinks_after_a_slow_block() {
    let mut state = LookupFeedback::new(4);
    state.observe(4, 16, 16);
    assert_eq!(state, LookupFeedback::new(4));
    state.observe(3, 17, 16);
    assert_eq!((state.overruns, state.proposal_limit), (1, 2));
    state.observe(2, 10, 16);
    assert_eq!((state.overruns, state.proposal_limit), (1, 2));
    state.observe(2, u64::MAX, 16);
    assert_eq!((state.overruns, state.proposal_limit), (2, 0));
    let mut short = LookupFeedback::new(4);
    short.observe(1, 17, 16);
    assert_eq!((short.overruns, short.proposal_limit), (1, 0));
}

impl DecodeStats {
    pub(crate) fn observe(&mut self, elapsed_us: u64) {
        if self.pulls == 0 {
            self.first_us = elapsed_us;
        }
        self.pulls = self.pulls.saturating_add(1);
        self.total_us = self.total_us.saturating_add(elapsed_us);
        self.max_us = self.max_us.max(elapsed_us);
    }
}
