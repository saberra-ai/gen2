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
