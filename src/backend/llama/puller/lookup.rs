use crate::planning::{LookupFeedback, LookupWidth};
use std::time::Instant;

use super::{DraftNext, DraftStats, ExecError, LlamaBatch, LlamaToken, NativePhase, TokenPuller};
use crate::backend::common::speculative::{
    LOOKUP_ROWS, PromptLookupPredictor, SpeculativePredictor,
};
use crate::backend::llama::{session::DepCtx, timed};

const PROMPT_WINDOW: usize = 4096;

pub(super) struct PromptLookup {
    predictor: PromptLookupPredictor,
    pub(super) allowed: bool,
    pub(super) retained: bool,
    rows: usize,
    fixed_width: Option<LookupWidth>,
    context: usize,
    budget: Option<(u64, LookupFeedback)>,
}

impl PromptLookup {
    fn new(prompt: &[LlamaToken], rows: usize, context: usize) -> Self {
        let mut predictor = PromptLookupPredictor::with_ngram_range(2, 3);
        for token in &prompt[prompt.len().saturating_sub(PROMPT_WINDOW)..] {
            predictor.observe(token.0 as u32);
        }
        Self {
            predictor,
            allowed: false,
            retained: false,
            rows,
            fixed_width: None,
            context,
            budget: None,
        }
    }

    pub(super) fn observe(&mut self, token: LlamaToken) {
        self.predictor.observe(token.0 as u32);
    }

    pub(super) fn set_width(&mut self, width: LookupWidth) {
        self.fixed_width = Some(width);
    }

    pub(super) fn set_budget(&mut self, us: u64) {
        self.budget = Some((us, LookupFeedback::new(self.max_proposals())));
    }

    pub(super) fn record_block(
        &mut self,
        stats: &mut DraftStats,
        proposed: usize,
        elapsed_us: u64,
    ) {
        if let Some((us, feedback)) = &mut self.budget {
            feedback.observe(proposed, elapsed_us, *us, self.fixed_width);
            stats.lookup = Some(*feedback);
        }
    }

    fn max_proposals(&self) -> usize {
        let available = self.rows - 1;
        self.fixed_width
            .map_or(available, |w| available.min(w.proposals()))
    }

    fn proposal_limit(&self, remaining: usize, pos: usize) -> usize {
        remaining
            .min(self.context.saturating_sub(pos))
            .saturating_sub(1)
            .min(self.max_proposals())
            .min(
                self.budget
                    .map_or(usize::MAX, |(_, state)| state.proposal_limit),
            )
    }
}

impl TokenPuller {
    pub(in crate::backend::llama) fn prepare_prompt_lookup(&mut self, prompt: &[LlamaToken]) {
        let Some(DepCtx::Plain { ctx, .. }) =
            self.ctx_cell.as_ref().map(|cell| cell.borrow_dependent())
        else {
            return;
        };
        let rows = LOOKUP_ROWS.min(ctx.n_batch().min(ctx.n_ubatch()) as usize);
        if rows < 2
            || self.cur_pos <= 0
            || self.cur_pos as usize != prompt.len()
            || ctx.kv_cache_seq_pos_max(0) != self.cur_pos - 1
        {
            return;
        }
        self.lookup = Some(PromptLookup::new(prompt, rows, ctx.n_ctx() as usize));
        self.batch = LlamaBatch::new(rows, 1);
    }

    pub(super) fn next_lookup_token(
        &mut self,
        draft: Option<&mut Option<DraftStats>>,
        allowed: bool,
    ) -> Result<LlamaToken, ExecError> {
        ExecError::check_cancelled(&self.cancel)?;
        let anchor = match self.block.next_action() {
            DraftNext::Verified(token) => {
                let lookup = self.lookup.as_mut().unwrap();
                lookup.observe(token);
                if lookup.retained {
                    self.generated.push(token);
                }
                return Ok(token);
            }
            DraftNext::Correction(token) => token,
            DraftNext::Sample => self.sample_one()?,
        };
        ExecError::check_cancelled(&self.cancel)?;
        if self.is_text_end(anchor) || self.can_skip_advance() {
            return Ok(anchor);
        }
        let lookup = self.lookup.as_mut().unwrap();
        lookup.observe(anchor);
        let limit = lookup.proposal_limit(
            self.max_tokens.unwrap() - self.produced,
            self.cur_pos as usize,
        );
        if !allowed || limit == 0 {
            self.decode_single(anchor)?;
            return Ok(anchor);
        }
        let mut scratch = None;
        let timer = draft
            .or_else(|| lookup.budget.as_ref().map(|_| &mut scratch))
            .map(|stats| (stats, Instant::now()));
        let proposed = timed(NativePhase::Draft, || {
            lookup
                .predictor
                .draft(limit)
                .into_iter()
                .map(|id| LlamaToken(id as i32))
                .collect::<Vec<_>>()
        });
        if proposed.is_empty() {
            self.decode_single(anchor)?;
        } else {
            let timing = timer.map(|(stats, t)| (stats, t.elapsed().as_micros() as u64));
            let retained = lookup.retained;
            self.verify_block(anchor, &proposed, proposed.len(), timing)?;
            if retained {
                self.generated.push(anchor);
            }
        }
        Ok(anchor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_reserves_the_anchor_before_clipping_proposals() {
        let mut lookup = PromptLookup::new(&[], LOOKUP_ROWS, 64);
        assert_eq!(lookup.proposal_limit(10, 4), 4);
        assert_eq!(lookup.proposal_limit(3, 4), 2);
        assert_eq!(lookup.proposal_limit(10, 62), 1);
        assert_eq!(lookup.proposal_limit(10, 63), 0);
        assert_eq!(lookup.proposal_limit(10, 64), 0);
        lookup.rows = 2;
        assert_eq!(lookup.proposal_limit(10, 4), 1);
    }

    #[test]
    fn lookup_width_only_narrows_the_current_request() {
        for (width, proposals) in [(LookupWidth::Four, 4), (LookupWidth::Two, 2)] {
            let mut lookup = PromptLookup::new(&[], LOOKUP_ROWS, 64);
            lookup.set_width(width);
            assert_eq!(lookup.proposal_limit(10, 4), proposals);
            assert_eq!(lookup.proposal_limit(2, 4), 1);
            assert_eq!(lookup.proposal_limit(10, 62), 1);
            let mut small_batch = PromptLookup::new(&[], 2, 64);
            small_batch.set_width(width);
            assert_eq!(small_batch.proposal_limit(10, 4), 1);
        }
        assert_eq!(
            PromptLookup::new(&[], LOOKUP_ROWS, 64).proposal_limit(10, 4),
            4
        );
    }

    #[test]
    fn lookup_budget_caps_proposals_and_resets_on_the_next_request() {
        let mut lookup = PromptLookup::new(&[], LOOKUP_ROWS, 64);
        let mut stats = DraftStats::default();
        lookup.set_budget(16);
        lookup.record_block(&mut stats, 4, 17);
        assert_eq!(lookup.proposal_limit(10, 4), 2);
        assert_eq!(lookup.proposal_limit(10, 62), 1);
        assert_eq!(stats.lookup.unwrap().overruns, 1);
        lookup.record_block(&mut stats, 2, 17);
        assert_eq!(lookup.proposal_limit(10, 4), 0);
        assert_eq!(stats.lookup.unwrap().overruns, 2);
        let next = PromptLookup::new(&[], LOOKUP_ROWS, 64);
        assert_eq!(next.proposal_limit(10, 4), 4);
    }

    #[test]
    fn measured_overrun_stops_proposals_without_switching_width() {
        for width in [LookupWidth::Two, LookupWidth::Four] {
            let mut lookup = PromptLookup::new(&[], LOOKUP_ROWS, 64);
            let mut stats = DraftStats::default();
            lookup.set_width(width);
            lookup.set_budget(16);
            lookup.record_block(&mut stats, width.proposals(), 16);
            assert_eq!(lookup.proposal_limit(10, 4), width.proposals());
            assert_eq!(stats.lookup.unwrap().overruns, 0);
            lookup.record_block(&mut stats, width.proposals(), 17);
            assert_eq!(lookup.proposal_limit(10, 4), 0);
            assert_eq!(
                stats.lookup.unwrap(),
                LookupFeedback {
                    overruns: 1,
                    proposal_limit: 0
                }
            );
        }
    }

    #[test]
    fn lookup_matches_only_the_prompt_tail_and_observed_output() {
        let mut prompt = vec![LlamaToken(7), LlamaToken(8), LlamaToken(9)];
        prompt.extend(vec![LlamaToken(0); PROMPT_WINDOW - 3]);
        prompt.extend([LlamaToken(1), LlamaToken(2), LlamaToken(3)]);
        let mut lookup = PromptLookup::new(&prompt, LOOKUP_ROWS, 8192);
        lookup.observe(LlamaToken(7));
        lookup.observe(LlamaToken(8));
        assert!(lookup.predictor.draft(1).is_empty());
        lookup.observe(LlamaToken(1));
        assert!(lookup.predictor.draft(1).is_empty());
        lookup.observe(LlamaToken(2));
        assert_eq!(lookup.predictor.draft(1), [3]);
        lookup.observe(LlamaToken(7));
        lookup.observe(LlamaToken(8));
        assert_eq!(lookup.predictor.draft(1), [1]);
    }
}
