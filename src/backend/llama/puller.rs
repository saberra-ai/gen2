use std::sync::atomic::{AtomicBool, Ordering};

use encoding_rs::UTF_8;
use llama_cpp_2::ggml_time_us;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::AddBos;
use llama_cpp_2::mtmd::{MtmdAudioOutputMode, MtmdPcmChunk};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;

use super::bundle::ModelBundle;
use super::session::{DecodeState, SessionCtxCell};
use crate::backend::common::grammar::GrammarMatcher;
use crate::backend::common::output_filter::OutputFilter;
use crate::backend::common::stop_matcher::StopMatcher;
use crate::engine::ExecError;
use crate::engine::{ExecutionStats, HookBus, HookEvent};
use crate::generation::{GenSpec, OutputMode, SpeechChunk, TokenEvent};
use crate::planning::{DraftStats, FirstSample, NativePhase};
use std::collections::VecDeque;

use parking_lot::Mutex;
use std::sync::{Arc, Weak};

#[cfg(any(feature = "llama-dflash2", feature = "llama-prompt-lookup"))]
#[derive(Default)]
struct DraftDecode {
    #[cfg(feature = "llama-dflash2")]
    enabled: bool,
    #[cfg(feature = "llama-dflash2")]
    feedback: Option<super::dflash2::DraftFeedback>,
    queued: VecDeque<LlamaToken>,
    // Already sampled, but outside the verified KV prefix.
    correction: Option<LlamaToken>,
    #[cfg(feature = "llama-dflash2")]
    anchor: Option<LlamaToken>,
    drafted: u32,
    accepted: u32,
    #[cfg(feature = "llama-dflash2")]
    failed: bool,
}

#[cfg(any(feature = "llama-dflash2", feature = "llama-prompt-lookup"))]
#[derive(Debug, PartialEq)]
enum DraftNext {
    Verified(LlamaToken),
    Correction(LlamaToken),
    Sample,
}

#[cfg(any(feature = "llama-dflash2", feature = "llama-prompt-lookup"))]
impl DraftDecode {
    fn verify_token(&mut self, proposed: LlamaToken, sampled: LlamaToken, is_end: bool) -> bool {
        if sampled != proposed || is_end {
            self.correction = Some(sampled);
            return false;
        }
        self.queued.push_back(sampled);
        true
    }

    fn next_action(&mut self) -> DraftNext {
        if let Some(token) = self.queued.pop_front() {
            DraftNext::Verified(token)
        } else if let Some(token) = self.correction.take() {
            DraftNext::Correction(token)
        } else {
            DraftNext::Sample
        }
    }
}

#[cfg(any(feature = "llama-dflash2", feature = "llama-prompt-lookup"))]
fn record_draft_block(
    stats: &mut DraftStats,
    proposed: usize,
    verified: usize,
    accepted: usize,
    proposal_us: u64,
    verification_us: u64,
) {
    debug_assert!(accepted <= verified && verified <= proposed);
    stats.blocks += 1;
    stats.proposed += proposed as u64;
    stats.verified += verified as u64;
    stats.accepted += accepted as u64;
    stats.proposal_us += proposal_us;
    stats.verification_us += verification_us;
    stats.max_block_us = stats.max_block_us.max(proposal_us + verification_us);
}

enum ReplyDecoder {
    Text { extra_end: Option<LlamaToken> },
    StartSpeech { mode: OutputMode, seed: Option<u32> },
    Speech,
}

impl ReplyDecoder {
    fn from_spec(spec: &GenSpec, bundle: &ModelBundle) -> Self {
        match spec.output_mode {
            OutputMode::Text => {
                let extra_end = *bundle.text_end.get_or_init(|| {
                    if bundle.meta.architecture.as_deref() == Some("lfm3") {
                        bundle
                            .model
                            .str_to_token("<|text_end|>", AddBos::Never)
                            .ok()
                            .and_then(|tokens| match tokens.as_slice() {
                                [token] => Some(*token),
                                _ => None,
                            })
                    } else {
                        None
                    }
                });
                Self::Text { extra_end }
            }
            mode => Self::StartSpeech {
                mode,
                seed: spec.seed.map(|seed| seed as u32),
            },
        }
    }
}

mod grammar;
pub(super) mod greedy;
#[cfg(feature = "llama-prompt-lookup")]
mod lookup;
#[cfg(all(test, feature = "validation"))]
mod paired;
pub(super) use grammar::grammar_candidates;

fn strict_mask_error() -> ExecError {
    ExecError::Coded {
        code: "strict_grammar_mask_failed".into(),
        message: "strict grammar mask failed".into(),
    }
}

fn strict_consumption_error() -> ExecError {
    ExecError::Coded {
        code: "strict_grammar_consumption_failed".into(),
        message: "strict grammar consumption failed".into(),
    }
}

pub(crate) enum Sampler {
    Greedy,
    Native(LlamaSampler),
    Grammar {
        sampler: LlamaSampler,
        grammar: Box<GrammarMatcher>,
        compact: bool,
        #[cfg(feature = "llama-grammar-lookahead")]
        forced: Option<VecDeque<Result<LlamaToken, ExecError>>>,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FinalAdvance {
    Required,
    Optional,
    Discard,
}

impl FinalAdvance {
    fn skip_at_cap(self, produced: usize, cap: Option<usize>) -> bool {
        self == Self::Discard && cap.and_then(|limit| limit.checked_sub(produced)) == Some(1)
    }
}

#[test]
fn only_discardable_last_token_skips_advance() {
    use FinalAdvance::*;
    assert!(!Required.skip_at_cap(0, Some(1)));
    assert!(!Optional.skip_at_cap(0, Some(1)));
    assert!(!Discard.skip_at_cap(0, None));
    assert!(!Discard.skip_at_cap(0, Some(0)));
    assert!(Discard.skip_at_cap(0, Some(1)));
    assert!(!Discard.skip_at_cap(0, Some(2)));
    assert!(Discard.skip_at_cap(1, Some(2)));
    assert!(!Discard.skip_at_cap(2, Some(2)));
}

pub struct TokenPuller {
    session_id: u64,
    hooks: Arc<HookBus>,
    bundle: Arc<ModelBundle>,

    // OWNED decode state parts (wrapped so we can move them back on Drop)
    ctx_cell: Option<SessionCtxCell>,
    sampler: Option<Sampler>,

    batch: LlamaBatch<'static>,
    prompt_tokens: usize,
    generated: Vec<LlamaToken>,
    cur_pos: i32,
    logits_i: i32,
    produced: usize,
    max_tokens: Option<usize>,
    final_advance: FinalAdvance,
    grammar_eos_pending: bool,
    reply_decoder: ReplyDecoder,
    request_context: Option<crate::types::RequestContext>,
    paused: Arc<AtomicBool>,
    stopped: Arc<AtomicBool>,
    pub(super) cancel: Arc<AtomicBool>,
    utf8_decoder: encoding_rs::Decoder,
    start_us: u64,
    first_token_us: Option<u64>,
    pre_events: VecDeque<TokenEvent>,
    done: bool,
    #[cfg(any(feature = "llama-dflash2", feature = "llama-prompt-lookup"))]
    block: DraftDecode,
    #[cfg(feature = "llama-prompt-lookup")]
    lookup: Option<lookup::PromptLookup>,

    /// Cross-backend stop-pattern filter. Every emitted token funnels through
    /// here so the llama backend gets the same zero-garbage chat behaviour
    /// as MLX (see `gen2/backend/common/output_filter.rs`).
    filter: OutputFilter,

    // weak link to Session.state (Mutex<Option<DecodeState>>)
    restore_to: Weak<Mutex<Option<DecodeState>>>,
    #[cfg(feature = "resource-audit")]
    _owner: crate::advanced::ownership::Owner,
}

fn chat_filter(bundle: &ModelBundle) -> OutputFilter {
    if bundle.meta.architecture.as_deref() == Some("lfm3") {
        OutputFilter::new(Vec::new())
    } else {
        OutputFilter::with_matcher(StopMatcher::chat())
    }
}

impl TokenPuller {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn _new(
        session_id: u64,
        hooks: Arc<HookBus>,
        bundle: Arc<ModelBundle>,
        ctx_cell: SessionCtxCell,
        sampler: Sampler,
        prompt_tokens: usize,
        cur_pos: i32,
        gen_spec: GenSpec,
        paused: Arc<AtomicBool>,
        stopped: Arc<AtomicBool>,
        pre_events: VecDeque<TokenEvent>,
        initial_logits_i: i32,
    ) -> Self {
        let batch = LlamaBatch::new(1, 1);
        let reply_decoder = ReplyDecoder::from_spec(&gen_spec, &bundle);
        let filter = chat_filter(&bundle);
        Self {
            #[cfg(feature = "resource-audit")]
            _owner: crate::advanced::ownership::Owner::new("llama_pullers"),
            session_id,
            hooks,
            bundle,
            ctx_cell: Some(ctx_cell),
            sampler: Some(sampler),
            batch,
            prompt_tokens,
            generated: Vec::new(),
            cur_pos,
            logits_i: initial_logits_i,
            produced: 0,
            max_tokens: gen_spec.max_tokens,
            reply_decoder,
            request_context: None,
            grammar_eos_pending: false,
            paused,
            cancel: stopped.clone(),
            stopped,
            utf8_decoder: UTF_8.new_decoder(),
            start_us: ggml_time_us() as u64,
            first_token_us: None,
            pre_events,
            done: false,
            #[cfg(any(feature = "llama-dflash2", feature = "llama-prompt-lookup"))]
            block: DraftDecode::default(),
            #[cfg(feature = "llama-prompt-lookup")]
            lookup: None,
            filter,
            restore_to: Default::default(),
            final_advance: FinalAdvance::Required,
        }
    }

    pub(crate) fn set_request_context(&mut self, context: Option<crate::types::RequestContext>) {
        #[cfg(all(test, feature = "validation", feature = "llama-grammar-lookahead"))]
        if paired::CONTROL.load(Ordering::Relaxed)
            && let Some(Sampler::Grammar { forced, .. }) = &mut self.sampler
        {
            *forced = None;
        }
        self.request_context = context;
    }

    /// Arm the output parser's enabled-tool gate for this pull.
    pub(crate) fn arm_enabled_tools(&mut self, tools: std::collections::HashSet<String>) {
        self.filter.set_enabled_tools(tools);
    }

    fn emit_final_stats(&self) {
        self.hooks.emit(HookEvent::FinalStats {
            session_id: self.session_id,
            stats: self.stats_now(),
        });
        if let Some(tally) = self.filter.tool_call_tally()
            && !tally.is_empty()
        {
            self.hooks.emit(HookEvent::ToolCallOutcomes {
                session_id: self.session_id,
                tally,
            });
        }
    }

    fn stats_now(&self) -> ExecutionStats {
        let elapsed_us = (ggml_time_us() as u64).saturating_sub(self.start_us);
        let elapsed_s = (elapsed_us as f64) / 1_000_000.0;
        let avg_tps = if elapsed_s > 0.0 {
            (self.produced as f64 / elapsed_s) as f32
        } else {
            0.0
        };
        ExecutionStats {
            provider_usage: false,
            provider_length: false,
            request_context: self.request_context.clone(),
            reasoning_ms: None,
            prompt_tokens: self.prompt_tokens as u32,
            decode_tokens: self.produced as u32,
            first_token_us: self.first_token_us.unwrap_or(0),
            avg_tps,
            // llama backend doesn't track engine-level KV cache budget
            cache_tokens: 0,
            cache_budget: 0,
            evictions: 0,
            spec_drafted: {
                #[cfg(any(feature = "llama-dflash2", feature = "llama-prompt-lookup"))]
                {
                    self.block.drafted
                }
                #[cfg(not(any(feature = "llama-dflash2", feature = "llama-prompt-lookup")))]
                {
                    0
                }
            },
            spec_accepted: {
                #[cfg(any(feature = "llama-dflash2", feature = "llama-prompt-lookup"))]
                {
                    self.block.accepted
                }
                #[cfg(not(any(feature = "llama-dflash2", feature = "llama-prompt-lookup")))]
                {
                    0
                }
            },
        }
    }

    /// Sample and accept one token at the current logits row.
    fn sample_one(&mut self) -> Result<LlamaToken, ExecError> {
        super::timed(NativePhase::Sampling, || self.sample_and_accept())
    }

    fn sample_and_accept(&mut self) -> Result<LlamaToken, ExecError> {
        let logits_i = self.logits_i;
        let ctx_ref = self
            .ctx_cell
            .as_ref()
            .ok_or(ExecError::InvalidArg("context already consumed"))?;
        let sampler = self
            .sampler
            .as_mut()
            .ok_or(ExecError::InvalidArg("sampler already consumed"))?;
        match sampler {
            Sampler::Greedy if logits_i >= 0 => Ok(ctx_ref
                .with_dependent(|_, ctx| LlamaToken(greedy::argmax(ctx.get_logits_ith(logits_i))))),
            // Media prefill uses -1, outside the binding's initialized row list.
            Sampler::Greedy => {
                Ok(ctx_ref.with_dependent(|_, ctx| LlamaSampler::greedy().sample(ctx, logits_i)))
            }
            Sampler::Grammar {
                sampler,
                grammar,
                compact,
                ..
            } => {
                let token = ctx_ref.with_dependent(|_, ctx| -> Result<LlamaToken, ExecError> {
                    let mut data =
                        grammar_candidates(grammar, ctx.get_logits_ith(logits_i), *compact)
                            .map_err(|error| {
                                if self.request_context.is_some() {
                                    strict_mask_error()
                                } else {
                                    ExecError::Other(error)
                                }
                            })?;
                    sampler.apply(&mut data);
                    Ok(data
                        .selected_token()
                        .unwrap_or_else(|| data.sample_token_greedy()))
                })?;
                // Advance grammar state with the accepted token (no-op once
                // the parser has stopped; ignore that benign error).
                let accepting = grammar.is_accepting();
                if let Err(e) = grammar.observe(token.0 as u32) {
                    if self.request_context.is_some() {
                        if !(accepting && self.bundle.model.is_eog_token(token)) {
                            return Err(strict_consumption_error());
                        }
                    } else {
                        tracing::debug!(?e, "grammar observe failed (accepting/exhausted)");
                    }
                }
                // Native sample accepts internally. Applying the chain alone does not.
                sampler.accept(token);
                Ok(token)
            }
            Sampler::Native(sampler) => {
                Ok(ctx_ref.with_dependent(|_, ctx| sampler.sample(ctx, logits_i)))
            }
        }
    }

    fn start_speech(&mut self) -> Result<(), ExecError> {
        let ReplyDecoder::StartSpeech { mode, seed } = self.reply_decoder else {
            return Ok(());
        };
        let suffix = match mode {
            OutputMode::Speech => "<|audio_start|>",
            OutputMode::TextAndSpeech => "<|mixed_start|>",
            OutputMode::Text => unreachable!("text uses the regular decoder"),
        };
        self.cur_pos = self
            .ctx_cell
            .as_mut()
            .unwrap()
            .with_dependent_mut(|bundle, ctx| {
                let mtmd = bundle
                    .mtmd_ctx
                    .as_ref()
                    .ok_or(ExecError::FeatureUnsupported("speech output"))?;
                ctx.start_mtmd_audio(mtmd, self.cur_pos, suffix, MtmdAudioOutputMode::Auto, seed)
                    .map_err(|err| ExecError::Other(err.into()))
            })?;
        self.logits_i = -1;
        self.reply_decoder = ReplyDecoder::Speech;
        Ok(())
    }

    fn push_pcm(&mut self, pcm: MtmdPcmChunk) {
        if self.first_token_us.is_none() {
            self.first_token_us = Some((ggml_time_us() as u64).saturating_sub(self.start_us));
        }
        self.filter.flush_held();
        self.filter.push_event(TokenEvent::Speech(SpeechChunk {
            sample_rate: pcm.sample_rate,
            samples: pcm.samples,
        }));
    }

    fn finish_reply(&mut self, terminal: TokenEvent) {
        if matches!(self.reply_decoder, ReplyDecoder::Speech) {
            let result = self
                .ctx_cell
                .as_mut()
                .unwrap()
                .with_dependent_mut(|_, ctx| ctx.finish_mtmd_audio());
            match result {
                Ok(Some(pcm)) => self.push_pcm(pcm),
                Ok(None) => {}
                Err(err) => {
                    self.filter.push_err(ExecError::Other(err.into()));
                    self.done = true;
                    return;
                }
            }
        }
        self.emit_final_stats();
        self.done = true;
        self.filter.finalize(terminal);
    }

    fn step_speech(&mut self) -> Result<Option<LlamaToken>, ExecError> {
        let wants_text = self
            .ctx_cell
            .as_ref()
            .unwrap()
            .with_dependent(|_, ctx| ctx.mtmd_audio_next_is_text());
        let token = if wants_text {
            Some(self.sample_one()?)
        } else {
            None
        };
        let step = self
            .ctx_cell
            .as_mut()
            .unwrap()
            .with_dependent_mut(|_, ctx| ctx.step_mtmd_audio(token))
            .map_err(|err| ExecError::Other(err.into()))?;
        self.cur_pos = step.position;
        if let Some(pcm) = step.audio {
            self.push_pcm(pcm);
        }
        if step.stopped {
            self.finish_reply(TokenEvent::Eos);
            return Ok(None);
        }
        if token.is_none() {
            self.produced += 1;
        }
        Ok(token)
    }

    fn decode_single(&mut self, token: LlamaToken) -> Result<(), ExecError> {
        if self
            .request_context
            .as_ref()
            .is_some_and(|budget| self.cur_pos < 0 || self.cur_pos as u32 >= budget.capacity_tokens)
        {
            return Err(ExecError::ContextOverflow(
                "strict native decode capacity exhausted".into(),
            ));
        }
        self.batch.clear();
        self.batch
            .add(token, self.cur_pos, &[0], true)
            .map_err(|e| ExecError::Other(e.into()))?;
        let result = self
            .ctx_cell
            .as_mut()
            .ok_or(ExecError::InvalidArg("context already consumed"))?
            .with_dependent_mut(|_, ctx| {
                ctx.decode(&mut self.batch, &self.cancel, NativePhase::Decode)
            });
        #[cfg(feature = "llama-dflash2")]
        if result.is_err() && self.bundle.draft.is_some() {
            self.block.failed = true;
        }
        result?;
        self.generated.push(token);
        self.cur_pos += 1;
        self.logits_i = 0;
        Ok(())
    }

    #[cfg(feature = "llama-dflash2")]
    fn verify_draft_block(
        &mut self,
        anchor: LlamaToken,
        draft: Option<&mut Option<DraftStats>>,
    ) -> Result<(), ExecError> {
        use super::session::DepCtx;
        use std::time::Instant;
        let limit = self
            .block
            .feedback
            .as_mut()
            .map_or(usize::MAX, |f| f.next_limit());
        if limit == 0 {
            // Keep the anchor protocol and target feature injection intact.
            // Verified tokens and any correction still drain in order.
            return self.decode_single(anchor);
        }
        let mut scratch = None;
        let draft = draft.or_else(|| self.block.feedback.as_ref().map(|_| &mut scratch));
        let draft_model = self
            .bundle
            .draft
            .as_ref()
            .ok_or(ExecError::InvalidArg("no draft model"))?;
        let ctx_size = self
            .ctx_cell
            .as_ref()
            .unwrap()
            .with_dependent(|_, ctx| ctx.n_ctx()) as usize;
        // The trained noise block still needs room even when output is capped.
        if self.cur_pos as usize + draft_model.block_size > ctx_size {
            return self.decode_single(anchor);
        }
        let (mut proposed, timing) =
            self.ctx_cell
                .as_mut()
                .unwrap()
                .with_dependent_mut(|_, ctx| {
                    match ctx {
                        DepCtx::Draft(spec) => {
                            ExecError::check_cancelled(&self.cancel)?;
                            // Include cleanup of the temporary draft block in proposal time.
                            let timer = draft.map(|stats| (stats, Instant::now()));
                            let proposed = super::timed(NativePhase::Draft, || {
                                spec.draft_limited(self.cur_pos, anchor, &[], limit)
                            });
                            ExecError::check_cancelled(&self.cancel)?;
                            let proposed = proposed.map_err(|e| ExecError::Other(e.into()))?;
                            // Drafting writes temporary KV entries. As in llama-server,
                            // remove it before injecting the verified target features.
                            spec.draft_context_mut()
                                .kv_cache_seq_rm(0, Some(self.cur_pos as u32), None)
                                .map_err(|e| ExecError::Other(e.into()))?;
                            let timing =
                                timer.map(|(stats, t)| (stats, t.elapsed().as_micros() as u64));
                            Ok((proposed, timing))
                        }
                        _ => Err(ExecError::InvalidArg("no draft context")),
                    }
                })?;
        let drafted = proposed.len();
        if let Some(limit) = self.max_tokens {
            proposed.truncate(limit.saturating_sub(self.produced));
        }
        self.verify_block(anchor, &proposed, drafted, timing)
    }

    #[cfg(any(feature = "llama-dflash2", feature = "llama-prompt-lookup"))]
    fn verify_block(
        &mut self,
        anchor: LlamaToken,
        proposed: &[LlamaToken],
        drafted: usize,
        timing: Option<(&mut Option<DraftStats>, u64)>,
    ) -> Result<(), ExecError> {
        use super::session::DepCtx;
        self.block.drafted = self.block.drafted.saturating_add(drafted as u32);
        // Verification covers batch construction, target decode, sampling and rollback.
        let verification = timing.map(|(stats, us)| (stats, us, std::time::Instant::now()));
        self.batch.clear();
        self.batch
            .add(anchor, self.cur_pos, &[0], true)
            .map_err(|e| ExecError::Other(e.into()))?;
        for (i, &token) in proposed.iter().enumerate() {
            self.batch
                .add(token, self.cur_pos + i as i32 + 1, &[0], true)
                .map_err(|e| ExecError::Other(e.into()))?;
        }
        self.ctx_cell
            .as_mut()
            .unwrap()
            .with_dependent_mut(|_, ctx| {
                ctx.decode(&mut self.batch, &self.cancel, NativePhase::Decode)
            })?;
        self.logits_i = 0;
        let mut accepted = 0usize;
        for token in proposed.iter().copied() {
            ExecError::check_cancelled(&self.cancel)?;
            let verified = self.sample_one()?;
            if !self
                .block
                .verify_token(token, verified, self.is_text_end(verified))
            {
                break;
            }
            accepted += 1;
            self.logits_i += 1;
        }
        let keep = self.cur_pos + accepted as i32 + 1;
        self.ctx_cell
            .as_mut()
            .unwrap()
            .with_dependent_mut(|_, ctx| -> Result<(), ExecError> {
                if accepted < proposed.len() {
                    ctx.kv_cache_seq_rm(0, Some(keep as u32), None)
                        .map_err(|e| ExecError::Other(e.into()))?;
                }
                #[cfg(feature = "llama-prompt-lookup")]
                if matches!(ctx, DepCtx::Plain { .. }) && ctx.kv_cache_seq_pos_max(0) != keep - 1 {
                    return Err(ExecError::InvalidArg("prompt lookup KV position mismatch"));
                }
                #[cfg(feature = "llama-dflash2")]
                if drafted > 0
                    && let DepCtx::Draft(spec) = ctx
                {
                    spec.draft_context_mut()
                        .kv_cache_seq_rm(0, Some(keep as u32), None)
                        .map_err(|e| ExecError::Other(e.into()))?;
                    spec.accept(accepted as u16)
                        .map_err(|e| ExecError::Other(e.into()))?;
                }
                Ok(())
            })?;
        ExecError::check_cancelled(&self.cancel)?;
        self.cur_pos = keep;
        self.block.accepted = self.block.accepted.saturating_add(accepted as u32);
        if let Some((stats, proposal_us, start)) = verification {
            let verification_us = start.elapsed().as_micros() as u64;
            let stats = stats.get_or_insert_default();
            record_draft_block(
                stats,
                drafted,
                proposed.len(),
                accepted,
                proposal_us,
                verification_us,
            );
            #[cfg(feature = "llama-dflash2")]
            if let Some(feedback) = &mut self.block.feedback {
                feedback.observe(accepted, proposal_us.saturating_add(verification_us));
            }
            #[cfg(feature = "llama-prompt-lookup")]
            if let Some(lookup) = &mut self.lookup {
                lookup.record_block(
                    stats,
                    proposed.len(),
                    proposal_us.saturating_add(verification_us),
                );
            }
        }
        Ok(())
    }

    fn is_text_end(&self, token: LlamaToken) -> bool {
        let ReplyDecoder::Text { extra_end } = self.reply_decoder else {
            return false;
        };
        extra_end == Some(token) || self.bundle.model.is_eog_token(token)
    }

    fn disable_session_restore(&mut self) {
        self.restore_to = Weak::new();
    }

    fn plain_context_has_room(&self) -> bool {
        self.ctx_cell.as_ref().is_some_and(|cell| {
            cell.with_dependent(|_, ctx| {
                matches!(ctx, super::session::DepCtx::Plain { .. })
                    && self.cur_pos >= 0
                    && (self.cur_pos as u32) < ctx.n_ctx()
            })
        })
    }

    fn can_skip_advance(&self) -> bool {
        self.final_advance
            .skip_at_cap(self.produced, self.max_tokens)
            && self.request_context.is_none()
            && self.plain_context_has_room()
    }

    fn skip_grammar_advance(&mut self) -> Result<bool, ExecError> {
        #[cfg(all(test, feature = "validation", not(feature = "llama-grammar-lookahead")))]
        if paired::CONTROL.load(Ordering::Relaxed) {
            return Ok(false);
        }
        let Some(budget) = &self.request_context else {
            return Ok(false);
        };
        let Some(Sampler::Grammar {
            compact: true,
            grammar,
            #[cfg(feature = "llama-grammar-lookahead")]
            forced,
            ..
        }) = &mut self.sampler
        else {
            return Ok(false);
        };
        #[cfg(feature = "llama-grammar-lookahead")]
        if let Some(queue) = forced
            && let ReplyDecoder::Text { extra_end } = self.reply_decoder
            && self.logits_i >= 0
            && self.cur_pos >= 0
            && !grammar.requires_eos()
        {
            let room = self.ctx_cell.as_ref().map_or(0, |cell| {
                cell.with_dependent(|_, ctx| {
                    if matches!(ctx, super::session::DepCtx::Plain { .. }) {
                        ctx.n_ctx()
                            .min(budget.capacity_tokens)
                            .saturating_sub(self.cur_pos as u32) as usize
                    } else {
                        0
                    }
                })
            });
            let remaining = self
                .max_tokens
                .unwrap_or(usize::MAX)
                .saturating_sub(self.produced);
            let model = &self.bundle.model;
            super::timed(NativePhase::GrammarPreview, || {
                Self::preview_suffix(
                    grammar,
                    queue,
                    room.min(remaining).saturating_sub(1),
                    model.n_vocab() as usize,
                    |token| extra_end == Some(token) || model.is_eog_token(token),
                    &self.cancel,
                )
            })?;
        }
        if !grammar.requires_eos() {
            return Ok(false);
        }
        #[cfg(feature = "llama-grammar-lookahead")]
        let drained = forced.as_ref().is_none_or(VecDeque::is_empty);
        #[cfg(not(feature = "llama-grammar-lookahead"))]
        let drained = true;
        let model = &self.bundle.model;
        let eos = model.token_eos();
        if (0..model.n_vocab()).contains(&eos.0)
            && model.is_eog_token(eos)
            && (self.cur_pos as u32) < budget.capacity_tokens
            && self.plain_context_has_room()
        {
            self.grammar_eos_pending = drained;
            return Ok(true);
        }
        Ok(false)
    }

    #[cfg(feature = "llama-grammar-lookahead")]
    fn preview_suffix(
        grammar: &mut GrammarMatcher,
        queue: &mut VecDeque<Result<LlamaToken, ExecError>>,
        remaining: usize,
        vocab: usize,
        is_end: impl Fn(LlamaToken) -> bool,
        cancel: &AtomicBool,
    ) -> Result<(), ExecError> {
        const LIMIT: usize = 16;
        if queue.back().is_some_and(Result::is_err) {
            return Ok(());
        }
        for _ in queue.len()..LIMIT.min(remaining) {
            ExecError::check_cancelled(cancel)?;
            let token = match grammar.peek_singleton(vocab) {
                Ok(Some(id)) => LlamaToken(id as i32),
                Ok(None) => break,
                Err(_) => {
                    queue.push_back(Err(strict_mask_error()));
                    break;
                }
            };
            if is_end(token) {
                break;
            }
            if grammar.observe(token.0 as u32).is_err() {
                queue.push_back(Err(strict_consumption_error()));
                break;
            }
            queue.push_back(Ok(token));
            if grammar.requires_eos() {
                break;
            }
        }
        Ok(())
    }

    fn next_token(
        &mut self,
        _draft: Option<&mut Option<DraftStats>>,
        first: Option<&mut Option<FirstSample>>,
    ) -> Result<LlamaToken, ExecError> {
        #[cfg(feature = "llama-dflash2")]
        if self.block.enabled {
            if let Some(anchor) = self.block.anchor.take()
                && let Err(e) = self.verify_draft_block(anchor, _draft)
            {
                self.block.failed = true;
                return Err(e);
            }
            let token = match self.block.next_action() {
                DraftNext::Verified(token) => return Ok(token),
                DraftNext::Correction(token) => token,
                DraftNext::Sample => {
                    let ctx_size =
                        self.ctx_cell
                            .as_ref()
                            .unwrap()
                            .with_dependent(|_, ctx| ctx.n_ctx()) as i32;
                    if self.cur_pos >= ctx_size {
                        return Err(ExecError::InvalidArg("draft context exhausted"));
                    }
                    self.sample_one()?
                }
            };
            if !self.is_text_end(token) {
                // Emit the anchor before running the next block, matching llama-server TTFT.
                self.block.anchor = Some(token);
            }
            return Ok(token);
        }
        let timing = first
            .filter(|slot| self.produced == 0 && slot.is_none())
            .map(|slot| (slot, std::time::Instant::now()));
        #[cfg(feature = "llama-grammar-lookahead")]
        let token = if let Some(Sampler::Grammar {
            sampler,
            forced: Some(queue),
            ..
        }) = &mut self.sampler
            && let Some(next) = queue.pop_front()
        {
            let token = next?;
            super::timed(NativePhase::ForcedToken, || sampler.accept(token));
            token
        } else {
            self.sample_one()?
        };
        #[cfg(not(feature = "llama-grammar-lookahead"))]
        let token = self.sample_one()?;
        let measured = timing.map(|(slot, start)| (slot, start.elapsed().as_micros() as u64));
        let mut advance_us = None;
        if !self.is_text_end(token) {
            if self.skip_grammar_advance()? || self.can_skip_advance() {
                ExecError::check_cancelled(&self.cancel)?;
                self.disable_session_restore();
            } else {
                let start = measured.as_ref().map(|_| std::time::Instant::now());
                self.decode_single(token)?;
                #[cfg(feature = "llama-prompt-lookup")]
                if let Some(lookup) = &mut self.lookup {
                    lookup.observe(token);
                }
                advance_us = start.map(|s| s.elapsed().as_micros() as u64);
            }
        }
        if let Some((slot, sample_us)) = measured {
            *slot = Some(FirstSample {
                sample_us,
                advance_us,
            });
        }
        Ok(token)
    }

    #[cfg(feature = "llama-dflash2")]
    fn settle_draft(&mut self) -> Result<(), ExecError> {
        if self.block.failed {
            return Err(ExecError::InvalidArg(
                "draft decode failed; discard context",
            ));
        }
        if !self.block.enabled {
            return Ok(());
        }
        if let Some(anchor) = self.block.anchor.take() {
            self.decode_single(anchor)?;
        }
        self.trim_queued()
    }

    #[cfg(any(feature = "llama-dflash2", feature = "llama-prompt-lookup"))]
    fn trim_queued(&mut self) -> Result<(), ExecError> {
        if !self.block.queued.is_empty() {
            let count = self.block.queued.len() as i32;
            let keep = self.cur_pos - count;
            self.ctx_cell.as_mut().unwrap().with_dependent_mut(
                |_, ctx| -> Result<(), ExecError> {
                    ctx.kv_cache_seq_rm(0, Some(keep as u32), None)
                        .map_err(|e| ExecError::Other(e.into()))?;
                    #[cfg(feature = "llama-prompt-lookup")]
                    if matches!(ctx, super::session::DepCtx::Plain { .. })
                        && ctx.kv_cache_seq_pos_max(0) != keep - 1
                    {
                        return Err(ExecError::InvalidArg(
                            "unconsumed draft tokens remain in KV",
                        ));
                    }
                    #[cfg(feature = "llama-dflash2")]
                    if let super::session::DepCtx::Draft(spec) = ctx {
                        spec.draft_context_mut()
                            .kv_cache_seq_rm(0, Some(keep as u32), None)
                            .map_err(|e| ExecError::Other(e.into()))?;
                    }
                    Ok(())
                },
            )?;
            self.cur_pos = keep;
            self.logits_i -= count;
            self.block.queued.clear();
        }
        Ok(())
    }
}

impl TokenPuller {
    #[cfg(feature = "llama-dflash2")]
    pub(crate) fn enable_draft(&mut self, enabled: bool) {
        self.block.enabled = enabled;
        if enabled && let Some(draft) = &self.bundle.draft {
            self.batch = LlamaBatch::new(draft.max_tokens + 1, 1);
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_from_session(
        session_id: u64,
        hooks: Arc<HookBus>,
        bundle: Arc<ModelBundle>,
        restore_to: Weak<Mutex<Option<DecodeState>>>,
        capped_text: bool,
        state: DecodeState, // taken from Session
        sampler: Sampler,
        gen_spec: GenSpec,
        paused: Arc<AtomicBool>,
        stopped: Arc<AtomicBool>,
        pre_events: VecDeque<TokenEvent>,
    ) -> Self {
        let batch = LlamaBatch::new(1, 1);
        let reply_decoder = ReplyDecoder::from_spec(&gen_spec, &bundle);
        let filter = chat_filter(&bundle);
        Self {
            #[cfg(feature = "resource-audit")]
            _owner: crate::advanced::ownership::Owner::new("llama_pullers"),
            session_id,
            hooks,
            bundle,
            ctx_cell: Some(state.ctx_cell),
            sampler: Some(sampler),
            batch,
            generated: state.generated,
            prompt_tokens: state.cur_pos.max(0) as usize,
            cur_pos: state.cur_pos,
            logits_i: state.logits_i,
            produced: 0,
            max_tokens: gen_spec.max_tokens,
            reply_decoder,
            request_context: None,
            grammar_eos_pending: false,
            paused,
            cancel: stopped.clone(),
            stopped,
            utf8_decoder: UTF_8.new_decoder(),
            // Use prefill start time for accurate TTFT (includes prefill, not just decode)
            start_us: state.prefill_start_us,
            first_token_us: None,
            pre_events,
            done: false,
            #[cfg(any(feature = "llama-dflash2", feature = "llama-prompt-lookup"))]
            block: DraftDecode::default(),
            #[cfg(feature = "llama-prompt-lookup")]
            lookup: None,
            filter,
            restore_to,
            final_advance: if capped_text {
                FinalAdvance::Optional
            } else {
                FinalAdvance::Required
            },
        }
    }
}

impl Drop for TokenPuller {
    fn drop(&mut self) {
        if self.cancel.load(Ordering::Acquire) {
            self.stopped.store(true, Ordering::Release);
            return;
        }
        #[cfg(feature = "llama-prompt-lookup")]
        if self.lookup.as_ref().is_some_and(|lookup| lookup.retained)
            && let Err(e) = self.trim_queued()
        {
            tracing::error!(%e, "prompt lookup state could not be restored");
            self.stopped.store(true, Ordering::Release);
            return;
        }
        #[cfg(feature = "llama-dflash2")]
        if let Err(e) = self.settle_draft() {
            tracing::error!(%e, "draft state could not be restored");
            self.stopped.store(true, Ordering::Release);
            return;
        }
        if let Some(ctx_cell) = self.ctx_cell.as_mut()
            && matches!(self.reply_decoder, ReplyDecoder::Speech)
        {
            ctx_cell.with_dependent_mut(|_, ctx| ctx.discard_mtmd_audio());
        }
        if let Some(slot) = self.restore_to.upgrade()
            && let (Some(ctx_cell), Some(_sampler)) = (self.ctx_cell.take(), self.sampler.take())
        {
            let mut g = slot.lock();
            let mut state =
                DecodeState::ready(ctx_cell, self.cur_pos, self.logits_i, self.start_us);
            state.generated = std::mem::take(&mut self.generated);
            *g = Some(state);
        }
    }
}

impl Iterator for TokenPuller {
    type Item = Result<TokenEvent, ExecError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.pull_next(None, None)
    }
}

impl TokenPuller {
    fn pull_next(
        &mut self,
        mut draft: Option<&mut Option<DraftStats>>,
        mut first: Option<&mut Option<FirstSample>>,
    ) -> Option<Result<TokenEvent, ExecError>> {
        #[cfg(feature = "llama-prompt-lookup")]
        let lookup_allowed = self
            .lookup
            .as_mut()
            .is_some_and(|lookup| std::mem::take(&mut lookup.allowed));
        // Outer loop handles stop-matcher hold-back: if a sampled token
        // ends up held (partial-match suffix), we sample again rather
        // than return `None` early. Same pattern as the MLX puller.
        loop {
            if let Some(ev) = self.filter.pop() {
                return Some(ev);
            }
            if self.done || self.filter.is_done() {
                return None;
            }
            if let Some(ev) = self.pre_events.pop_front() {
                return Some(Ok(ev));
            }
            if self.stopped.load(Ordering::Acquire) || self.cancel.load(Ordering::Acquire) {
                tracing::info!(
                    target: "pio::gen2::llama::term",
                    produced = self.produced,
                    "termination: stopped flag"
                );
                self.finish_reply(TokenEvent::Stopped);
                continue;
            }
            if self.paused.load(Ordering::Acquire) {
                return Some(Ok(TokenEvent::Paused));
            }
            if let Some(limit) = self.max_tokens
                && self.produced >= limit
            {
                tracing::info!(
                    target: "pio::gen2::llama::term",
                    produced = self.produced,
                    limit,
                    "termination: max_tokens"
                );
                self.finish_reply(TokenEvent::Eos);
                continue;
            }

            if self.grammar_eos_pending {
                self.finish_reply(TokenEvent::Eos);
                continue;
            }

            // ── Sample + decode one token ──────────────────────────────
            // (grammar-aware: masks logits via llguidance when a
            // GrammarMatcher is present — see `sample_one`).
            let step = self.start_speech().and_then(|()| match self.reply_decoder {
                ReplyDecoder::Speech => self.step_speech(),
                #[cfg(feature = "llama-prompt-lookup")]
                ReplyDecoder::Text { .. }
                    if self.produced > 0
                        && self.lookup.as_ref().is_some_and(|lookup| {
                            lookup.retained || self.final_advance == FinalAdvance::Discard
                        }) =>
                {
                    self.next_lookup_token(draft.as_deref_mut(), lookup_allowed)
                        .map(Some)
                }
                _ => self
                    .next_token(draft.as_deref_mut(), first.as_deref_mut())
                    .map(Some),
            });
            let token = match step {
                Ok(Some(token)) => token,
                Ok(None) => continue,
                Err(e) => {
                    self.emit_final_stats();
                    self.done = true;
                    #[cfg(feature = "llama-prompt-lookup")]
                    if self.lookup.as_ref().is_some_and(|lookup| lookup.retained) {
                        self.disable_session_restore();
                        self.lookup = None;
                    }
                    if !matches!(self.reply_decoder, ReplyDecoder::Text { .. }) {
                        self.ctx_cell.take();
                        self.stopped.store(true, Ordering::Release);
                    }
                    self.filter.push_err(e);
                    continue;
                }
            };

            if self.is_text_end(token) {
                tracing::info!(
                    target: "pio::gen2::llama::term",
                    produced = self.produced,
                    token_id = token.0,
                    "termination: model emitted EOG token"
                );
                self.emit_final_stats();
                self.done = true;
                self.filter.finalize(TokenEvent::Eos);
                continue;
            }

            if self.cancel.load(Ordering::Acquire) {
                self.finish_reply(TokenEvent::Stopped);
                continue;
            }
            let out =
                match self
                    .bundle
                    .model
                    .token_to_piece(token, &mut self.utf8_decoder, true, None)
                {
                    Ok(b) => b,
                    Err(e) => {
                        self.emit_final_stats();
                        self.filter.push_err(ExecError::Other(e.into()));
                        continue;
                    }
                };

            if self.first_token_us.is_none() {
                self.first_token_us = Some((ggml_time_us() as u64).saturating_sub(self.start_us));
            }
            self.produced += 1;
            if matches!(self.reply_decoder, ReplyDecoder::Speech)
                && matches!(
                    out.as_str(),
                    "<|text_end|>"
                        | "<|audio_start|>"
                        | "<|mixed_start|>"
                        | "<|mixed_end|>"
                        | "<|audio_end|>"
                )
            {
                continue;
            }
            self.hooks.emit(HookEvent::DecodeStep {
                session_id: self.session_id,
                token_id: token.0 as u32,
                text_len: out.len(),
            });

            // Route through the shared filter. It may hold (partial
            // match) — in that case we loop back and sample again.
            // On Clean/Full it pushes events into the pending queue
            // which the loop top drains.
            self.filter.push_token(token.0 as u32, out);
            if self.filter.is_done() {
                self.emit_final_stats();
            }
        }
    }
}

// ─── Trait impls (Phase 2) ─────────────────────────────────────────────────

impl crate::backend::traits::TokenPullerDyn for TokenPuller {
    fn take_spare_context(&mut self) -> Option<super::SpareContext> {
        if self.cancel.load(Ordering::Acquire) || self.stopped.load(Ordering::Acquire) {
            return None;
        }
        super::SpareContext::reset(self.ctx_cell.take()?)
    }

    #[cfg(feature = "llama-dflash2")]
    fn set_draft_baseline(&mut self, per_token: std::time::Duration) {
        if self.block.enabled
            && let Some(draft) = &self.bundle.draft
        {
            self.block.feedback = Some(super::dflash2::DraftFeedback::new(
                per_token,
                draft.max_tokens,
            ));
        }
    }

    fn discard_after_turn(&mut self) {
        if self.final_advance == FinalAdvance::Optional {
            self.final_advance = FinalAdvance::Discard;
            #[cfg(feature = "llama-prompt-lookup")]
            if self.lookup.is_some() {
                self.disable_session_restore();
            }
        }
    }

    #[cfg(feature = "llama-prompt-lookup")]
    fn retain_prompt_lookup(&mut self) {
        if let Some(lookup) = &mut self.lookup {
            lookup.retained = self.final_advance == FinalAdvance::Optional;
        }
    }

    #[cfg(feature = "llama-prompt-lookup")]
    fn set_prompt_lookup_width(&mut self, width: crate::planning::LookupWidth) {
        if let Some(lookup) = &mut self.lookup {
            lookup.set_width(width);
        }
    }

    #[cfg(feature = "llama-prompt-lookup")]
    fn set_prompt_lookup_budget(&mut self, max_block_us: u64) {
        if let Some(lookup) = &mut self.lookup {
            lookup.set_budget(max_block_us);
        }
    }

    #[cfg(feature = "llama-prompt-lookup")]
    fn set_prompt_lookup_allowed(&mut self, allowed: bool) {
        if let Some(lookup) = &mut self.lookup {
            lookup.allowed =
                allowed && (lookup.retained || self.final_advance == FinalAdvance::Discard);
        }
    }

    fn next_event(&mut self) -> Option<Result<TokenEvent, ExecError>> {
        <Self as Iterator>::next(self)
    }

    #[cfg(any(feature = "llama-dflash2", feature = "llama-prompt-lookup"))]
    fn next_observed(
        &mut self,
        draft: &mut Option<DraftStats>,
    ) -> Option<Result<TokenEvent, ExecError>> {
        self.pull_next(Some(draft), None)
    }

    fn next_measured(
        &mut self,
        draft: &mut Option<DraftStats>,
        first: &mut Option<FirstSample>,
    ) -> Option<Result<TokenEvent, ExecError>> {
        self.pull_next(Some(draft), Some(first))
    }
}

#[cfg(all(test, any(feature = "llama-dflash2", feature = "llama-prompt-lookup")))]
#[test]
fn dflash_counts_clipped_proposals_and_times_complete_blocks() {
    let mut stats = DraftStats::default();
    record_draft_block(&mut stats, 5, 5, 3, 4, 17);
    record_draft_block(&mut stats, 5, 2, 2, 8, 6);
    assert_eq!(stats.blocks, 2);
    assert_eq!(stats.proposed, 10);
    assert_eq!(stats.verified, 7);
    assert_eq!(stats.accepted, 5);
    assert_eq!(stats.proposal_us, 12);
    assert_eq!(stats.verification_us, 23);
    assert_eq!(stats.max_block_us, 21);
}

#[cfg(all(test, any(feature = "llama-dflash2", feature = "llama-prompt-lookup")))]
#[test]
fn dflash_emits_verified_prefix_then_correction_once() {
    use DraftNext::*;
    let mut block = DraftDecode::default();
    assert!(block.verify_token(LlamaToken(1), LlamaToken(1), false));
    assert!(block.verify_token(LlamaToken(2), LlamaToken(2), false));
    assert!(!block.verify_token(LlamaToken(3), LlamaToken(4), false));
    assert_eq!(block.next_action(), Verified(LlamaToken(1)));
    assert_eq!(block.next_action(), Verified(LlamaToken(2)));
    assert_eq!(block.next_action(), Correction(LlamaToken(4)));
    assert_eq!(block.next_action(), Sample);
}

#[cfg(all(test, any(feature = "llama-dflash2", feature = "llama-prompt-lookup")))]
#[test]
fn dflash_matching_eog_stays_out_of_verified_prefix() {
    let mut block = DraftDecode::default();
    let eog = LlamaToken(9);
    assert!(!block.verify_token(eog, eog, true));
    assert_eq!(block.next_action(), DraftNext::Correction(eog));
    assert_eq!(block.next_action(), DraftNext::Sample);
}

#[cfg(all(test, any(feature = "llama-dflash2", feature = "llama-prompt-lookup")))]
#[test]
fn dflash_full_match_samples_after_verified_prefix() {
    let mut block = DraftDecode::default();
    let token = LlamaToken(1);
    assert!(block.verify_token(token, token, false));
    assert_eq!(block.next_action(), DraftNext::Verified(token));
    assert_eq!(block.next_action(), DraftNext::Sample);
}

#[test]
#[ignore = "requires PIO_TEST_MODEL pointing to Qwen3 0.6B"]
fn long_native_token_pieces_reach_the_decoder_intact() {
    use llama_cpp_2::model::{LlamaModel, params::LlamaModelParams};
    let backend = super::engine::get_backend().unwrap();
    let params = LlamaModelParams::default().with_vocab_only(true);
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let model = LlamaModel::load_from_file(&backend, path, &params).unwrap();
    let text = " ".repeat(64);
    let tokens = model.str_to_token(&text, AddBos::Never).unwrap();
    assert_eq!(tokens.len(), 1);
    let mut decoder = UTF_8.new_decoder();
    assert_eq!(
        model
            .token_to_piece(tokens[0], &mut decoder, true, None)
            .unwrap(),
        text
    );
}
