use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::task::Poll;
use std::time::Instant;

#[cfg(test)]
mod control;
mod microphone;
#[cfg(test)]
mod partition;
mod prefill;
mod prefix;

use self::microphone::MicrophoneCapture;
use self::prefill::Batch;
use super::bundle::ModelBundle;
use super::media::MediaPrompt;
use super::puller::{Sampler, TokenPuller};
use crate::Message;
use crate::backend::common::chat_template::ChatTemplate;
use crate::backend::common::grammar::GrammarVocab;
use crate::engine::{Capabilities, ExecError, HookBus, HookEvent, Settings};
use crate::generation::{GenSpec, TokenEvent};
use crate::kv::{
    KvLoadReport, KvLoadSpec, KvMeta, KvMiss, KvReuse, KvSaveSpec, KvSnapshot, capture_blob,
    parse_blob, read_from_path, write_to_path,
};
use crate::planning::NativePhase;
use crate::session_rt::media_util::{media_parts, with_media_markers};
use crate::session_rt::prompt::merge_prompts;
use crate::types::message::{MessageBody, MessageChunk, MessageContent, TokenizerConfigToken};
use chrono::Utc;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::{AddBos, LlamaModel};
use llama_cpp_2::mtmd::mtmd_default_marker;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use parking_lot::{Mutex, RwLock};
use rand::RngExt;
use self_cell::self_cell;
use std::fmt;

/// Fallback prefill batch size when settings carry none. Normal app paths
/// fill `batch_size` from the device profile (`default_batch_size()`); this
/// only fires for bare-Settings callers (tests, embedded users).
const DEFAULT_BATCH_SIZE: u32 = 512;
use std::ops::{Deref, DerefMut};

pub type SessionId = u64;

// Wrapper so self_cell can accept an ident for the dependent type
pub enum DepCtx<'a> {
    Plain {
        ctx: LlamaContext<'a>,
        cpu: bool,
        shape: ContextShape,
        #[cfg(feature = "resource-audit")]
        _owner: crate::advanced::ownership::Owner,
    },
    #[cfg(feature = "llama-dflash2")]
    Draft(llama_cpp_2::speculative::MtpSpeculative<'a>),
}
impl<'a> Deref for DepCtx<'a> {
    type Target = LlamaContext<'a>;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Plain { ctx, .. } => ctx,
            #[cfg(feature = "llama-dflash2")]
            Self::Draft(spec) => spec.target_context(),
        }
    }
}
impl<'a> DerefMut for DepCtx<'a> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            Self::Plain { ctx, .. } => ctx,
            #[cfg(feature = "llama-dflash2")]
            Self::Draft(spec) => spec.target_context_mut(),
        }
    }
}

impl<'a> DepCtx<'a> {
    fn create(
        owner: &'a ContextModels,
        backend: &LlamaBackend,
        params: LlamaContextParams,
    ) -> Result<Self, ExecError> {
        super::timed(NativePhase::ContextCreate, || {
            #[cfg(feature = "llama-dflash2")]
            if let Some(draft) = &owner.draft {
                return draft
                    .contexts(backend, &owner.model, owner.external.as_deref(), params)
                    .map(Self::Draft);
            }
            let shape = ContextShape::from(&params);
            // Native output capacity is fixed before the pull policy is known.
            let rows = 1;
            #[cfg(feature = "llama-prompt-lookup")]
            let rows = if owner.supports_prompt_lookup() {
                params
                    .n_batch()
                    .clamp(1, crate::backend::common::speculative::LOOKUP_ROWS as u32)
            } else {
                rows
            };
            owner
                .model
                .new_context(backend, params.with_output_limits(rows, rows))
                .map(|ctx| Self::Plain {
                    ctx,
                    cpu: !owner.offload.on_gpu(),
                    shape,
                    #[cfg(feature = "resource-audit")]
                    _owner: crate::advanced::ownership::Owner::new("llama_contexts"),
                })
                .map_err(|e| ExecError::Other(e.into()))
        })
    }

    /// The drafter consumes target data after every physical prefill/decode batch.
    pub fn decode(
        &mut self,
        batch: &mut LlamaBatch<'_>,
        cancel: &AtomicBool,
        phase: NativePhase,
    ) -> Result<(), ExecError> {
        self.submit(batch, cancel, phase, false, None)
    }

    fn submit(
        &mut self,
        batch: &mut LlamaBatch<'_>,
        cancel: &AtomicBool,
        phase: NativePhase,
        checkpoints: bool,
        thread_limit: Option<NonZeroUsize>,
    ) -> Result<(), ExecError> {
        ExecError::check_cancelled(cancel)?;
        let result = super::timed_submission(phase, |timing| {
            let submitted = if timing && matches!(phase, NativePhase::Prefill | NativePhase::Decode)
            {
                u64::try_from(batch.n_tokens()).ok()
            } else {
                None
            };
            let result = match (&mut *self, thread_limit) {
                (Self::Plain { ctx, cpu: true, .. }, Some(limit)) => {
                    ctx.decode_limited(batch, cancel, limit)
                }
                (Self::Plain { ctx, cpu, .. }, _) if *cpu || checkpoints => {
                    ctx.decode_cancellable(batch, cancel)
                }
                (ctx, _) => ctx.deref_mut().decode(batch),
            };
            (result, submitted)
        });
        ExecError::check_cancelled(cancel)?;
        result.map_err(|e| ExecError::Other(e.into()))?;
        #[cfg(feature = "llama-dflash2")]
        if let Self::Draft(spec) = self {
            let result = super::timed(NativePhase::DraftInjection, || spec.process(batch));
            ExecError::check_cancelled(cancel)?;
            result.map_err(|e| {
                ExecError::Other(anyhow::Error::new(e).context("Draft context update failed"))
            })?;
        }
        Ok(())
    }

    /// Compaction restarts both sequences, never just the target's transcript.
    pub fn clear_kv_cache(&mut self) {
        self.deref_mut().clear_kv_cache();
        #[cfg(feature = "llama-dflash2")]
        if let Self::Draft(spec) = self {
            spec.draft_context_mut().clear_kv_cache();
        }
    }
}

fn context_size(bundle: &ModelBundle, settings: &Settings) -> u32 {
    // Create context. An explicit user setting wins; otherwise clamp
    // the model's training context to what actually fits this host —
    // n_ctx_train can be 262144, whose KV cache alone would blow the
    // inference budget the fit/residency layers were built around.
    settings.system.ctx_size.unwrap_or_else(|| {
        use crate::bundle::gguf::fit_context;
        let hw = crate::hardware::HardwareProfile::cached();
        let kv = bundle.context_kv_bytes_per_token;
        let fitted = fit_context(
            hw.inference_budget_bytes(),
            bundle.model.size(),
            kv,
            bundle.meta.n_ctx.max(128),
            Some(hw.tier_context_cap()),
        );
        if fitted < bundle.meta.n_ctx {
            tracing::info!(
                target: "pio::gen2::llama::ctx_fit",
                n_ctx_train = bundle.meta.n_ctx,
                fitted,
                kv_bytes_per_token = kv,
                model_bytes = bundle.model.size(),
                budget_bytes = hw.inference_budget_bytes(),
                "clamped default context to fit host memory"
            );
        }
        fitted.max(128)
    })
}

fn context_params(settings: &Settings, ctx_size: u32, batch_size: u32) -> LlamaContextParams {
    use llama_cpp_2::context::params::KvCacheType;
    // The native physical micro-batch would otherwise cap larger prefill batches.
    let mut params = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(ctx_size))
        .with_n_batch(batch_size)
        .with_n_ubatch(batch_size)
        .with_flash_attention_policy(if settings.system.flash_attn == Some(false) {
            llama_cpp_sys_2::LLAMA_FLASH_ATTN_TYPE_DISABLED
        } else {
            llama_cpp_sys_2::LLAMA_FLASH_ATTN_TYPE_AUTO
        });
    if let Some(n) = settings.system.threads {
        params = params.with_n_threads(n as i32);
    }
    if let Some(n) = settings.system.threads_batch {
        params = params.with_n_threads_batch(n as i32);
    }
    if settings.system.kv_cache_type.as_deref() == Some("q8_0") {
        params = params
            .with_type_k(KvCacheType::Q8_0)
            .with_type_v(KvCacheType::Q8_0);
    }
    params
}

// Each context pins both models until the native contexts have been destroyed.
// The engine can release an unpinned external draft independently of the target.
pub(crate) struct ContextModels {
    bundle: Arc<ModelBundle>,
    #[cfg(feature = "llama-dflash2")]
    external: Option<Arc<llama_cpp_2::model::LlamaModel>>,
}

impl Deref for ContextModels {
    type Target = Arc<ModelBundle>;
    fn deref(&self) -> &Self::Target {
        &self.bundle
    }
}

self_cell! {
    pub(crate) struct SessionCtxCell {
        owner: ContextModels,
        #[covariant]
        dependent: DepCtx,
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ContextShape {
    context: Option<NonZeroU32>,
    batch: u32,
    micro_batch: u32,
    threads: i32,
    batch_threads: i32,
    flash: llama_cpp_sys_2::llama_flash_attn_type,
    key: llama_cpp_2::context::params::KvCacheType,
    value: llama_cpp_2::context::params::KvCacheType,
}

impl From<&LlamaContextParams> for ContextShape {
    fn from(params: &LlamaContextParams) -> Self {
        Self {
            context: params.n_ctx(),
            batch: params.n_batch(),
            micro_batch: params.n_ubatch(),
            threads: params.n_threads(),
            batch_threads: params.n_threads_batch(),
            flash: params.flash_attention_policy(),
            key: params.type_k(),
            value: params.type_v(),
        }
    }
}

#[doc(hidden)]
#[allow(unnameable_types)]
pub struct SpareContext {
    cell: SessionCtxCell,
    pub(crate) warmed: Option<usize>,
}

impl SpareContext {
    pub(super) fn prepare(
        bundle: Arc<ModelBundle>,
        backend: &LlamaBackend,
        settings: &Settings,
    ) -> Result<Self, ExecError> {
        let ctx_size = context_size(&bundle, settings);
        let (cell, _) = SessionCtxCell::allocate(bundle, backend, settings, ctx_size, None)?;
        Ok(Self { cell, warmed: None })
    }

    pub(super) fn reset(mut cell: SessionCtxCell) -> Option<Self> {
        let empty = cell.with_dependent_mut(|_, ctx| match ctx {
            DepCtx::Plain { ctx, .. } => super::timed(NativePhase::ContextReset, || {
                ctx.synchronize();
                // The binding clears both sequence metadata and KV buffers.
                ctx.clear_kv_cache();
                ctx.kv_cache_seq_pos_max(0) == -1
            }),
            #[cfg(feature = "llama-dflash2")]
            DepCtx::Draft(_) => false,
        });
        empty.then_some(Self { cell, warmed: None })
    }

    pub(crate) fn warmup(
        mut self,
        requested: usize,
        mut allowed: impl FnMut() -> bool,
    ) -> crate::Result<Self> {
        self.cell
            .with_dependent_mut(|owner, ctx| -> crate::Result<()> {
                let n = requested.min(
                    ctx.n_batch()
                        .min(ctx.n_ubatch())
                        .min(ctx.n_ctx().saturating_sub(1)) as usize,
                );
                if n == 0 || owner.model.n_vocab() <= 0 {
                    return Err(crate::Error::Unsupported(
                        "synthetic inference batch".into(),
                    ));
                }
                let token = LlamaToken(0);
                let mut batch = LlamaBatch::new(n, 1);
                batch
                    .add_sequence(&vec![token; n], 0, false)
                    .map_err(|e| ExecError::Other(e.into()))?;
                let cancel = AtomicBool::new(false);
                if !allowed() {
                    return Err(crate::Error::Busy);
                }
                ctx.decode(&mut batch, &cancel, NativePhase::Prefill)?;
                ctx.synchronize();
                if !allowed() {
                    return Err(crate::Error::Busy);
                }
                batch.clear();
                batch
                    .add(token, n as i32, &[0], true)
                    .map_err(|e| ExecError::Other(e.into()))?;
                ctx.decode(&mut batch, &cancel, NativePhase::Decode)?;
                Ok(())
            })?;
        let mut spare = Self::reset(self.cell)
            .ok_or_else(|| ExecError::KvCorrupt("GPU warmup left a nonempty context".into()))?;
        spare.warmed = Some(requested);
        Ok(spare)
    }

    fn acquire(
        self,
        bundle: &Arc<ModelBundle>,
        params: &LlamaContextParams,
    ) -> Option<SessionCtxCell> {
        if !Arc::ptr_eq(self.cell.borrow_owner(), bundle)
            || !matches!(self.cell.borrow_dependent(), DepCtx::Plain { shape, .. } if *shape == ContextShape::from(params))
        {
            return None;
        }
        super::timed(NativePhase::ContextReuse, || {
            (self.cell.borrow_dependent().kv_cache_seq_pos_max(0) == -1).then_some(self.cell)
        })
    }
}

impl SessionCtxCell {
    fn allocate(
        bundle: Arc<ModelBundle>,
        backend: &LlamaBackend,
        settings: &Settings,
        ctx_size: u32,
        spare: Option<SpareContext>,
    ) -> Result<(Self, u32), ExecError> {
        let batch_size = settings.system.batch_size.unwrap_or(DEFAULT_BATCH_SIZE);
        let params = context_params(settings, ctx_size, batch_size);
        let cell = match spare.and_then(|cell| cell.acquire(&bundle, &params)) {
            Some(cell) => cell,
            None => {
                let owner = ContextModels {
                    #[cfg(feature = "llama-dflash2")]
                    external: match &bundle.draft {
                        Some(draft) => draft.acquire(backend)?,
                        None => None,
                    },
                    bundle,
                };
                Self::try_new(owner, |owner| DepCtx::create(owner, backend, params))?
            }
        };
        Ok((cell, batch_size))
    }
}

impl fmt::Debug for SessionCtxCell {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SessionCtxCell").finish()
    }
}

pub struct Session {
    pub id: SessionId,
    pub bundle: Arc<ModelBundle>,
    hooks: Arc<HookBus>,
    settings: Settings,
    chat_template: ChatTemplate,
    paused: Arc<AtomicBool>,
    stopped: Arc<AtomicBool>,
    state: Arc<Mutex<Option<DecodeState>>>,
    messages: RwLock<Vec<Message>>,
    execution: [u8; 32],
    reuse: Mutex<KvReuse>,
    /// Number of old messages dropped during session creation due to context overflow.
    initial_messages_dropped: usize,
    /// Context window this session's llama context was created with —
    /// after the fit clamp, so callers can observe what actually loaded.
    ctx_size: u32,
    /// Tool names enabled for this session — arms the output parser's
    /// name-gate on every pull (rehearsal text stays text).
    enabled_tool_names: Option<std::collections::HashSet<String>>,
    text_prompt: Option<TextPrompt>,
    /// The chat template's `enable_thinking`, pinned when the session
    /// started. Every subsequent render must preserve that choice.
    enable_thinking: bool,
    strict_request: Option<GenSpec>,
    request_context: Option<crate::types::RequestContext>,
    prepared_sampling: Mutex<Option<Sampler>>,
    #[cfg(feature = "resource-audit")]
    _owner: crate::advanced::ownership::Owner,
}

pub(super) type PromptTools = (Vec<crate::types::message::ToolSpec>, String);

struct TextPrompt {
    tools: Option<PromptTools>,
    prefilled: Mutex<Arc<Vec<LlamaToken>>>,
}

impl TextPrompt {
    fn matching_prefix(
        previous: &[LlamaToken],
        generated: &[LlamaToken],
        position: usize,
        next: &[LlamaToken],
    ) -> usize {
        if previous.is_empty() || previous.len() > position {
            return 0;
        }
        let tail = if position - previous.len() == generated.len() {
            generated
        } else {
            &[]
        };
        previous
            .iter()
            .chain(tail)
            .zip(next)
            .take_while(|(a, b)| a == b)
            .count()
            .min(next.len().saturating_sub(1))
    }

    fn retain_prefix(&self, state: &mut DecodeState, tokens: Vec<LlamaToken>) -> Vec<LlamaToken> {
        let mut previous = self.prefilled.lock();
        if let Some(staged) = state.staged.take() {
            let previous = Arc::make_mut(&mut previous);
            previous.append(&mut state.generated);
            previous.truncate(staged.retained);
            if let Some(owner) = staged.owner.upgrade()
                && let Some(request) = owner.prompt.get()
                && let Some(suffix) = request.take_suffix()
            {
                previous.extend(suffix.into_iter().map(LlamaToken));
                if matches!(
                    request.input.get(),
                    Some(crate::planning::PromptInput::Message(_))
                ) && state.logits_i >= 0
                    && state.cur_pos > 0
                    && state.cur_pos as usize == previous.len()
                    && *previous == tokens
                    && super::timed(NativePhase::LogitsCheck, || {
                        state.ctx_cell.with_dependent(|_, ctx| {
                            ctx.kv_cache_seq_pos_max(0) == state.cur_pos - 1
                        })
                    })
                {
                    state.prefill_start_us = llama_cpp_2::ggml_time_us() as u64;
                    return Vec::new();
                }
            }
        }
        let limit = Self::matching_prefix(
            &previous,
            &state.generated,
            state.cur_pos.max(0) as usize,
            &tokens,
        );
        let kept = state.retain_kv(limit);
        state.generated.clear();
        *previous = Arc::new(tokens);
        previous[kept..].to_vec()
    }
}

impl fmt::Debug for Session {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Session")
            .field("id", &self.id)
            .field("settings", &self.settings)
            .finish()
    }
}

/// Prompt storage and the native batch stay with the controller's context.
#[derive(Debug)]
struct TextPrefill {
    aligned_batches: bool,
    capture: Option<Box<prefix::Capture>>,
    tokens: Arc<Vec<LlamaToken>>,
    cursor: usize,
    batch: LlamaBatch<'static>,
    capacity: usize,
    limit: usize,
}

impl TextPrefill {
    fn step(
        &mut self,
        ctx: &mut SessionCtxCell,
        pos: i32,
        cancel: &AtomicBool,
        batch: Batch,
        metal: bool,
        measure: bool,
    ) -> Result<i32, ExecError> {
        let adaptive = batch != Batch::Fixed;
        let single_batch = if metal && pos > 0 { 64 } else { 32 };
        use crate::planning::PROBE_TOKENS;
        if adaptive && self.cursor == 0 && self.tokens.len() > single_batch {
            self.limit = self.limit.min(PROBE_TOKENS);
        }
        let boundary = self
            .capture
            .as_ref()
            .map_or(self.tokens.len(), |c| c.boundary);
        let end = (self.cursor + batch.limit(self.capacity, self.limit)).min(boundary);
        self.batch.clear();
        for (offset, &token) in self.tokens[self.cursor..end].iter().enumerate() {
            let last = self.cursor + offset + 1 == self.tokens.len();
            self.batch
                .add(token, pos + offset as i32, &[0], last)
                .map_err(|err| ExecError::Other(err.into()))?;
        }
        let start = Instant::now();
        ctx.with_dependent_mut(|_, ctx| {
            if metal && pos > 0 && self.cursor == 0 && matches!(batch, Batch::Interruptible(_)) {
                super::timed(NativePhase::PrefillWait, || ctx.synchronize());
            }
            ctx.submit(
                &mut self.batch,
                cancel,
                NativePhase::Prefill,
                metal && batch == Batch::GraphCheckpoints,
                match batch {
                    Batch::Thermal(limit) => Some(limit),
                    _ => None,
                },
            )?;
            // Bound speculative work between yields. Ordinary aligned capture
            // needs one synchronization to measure the complete prefix.
            if metal
                && batch != Batch::GraphCheckpoints
                && (end < self.tokens.len() || measure)
                && self
                    .capture
                    .as_ref()
                    .is_none_or(|capture| capture.preparing() || end == boundary)
            {
                super::timed(NativePhase::PrefillWait, || ctx.synchronize());
                ExecError::check_cancelled(cancel)?;
            }
            Ok::<_, ExecError>(())
        })?;
        let elapsed = start.elapsed().as_micros().max(1);
        let count = end - self.cursor;
        self.cursor = end;
        if let Some(capture) = self.capture.as_mut() {
            capture.elapsed += start.elapsed();
            if end == boundary {
                let capture = self.capture.take().unwrap();
                if !cancel.load(Ordering::Acquire) {
                    capture.save(ctx);
                }
            }
        }
        if adaptive && end < self.tokens.len() {
            self.limit = batch.after_step(count, elapsed, self.capacity, metal);
        }
        tracing::debug!(target: "gen2::llama::prefill", batch_tokens = count, elapsed_us = elapsed as u64, processed = end, total = self.tokens.len(), next_limit = self.limit);
        Ok(count as i32)
    }
}

#[derive(Debug)]
pub(crate) struct DecodeState {
    pub ctx_cell: SessionCtxCell,
    pub cur_pos: i32,
    pub(super) generated: Vec<LlamaToken>,
    pub logits_i: i32,
    microphone: Option<MicrophoneCapture>,
    staged: Option<StagedPrefix>,
    prefill: Option<TextPrefill>,
    /// Timestamp (ggml_time_us) when prefill started, for accurate TTFT.
    pub prefill_start_us: u64,
}

#[derive(Debug)]
struct StagedPrefix {
    retained: usize,
    owner: std::sync::Weak<crate::planning::ControllerClock>,
    extension: Option<std::sync::Weak<crate::planning::ControllerClock>>,
}

impl DecodeState {
    fn retain_kv(&mut self, limit: usize) -> usize {
        let kept = self.ctx_cell.with_dependent_mut(|_, ctx| {
            #[cfg(feature = "llama-dflash2")]
            if matches!(ctx, DepCtx::Draft(_)) {
                ctx.clear_kv_cache();
                return 0;
            }
            let plain = ctx.deref_mut();
            if limit > 0
                && (limit == self.cur_pos as usize
                    || plain.kv_cache_seq_rm(0, Some(limit as u32), None).is_ok())
                && plain.kv_cache_seq_pos_max(0) == limit as i32 - 1
            {
                return limit;
            }
            ctx.clear_kv_cache();
            0
        });
        self.cur_pos = kept as i32;
        kept
    }

    pub(super) fn ready(
        ctx_cell: SessionCtxCell,
        cur_pos: i32,
        logits_i: i32,
        prefill_start_us: u64,
    ) -> Self {
        Self {
            ctx_cell,
            cur_pos,
            logits_i,
            prefill_start_us,
            generated: Vec::new(),
            microphone: None,
            staged: None,
            prefill: None,
        }
    }

    fn queue_text(
        &mut self,
        id: SessionId,
        hooks: &HookBus,
        tokens: impl Into<Arc<Vec<LlamaToken>>>,
        capacity: u32,
    ) {
        let tokens = tokens.into();
        if tokens.is_empty() {
            return;
        }
        self.prefill_start_us = llama_cpp_2::ggml_time_us() as u64;
        let capacity = (capacity as usize).min(tokens.len()).max(1);
        hooks.emit(HookEvent::SessionPrefillStart {
            session_id: id,
            prompt_tokens: tokens.len(),
        });
        self.prefill = Some(TextPrefill {
            aligned_batches: false,
            capture: None,
            tokens,
            cursor: 0,
            batch: LlamaBatch::new(capacity, 1),
            capacity,
            limit: capacity,
        });
    }

    fn prefill_media(&mut self, prompt: MediaPrompt, batch_size: u32) -> Result<usize, ExecError> {
        if self.microphone.is_some() {
            return Err(ExecError::InvalidArg("microphone is already capturing"));
        }
        let prefix_positions = prompt.prefix.total_positions();
        let microphone = prompt
            .microphone_suffix
            .as_deref()
            .map(|suffix| {
                self.ctx_cell.with_dependent(|bundle, _| {
                    let suffix = tokenize_chat_prompt(&bundle.model, suffix)?;
                    if suffix.is_empty() {
                        return Err(ExecError::InvalidArg("empty microphone prompt suffix"));
                    }
                    Ok(MicrophoneCapture {
                        suffix,
                        pcm: Vec::new(),
                    })
                })
            })
            .transpose()?;
        let suffix_positions = microphone
            .as_ref()
            .map_or(0, |capture| capture.suffix.len() as i32);
        let available = self.ctx_cell.with_dependent(|_, ctx| ctx.n_ctx()) as i32;
        if prefix_positions <= 0
            || self
                .cur_pos
                .saturating_add(prefix_positions)
                .saturating_add(suffix_positions)
                >= available
        {
            return Err(ExecError::ContextOverflow(
                "media turn exceeds the remaining context".into(),
            ));
        }

        self.cur_pos = self.ctx_cell.with_dependent_mut(|bundle, ctx| {
            let mtmd = bundle
                .mtmd_ctx
                .as_ref()
                .ok_or(ExecError::FeatureUnsupported("media input"))?;
            let end = super::timed(NativePhase::MediaPrefill, || {
                prompt.prefix.eval_chunks(
                    mtmd,
                    ctx,
                    self.cur_pos,
                    0,
                    batch_size as i32,
                    microphone.is_none(),
                )
            })
            .map_err(|err| ExecError::Other(err.into()))?;
            if microphone.is_some() {
                ctx.start_mtmd_audio_input(mtmd)
                    .map_err(microphone::native_error)?;
            }
            Ok::<_, ExecError>(end)
        })?;
        // MTMD computes logits for the final row only.
        self.logits_i = -1;
        self.microphone = microphone;
        Ok(prefix_positions as usize)
    }
}

/// Build a [`GrammarVocab`] straight from the GGUF's embedded vocab so
/// grammar-constrained decoding works without a `tokenizer.json`. Mirrors
/// `llama_cpp_2::llguidance_sampler::build_tok_env`: a token's normal byte
/// form, else its special form prefixed with the `0xFF` toktrie marker,
/// else an empty entry. Called lazily once per loaded model bundle; temporary
/// token-byte vectors are discarded after preparing its immutable token trie.
#[cfg(test)]
fn grammar_vocab_from_model(model: &LlamaModel) -> GrammarVocab {
    read_grammar_vocab(model, || true).expect("unconditional vocabulary read")
}

pub(super) fn read_grammar_vocab(
    model: &LlamaModel,
    allowed: impl Fn() -> bool,
) -> Option<GrammarVocab> {
    let n_vocab = model.n_vocab();
    let mut words: Vec<Vec<u8>> = Vec::with_capacity(n_vocab.max(0) as usize);
    for i in 0..n_vocab {
        if i % 2048 == 0 && !allowed() {
            return None;
        }
        let token = LlamaToken(i);
        let normal = model
            .token_to_piece_bytes(token, 32, false, None)
            .unwrap_or_default();
        if !normal.is_empty() {
            words.push(normal);
            continue;
        }
        let special = model
            .token_to_piece_bytes(token, 32, true, None)
            .unwrap_or_default();
        if special.is_empty() {
            words.push(Vec::new());
        } else {
            let mut marked = Vec::with_capacity(special.len() + 1);
            marked.push(0xFF);
            marked.extend(special);
            words.push(marked);
        }
    }
    Some(GrammarVocab {
        words,
        eos: model.token_eos().0 as u32,
        bos: Some(model.token_bos().0 as u32),
    })
}

/// Tokenize a chat-template-rendered prompt for the llama.cpp backend.
///
/// Always uses [`AddBos::Never`]. The chat template is constructed with
/// `bos_token` and renders `{{ bos_token }}` as a literal `<bos>` string at
/// the start of the prompt; with `parse_special = true` (the default in
/// `str_to_token`), that string resolves back to the BOS token id.
/// `AddBos::Always` would prepend a *second* BOS — llama.cpp logs
/// `check_double_bos_eos` when this happens, and Gemma 4 IT models respond
/// to `[BOS, BOS, ...]` by emitting their EOS (token 106 `<turn|>`) within
/// 7-8 sampled tokens, as if the conversation were already closed.
///
/// All chat-prompt tokenization in this backend MUST go through this
/// helper rather than calling `str_to_token` directly, otherwise the
/// double-BOS bug regresses silently.
pub(crate) fn tokenize_chat_prompt(
    model: &llama_cpp_2::model::LlamaModel,
    prompt: &str,
) -> Result<Vec<llama_cpp_2::token::LlamaToken>, ExecError> {
    super::timed(NativePhase::Tokenization, || {
        model.str_to_token(prompt, AddBos::Never)
    })
    .map_err(|e| ExecError::Other(e.into()))
}

impl Session {
    #[cfg(test)]
    pub(super) fn allocated_context(&self) -> u32 {
        self.state
            .lock()
            .as_ref()
            .unwrap()
            .ctx_cell
            .with_dependent(|_, ctx| ctx.n_ctx())
    }

    fn advance_prefill(
        &self,
        cancel: &AtomicBool,
        batch: Batch,
        measure: bool,
    ) -> Result<(Poll<()>, Option<usize>), ExecError> {
        let mut guard = self.state.lock();
        let state = guard
            .as_mut()
            .ok_or(ExecError::InvalidArg("session already consumed"))?;
        let Some(prompt) = state.prefill.as_mut() else {
            return Ok((Poll::Ready(()), None));
        };
        // Capture time must include GPU execution even for fixed aligned batches.
        let metal = (prompt.capture.is_some()
            || (batch != Batch::Fixed && !prompt.aligned_batches))
            && state.ctx_cell.borrow_owner().offload.backend.as_deref() == Some("MTL");
        let cpu_trial = measure
            && matches!(
                state.ctx_cell.borrow_dependent(),
                DepCtx::Plain { cpu: true, .. }
            );
        let batch = batch.resolve(prompt.aligned_batches, metal || cpu_trial);
        let measure = measure || state.staged.is_some();
        let count = match prompt.step(
            &mut state.ctx_cell,
            state.cur_pos,
            cancel,
            batch,
            metal,
            measure,
        ) {
            Ok(count) => count,
            Err(error) => {
                super::timed(NativePhase::PrefillCleanup, || *guard = None);
                self.stop();
                return Err(error);
            }
        };
        let adaptive_tokens = (batch != Batch::Fixed).then_some(count as usize);
        state.cur_pos += count;
        if prompt.cursor < prompt.tokens.len() {
            return Ok((Poll::Pending, adaptive_tokens));
        }
        state.logits_i = count - 1;
        let prompt_tokens = prompt.tokens.len();
        state.prefill = None;
        drop(guard);
        self.hooks.emit(HookEvent::SessionPrefillOk {
            session_id: self.id,
            prompt_tokens,
        });
        Ok((Poll::Ready(()), adaptive_tokens))
    }

    pub(super) fn finish_prefill(&self, cancel: &AtomicBool) -> Result<(), ExecError> {
        while self
            .advance_prefill(cancel, Batch::Fixed, false)?
            .0
            .is_pending()
        {}
        Ok(())
    }

    fn require_ready(&self) -> Result<(), ExecError> {
        if self.has_pending_prefill() {
            return Err(ExecError::InvalidArg("prompt prefill is unfinished"));
        }
        Ok(())
    }

    pub fn pause(&self) {
        if self.strict_request.is_some() {
            return;
        }
        self.paused.store(true, Ordering::Release);
    }
    pub fn resume(&self) {
        if self.strict_request.is_some() {
            return;
        }
        self.paused.store(false, Ordering::Release);
    }
    pub fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
    }

    /// Messages dropped during initial session creation due to context overflow.
    pub fn initial_messages_dropped(&self) -> usize {
        self.initial_messages_dropped
    }

    /// Returns true if the session's decode state was lost (e.g. due to an FFI
    /// panic in the puller). When poisoned the session cannot generate further
    /// tokens and must be discarded.
    pub fn is_poisoned(&self) -> bool {
        // If the state slot is None, it means either a puller is active (normal)
        // or the puller was dropped without restoring state (poisoned).
        // We check the stopped flag as a proxy: if stopped was set, we know
        // no puller should be outstanding.
        let guard = self.state.lock();
        guard.is_none() && self.stopped.load(Ordering::Acquire)
    }

    pub fn pull(&self, gen_spec: GenSpec) -> Result<TokenPuller, ExecError> {
        self.begin_pull(gen_spec, &AtomicBool::new(false))
    }

    fn begin_pull(
        &self,
        mut gen_spec: GenSpec,
        cancel: &AtomicBool,
    ) -> Result<TokenPuller, ExecError> {
        self.require_ready()?;
        if gen_spec.require_full_context && self.strict_request.is_none() {
            return Err(ExecError::FeatureUnsupported(
                "strict pull requires strict preparation",
            ));
        }
        if gen_spec.output_mode != crate::generation::OutputMode::Text {
            if !self
                .bundle
                .capabilities
                .contains(crate::engine::Capabilities::SPEECH)
            {
                return Err(ExecError::FeatureUnsupported("speech output"));
            }
            if gen_spec.grammar.is_some() || gen_spec.require_full_context {
                return Err(ExecError::InvalidArg(
                    "speech output requires unconstrained decoding",
                ));
            }
        }
        let capped_text = gen_spec.max_tokens.is_some_and(|limit| limit > 0)
            && gen_spec.output_mode == crate::generation::OutputMode::Text
            && gen_spec.grammar.is_none()
            && self.strict_request.is_none()
            && (self.bundle.mtmd_ctx.is_none()
                || media_parts(self.messages.read().iter()).next().is_none());
        if gen_spec.max_tokens.is_none() {
            gen_spec.max_tokens = self.settings.stopping.max_tokens;
        }
        // Apply per-pull GenSpec sampling overrides on top of engine
        // Settings. Without this, the sampler chain below reads from
        // `settings.sampling.*` directly and ignores GenSpec — which
        // silently drops `recommended_sampling(model_id)` values that
        // the matrix harness and any per-call temp/top_p override try
        // to pass.
        let effective_settings = self.settings.with_gen_spec_overrides(&gen_spec);
        #[cfg(feature = "llama-dflash2")]
        let use_draft = gen_spec.output_mode == crate::generation::OutputMode::Text
            && self.bundle.draft.is_some()
            && effective_settings.sampling.temperature == Some(0.0)
            && gen_spec.grammar.is_none()
            && !matches!(
                gen_spec.speculative,
                Some(crate::backend::common::speculative::SpeculativeMode::Off)
            );
        let sampler = if let Some(request) = &self.strict_request {
            if &gen_spec != request {
                return Err(ExecError::InvalidArg(
                    "strict request generation settings are frozen",
                ));
            }
            self.prepared_sampling
                .lock()
                .take()
                .ok_or(ExecError::FeatureUnsupported("strict session pause/resume"))?
        } else {
            Self::build_sampler_and_grammar(&effective_settings, &gen_spec, &self.bundle, cancel)?
        };
        let mut guard = self.state.lock();
        if guard
            .as_ref()
            .is_some_and(|state| state.microphone.is_some())
        {
            return Err(ExecError::InvalidArg(
                "commit microphone input before generation",
            ));
        }
        if guard.as_ref().is_some_and(|state| state.staged.is_some()) {
            return Err(ExecError::InvalidArg(
                "submit the user message before generation",
            ));
        }
        let state = guard
            .take()
            .ok_or(ExecError::InvalidArg("session already consumed"))?;
        let state_slot = Arc::downgrade(&self.state);

        #[cfg(feature = "llama-prompt-lookup")]
        let lookup = capped_text
            && matches!(
                gen_spec.speculative,
                Some(crate::backend::common::speculative::SpeculativeMode::Pld)
            )
            && matches!(gen_spec.max_tokens, Some(4..=4096))
            && effective_settings.sampling.temperature == Some(0.0)
            && !self.settings.system.has_draft()
            && self.initial_messages_dropped == 0
            && self.enabled_tool_names.is_none()
            && self.bundle.supports_prompt_lookup();

        let pre_events = self.build_media_events();
        let mut puller = TokenPuller::new_from_session(
            self.id,
            self.hooks.clone(),
            self.bundle.clone(),
            state_slot,
            capped_text,
            state,
            sampler,
            gen_spec,
            self.paused.clone(),
            self.stopped.clone(),
            pre_events,
        );
        #[cfg(feature = "llama-prompt-lookup")]
        if lookup && let Some(prompt) = &self.text_prompt {
            puller.prepare_prompt_lookup(&prompt.prefilled.lock());
        }
        puller.set_request_context(self.request_context.clone());
        if let Some(tools) = &self.enabled_tool_names {
            puller.arm_enabled_tools(tools.clone());
        }
        #[cfg(feature = "llama-dflash2")]
        puller.enable_draft(use_draft);
        Ok(puller)
    }

    /// Build the base sampler chain plus an optional `GrammarMatcher`
    /// from `gen_spec.grammar`. The matcher masks logits in the puller
    /// (`TokenPuller::sample_one`) using the SAME llguidance engine the
    /// MLX backend uses — fed the GGUF's embedded vocab via
    /// [`read_grammar_vocab`]. This replaces llama.cpp's built-in
    /// `LlamaSampler::llguidance`, whose runtime Matcher rejected the
    /// opening token at the pinned dep rev and silently fell back to
    /// unconstrained output. On matcher-build failure we generate
    /// unconstrained for legacy requests; exact-context requests fail closed.
    fn build_sampler_and_grammar(
        settings: &Settings,
        gen_spec: &GenSpec,
        bundle: &ModelBundle,
        cancel: &AtomicBool,
    ) -> Result<Sampler, ExecError> {
        let Some(spec) = gen_spec.grammar.clone() else {
            let chain = Self::sampler_modifiers(settings, bundle, gen_spec.output_mode);
            // These contexts have no backend sampler. Only an unmodified
            // text row has token IDs equal to its raw logit offsets.
            if cfg!(feature = "llama-direct-greedy")
                && chain.is_empty()
                && settings.sampling.temperature == Some(0.0)
                && gen_spec.output_mode == crate::generation::OutputMode::Text
            {
                return Ok(Sampler::Greedy);
            }
            return Ok(Sampler::Native(Self::native_sampler(settings, chain)));
        };
        let matcher = super::timed(NativePhase::GrammarSetup, || {
            bundle.grammar.matcher_cancellable(
                || {
                    read_grammar_vocab(&bundle.model, || !cancel.load(Ordering::Acquire))
                        .ok_or_else(|| ExecError::Cancelled.into())
                },
                spec,
                cancel,
            )
        });
        ExecError::check_cancelled(cancel)?;
        match matcher {
            Ok(matcher) => {
                // Grammar masking forces *structural* validity but the schema
                // still permits arbitrary inter-token whitespace, and a small
                // model can wedge there — looping on `\n`+indent until
                // max_tokens, producing truncated JSON. Prepend a mild
                // repeat/presence penalty (independent of user settings, which
                // default to no penalty) so repeated whitespace gets damped and
                // generation makes progress to the closing brace. NO frequency
                // penalty here: grammar-constrained JSON legitimately repeats
                // content ids and a count-proportional penalty poisons them
                // (see GRAMMAR_ANTILOOP_PENALTIES).
                let bias =
                    Self::architecture_logit_bias(bundle, crate::generation::OutputMode::Text);
                #[cfg(feature = "llama-grammar-lookahead")]
                let forced = (bias.is_none()
                    && gen_spec.require_full_context
                    && gen_spec.output_mode == crate::generation::OutputMode::Text
                    && bundle.mtmd_ctx.is_none())
                .then(std::collections::VecDeque::new);
                let sampler = Self::sampler_from_settings_antiloop(settings, bundle, bias);
                Ok(Sampler::Grammar {
                    sampler,
                    grammar: Box::new(matcher),
                    compact: Self::compact_grammar_candidates(settings),
                    #[cfg(feature = "llama-grammar-lookahead")]
                    forced,
                })
            }
            Err(e) if matches!(e.downcast_ref::<ExecError>(), Some(ExecError::Cancelled)) => {
                Err(ExecError::Cancelled)
            }
            Err(e) => {
                if gen_spec.require_full_context {
                    return Err(ExecError::Coded {
                        code: "strict_grammar_construction_failed".into(),
                        message: "strict grammar construction failed".into(),
                    });
                }
                tracing::warn!(
                    ?e,
                    "llama grammar matcher build failed; generating unconstrained"
                );
                Ok(Sampler::Native(Self::sampler_from_settings(
                    settings,
                    bundle,
                    gen_spec.output_mode,
                )))
            }
        }
    }

    fn compact_grammar_candidates(settings: &Settings) -> bool {
        // GenSpec can override engine defaults after validation. A negative
        // repeat penalty can turn an excluded token's -inf into +inf.
        let sampling = &settings.sampling;
        sampling.temperature == Some(0.0)
            && sampling
                .penalty_repeat
                .is_none_or(|p| p.is_finite() && p > 0.0)
            && sampling.penalty_freq.is_none_or(f32::is_finite)
            && sampling.penalty_present.is_none_or(f32::is_finite)
    }

    /// Grammar-path antiloop penalty parameters:
    /// `(last_n, repeat, freq, present)` for [`LlamaSampler::penalties`].
    ///
    /// CONSTRAINT — `freq` MUST stay 0.0 on the grammar path.
    /// Grammar-constrained JSON legitimately repeats content ids (e.g.
    /// `"collection":"people"` once per op in a semantic-ops array); a
    /// frequency penalty grows with every occurrence and by ~op 4 buries the
    /// true id's logits, so the model escapes to `""` — observed as
    /// start-strong-decay-to-empty at both 1.2B and 8B, with the
    /// antiloop-free MLX path proving the counterfactual (R09 §5.2).
    /// The mild repeat + one-shot presence penalty keep the original
    /// whitespace-run/rambling protection without count-proportional
    /// distortion; schemas additionally ship
    /// `"x-guidance": {"whitespace_flexible": false}`, which removed the
    /// original wedge motivation for the strong frequency component.
    const GRAMMAR_ANTILOOP_PENALTIES: (i32, f32, f32, f32) = (256, 1.05, 0.0, 0.8);

    /// Like [`Self::sampler_from_settings`] but guarantees a repeat /
    /// presence penalty is present (prepended) to break degenerate
    /// repetition loops under grammar-constrained decoding. Only used on the
    /// grammar path; unconstrained generation keeps the user's exact chain.
    /// Parameters (and the no-frequency-penalty constraint) live in
    /// [`Self::GRAMMAR_ANTILOOP_PENALTIES`].
    fn sampler_from_settings_antiloop(
        settings: &Settings,
        bundle: &ModelBundle,
        bias: Option<LlamaSampler>,
    ) -> LlamaSampler {
        let (last_n, repeat, freq, present) = Self::GRAMMAR_ANTILOOP_PENALTIES;
        let antiloop =
            LlamaSampler::penalties(bundle.model.n_vocab(), last_n, repeat, freq, present);
        LlamaSampler::chain_simple(vec![
            antiloop,
            Self::native_sampler(settings, Self::modifiers_with_bias(settings, bundle, bias)),
        ])
    }

    pub fn save_cache(&self, dst: KvSaveSpec) -> Result<KvSnapshot, ExecError> {
        self.capture(dst, None, [0; 32])
    }

    fn capture(
        &self,
        dst: KvSaveSpec,
        reply: Option<&Message>,
        scope: [u8; 32],
    ) -> Result<KvSnapshot, ExecError> {
        self.require_ready()?;
        if self.strict_request.is_some() {
            return Err(ExecError::FeatureUnsupported("strict session KV cache"));
        }
        #[cfg(feature = "llama-dflash2")]
        if self.bundle.draft.is_some() {
            return Err(ExecError::FeatureUnsupported(
                "drafted persistent KV snapshots",
            ));
        }
        let guard = self.state.lock();
        let state = guard
            .as_ref()
            .ok_or(ExecError::InvalidArg("session already consumed"))?;
        if state.staged.is_some() {
            return Err(ExecError::FeatureUnsupported("unsubmitted prompt snapshot"));
        }
        if state.microphone.is_some() {
            return Err(ExecError::FeatureUnsupported(
                "uncommitted microphone KV cache",
            ));
        }
        let sz = state.ctx_cell.with_dependent(|_, ctx| ctx.get_state_size());
        if sz == 0 {
            return Err(ExecError::Other(anyhow::anyhow!("no state available")));
        }
        let capacity = sz
            .checked_add(SAMPLED_DIGEST_BYTES)
            .ok_or_else(|| ExecError::KvIncompatible("snapshot size overflow".into()))?;
        let pos_max = state
            .ctx_cell
            .with_dependent(|_, ctx| ctx.kv_cache_seq_pos_max(0));
        let tokens_covered = (pos_max + 1).max(0) as usize;

        let mut meta = self.build_kv_meta(&self.bundle)?;
        meta.kv_token_count = state.cur_pos.max(0) as u64;
        if tokens_covered == 0 || tokens_covered as u64 != meta.kv_token_count {
            return Err(ExecError::KvIncompatible(
                "native KV position mismatch".into(),
            ));
        }
        let prompt = self
            .text_prompt
            .as_ref()
            .ok_or(ExecError::FeatureUnsupported("media snapshot"))?;
        let prefilled = prompt.prefilled.lock();
        if prefilled.is_empty()
            || prefilled.len().checked_add(state.generated.len()) != Some(tokens_covered)
        {
            return Err(ExecError::KvIncompatible("unknown token prefix".into()));
        }
        meta.transcript_sha256 =
            transcript_sha256(&self.messages.read(), reply, scope, &prefilled)?;
        let digest = sampled_digest(&meta, &state.generated);
        drop(prefilled);
        let blob = capture_blob(meta.clone(), capacity, |buf| {
            let written = state
                .ctx_cell
                .with_dependent(|_, ctx| ctx.copy_state_into(&mut buf[..sz]));
            anyhow::ensure!(written > 0 && written <= sz, "failed to copy state");
            let end = written + SAMPLED_DIGEST_BYTES;
            buf[written..end].copy_from_slice(&digest);
            Ok(end)
        })
        .map_err(ExecError::Other)?;
        if let KvSaveSpec::ToPath(path) = dst {
            write_to_path(&path, &blob).map_err(|e| ExecError::Io(e.to_string()))?;
        }
        Ok(KvSnapshot {
            tokens_covered,
            bytes: blob,
            meta,
        })
    }

    pub fn load_cache(&self, src: KvLoadSpec) -> Result<KvLoadReport, ExecError> {
        self.require_ready()?;
        if self.strict_request.is_some() {
            return Err(ExecError::FeatureUnsupported("strict session KV cache"));
        }
        #[cfg(feature = "llama-dflash2")]
        if self.bundle.draft.is_some() {
            return Err(ExecError::FeatureUnsupported(
                "drafted persistent KV snapshots",
            ));
        }
        let mut guard = self.state.lock();
        let state = guard
            .as_mut()
            .ok_or(ExecError::InvalidArg("session already consumed"))?;
        if state.staged.is_some() {
            return Err(ExecError::FeatureUnsupported("unsubmitted prompt snapshot"));
        }
        if state.microphone.is_some() {
            return Err(ExecError::FeatureUnsupported(
                "uncommitted microphone KV cache",
            ));
        }
        let path = match &src {
            KvLoadSpec::Strict(p) | KvLoadSpec::Lenient(p) => p,
        };
        let blob = read_from_path(path).map_err(|e| ExecError::Io(e.to_string()))?;
        let (hdr, payload) = parse_blob(&blob).map_err(|e| ExecError::KvCorrupt(e.to_string()))?;
        let (payload, sampled) = split_native_state(payload)
            .ok_or_else(|| ExecError::KvCorrupt("missing native state or token digest".into()))?;

        // Validate meta compatibility (strict checks). Also verify tokenizer/template.
        let cur = &self.bundle.meta;
        let mut incompatible_reasons: Vec<String> = Vec::new();
        if hdr.meta.model_uuid != cur.model_uuid {
            incompatible_reasons.push("model_uuid".into());
        }
        if hdr.meta.n_ctx != self.ctx_size {
            incompatible_reasons.push("n_ctx".into());
        }
        if hdr.meta.n_layer != cur.n_layer {
            incompatible_reasons.push("n_layer".into());
        }
        let expected_meta = self.build_kv_meta(&self.bundle)?;
        if hdr.meta.tokenizer_digest != expected_meta.tokenizer_digest {
            incompatible_reasons.push("tokenizer_digest".into());
        }
        if hdr.meta.template_fingerprint != expected_meta.template_fingerprint {
            incompatible_reasons.push("template_fingerprint".into());
        }
        if let Some(prompt) = &self.text_prompt {
            let prefilled = prompt.prefilled.lock();
            if prefilled.is_empty()
                || state.cur_pos as u64 != hdr.meta.kv_token_count
                || prefilled.len().checked_add(state.generated.len())
                    != Some(state.cur_pos as usize)
                || sampled_digest(&hdr.meta, &state.generated) != *sampled
                || state.logits_i < 0
                || transcript_sha256(&self.messages.read(), None, [0; 32], &prefilled)?
                    != hdr.meta.transcript_sha256
            {
                incompatible_reasons.push("prompt or decode position".into());
            }
        } else {
            incompatible_reasons.push("missing text prefix".into());
        }
        if !incompatible_reasons.is_empty() {
            let reason = format!("incompatible: {}", incompatible_reasons.join(","));
            return match src {
                KvLoadSpec::Strict(_) => Err(ExecError::KvIncompatible(reason)),
                KvLoadSpec::Lenient(_) => Ok(KvLoadReport {
                    loaded: false,
                    reason: Some(reason),
                    tokens_covered: 0,
                }),
            };
        }

        if payload.is_empty()
            || hdr.meta.kv_token_count == 0
            || hdr.meta.kv_token_count > u64::from(self.ctx_size)
        {
            return Err(ExecError::KvCorrupt(
                "invalid KV size or token count".into(),
            ));
        }
        // SAFETY: payload was produced by copy_state_data from a compatible context
        // (validated by the meta checks above). set_state_data restores KV cache state.
        let read = state
            .ctx_cell
            .with_dependent_mut(|_, ctx| unsafe { ctx.set_state_data(payload) });
        if read != payload.len() {
            *guard = None;
            self.stop();
            return Err(ExecError::KvCorrupt("incomplete native restore".into()));
        }
        let pos_max = state
            .ctx_cell
            .with_dependent(|_, ctx| ctx.kv_cache_seq_pos_max(0));
        let tokens_covered = (pos_max + 1).max(0) as usize;
        if tokens_covered as u64 != hdr.meta.kv_token_count {
            *guard = None;
            self.stop();
            return Err(ExecError::KvCorrupt(
                "restored KV token count mismatch".into(),
            ));
        }
        Ok(KvLoadReport {
            loaded: true,
            reason: None,
            tokens_covered,
        })
    }

    fn build_kv_meta(&self, bundle: &Arc<ModelBundle>) -> Result<KvMeta, ExecError> {
        // Digests are pre-computed in ModelMeta at model load time (see loader.rs)
        Ok(KvMeta {
            model_uuid: bundle.meta.model_uuid.clone(),
            n_ctx: self.ctx_size,
            n_layer: bundle.meta.n_layer,
            tokenizer_digest: bundle.meta.tokenizer_digest,
            template_fingerprint: self.execution,
            created_at_us: Utc::now().timestamp_micros(),
            kv_token_count: 0,
            transcript_sha256: [0u8; 32],
        })
    }
}

const SAMPLED_DIGEST_BYTES: usize = 32;

fn sampled_digest(meta: &KvMeta, tokens: &[LlamaToken]) -> [u8; SAMPLED_DIGEST_BYTES] {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(b"gen2/kv/sampled/v1");
    hash.update(meta.transcript_sha256);
    for token in tokens {
        hash.update(token.0.to_le_bytes());
    }
    hash.finalize().into()
}

fn split_native_state(payload: &[u8]) -> Option<(&[u8], &[u8; SAMPLED_DIGEST_BYTES])> {
    let (state, sampled) = payload.split_last_chunk::<SAMPLED_DIGEST_BYTES>()?;
    (!state.is_empty()).then_some((state, sampled))
}

// Hash the complete wire record, including tool-call IDs. At the end
// of generation the reply lives in the caller's history, and reaches
// Session.messages only when the next warm append arrives.
fn transcript_sha256(
    messages: &[Message],
    reply: Option<&Message>,
    scope: [u8; 32],
    prefilled: &[LlamaToken],
) -> Result<[u8; 32], ExecError> {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(b"gen2/kv/prefix/v1");
    hash.update(scope);
    hash.update((prefilled.len() as u64).to_le_bytes());
    for token in prefilled {
        hash.update(token.0.to_le_bytes());
    }
    for message in messages.iter().chain(reply) {
        let body = serde_json::to_vec(message).map_err(|e| ExecError::Other(e.into()))?;
        hash.update((body.len() as u64).to_le_bytes());
        hash.update(body);
    }
    Ok(hash.finalize().into())
}

impl Session {
    fn sampler_from_settings(
        settings: &Settings,
        bundle: &ModelBundle,
        output_mode: crate::generation::OutputMode,
    ) -> LlamaSampler {
        Self::native_sampler(
            settings,
            Self::sampler_modifiers(settings, bundle, output_mode),
        )
    }

    fn sampler_modifiers(
        settings: &Settings,
        bundle: &ModelBundle,
        output_mode: crate::generation::OutputMode,
    ) -> Vec<LlamaSampler> {
        Self::modifiers_with_bias(
            settings,
            bundle,
            Self::architecture_logit_bias(bundle, output_mode),
        )
    }

    fn modifiers_with_bias(
        settings: &Settings,
        bundle: &ModelBundle,
        bias: Option<LlamaSampler>,
    ) -> Vec<LlamaSampler> {
        // Order: penalties → arch_bias → top_k → min_p → top_p → temp → dist
        let mut chain = Vec::new();

        if let Some(penalties) = Self::penalties_sampler(settings, bundle) {
            tracing::debug!("Sampling penalties: {:?}", penalties);
            chain.push(penalties);
        }
        if let Some(bias) = bias {
            chain.push(bias);
        }

        chain
    }

    fn native_sampler(settings: &Settings, mut chain: Vec<LlamaSampler>) -> LlamaSampler {
        // Temperature zero means "take the most likely token", and the
        // truncation samplers below cannot change which token that is: they
        // discard tails, and the maximum is never in a tail. Running them
        // anyway sorts a vocabulary — 151k entries for Qwen3 — once per token,
        // for a result that is decided before they start. Penalties and the
        // architecture bias stay, because those rewrite logits and so can move
        // the maximum.
        if settings.sampling.temperature == Some(0.0) {
            chain.push(LlamaSampler::greedy());
            return LlamaSampler::chain_simple(chain);
        }

        if let Some(k) = settings.sampling.top_k {
            tracing::debug!("Sampling top_k: {}", k);
            chain.push(LlamaSampler::top_k(k));
        }
        // min_p: default 0.05 when neither min_p nor top_p is explicitly set
        let min_p = settings.sampling.min_p.or_else(|| {
            if settings.sampling.top_p.is_none() {
                Some(0.05)
            } else {
                None
            }
        });
        if let Some(mp) = min_p {
            tracing::debug!("Sampling min_p: {}", mp);
            chain.push(LlamaSampler::min_p(mp, 1));
        }
        if let Some(tp) = settings.sampling.top_p {
            tracing::debug!("Sampling top_p: {}", tp);
            chain.push(LlamaSampler::top_p(tp, 0));
        }
        if let Some(t) = settings.sampling.temperature {
            tracing::debug!("Sampling temperature: {}", t);
            chain.push(LlamaSampler::temp(t));
        }

        let seed = settings
            .sampling
            .seed
            .unwrap_or_else(|| rand::rng().random());
        chain.push(LlamaSampler::dist(seed));

        LlamaSampler::chain_simple(chain)
    }

    /// Per-architecture logit bias to harden sampling against quantization
    /// pathologies. Currently:
    ///
    /// - **Gemma 1 / 2 / 3**: suppress `<start_of_turn>`. Llama.cpp marks
    ///   both `<start_of_turn>` and `<end_of_turn>` as EOG in the gemma
    ///   vocab; under aggressive quants (IQ2_M, Q2_K) the model occasionally
    ///   picks `<start_of_turn>` mid-reply, producing a sentence cut at a
    ///   random position. Suppressing it lets the model continue until it
    ///   either picks `<end_of_turn>` or a continuation token.
    ///
    /// - **Gemma 4**: no-op. Gemma 4 collapses both turn markers into a
    ///   single `<turn|>` token (id 106) which IS the model's legitimate
    ///   EOS. Suppressing it would break end-of-turn entirely. If your
    ///   Gemma 4 replies are getting cut mid-sentence, that's quantization
    ///   noise causing premature EOS sampling — the fix is a higher-
    ///   precision quant (Q4_K_M minimum), not a sampler change. The scan
    ///   below returns None for Gemma 4 because the vocab has no
    ///   `<start_of_turn>` token to suppress.
    fn architecture_logit_bias(
        bundle: &ModelBundle,
        output_mode: crate::generation::OutputMode,
    ) -> Option<LlamaSampler> {
        use llama_cpp_2::token::LlamaToken;
        use llama_cpp_2::token::logit_bias::LlamaLogitBias;
        let arch = bundle.meta.architecture.as_deref()?;
        if arch == "lfm3" && output_mode == crate::generation::OutputMode::Text {
            let bias: Vec<_> = ["<|audio_start|>", "<|mixed_start|>"]
                .into_iter()
                .filter_map(|piece| {
                    let tokens = bundle.model.str_to_token(piece, AddBos::Never).ok()?;
                    match tokens.as_slice() {
                        [token] => Some(LlamaLogitBias::new(*token, f32::NEG_INFINITY)),
                        _ => None,
                    }
                })
                .collect();
            return (!bias.is_empty())
                .then(|| LlamaSampler::logit_bias(bundle.model.n_vocab(), &bias));
        }
        let family = crate::zoo::ModelFamily::detect(Some(arch), None);
        if !matches!(
            family,
            crate::zoo::ModelFamily::Gemma2
                | crate::zoo::ModelFamily::Gemma3
                | crate::zoo::ModelFamily::Gemma4,
        ) {
            return None;
        }
        // The literal string `<start_of_turn>` doesn't tokenize to a single
        // id via `str_to_token` (the Gemma SentencePiece tokenizer treats
        // it as plain text and breaks it into 7 pieces). Instead, scan the
        // start of the vocab — Gemma reserves `<start_of_turn>` /
        // `<end_of_turn>` as control tokens in the first ~256 ids — and
        // match by piece text directly.
        let n_vocab = bundle.model.n_vocab();
        let scan_end = 256.min(n_vocab);
        let mut found: Option<i32> = None;
        for id in 0..scan_end {
            let bytes = bundle
                .model
                .token_to_piece_bytes(LlamaToken(id), 32, true, None)
                .unwrap_or_default();
            if bytes.as_slice() == b"<start_of_turn>" {
                found = Some(id);
                break;
            }
        }
        let Some(tok_id) = found else {
            tracing::warn!(
                target: "pio::gen2::llama::sampler",
                arch = %arch,
                "could not locate <start_of_turn> in vocab[0..{scan_end}]; skipping gemma logit bias"
            );
            return None;
        };
        let biases = vec![LlamaLogitBias::new(LlamaToken(tok_id), f32::NEG_INFINITY)];
        tracing::info!(
            target: "pio::gen2::llama::sampler",
            arch = %arch,
            token_id = tok_id,
            "gemma logit bias: suppressing <start_of_turn>"
        );
        Some(LlamaSampler::logit_bias(n_vocab, &biases))
    }

    fn penalties_sampler(settings: &Settings, bundle: &ModelBundle) -> Option<LlamaSampler> {
        let sampling = &settings.sampling;
        // `-1` has always meant "the whole context" to callers, and the
        // settings validator still accepts it. llama.cpp stopped reading it
        // that way (negative values now clamp to 0, which disables the
        // penalty), so the translation happens here instead of silently
        // flipping the setting off.
        let penalty_last_n = match sampling.penalty_last_n.unwrap_or(0) {
            -1 => i32::try_from(bundle.meta.n_ctx).unwrap_or(i32::MAX),
            n => n,
        };
        let penalty_repeat = sampling.penalty_repeat.unwrap_or(1.0);
        let penalty_freq = sampling.penalty_freq.unwrap_or(0.0);
        let penalty_present = sampling.penalty_present.unwrap_or(0.0);

        // Match llama_sampler_penalties::is_disabled, including family
        // defaults that set a penalty but leave the history window at zero.
        if penalty_last_n == 0
            || (penalty_repeat == 1.0 && penalty_freq == 0.0 && penalty_present == 0.0)
        {
            None
        } else {
            Some(LlamaSampler::penalties(
                bundle.model.n_vocab(),
                penalty_last_n,
                penalty_repeat,
                penalty_freq,
                penalty_present,
            ))
        }
    }
}

impl Session {
    /// Verify the transcript and the original prefill before restoring KV.
    /// Keep sampled positions only if the new rendering reproduces the saved IDs.
    #[allow(clippy::too_many_arguments, clippy::arc_with_non_send_sync)]
    fn try_restore(
        enabled_tool_names: &Option<std::collections::HashSet<String>>,
        enable_thinking: bool,
        id: SessionId,
        bundle: &Arc<ModelBundle>,
        backend: &Arc<LlamaBackend>,
        hooks: &Arc<HookBus>,
        settings: &Settings,
        chat_template: &ChatTemplate,
        tools: &Option<PromptTools>,
        messages: &[Message],
        spec: Option<&KvLoadSpec>,
        snapshot: Option<(&[u8], [u8; 32])>,
        execution: [u8; 32],
        ctx_size: u32,
        ctx_limit: usize,
        cancel: &AtomicBool,
    ) -> Result<Option<Self>, ExecError> {
        let strict = matches!(spec, Some(KvLoadSpec::Strict(_)));
        macro_rules! miss {
            ($reason:expr) => {{
                let reason: String = $reason;
                if strict {
                    return Err(ExecError::KvIncompatible(reason));
                }
                tracing::info!(target: "pio::gen2::kv::keepwarm", %reason, "restore miss — cold path");
                return Ok(None);
            }};
        }

        let disk;
        let (blob, scope) = if let Some(candidate) = snapshot {
            candidate
        } else if let Some(KvLoadSpec::Strict(path) | KvLoadSpec::Lenient(path)) = spec {
            disk = match read_from_path(path) {
                Ok(b) => b,
                Err(e) => miss!(format!("kv blob unreadable: {e}")),
            };
            (&disk[..], [0; 32])
        } else {
            return Ok(None);
        };
        let (hdr, payload) = match parse_blob(blob) {
            Ok(v) => v,
            Err(e) => miss!(format!("kv blob corrupt: {e}")),
        };
        let Some((payload, sampled)) = split_native_state(payload) else {
            miss!("missing native state or token digest".into());
        };
        let cur = &bundle.meta;
        if hdr.meta.model_uuid != cur.model_uuid
            || hdr.meta.n_ctx != ctx_size
            || hdr.meta.n_layer != cur.n_layer
            || hdr.meta.tokenizer_digest != cur.tokenizer_digest
            || hdr.meta.template_fingerprint != execution
        {
            miss!("model identity mismatch".to_string());
        }
        if payload.is_empty() || hdr.meta.kv_token_count == 0 {
            miss!("pre-keepwarm blob (no token count)".to_string());
        }
        if messages.len() < 2 {
            miss!("transcript too short for resume".to_string());
        }
        let Ok(restored_n) = usize::try_from(hdr.meta.kv_token_count) else {
            miss!("KV token count out of range".into());
        };
        if restored_n > ctx_size as usize || messages.last().unwrap().role == "assistant" {
            miss!("invalid KV position or missing user addition".into());
        }
        let saved = &messages[..messages.len() - 1];
        let before_reply = if saved.last().unwrap().role == "assistant" {
            &saved[..saved.len() - 1]
        } else {
            saved
        };
        if before_reply.is_empty() {
            miss!("no previous prompt".into());
        }
        let render = |history: &[Message]| {
            let text = chat_template
                .apply(history.to_vec(), tools.clone(), Some(enable_thinking))
                .map_err(ExecError::Other)?;
            tokenize_chat_prompt(&bundle.model, &text)
        };
        let previous = render(before_reply)?;
        if previous.is_empty()
            || previous.len() > restored_n
            || (transcript_sha256(saved, None, scope, &previous)? != hdr.meta.transcript_sha256
                && (snapshot.is_some()
                    || before_reply.len() == saved.len()
                    || transcript_sha256(before_reply, None, scope, &previous)?
                        != hdr.meta.transcript_sha256))
        {
            miss!("transcript or token prefix divergence".into());
        }
        ExecError::check_cancelled(cancel)?;
        let full = render(messages)?;
        if full.len() > ctx_limit {
            miss!("rendered conversation exceeds the context budget".into());
        }

        let (mut ctx_cell, batch_size) =
            SessionCtxCell::allocate(bundle.clone(), backend, settings, ctx_size, None)?;

        // SAFETY: payload came from copy_state_data on a context validated
        // compatible by the identity checks above.
        ExecError::check_cancelled(cancel)?;
        let read = super::timed(NativePhase::Restore, || {
            ctx_cell.with_dependent_mut(|_, ctx| unsafe { ctx.set_state_data(payload) })
        });
        ExecError::check_cancelled(cancel)?;
        let pos_max = ctx_cell.with_dependent(|_, ctx| ctx.kv_cache_seq_pos_max(0));
        if read != payload.len() || (pos_max.saturating_add(1).max(0) as usize) != restored_n {
            miss!(format!(
                "restored KV covers {} tokens, header claims {restored_n}",
                (pos_max + 1).max(0)
            ));
        }

        let mut state = DecodeState::ready(ctx_cell, restored_n as i32, -1, 0);
        if full.starts_with(&previous)
            && let Some(tail) = full.get(previous.len()..restored_n)
            && sampled_digest(&hdr.meta, tail) == *sampled
        {
            state.generated.extend_from_slice(tail);
        }
        let prompt = TextPrompt {
            tools: tools.clone(),
            prefilled: Mutex::new(Arc::new(previous)),
        };
        let suffix = prompt.retain_prefix(&mut state, full);
        let retained = state.cur_pos as usize;
        if retained == 0 {
            miss!("cannot retain a verified token prefix".into());
        }
        state.queue_text(id, hooks, suffix, batch_size);
        tracing::info!(
            target: "pio::gen2::kv::keepwarm",
            restored_tokens = retained,
            "session restored from saved KV"
        );

        Ok(Some(Self {
            #[cfg(feature = "resource-audit")]
            _owner: crate::advanced::ownership::Owner::new("llama_sessions"),
            id,
            bundle: bundle.clone(),
            hooks: hooks.clone(),
            settings: settings.clone(),
            chat_template: chat_template.clone(),
            paused: Arc::new(AtomicBool::new(false)),
            stopped: Arc::new(AtomicBool::new(false)),
            state: Arc::new(Mutex::new(Some(state))),
            messages: RwLock::new(messages.to_vec()),
            execution,
            reuse: Mutex::new(KvReuse::ExactRestore(retained)),
            initial_messages_dropped: 0,
            ctx_size,
            enabled_tool_names: enabled_tool_names.clone(),
            text_prompt: Some(prompt),
            enable_thinking,
            strict_request: None,
            request_context: None,
            prepared_sampling: Mutex::new(None),
        }))
    }

    #[allow(clippy::too_many_arguments, clippy::arc_with_non_send_sync)]
    pub(crate) fn new(
        id: SessionId,
        bundle: Arc<ModelBundle>,
        backend: Arc<LlamaBackend>,
        hooks: Arc<HookBus>,
        settings: Settings,
        messages: Vec<Message>,
        persona: Option<&crate::types::Persona>,
        cache: Option<KvLoadSpec>,
        tools: Option<(Vec<crate::types::message::ToolSpec>, String)>,
        thinking: crate::generation::ThinkingMode,
        strict_request: Option<GenSpec>,
        budget: crate::kv::ContextBudget,
        snapshot: Option<(&[u8], [u8; 32])>,
        spare: Option<SpareContext>,
        cancel: &AtomicBool,
    ) -> Result<Self, ExecError> {
        let has_media = media_parts(&messages).next().is_some();
        let has_microphone =
            media_parts(&messages).any(|part| matches!(part, MessageChunk::Microphone));
        if has_microphone && !bundle.capabilities.contains(Capabilities::MICROPHONE) {
            return Err(ExecError::FeatureUnsupported("microphone input"));
        }
        if let Some(request) = &strict_request {
            if !request.require_full_context || !request.max_tokens.is_some_and(|n| n > 0) {
                return Err(ExecError::InvalidArg(
                    "strict request needs a positive output budget",
                ));
            }
            if cache.is_some()
                || has_media
                || !matches!(
                    request.speculative,
                    Some(crate::backend::common::speculative::SpeculativeMode::Off)
                )
            {
                return Err(ExecError::FeatureUnsupported(
                    "strict request cache/media/speculation",
                ));
            }
            #[cfg(feature = "llama-dflash2")]
            if bundle.draft.is_some() {
                return Err(ExecError::FeatureUnsupported("strict drafted request"));
            }
        }
        let enabled_tool_names: Option<std::collections::HashSet<String>> = tools
            .as_ref()
            .map(|(ts, _)| ts.iter().map(|t| t.function.name.clone()).collect());
        // The chat template's `enable_thinking`. An explicit policy wins;
        // `Auto` is the family's default — see
        // `ModelFamily::default_enable_thinking`, the single owner of that
        // flag: Gemma 4 IT gates its thinking block on it and, without it,
        // emits `<turn|>` inside markdown bold instead of finishing answers,
        // so the family mirrors llama-cli's `--jinja` default of `true`.
        let enable_thinking = match thinking {
            crate::generation::ThinkingMode::On => true,
            crate::generation::ThinkingMode::Off => false,
            crate::generation::ThinkingMode::Auto => {
                crate::zoo::ModelFamily::detect(bundle.meta.architecture.as_deref(), None)
                    .default_enable_thinking()
            }
        };
        let mut messages = messages;

        let include_meta = crate::session_rt::prompt::include_meta(settings.prompt.include_meta);
        let meta_prompt = if include_meta {
            crate::session_rt::prompt::build_meta_prompt()
        } else {
            String::new()
        };
        let system_prompt = settings.prompt.system_prompt.as_deref();

        let merged_prompt = merge_prompts(&meta_prompt, system_prompt, persona);

        if strict_request.is_none() {
            tracing::debug!(message_count = messages.len(), "preparing session prompt");
        }

        // Build chat template FIRST so the system-injection logic below
        // can probe whether the template accepts a `system` role at
        // message[0]. Gemma 2's template raises an exception if it
        // sees one — surfaced by the 20-turn zoo matrix on gemma-2-2b
        // as `syntax error: System role not supported`. The probe lets
        // us route around that by folding system into the first user
        // message instead.
        let chat_template = bundle
            .chat_template
            .get_or_try_init(|| -> Result<ChatTemplate, ExecError> {
                let mut bos_decoder = encoding_rs::UTF_8.new_decoder();
                let mut eos_decoder = encoding_rs::UTF_8.new_decoder();
                Ok(ChatTemplate::new(
                    bundle
                        .model
                        .chat_template(None)
                        .map_err(|e| ExecError::Other(e.into()))?
                        .to_string()
                        .map_err(|e| ExecError::Other(e.into()))?,
                    Some(TokenizerConfigToken::String(
                        bundle
                            .model
                            .token_to_piece(bundle.model.token_bos(), &mut bos_decoder, true, None)
                            .map_err(|e| ExecError::Other(e.into()))?,
                    )),
                    Some(TokenizerConfigToken::String(
                        bundle
                            .model
                            .token_to_piece(bundle.model.token_eos(), &mut eos_decoder, true, None)
                            .map_err(|e| ExecError::Other(e.into()))?,
                    )),
                ))
            })?
            .clone();

        let has_system = messages.iter().any(|m| m.role == "system");
        if !has_system && !merged_prompt.trim().is_empty() {
            if chat_template.supports_system_role() {
                messages.insert(
                    0,
                    Message {
                        role: "system".into(),
                        body: MessageBody::Content {
                            content: MessageContent::SingleText(merged_prompt),
                        },
                        name: None,
                        tool_call_id: None,
                    },
                );
            } else if let Some(first_user_idx) = messages.iter().position(|m| m.role == "user")
                && let MessageBody::Content {
                    content: MessageContent::SingleText(text),
                } = &mut messages[first_user_idx].body
            {
                *text = format!("{}\n\n{}", merged_prompt, text);
                // For non-SingleText content (multimodal etc.) we leave
                // the message alone — folding into a chunked content is
                // an open question per modality and gets handled in the
                // template anyway via the user-role path.
            }
            // else: no user message to fold into, no system support;
            // skip injection entirely. The model will just get whatever
            // messages it was passed.
        }

        let ctx_size = context_size(&bundle, &settings);
        let max_tokens = match budget {
            crate::kv::ContextBudget::Fixed(limit) => limit.or(settings.stopping.max_tokens),
            crate::kv::ContextBudget::Demand(limit) => Some(limit),
        };
        let reserve = crate::session_rt::prompt::generation_reserve(ctx_size as usize, max_tokens);
        let ctx_limit = (ctx_size as usize).saturating_sub(reserve);

        let execution = {
            use sha2::{Digest, Sha256};
            static PROCESS_SCOPE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
            let native = option_env!("GEN2_LLAMA_REVISION")
                .unwrap_or_else(|| PROCESS_SCOPE.get_or_init(|| uuid::Uuid::new_v4().to_string()));
            let identity = serde_json::to_vec(&(
                settings.system.llama_identity(native),
                bundle.meta.template_fingerprint,
                ctx_size,
                &settings.system.kv_cache_type,
                settings.system.flash_attn,
                &tools,
                thinking,
                enable_thinking,
            ))
            .map_err(|e| ExecError::Other(e.into()))?;
            Sha256::digest(identity).into()
        };
        let mut reuse = KvReuse::Cold;
        let eligible = strict_request.is_none()
            && !has_media
            && !settings.system.has_draft()
            && (tools.is_none() || matches!(cache, Some(KvLoadSpec::Strict(_))));
        if !eligible {
            reuse = KvReuse::Miss(KvMiss::Unsupported);
            if matches!(cache, Some(KvLoadSpec::Strict(_))) {
                return Err(ExecError::FeatureUnsupported("persistent KV restore"));
            }
        } else if cache.is_some() || snapshot.is_some() {
            match Self::try_restore(
                &enabled_tool_names,
                enable_thinking,
                id,
                &bundle,
                &backend,
                &hooks,
                &settings,
                &chat_template,
                &tools,
                &messages,
                cache.as_ref(),
                snapshot,
                execution,
                ctx_size,
                ctx_limit,
                cancel,
            ) {
                Ok(Some(session)) => return Ok(session),
                Err(ExecError::Cancelled) => return Err(ExecError::Cancelled),
                Err(e) if matches!(cache, Some(KvLoadSpec::Strict(_))) => return Err(e),
                _ => reuse = KvReuse::Miss(KvMiss::Incompatible),
            }
        }

        let template_messages = if bundle.mtmd_ctx.is_some() && has_media {
            with_media_markers(
                &messages,
                bundle
                    .mtmd_marker
                    .as_deref()
                    .unwrap_or(mtmd_default_marker()),
            )
        } else {
            messages.clone()
        };
        let prompt = chat_template
            .apply(template_messages, tools.clone(), Some(enable_thinking))
            .map_err(ExecError::Other)?;
        if strict_request.is_none() {
            tracing::info!(target:"pio::gen2::llama::prompt", len=prompt.len(), enable_thinking, "rendered chat prompt");
        }
        let mut tokens_list = bundle.prompt_tokens(&prompt)?;
        ExecError::check_cancelled(cancel)?;
        if strict_request.is_none() {
            tracing::info!(target:"pio::gen2::llama::prompt", n_tokens=tokens_list.len(), "tokenized chat prompt");
        }

        let original_message_count = messages.len();
        if implicit_truncation(env!("CARGO_PKG_VERSION_MAJOR"))
            && strict_request.is_none()
            && !has_microphone
            && (has_media || (tokens_list.len() > ctx_limit && messages.len() > 2))
        {
            let tokenizer = Arc::new(super::tokenizer_adapter::LlamaSessionTokenizer {
                bundle: bundle.clone(),
                chat_template: chat_template.clone(),
                tools: tools.clone(),
                enable_thinking,
            }) as Arc<dyn crate::backend::traits::SessionTokenizer>;
            let outcome =
                crate::session_rt::ColdStart::apply_with_limit(tokenizer, ctx_limit, messages)?;
            messages = outcome.messages;
            // Only re-tokenize if truncation actually dropped something; otherwise
            // `tokens_list` from the initial tokenization above is still valid.
            if outcome.dropped > 0 {
                let final_prompt = chat_template
                    .apply(messages.clone(), tools.clone(), Some(enable_thinking))
                    .map_err(ExecError::Other)?;
                tokens_list = bundle.prompt_tokens(&final_prompt)?;
            }
        }
        if !has_media && strict_request.is_none() {
            check_rendered_context(tokens_list.len(), ctx_limit)?;
        }
        ExecError::check_cancelled(cancel)?;
        // A template rendering zero tokens would skip prefill and leave the
        // previous native logits row untouched. Never hand it a spare.
        let spare = spare.filter(|_| !tokens_list.is_empty());
        let ctx_size = match budget {
            crate::kv::ContextBudget::Demand(output)
                if eligible && cache.is_none() && snapshot.is_none() && spare.is_none() =>
            {
                // Use a bounded set of allocation sizes across changing prompts.
                // Rounding up preserves every requested token under the ceiling.
                tokens_list
                    .len()
                    .checked_add(output)
                    .and_then(|n| n.max(512).checked_next_power_of_two())
                    .and_then(|n| u32::try_from(n).ok())
                    .map_or(ctx_size, |n| n.min(ctx_size))
            }
            _ => ctx_size,
        };
        let (ctx_cell, batch_size) =
            SessionCtxCell::allocate(bundle.clone(), &backend, &settings, ctx_size, spare)?;

        // Query the actual single-sequence allocation before ANY prefill. The
        // same frozen rendered token vector below is checked and then consumed.
        let actual_context = ctx_cell.with_dependent(|_, ctx| ctx.n_ctx());
        let request_context = strict_request
            .as_ref()
            .map(|request| {
                exact_request_context(
                    tokens_list.len(),
                    request.max_tokens.unwrap(),
                    actual_context,
                )
            })
            .transpose()?;
        ExecError::check_cancelled(cancel)?;
        let prepared_sampling = strict_request
            .as_ref()
            .map(|request| {
                Self::build_sampler_and_grammar(
                    &settings.with_gen_spec_overrides(request),
                    request,
                    &bundle,
                    cancel,
                )
            })
            .transpose()?;

        ExecError::check_cancelled(cancel)?;
        if has_media {
            let mtmd_ctx = bundle
                .mtmd_ctx
                .as_ref()
                .ok_or(ExecError::FeatureUnsupported("media input"))?;
            let marker = bundle
                .mtmd_marker
                .as_deref()
                .unwrap_or(mtmd_default_marker());
            let prompt = super::media::tokenize(mtmd_ctx, prompt, marker, &messages, true)?;
            let mut state = DecodeState::ready(ctx_cell, 0, -1, llama_cpp_2::ggml_time_us() as u64);
            let prompt_tokens = state.prefill_media(prompt, batch_size)?;
            if state.microphone.is_none() {
                hooks.emit(HookEvent::SessionPrefillStart {
                    session_id: id,
                    prompt_tokens,
                });
                hooks.emit(HookEvent::SessionPrefillOk {
                    session_id: id,
                    prompt_tokens,
                });
            }

            return Ok(Self {
                #[cfg(feature = "resource-audit")]
                _owner: crate::advanced::ownership::Owner::new("llama_sessions"),
                id,
                bundle,
                hooks,
                settings,
                chat_template,
                paused: Arc::new(AtomicBool::new(false)),
                stopped: Arc::new(AtomicBool::new(false)),
                state: Arc::new(Mutex::new(Some(state))),
                messages: RwLock::new(messages),
                initial_messages_dropped: 0, // MTMD path has no truncation
                ctx_size,
                enabled_tool_names,
                text_prompt: None,
                enable_thinking,
                strict_request: None,
                request_context: None,
                execution,
                reuse: Mutex::new(KvReuse::Miss(KvMiss::Unsupported)),
                prepared_sampling: Mutex::new(None),
            });
        }

        let mut state = DecodeState::ready(ctx_cell, 0, -1, 0);
        let text_prompt = Some(TextPrompt {
            tools,
            prefilled: Mutex::new(tokens_list.clone()),
        });
        state.queue_text(id, &hooks, tokens_list, batch_size);

        Ok(Self {
            #[cfg(feature = "resource-audit")]
            _owner: crate::advanced::ownership::Owner::new("llama_sessions"),
            id,
            bundle,
            hooks,
            settings,
            chat_template,
            paused: Arc::new(AtomicBool::new(false)),
            stopped: Arc::new(AtomicBool::new(false)),
            state: Arc::new(Mutex::new(Some(state))),
            initial_messages_dropped: original_message_count.saturating_sub(messages.len()),
            messages: RwLock::new(messages),
            ctx_size,
            enabled_tool_names,
            text_prompt,
            enable_thinking,
            strict_request,
            request_context,
            execution,
            reuse: Mutex::new(reuse),
            prepared_sampling: Mutex::new(prepared_sampling),
        })
    }
}

impl Session {
    fn build_media_events(&self) -> std::collections::VecDeque<TokenEvent> {
        use crate::generation::MediaBoundary;
        use crate::types::message::{MessageBody, MessageChunk, MessageContent};
        let mut out = std::collections::VecDeque::new();
        let mut idx = 0usize;
        let msgs = self.messages.read();

        for m in msgs.iter() {
            if let MessageBody::Content { content } = &m.body
                && let MessageContent::MultipleChunks(chunks) = content
            {
                for ch in chunks {
                    if matches!(ch, MessageChunk::ImageUrl { .. }) {
                        out.push_back(TokenEvent::MediaBoundary(MediaBoundary::BeginImage { idx }));
                        out.push_back(TokenEvent::MediaBoundary(MediaBoundary::EndImage { idx }));
                        idx += 1;
                    }
                }
            }
        }
        out
    }
}

impl Session {
    fn append_lfm3_omni(&self, new_messages: Vec<Message>) -> Result<usize, ExecError> {
        let Some(mtmd) = self.bundle.mtmd_ctx.as_ref() else {
            return Err(ExecError::FeatureUnsupported("LFM3-Omni projector"));
        };
        if let Some(media) = crate::session_rt::media_util::unsupported_media(&new_messages, || {
            self.bundle.capabilities
        }) {
            return Err(ExecError::FeatureUnsupported(media));
        }

        let delta: Vec<_> = new_messages
            .iter()
            .filter(|m| m.role != "assistant")
            .cloned()
            .collect();
        if delta.is_empty() {
            self.messages.write().extend(new_messages);
            return Ok(0);
        }
        let marker = self
            .bundle
            .mtmd_marker
            .as_deref()
            .unwrap_or(mtmd_default_marker());
        let prompt = self
            .chat_template
            .apply(
                with_media_markers(&delta, marker),
                None,
                Some(self.enable_thinking),
            )
            .map_err(ExecError::Other)?;
        // Both Gen2's text decoder and the LFM3 codec stop before decoding the
        // sampled end-of-turn token. Close that assistant turn and strip the
        // explicit BOS that the template puts at the start of a fresh chat.
        let continuation = format!(
            "<|im_end|>\n{}",
            prompt.strip_prefix("<|startoftext|>").unwrap_or(&prompt)
        );
        let prompt = super::media::tokenize(mtmd, continuation, marker, &delta, false)?;
        let mut guard = self.state.lock();
        let st = guard
            .as_mut()
            .ok_or(ExecError::InvalidArg("session already consumed"))?;
        let batch_size = self
            .settings
            .system
            .batch_size
            .unwrap_or(DEFAULT_BATCH_SIZE);
        st.prefill_start_us = llama_cpp_2::ggml_time_us() as u64;
        let prompt_tokens = match st.prefill_media(prompt, batch_size) {
            Ok(positions) => positions,
            Err(err) => {
                *guard = None;
                self.stopped.store(true, Ordering::Release);
                return Err(err);
            }
        };
        if st.microphone.is_none() {
            self.hooks.emit(HookEvent::SessionPrefillStart {
                session_id: self.id,
                prompt_tokens,
            });
            self.hooks.emit(HookEvent::SessionPrefillOk {
                session_id: self.id,
                prompt_tokens,
            });
        }
        self.messages.write().extend(new_messages);

        Ok(0)
    }

    /// Return the number of old messages dropped during context compaction.
    /// A template may change earlier tokens when a new user message arrives.
    pub fn append_messages(&self, new_messages: Vec<Message>) -> Result<usize, ExecError> {
        self.append_messages_cancellable(new_messages, &self.stopped)
    }

    fn restore_committed(&self, state: &mut DecodeState) {
        if let Some(prompt) = &self.text_prompt
            && let Some(staged) = state.staged.take()
        {
            let mut original = prompt.prefilled.lock().as_ref().clone();
            original.extend_from_slice(&state.generated);
            let kept = state.retain_kv(staged.retained.min(original.len().saturating_sub(1)));
            if kept > 0 {
                *self.reuse.lock() = KvReuse::WarmAppend(kept);
            }
            state.queue_text(
                self.id,
                &self.hooks,
                original.split_off(kept),
                self.settings
                    .system
                    .batch_size
                    .unwrap_or(DEFAULT_BATCH_SIZE),
            );
        }
    }

    fn queue_append(
        &self,
        new_messages: Vec<Message>,
        cancel: &AtomicBool,
        max_tokens: Option<usize>,
    ) -> Result<usize, ExecError> {
        self.require_ready()?;
        ExecError::check_cancelled(cancel)?;
        *self.reuse.lock() = KvReuse::Miss(KvMiss::Unsupported);
        if self.strict_request.is_some() {
            return Err(ExecError::FeatureUnsupported("strict session append"));
        }
        if new_messages.is_empty() {
            if let Some(state) = self.state.lock().as_mut() {
                self.restore_committed(state);
            }
            return Ok(0);
        }

        if self
            .bundle
            .capabilities
            .contains(crate::engine::Capabilities::VIDEO)
        {
            return self.append_lfm3_omni(new_messages);
        }

        {
            let mut msgs = self.messages.write();
            msgs.extend(new_messages.clone());
        }

        let tpl = &self.chat_template;

        let all_messages = self.messages.read().clone();
        let tools = self
            .text_prompt
            .as_ref()
            .and_then(|prompt| prompt.tools.clone());
        let full_prompt = tpl
            .apply(all_messages, tools.clone(), Some(self.enable_thinking))
            .map_err(ExecError::Other)?;
        let full_tokens = tokenize_chat_prompt(&self.bundle.model, &full_prompt)?;

        let ctx_size = context_size(&self.bundle, &self.settings) as usize;
        let gen_reserve = crate::session_rt::prompt::generation_reserve(
            ctx_size,
            max_tokens.or(self.settings.stopping.max_tokens),
        );
        let ctx_limit = ctx_size.saturating_sub(gen_reserve);

        let mut guard = self.state.lock();
        let st = guard
            .as_mut()
            .ok_or(ExecError::InvalidArg("session already consumed"))?;

        if full_tokens.len() > ctx_limit {
            if !implicit_truncation(env!("CARGO_PKG_VERSION_MAJOR")) {
                check_rendered_context(full_tokens.len(), ctx_limit)?;
            }
            tracing::warn!(
                "context overflow: {} tokens > {} limit, compacting or truncating conversation",
                full_tokens.len(),
                ctx_limit
            );

            *self.reuse.lock() = KvReuse::Miss(KvMiss::Truncated);
            // Clear KV cache
            st.ctx_cell
                .with_dependent_mut(|_, ctx| ctx.clear_kv_cache());
            st.cur_pos = 0;
            st.staged = None;
            st.generated.clear();

            let mut msgs = self.messages.write();

            // Generic driver in session_rt::truncate — Phase 3 refactor.
            let tokenizer = Arc::new(super::tokenizer_adapter::LlamaSessionTokenizer {
                bundle: self.bundle.clone(),
                chat_template: tpl.clone(),
                tools: tools.clone(),
                enable_thinking: self.enable_thinking,
            }) as Arc<dyn crate::backend::traits::SessionTokenizer>;
            let outcome =
                crate::session_rt::WarmStart::apply_with_limit(tokenizer, ctx_limit, msgs.clone())?;
            let working = outcome.messages;
            let dropped = outcome.dropped;

            // Re-tokenize the final message list for prefill.
            let remaining = {
                let p = tpl
                    .apply(working.clone(), tools, Some(self.enable_thinking))
                    .map_err(ExecError::Other)?;
                tokenize_chat_prompt(&self.bundle.model, &p)?
            };

            check_rendered_context(remaining.len(), ctx_limit)?;
            *msgs = working;
            drop(msgs);
            let remaining = Arc::new(remaining);

            if let Some(prompt) = &self.text_prompt {
                *prompt.prefilled.lock() = remaining.clone();
            }
            st.queue_text(
                self.id,
                &self.hooks,
                remaining,
                self.settings
                    .system
                    .batch_size
                    .unwrap_or(DEFAULT_BATCH_SIZE),
            );
            return Ok(dropped);
        }

        if let Some(prompt) = &self.text_prompt
            && new_messages.iter().any(|m| m.role != "assistant")
        {
            let suffix = prompt.retain_prefix(st, full_tokens);
            if st.cur_pos > 0 && suffix.is_empty() {
                *self.reuse.lock() = KvReuse::PreparedMessage(st.cur_pos as usize);
            } else if st.cur_pos > 0 {
                *self.reuse.lock() = KvReuse::WarmAppend(st.cur_pos as usize);
            } else {
                *self.reuse.lock() = KvReuse::Miss(KvMiss::Incompatible);
            }
            st.queue_text(
                self.id,
                &self.hooks,
                suffix,
                self.settings
                    .system
                    .batch_size
                    .unwrap_or(DEFAULT_BATCH_SIZE),
            );
            return Ok(0);
        }

        let to_render: Vec<Message> = new_messages
            .into_iter()
            .filter(|m| m.role != "assistant")
            .collect();

        if to_render.is_empty() {
            self.restore_committed(st);
            return Ok(0);
        }

        // No tools here: the tool block is already in KV from the first
        // prefill, and a delta rendered with tools would repeat it. The
        // thinking flag is not — it shapes the generation prompt itself.
        let delta_prompt = tpl
            .apply(to_render, None, Some(self.enable_thinking))
            .map_err(ExecError::Other)?;

        // Tokenize WITHOUT the BOS token — we've already emitted BOS
        // during the initial prefill and it must not reappear mid-stream.
        let remaining = tokenize_chat_prompt(&self.bundle.model, &delta_prompt)?;

        if st.cur_pos > 0 && !remaining.is_empty() {
            *self.reuse.lock() = KvReuse::WarmAppend(st.cur_pos as usize);
        }
        st.queue_text(
            self.id,
            &self.hooks,
            remaining,
            self.settings
                .system
                .batch_size
                .unwrap_or(DEFAULT_BATCH_SIZE),
        );
        Ok(0)
    }
}

// ─── Trait impls (Phase 2) ─────────────────────────────────────────────────
//
// Forward to existing inherent methods; dispatch enum remains in charge.

use crate::backend::traits::{BackendSession, KvSnapshot as KvSnapshotTrait, TokenPullerDyn};

impl BackendSession for Session {
    fn id(&self) -> SessionId {
        self.id
    }
    fn pause(&self) {
        Session::pause(self)
    }
    fn resume(&self) {
        Session::resume(self)
    }
    fn stop(&self) {
        Session::stop(self)
    }
    fn pull(&self, spec: GenSpec) -> Result<Box<dyn TokenPullerDyn>, ExecError> {
        let p = Session::pull(self, spec)?;
        Ok(Box::new(p) as Box<dyn TokenPullerDyn>)
    }
    fn append_messages(&self, new_messages: Vec<Message>) -> Result<usize, ExecError> {
        Session::append_messages(self, new_messages)
    }
    fn append_messages_cancellable(
        &self,
        new_messages: Vec<Message>,
        cancel: &AtomicBool,
    ) -> Result<usize, ExecError> {
        self.append_turn(new_messages, cancel, false, None)
    }
    fn append_turn(
        &self,
        messages: Vec<Message>,
        cancel: &AtomicBool,
        cooperative: bool,
        max_tokens: Option<usize>,
    ) -> Result<usize, ExecError> {
        let dropped = self.queue_append(messages, cancel, max_tokens)?;
        if !cooperative {
            self.finish_prefill(cancel)?;
        }
        Ok(dropped)
    }
    fn begin_append(
        &self,
        messages: Vec<Message>,
        cancel: &AtomicBool,
    ) -> Result<usize, ExecError> {
        self.queue_append(messages, cancel, None)
    }
    fn stage_prefix(
        &self,
        messages: Vec<Message>,
        clock: &Arc<crate::planning::ControllerClock>,
    ) -> bool {
        match self.stage_resident_prefix(messages, clock) {
            Ok(()) => true,
            Err(status) => {
                if let Some(request) = clock.prompt.get() {
                    request.finish(status);
                }
                false
            }
        }
    }

    fn withdraw_prefix(&self) {
        if let Some(state) = self.state.lock().as_mut()
            && let Some(staged) = &mut state.staged
        {
            if let Some(next) = staged.extension.take()
                && next
                    .upgrade()
                    .and_then(|clock| clock.prompt.get()?.report())
                    .is_some_and(|r| r.status == crate::kv::PromptStatus::Prepared)
            {
                staged.owner = next;
            }
            state.prefill = None;
        }
    }

    fn kv_reuse(&self) -> KvReuse {
        *self.reuse.lock()
    }

    fn snapshot_size(&self) -> Option<usize> {
        self.as_kv_snapshot()?;
        if self.enabled_tool_names.is_some()
            || self.initial_messages_dropped != 0
            || media_parts(self.messages.read().iter()).next().is_some()
        {
            return None;
        }
        let guard = self.state.lock();
        let state = guard.as_ref()?;
        if state.staged.is_some() || state.microphone.is_some() || state.prefill.is_some() {
            return None;
        }
        state
            .ctx_cell
            .with_dependent(|_, ctx| ctx.get_state_size())
            .checked_add(SAMPLED_DIGEST_BYTES)
    }

    fn checkpoint(&self, reply: &Message, scope: [u8; 32]) -> Result<KvSnapshot, ExecError> {
        self.capture(KvSaveSpec::InMemory, Some(reply), scope)
    }

    fn has_pending_prefill(&self) -> bool {
        self.state
            .lock()
            .as_ref()
            .is_some_and(|state| state.prefill.is_some())
    }
    fn prefill_step(&self, cancel: &AtomicBool) -> Result<Poll<()>, ExecError> {
        self.advance_prefill(cancel, Batch::Responsive(None), false)
            .map(|(progress, _)| progress)
    }
    fn prefill_batch(
        &self,
        cancel: &AtomicBool,
        limit: Option<NonZeroUsize>,
    ) -> Result<(Poll<()>, Option<usize>), ExecError> {
        self.advance_prefill(cancel, Batch::Responsive(limit), false)
    }
    fn retained_prefill_window(&self) -> Option<(usize, usize)> {
        let retained = match self.kv_reuse() {
            KvReuse::PreparedMessage(n) => return Some((n, 0)),
            KvReuse::WarmAppend(n) => n,
            _ => return None,
        };
        let guard = self.state.lock();
        let state = guard.as_ref()?;
        let pending = state.prefill.as_ref()?;
        (pending.cursor == 0 && usize::try_from(state.cur_pos).ok()? == retained)
            .then_some((retained, pending.tokens.len()))
    }

    fn measured_prefill_window(&self) -> Option<(usize, usize)> {
        let reuse = self.kv_reuse();
        let guard = self.state.lock();
        let state = guard.as_ref()?;
        let p = state.prefill.as_ref()?;
        let position = usize::try_from(state.cur_pos).ok()?;
        let retained = match reuse {
            KvReuse::Cold => 0,
            KvReuse::WarmAppend(n) => n,
            _ => return None,
        };
        if p.aligned_batches
            || p.capture.is_some()
            || p.capacity < p.tokens.len().min(crate::planning::FIRST_TEXT_BATCH)
            || !matches!(state.ctx_cell.borrow_dependent(), DepCtx::Plain { .. })
            || (state.ctx_cell.borrow_owner().offload.on_gpu()
                && state.ctx_cell.borrow_owner().offload.backend.as_deref() != Some("MTL"))
            || retained.checked_add(p.cursor)? != position
        {
            return None;
        }
        Some((position, p.tokens.len().checked_sub(p.cursor)?))
    }

    fn prefill_scheduled(
        &self,
        cancel: &AtomicBool,
        plan: crate::planning::SchedulePlan,
    ) -> Result<(Poll<()>, Option<usize>), ExecError> {
        self.advance_prefill(cancel, Batch::scheduled(plan), plan.measuring())
    }
    fn pull_cancellable(
        &self,
        spec: GenSpec,
        cancel: Arc<AtomicBool>,
    ) -> Result<Box<dyn TokenPullerDyn>, ExecError> {
        let mut puller = self.begin_pull(spec, &cancel)?;
        puller.cancel = cancel;
        Ok(Box::new(puller))
    }
    fn is_capturing_microphone(&self) -> bool {
        Session::is_capturing_microphone(self)
    }
    fn push_microphone(&self, samples: &[f32]) -> Result<usize, ExecError> {
        Session::push_microphone(self, samples)
    }
    fn commit_microphone(&self) -> Result<Vec<f32>, ExecError> {
        Session::commit_microphone(self)
    }
    fn as_kv_snapshot(&self) -> Option<&dyn KvSnapshotTrait> {
        if self.strict_request.is_some() {
            return None;
        }
        #[cfg(feature = "llama-dflash2")]
        if self.bundle.draft.is_some() {
            return None;
        }
        Some(self)
    }
    fn initial_messages_dropped(&self) -> usize {
        self.initial_messages_dropped
    }

    fn ctx_size(&self) -> u32 {
        self.ctx_size
    }
    fn is_poisoned(&self) -> bool {
        Session::is_poisoned(self)
    }
}

impl KvSnapshotTrait for Session {
    fn save_cache(&self, dst: KvSaveSpec) -> Result<KvSnapshot, ExecError> {
        Session::save_cache(self, dst)
    }
    fn load_cache(&self, src: KvLoadSpec) -> Result<KvLoadReport, ExecError> {
        Session::load_cache(self, src)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llama_cpp_2::model::params::LlamaModelParams;
    use std::path::PathBuf;

    #[test]
    fn native_context_respects_explicit_attention_opt_out() {
        use llama_cpp_sys_2::{
            LLAMA_FLASH_ATTN_TYPE_AUTO as AUTO, LLAMA_FLASH_ATTN_TYPE_DISABLED as OFF,
        };
        let mut settings = Settings::default();
        settings.system.threads = Some(2);
        settings.system.threads_batch = Some(4);
        for (setting, policy) in [(None, AUTO), (Some(true), AUTO), (Some(false), OFF)] {
            settings.system.flash_attn = setting;
            let params = context_params(&settings, 4096, 1024);
            assert_eq!(params.flash_attention_policy(), policy);
            assert_eq!(params.n_ctx().unwrap().get(), 4096);
            assert_eq!((params.n_batch(), params.n_ubatch()), (1024, 1024));
            assert_eq!((params.n_threads(), params.n_threads_batch()), (2, 4));
        }
    }

    #[test]
    fn spare_requires_identical_native_context_parameters() {
        use llama_cpp_2::context::params::KvCacheType;
        let mut settings = Settings::default();
        settings.system.threads = Some(2);
        settings.system.threads_batch = Some(4);
        let params = context_params(&settings, 4096, 512);
        let shape = ContextShape::from(&params);
        assert_eq!(
            shape,
            ContextShape::from(&context_params(&settings, 4096, 512))
        );
        for other in [
            params.clone().with_n_ctx(NonZeroU32::new(2048)),
            params.clone().with_n_batch(256),
            params.clone().with_n_ubatch(256),
            params.clone().with_n_threads(3),
            params.clone().with_n_threads_batch(5),
            params
                .clone()
                .with_flash_attention_policy(llama_cpp_sys_2::LLAMA_FLASH_ATTN_TYPE_DISABLED),
            params.clone().with_type_k(KvCacheType::Q8_0),
            params.with_type_v(KvCacheType::Q8_0),
        ] {
            assert_ne!(shape, ContextShape::from(&other));
        }
    }

    #[test]
    fn match_actual_kv_tokens_and_keep_a_final_logits_input() {
        let [a, b, c, d, e] = [1, 2, 3, 4, 5].map(LlamaToken);
        let prefix = TextPrompt::matching_prefix;
        assert_eq!(prefix(&[a, b, c], &[d], 4, &[a, b, e, d, e]), 2);
        assert_eq!(prefix(&[a, b, c], &[d], 4, &[a, b, c, d, e]), 4);
        assert_eq!(prefix(&[a, b, c], &[d], 4, &[a, b, c, d]), 3);
        assert_eq!(prefix(&[a, b, c], &[d], 5, &[a, b, c, d, e]), 3);
        assert_eq!(prefix(&[a, b, c], &[d], 2, &[a, b, c, d, e]), 0);
        assert_eq!(prefix(&[], &[a], 1, &[a, b]), 0);
    }

    #[test]
    fn never_pass_the_token_digest_to_native_restore() {
        for size in 0..=SAMPLED_DIGEST_BYTES {
            assert!(split_native_state(&vec![0; size]).is_none());
        }
        let mut payload = vec![5, 6];
        payload.extend([9; SAMPLED_DIGEST_BYTES]);
        let (state, digest) = split_native_state(&payload).unwrap();
        assert_eq!(state, [5, 6]);
        assert_eq!(*digest, [9; SAMPLED_DIGEST_BYTES]);
    }

    #[test]
    fn same_text_with_different_prefill_tokens_cannot_restore() {
        let messages = [Message::user("hello")];
        let fingerprint =
            |id| transcript_sha256(&messages, None, [0; 32], &[LlamaToken(id)]).unwrap();
        assert_ne!(fingerprint(11), fingerprint(12));
    }

    #[test]
    fn grammar_compaction_uses_the_effective_penalties() {
        let mut settings = Settings::default();
        settings.sampling.penalty_last_n = Some(16);
        let compact = |temperature, repeat, freq, present| {
            let request = GenSpec {
                temperature: Some(temperature),
                penalty_repeat: Some(repeat),
                penalty_freq: Some(freq),
                penalty_present: Some(present),
                ..Default::default()
            };
            Session::compact_grammar_candidates(&settings.with_gen_spec_overrides(&request))
        };
        assert!(compact(0.0, 1.1, 0.8, 0.5));
        assert!(!compact(0.5, 1.1, 0.8, 0.5));
        for invalid in [-1.0, 0.0, f32::NAN, f32::INFINITY] {
            assert!(!compact(0.0, invalid, 0.8, 0.5));
        }
        assert!(!compact(0.0, 1.1, f32::NAN, 0.0));
        assert!(!compact(0.0, 1.1, 0.0, f32::INFINITY));
    }

    /// Regression pin for R09 §5.2: the grammar-path antiloop sampler must
    /// NOT apply a frequency penalty. Grammar-constrained JSON legitimately
    /// repeats content ids (`"collection":"people"` per op); a
    /// count-proportional penalty buries the true id by ~op 4 and the model
    /// escapes to `""`. A built `LlamaSampler` chain is an opaque FFI
    /// handle, so the observable seam is the parameter tuple the chain is
    /// constructed from — this pins it (the real end-to-end proof is a live
    /// 8B creation through the grammar path, ticket 03's exit criterion).
    #[test]
    fn grammar_antiloop_penalties_omit_frequency_component() {
        let (last_n, repeat, freq, present) = Session::GRAMMAR_ANTILOOP_PENALTIES;
        assert_eq!(
            freq, 0.0,
            "frequency penalty poisons repeated content ids in grammar-constrained JSON (R09 §5.2)"
        );
        // The rest of the antiloop protection stays: mild repeat + one-shot
        // presence penalty over a bounded window.
        assert_eq!(last_n, 256);
        assert!(repeat > 1.0);
        assert!(present > 0.0);
    }

    /// Locate a Gemma-family GGUF for the test, preferring `PIO_TEST_GGUF`
    /// then falling back to the dev model paths used during the bug
    /// investigation. Returns `None` if no candidate exists — caller
    /// should `eprintln!` + return early so the suite stays green
    /// without a model bundled in CI.
    fn find_gemma_gguf() -> Option<PathBuf> {
        if let Ok(p) = std::env::var("PIO_TEST_GGUF") {
            let path = PathBuf::from(p);
            if path.exists() {
                return Some(path);
            }
        }
        for candidate in [
            "/Users/victor/pio-test-models/gemma-4-E2B-it-Q4_K_M.gguf",
            "/Users/victor/pio-test-models/gemma-4-E2B-it-UD-IQ2_M.gguf",
        ] {
            let path = PathBuf::from(candidate);
            if path.exists() {
                return Some(path);
            }
        }
        None
    }

    /// Regression: the chat template is constructed with `bos_token`, so
    /// `chat_template.apply()` renders a string that starts with a literal
    /// `<bos>`. With `parse_special=true`, `str_to_token` resolves that
    /// back to the BOS token id; combining that with `AddBos::Always`
    /// doubles the BOS token at position 0.
    ///
    /// Empirically, Gemma 4 IT models respond to `[BOS, BOS, ...]` by
    /// emitting their EOS (token 106 `<turn|>`) within 7-8 sampled tokens
    /// — the model treats the doubled start-of-sequence as "conversation
    /// already closed" and tries to terminate. Verified across E2B-IQ2_M,
    /// E2B-Q4_K_M, and 31B-Q4_K_XL — all truncate identically on factual
    /// prompts ("What is the capital of France?" → "The capital of France
    /// is **<turn|>").
    ///
    /// This test asserts the rendered + tokenized prompt has exactly one
    /// BOS at the start. Gated on a Gemma GGUF being available; skipped
    /// otherwise so the unit suite stays green.
    #[test]
    fn chat_template_tokenization_does_not_double_bos() {
        let Some(model_path) = find_gemma_gguf() else {
            eprintln!(
                "skipping: no Gemma GGUF found (set PIO_TEST_GGUF or place one in /Users/victor/pio-test-models/)"
            );
            return;
        };

        // Not `LlamaBackend::init()`: it may only succeed once per process,
        // and any test that ran first has already claimed it. This test failed
        // for exactly that reason in every configuration that compiles the
        // llama backend and runs the unit suite — which nothing did.
        let backend = crate::backend::llama::engine::get_backend().expect("llama backend");
        let params = LlamaModelParams::default();
        let model = llama_cpp_2::model::LlamaModel::load_from_file(&backend, &model_path, &params)
            .expect("load model");

        let mut bos_dec = encoding_rs::UTF_8.new_decoder();
        let mut eos_dec = encoding_rs::UTF_8.new_decoder();
        let template_str = model
            .chat_template(None)
            .expect("chat template present")
            .to_string()
            .expect("chat template utf-8");
        let bos_str = model
            .token_to_piece(model.token_bos(), &mut bos_dec, true, None)
            .expect("decode BOS");
        let eos_str = model
            .token_to_piece(model.token_eos(), &mut eos_dec, true, None)
            .expect("decode EOS");

        let chat_template = ChatTemplate::new(
            template_str,
            Some(TokenizerConfigToken::String(bos_str.clone())),
            Some(TokenizerConfigToken::String(eos_str)),
        );

        // Render a single-user-message chat the same way Session::new does.
        let user_msg = Message {
            role: "user".into(),
            body: MessageBody::Content {
                content: MessageContent::SingleText("What is the capital of France?".into()),
            },
            name: None,
            tool_call_id: None,
        };

        let prompt = chat_template
            .apply(vec![user_msg], None, Some(true))
            .expect("render chat template");

        // Sanity: the template should have placed the BOS string at the
        // very start. If this fails, the bug is in the template rather
        // than the tokenizer call — the test below would be misleading.
        assert!(
            prompt.starts_with(&bos_str),
            "chat template should render the BOS string at start; got: {:?}",
            prompt.chars().take(40).collect::<String>()
        );

        // The actual contract: route through the production helper and
        // assert exactly one BOS at position 0.
        let tokens = tokenize_chat_prompt(&model, &prompt).expect("tokenize prompt");

        let bos_id = model.token_bos();
        let leading_bos = tokens.iter().take_while(|t| **t == bos_id).count();

        assert_eq!(
            leading_bos,
            1,
            "rendered chat prompt was tokenized with {leading_bos} leading BOS tokens (expected 1). \
             Token ids: {:?}",
            tokens.iter().take(8).collect::<Vec<_>>()
        );
    }
}

fn implicit_truncation(major: &str) -> bool {
    major == "0"
}

fn check_rendered_context(tokens: usize, limit: usize) -> Result<(), ExecError> {
    if tokens > limit {
        return Err(ExecError::ContextOverflow(format!(
            "rendered prompt has {tokens} tokens, limit {limit}"
        )));
    }
    Ok(())
}

/// Unlike conversational truncation, the full requested output is reserved.
fn exact_request_context(
    prompt: usize,
    output: usize,
    capacity: u32,
) -> Result<crate::types::RequestContext, ExecError> {
    if output == 0
        || prompt
            .checked_add(output)
            .is_none_or(|total| total > capacity as usize)
    {
        return Err(ExecError::ContextOverflow(format!(
            "exact prompt={prompt} output={output} capacity={capacity}; input preserved"
        )));
    }
    Ok(crate::types::RequestContext {
        prompt_tokens: prompt as u32,
        output_tokens: output as u32,
        capacity_tokens: capacity,
    })
}
#[cfg(test)]
mod strict_context_tests {
    use super::*;
    #[test]
    fn only_legacy_turns_can_shorten_history_before_the_rendered_limit_check() {
        assert!(implicit_truncation("0"));
        assert!(!implicit_truncation("1"));
        assert!(check_rendered_context(128, 128).is_ok());
        assert!(matches!(
            check_rendered_context(129, 128),
            Err(ExecError::ContextOverflow(_))
        ));
    }

    #[test]
    fn exact_budget_uses_full_output_reserve_and_rejects_overflow() {
        let report = exact_request_context(1, 127, 128).unwrap();
        assert_eq!(report.output_tokens, 127);
        assert!(exact_request_context(2, 127, 128).is_err());
        assert!(exact_request_context(128, 1, 128).is_err());
        assert!(exact_request_context(1, 0, 128).is_err());
        assert!(exact_request_context(1, usize::MAX, 128).is_err());
    }
}
