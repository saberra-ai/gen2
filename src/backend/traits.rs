//! Backend trait system — swappable backend boxes declaring capabilities via
//! trait probes rather than a boolean `BackendCaps` struct.
//!
//! - [`Backend`] is the core contract every backend (local or remote) implements.
//! - [`LocalBackend`] extends [`Backend`] for in-process inference.
//! - [`RemoteBackend`] extends [`Backend`] for out-of-process inference
//!   (external API, P2P/Flock).
//! - Optional capabilities — [`KvSnapshot`], [`Embeddings`], [`Multimodal`] —
//!   are probed via `as_*` methods on [`Backend`] / [`BackendSession`]. Default
//!   `None` = capability unsupported.
//! - [`SessionTokenizer`] powers the generic context-truncation driver in
//!   [`crate::session_rt::truncate`]. Session-scoped because chat templates
//!   depend on the session's persona/settings.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::engine::telemetry::HookBus;
use crate::engine::{
    Capabilities, EmbedLoadRequest, ExecError, ExecutionStats, GpuOffload, LoadRequest, Settings,
};
use crate::generation::{GenSpec, TokenEvent};
use crate::kv::{KvLoadReport, KvLoadSpec, KvSaveSpec, KvSnapshot as KvSnapshotBlob};
use crate::session_rt::SessionSpec;
use crate::types::message::Message;

use super::caps::LatencyTier;
use super::facade::SessionId;

/// Core contract every backend — local or remote — implements.
///
/// Not `Send + Sync` — several backends (llama, MLX) hold non-thread-safe
/// FFI state. Backend state is confined to the controller's `run_loop`.
pub trait Backend: std::fmt::Debug {
    fn backend_name(&self) -> &'static str;

    /// Rust plugin contract implemented by this backend. Existing plugins
    /// default to v1. The controller checks this before loading weights.
    fn backend_contract_version(&self) -> u32 {
        1
    }

    fn load_model(&self, req: LoadRequest) -> Result<(), ExecError>;
    fn reload_model(&self) -> Result<(), ExecError>;
    fn unload_model(&self);
    fn is_model_loaded(&self) -> bool;

    fn upload_settings(&self, settings: Settings) -> Result<(), ExecError>;
    fn settings(&self) -> Arc<Settings>;
    fn settings_version(&self) -> u64;
    fn hooks(&self) -> Arc<HookBus>;

    fn capabilities(&self) -> Capabilities;

    /// Extra guarantees of this loaded generation. Plugins must explicitly
    /// qualify each mechanism. Modality flags come from `capabilities`.
    fn request_capabilities(&self) -> crate::model::RequestCapabilities {
        crate::model::RequestCapabilities::empty()
    }

    fn stats(&self) -> ExecutionStats;
    fn first_token_tier(&self) -> LatencyTier;

    /// Architecture string for the currently-loaded bundle (lowercase
    /// `general.architecture` from GGUF, or HF `model_type` for MLX).
    /// Returns `None` when no model is loaded or when the
    /// backend can't surface architecture.
    ///
    /// Used by the chat-event mapper to derive `ChannelMarkers` per
    /// model family — Gemma 4's `<|channel>thought` reasoning markers
    /// only fire when this returns `gemma4`.
    fn bundle_architecture(&self) -> Option<String> {
        None
    }

    /// Context window of the loaded model in tokens, when the backend knows
    /// it. Local backends answer with the window they allocated; a remote
    /// backend answers only if the provider advertised one. `None` when
    /// nothing is loaded or the size is unknown.
    fn context_window(&self) -> Option<u32> {
        None
    }

    /// Where the loaded model's weights are: layers on the GPU, and which
    /// GPU. `None` when nothing is loaded or the backend cannot say (a remote
    /// model, or a runtime that does not report placement).
    fn gpu_offload(&self) -> Option<GpuOffload> {
        None
    }

    /// Prepared grammar object ownership, including after model eviction.
    /// None means this backend does not report it, rather than zero objects.
    fn grammar_ownership(&self) -> Option<crate::model::GrammarOwnership> {
        None
    }

    fn start_session(&self, spec: SessionSpec) -> Result<Arc<dyn BackendSession>, ExecError>;
    /// Poll the request flag between batches when prefill is interruptible.
    fn start_session_cancellable(
        &self,
        spec: SessionSpec,
        _cancel: &AtomicBool,
    ) -> Result<Arc<dyn BackendSession>, ExecError> {
        self.start_session(spec)
    }
    /// Whether ordinary text prompts can yield between physical batches.
    fn supports_cooperative_prefill(&self) -> bool {
        false
    }

    /// Begin a text session on the calling thread. The controller drives
    /// pending batches before it acknowledges the turn or opens a puller.
    fn begin_session(
        &self,
        spec: SessionSpec,
        cancel: &AtomicBool,
    ) -> Result<Arc<dyn BackendSession>, ExecError> {
        self.start_session_cancellable(spec, cancel)
    }
    fn end_session(&self, id: SessionId) -> Result<(), ExecError>;

    /// Pre-load weights for a model directory in a background thread so the
    /// next `load_model` call with the same path can skip synchronous disk I/O.
    /// Default no-op — only implemented by backends that support warm loading.
    fn warm_model(&self, _model_dir: std::path::PathBuf) {}

    // Optional-capability upcasts. Default None = unsupported.
    fn as_embeddings(&self) -> Option<&dyn Embeddings> {
        None
    }
    fn as_multimodal(&self) -> Option<&dyn Multimodal> {
        None
    }
}

/// Local-model backend (llama, MLX, LiteRT-LM). Adds a context-size probe used by
/// the generic truncation driver.
pub trait LocalBackend: Backend {
    /// Context-window size in tokens. Zero if no model is loaded.
    fn n_ctx(&self) -> usize;
}

/// Remote-model backend (external API, future P2P/Flock). Context size is
/// informational — may be unknown until the remote reports it.
pub trait RemoteBackend: Backend {
    fn advertised_ctx(&self) -> Option<usize> {
        None
    }
}

/// One inference session. Returned as `Arc<dyn BackendSession>` so the
/// controller can hold heterogeneous sessions in a single map.
///
/// Not `Send + Sync` — the llama backend holds raw FFI pointers via
/// `llama_cpp_2::context::LlamaContext`. Sessions are thread-confined to
/// the controller's `run_loop`, which matches existing dispatch enum
/// semantics.
pub trait BackendSession: std::fmt::Debug {
    fn id(&self) -> SessionId;
    fn pause(&self);
    fn resume(&self);
    fn stop(&self);
    fn pull(&self, spec: GenSpec) -> Result<Box<dyn TokenPullerDyn>, ExecError>;
    fn append_messages(&self, new_messages: Vec<Message>) -> Result<usize, ExecError>;

    /// Each turn has a fresh stop flag, including warm continuations.
    fn append_messages_cancellable(
        &self,
        new_messages: Vec<Message>,
        _cancel: &AtomicBool,
    ) -> Result<usize, ExecError> {
        self.append_messages(new_messages)
    }

    /// Reserve output space for this turn only when budgeting warm history.
    fn append_turn(
        &self,
        messages: Vec<Message>,
        cancel: &AtomicBool,
        cooperative: bool,
        _max_tokens: Option<usize>,
    ) -> Result<usize, ExecError> {
        if cooperative {
            self.begin_append(messages, cancel)
        } else {
            self.append_messages_cancellable(messages, cancel)
        }
    }

    /// Begin a warm append. Return the number of messages dropped.
    fn begin_append(
        &self,
        messages: Vec<Message>,
        cancel: &AtomicBool,
    ) -> Result<usize, ExecError> {
        self.append_messages_cancellable(messages, cancel)
    }

    /// Stage only the verified input prefix on an idle retained session.
    #[cfg(feature = "backend-llamacpp")]
    #[doc(hidden)]
    fn stage_prefix(
        &self,
        _messages: Vec<Message>,
        _clock: &Arc<crate::planning::ControllerClock>,
    ) -> bool {
        false
    }

    #[cfg(feature = "backend-llamacpp")]
    #[doc(hidden)]
    fn withdraw_prefix(&self) {}

    /// Actual reuse recorded by the most recent preparation.
    fn kv_reuse(&self) -> crate::kv::KvReuse {
        crate::kv::KvReuse::Miss(crate::kv::KvMiss::Unsupported)
    }

    /// Native payload size before allocation, for automatic cache admission.
    fn snapshot_size(&self) -> Option<usize> {
        None
    }

    /// Capture a completed turn with the exact assistant message the host recorded.
    fn checkpoint(&self, _reply: &Message, _scope: [u8; 32]) -> Result<KvSnapshotBlob, ExecError> {
        Err(ExecError::FeatureUnsupported("automatic KV snapshots"))
    }

    /// A session with pending prompt batches cannot be used for generation.
    fn has_pending_prefill(&self) -> bool {
        false
    }

    /// Run at most one prompt batch. Pending means the controller should
    /// schedule another step without waiting for an external wakeup.
    fn prefill_step(&self, _cancel: &AtomicBool) -> Result<std::task::Poll<()>, ExecError> {
        Ok(std::task::Poll::Ready(()))
    }

    /// A cooperative step with a suggested token ceiling. Return the number
    /// actually submitted when adaptive sizing applies. A fixed batch or a
    /// backend without this control leaves the count absent.
    fn prefill_batch(
        &self,
        cancel: &AtomicBool,
        _limit: Option<std::num::NonZeroUsize>,
    ) -> Result<(std::task::Poll<()>, Option<usize>), ExecError> {
        self.prefill_step(cancel).map(|progress| (progress, None))
    }

    /// Verified live prefix and pending input before the first append batch.
    fn retained_prefill_window(&self) -> Option<(usize, usize)> {
        None
    }

    /// Current position and remaining input for a synchronized adaptive
    /// CPU or Metal batch. Other paths cannot contribute evidence to that profile.
    fn measured_prefill_window(&self) -> Option<(usize, usize)> {
        None
    }

    /// Apply live scheduling advice to one cooperative prompt batch.
    /// Backends without policy support keep their existing ceiling behavior.
    fn prefill_scheduled(
        &self,
        cancel: &AtomicBool,
        plan: crate::planning::SchedulePlan,
    ) -> Result<(std::task::Poll<()>, Option<usize>), ExecError> {
        self.prefill_batch(cancel, plan.adaptive_prefill_limit)
    }

    /// Backends with multiple native steps per pull can poll between them.
    fn pull_cancellable(
        &self,
        spec: GenSpec,
        _cancel: Arc<AtomicBool>,
    ) -> Result<Box<dyn TokenPullerDyn>, ExecError> {
        self.pull(spec)
    }

    /// A live microphone turn has prefilled its prompt prefix.
    fn is_capturing_microphone(&self) -> bool {
        false
    }

    /// Prefill available audio embeddings for this chunk of 16 kHz mono PCM.
    /// Returns the number of embeddings decoded into the language model.
    fn push_microphone(&self, _samples: &[f32]) -> Result<usize, ExecError> {
        Err(ExecError::FeatureUnsupported(
            "incremental microphone input",
        ))
    }

    /// Finish the audio and prompt suffix, then return the accepted PCM.
    fn commit_microphone(&self) -> Result<Vec<f32>, ExecError> {
        Err(ExecError::FeatureUnsupported(
            "incremental microphone input",
        ))
    }

    /// Optional KV cache probe — `None` unless the backend supports persistent
    /// KV. llama-cpp is the only such backend today.
    fn as_kv_snapshot(&self) -> Option<&dyn KvSnapshot> {
        None
    }
    /// Messages dropped during session creation by the generic truncation
    /// driver. Default 0 for backends that skip truncation.
    fn initial_messages_dropped(&self) -> usize {
        0
    }
    /// Per-session poison signal (FFI-level crash during decode). Default
    /// `false` — only llama surfaces this today.
    fn is_poisoned(&self) -> bool {
        false
    }
    /// Context window the session was actually created with (after any
    /// fit clamp). `0` = the backend doesn't preallocate a fixed context
    /// (MLX grows KV lazily).
    fn ctx_size(&self) -> u32 {
        0
    }
}

/// Object-safe token-stream iterator used by the facade's `TokenPuller` wrapper.
///
/// Not `Send` — llama puller holds raw FFI pointers; thread-confined to the
/// controller's `run_loop`.
pub trait TokenPullerDyn {
    /// The caller will never reuse this context after the turn. Backends may
    /// omit work needed only for a subsequent turn.
    fn discard_after_turn(&mut self) {}

    #[cfg(feature = "llama-dflash2")]
    #[doc(hidden)]
    fn set_draft_baseline(&mut self, _per_token: std::time::Duration) {}

    /// Preserve committed tokens and roll back any undelivered proposal suffix.
    #[cfg(feature = "llama-prompt-lookup")]
    #[doc(hidden)]
    fn retain_prompt_lookup(&mut self) {}

    /// Allow new proposals on this pull. Suppression still drains verified output.
    #[cfg(feature = "llama-prompt-lookup")]
    #[doc(hidden)]
    fn set_prompt_lookup_allowed(&mut self, _allowed: bool) {}

    #[cfg(feature = "llama-prompt-lookup")]
    #[doc(hidden)]
    fn set_prompt_lookup_width(&mut self, _width: crate::planning::LookupWidth) {}

    #[cfg(feature = "llama-prompt-lookup")]
    #[doc(hidden)]
    fn set_prompt_lookup_budget(&mut self, _max_block_us: u64) {}

    /// Called only after successful terminal delivery on a disposable turn.
    #[cfg(feature = "backend-llamacpp")]
    #[doc(hidden)]
    fn take_spare_context(&mut self) -> Option<super::llama::SpareContext> {
        None
    }

    fn next_event(&mut self) -> Option<Result<TokenEvent, ExecError>>;

    /// Advance once, accumulating completed draft blocks for an observed turn.
    fn next_observed(
        &mut self,
        _draft: &mut Option<crate::planning::DraftStats>,
    ) -> Option<Result<TokenEvent, ExecError>> {
        self.next_event()
    }

    /// Record the first ordinary sample if available. Existing plugins retain
    /// their observed pull and draft accounting without an extra iterator step.
    fn next_measured(
        &mut self,
        draft: &mut Option<crate::planning::DraftStats>,
        _first: &mut Option<crate::planning::FirstSample>,
    ) -> Option<Result<TokenEvent, ExecError>> {
        self.next_observed(draft)
    }
}

/// KV cache save/load — optional capability on [`BackendSession`].
pub trait KvSnapshot {
    fn save_cache(&self, dst: KvSaveSpec) -> Result<KvSnapshotBlob, ExecError>;
    fn load_cache(&self, src: KvLoadSpec) -> Result<KvLoadReport, ExecError>;
}

/// Embedding generation — optional capability on [`Backend`].
pub trait Embeddings {
    fn load_embedder(&self, req: EmbedLoadRequest) -> Result<(), ExecError>;
    fn is_embedder_loaded(&self) -> bool;
    fn generate_embeddings(&self, inputs: &[String]) -> Result<Vec<Vec<f32>>, ExecError>;
    fn unload_embedder(&self);
}

/// Multimodal input — optional capability on [`Backend`].
pub trait Multimodal {
    fn supports_images(&self) -> bool;
    fn supports_audio(&self) -> bool;
}

/// Minimal tokenizer contract for the truncation driver. Built per-session
/// because chat templates are session-scoped (see
/// `crate::backend::llama` for reference impl).
pub trait SessionTokenizer: Send + Sync {
    /// Apply the session's chat template, tokenize, and return the token count.
    fn count_tokens(&self, messages: &[Message]) -> Result<usize, ExecError>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    // Minimal stub impls to exercise the default methods.
    #[derive(Debug)]
    struct StubBackend;

    impl Backend for StubBackend {
        fn backend_name(&self) -> &'static str {
            "stub"
        }
        fn load_model(&self, _req: LoadRequest) -> Result<(), ExecError> {
            Ok(())
        }
        fn reload_model(&self) -> Result<(), ExecError> {
            Ok(())
        }
        fn unload_model(&self) {}
        fn is_model_loaded(&self) -> bool {
            false
        }
        fn upload_settings(&self, _settings: Settings) -> Result<(), ExecError> {
            Ok(())
        }
        fn settings(&self) -> Arc<Settings> {
            Arc::new(Settings::default())
        }
        fn settings_version(&self) -> u64 {
            0
        }
        fn hooks(&self) -> Arc<HookBus> {
            Arc::new(HookBus::default())
        }
        fn capabilities(&self) -> Capabilities {
            Capabilities::TEXT
        }
        fn stats(&self) -> ExecutionStats {
            ExecutionStats::default()
        }
        fn first_token_tier(&self) -> LatencyTier {
            LatencyTier::Medium
        }
        fn start_session(&self, _spec: SessionSpec) -> Result<Arc<dyn BackendSession>, ExecError> {
            Err(ExecError::ModelNotLoaded)
        }
        fn end_session(&self, _id: SessionId) -> Result<(), ExecError> {
            Ok(())
        }
    }

    #[derive(Debug)]
    struct StubSession;

    impl BackendSession for StubSession {
        fn id(&self) -> SessionId {
            0
        }
        fn pause(&self) {}
        fn resume(&self) {}
        fn stop(&self) {}
        fn pull(&self, _spec: GenSpec) -> Result<Box<dyn TokenPullerDyn>, ExecError> {
            Err(ExecError::ModelNotLoaded)
        }
        fn append_messages(&self, _new_messages: Vec<Message>) -> Result<usize, ExecError> {
            Ok(0)
        }
    }

    #[test]
    fn backend_default_optional_upcasts_return_none() {
        let b = StubBackend;
        assert!(b.as_embeddings().is_none());
        assert!(b.as_multimodal().is_none());
    }

    #[test]
    fn backend_session_defaults() {
        let s = StubSession;
        assert_eq!(s.initial_messages_dropped(), 0);
        assert!(!s.is_poisoned());
        assert!(s.as_kv_snapshot().is_none());
    }
}
