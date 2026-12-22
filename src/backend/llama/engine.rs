use arc_swap::{ArcSwap, ArcSwapOption};
use dashmap::DashMap;
use std::sync::{
    Arc, Weak,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

use super::bundle::ModelBundle;
use super::embedder::LlamaEmbedder;
use super::session::{Session, SessionId};
use crate::engine::telemetry::{HookBus, HookEvent};
use crate::engine::{
    Capabilities, EmbedLoadRequest, ExecError, ExecutionStats, LoadRequest, Settings,
};
use crate::session_rt::SessionSpec;
use crate::session_rt::media_util::unsupported_media;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::{LogOptions, send_logs_to_tracing};
use once_cell::sync::OnceCell;
use parking_lot::RwLock;

static BACKEND: OnceCell<Arc<LlamaBackend>> = OnceCell::new();

/// The process's one llama backend.
///
/// `LlamaBackend::init` may be called once per process and errors with
/// `BackendAlreadyInitialized` after that, so everything that needs one has to
/// come through here — tests included, since they share a process with
/// whatever ran before them.
pub(crate) fn get_backend() -> Result<Arc<LlamaBackend>, ExecError> {
    BACKEND
        .get_or_try_init(|| {
            // Install once, just before the first native call. A host without
            // a console must never receive llama.cpp's default stderr logger.
            send_logs_to_tracing(LogOptions::default().with_logs_enabled(true));
            let inner = super::timed(
                crate::planning::NativePhase::BackendInit,
                LlamaBackend::init,
            )
            .map_err(|e| ExecError::Other(e.into()))?;
            Ok(Arc::new(inner))
        })
        .map(Arc::clone)
}

fn backend_for_load(path: &std::path::Path) -> Result<Arc<LlamaBackend>, ExecError> {
    // The advisory read overlaps first native initialization. The kernel
    // can decline the hint. Never pay for it on restores or CPU-only hosts
    // unless explicitly requested by a measured device configuration.
    #[cfg(target_os = "macos")]
    if BACKEND.get().is_none()
        && let Some(bytes) = std::env::var("GEN2_HEADER_READAHEAD_KIB")
            .ok()
            .and_then(|n| n.parse::<i32>().ok())
            .filter(|n| (1..=8192).contains(n))
        && let Ok(file) = std::fs::File::open(path)
        && file.metadata().is_ok_and(|md| md.is_file())
    {
        use std::os::fd::AsRawFd;
        let hint = libc::radvisory {
            ra_offset: 0,
            ra_count: bytes * 1024,
        };
        // SAFETY: file and the input record live through fcntl. The kernel
        // copies the byte range before starting any asynchronous I/O.
        unsafe { libc::fcntl(file.as_raw_fd(), libc::F_RDADVISE, &hint) };
    }
    #[cfg(not(target_os = "macos"))]
    let _ = path;
    get_backend()
}

/// A controller reply must never keep an evicted model alive.
pub struct GrammarPreparation(Weak<ModelBundle>);

impl GrammarPreparation {
    pub(crate) fn run(self, allowed: impl Fn() -> bool) -> crate::Result<bool> {
        let bundle = self.0.upgrade().ok_or(crate::Error::ModelNotLoaded)?;
        bundle.grammar.prewarm(
            || {
                super::session::read_grammar_vocab(&bundle.model, || {
                    allowed() || bundle.grammar.has_waiters()
                })
                .ok_or(crate::Error::Busy)
            },
            &allowed,
        )
    }
}

pub struct Engine {
    bundle: ArcSwapOption<ModelBundle>,
    grammar_tracker: Arc<crate::backend::common::grammar::GrammarOwnershipTracker>,
    // Keep a lightweight registry to track IDs without holding non-Send Session types.
    sessions: DashMap<SessionId, ()>,
    settings: ArcSwap<Settings>,
    last_load: RwLock<Option<LoadRequest>>,
    settings_version: AtomicU64,
    next_session_id: AtomicU64,
    hooks: Arc<HookBus>,
    embedder: ArcSwapOption<LlamaEmbedder>,
    load_guard: parking_lot::Mutex<()>,
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine")
            .field("sessions", &self.sessions.len())
            .field(
                "settings_version",
                &self.settings_version.load(Ordering::SeqCst),
            )
            .field("has_bundle", &self.bundle.load_full().is_some())
            .field("has_embedder", &self.embedder.load_full().is_some())
            .finish()
    }
}

impl Engine {
    /// Construct an engine. Bundle/session internals arrive in later milestones.
    pub fn new() -> Self {
        Self {
            bundle: ArcSwapOption::from(None),
            grammar_tracker: Arc::new(
                crate::backend::common::grammar::GrammarOwnershipTracker::default(),
            ),
            sessions: DashMap::new(),
            settings: ArcSwap::from_pointee(Settings::default()),
            last_load: RwLock::new(None),
            settings_version: AtomicU64::new(0),
            next_session_id: AtomicU64::new(1),
            hooks: Arc::new(HookBus::new()),
            embedder: ArcSwapOption::from(None),
            load_guard: parking_lot::Mutex::new(()),
        }
    }

    // 1) dynamically load models / optional mmproj — stubbed.
    pub fn load_model(&self, req: LoadRequest) -> Result<(), ExecError> {
        let _g = self.load_guard.lock();
        let backend = backend_for_load(&req.model_path)?;
        let bundle = super::timed(crate::planning::NativePhase::WeightLoad, || {
            super::loader::build_bundle(
                &backend,
                &req,
                &self.settings(),
                self.grammar_tracker.clone(),
            )
        })?;
        let caps = bundle.capabilities;
        let meta = bundle.meta.clone();
        // Drop session registry so callers can't keep using stale sessions after a reload.
        self.sessions.clear();
        self.bundle.store(Some(Arc::new(bundle)));
        *self.last_load.write() = Some(req);
        tracing::info!("engine.load_model.ok");
        self.hooks.emit(HookEvent::EngineLoadOk {
            caps_text: true,
            caps_images: caps.contains(Capabilities::IMAGES),
            caps_audio: caps.contains(Capabilities::AUDIO),
            meta,
        });
        Ok(())
    }

    pub fn reload_model(&self) -> Result<(), ExecError> {
        let req = self
            .last_load
            .read()
            .clone()
            .ok_or(ExecError::ModelNotLoaded)?;
        self.load_model(req)
    }

    pub fn load_embedder(&self, req: EmbedLoadRequest) -> Result<(), ExecError> {
        let backend = get_backend()?;
        let embedder = super::loader::build_embedder(&backend, &req)?;
        self.embedder.store(Some(Arc::new(embedder)));
        Ok(())
    }

    pub fn is_embedder_loaded(&self) -> bool {
        self.embedder.load_full().is_some()
    }

    // 2) upload settings
    pub fn upload_settings(&self, settings: Settings) -> Result<(), ExecError> {
        settings.validate()?;
        let _guard = self.load_guard.lock();
        if self.is_model_loaded()
            && (settings.system.dflash2 != self.settings().system.dflash2
                || settings.system.draft != self.settings().system.draft)
        {
            return Err(ExecError::SettingsError(
                "Draft configuration is fixed at model load; unload before changing it".into(),
            ));
        }
        self.settings.store(Arc::new(settings));
        self.settings_version.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    pub fn settings(&self) -> Arc<Settings> {
        self.settings.load_full()
    }
    pub fn settings_version(&self) -> u64 {
        self.settings_version.load(Ordering::SeqCst)
    }
    pub fn hooks(&self) -> Arc<HookBus> {
        self.hooks.clone()
    }

    // 3) start session — create context, prefill, sampler, and session state.
    pub fn start_session(&self, spec: SessionSpec) -> Result<Arc<Session>, ExecError> {
        self.start_with_cancel(spec, &AtomicBool::new(false), false, None)
    }

    pub(crate) fn start_with_cancel(
        &self,
        spec: SessionSpec,
        cancel: &AtomicBool,
        cooperative: bool,
        snapshot: Option<(&[u8], [u8; 32])>,
    ) -> Result<Arc<Session>, ExecError> {
        self.start_with_context(
            spec,
            cancel,
            cooperative,
            snapshot,
            None,
            crate::kv::ContextBudget::Fixed(None),
        )
    }

    pub(crate) fn start_with_context(
        &self,
        spec: SessionSpec,
        cancel: &AtomicBool,
        cooperative: bool,
        snapshot: Option<(&[u8], [u8; 32])>,
        spare: Option<super::SpareContext>,
        budget: crate::kv::ContextBudget,
    ) -> Result<Arc<Session>, ExecError> {
        let bundle = self.bundle.load_full().ok_or(ExecError::ModelNotLoaded)?;
        let backend = get_backend()?;
        let base_settings = self.settings();
        let settings = if let Some(mut overrides) = spec.overrides.clone() {
            overrides.inherit_missing(base_settings.as_ref());
            overrides
        } else {
            (*base_settings).clone()
        };
        settings.validate()?;
        if settings.system.dflash2 != base_settings.system.dflash2
            || settings.system.draft != base_settings.system.draft
        {
            return Err(ExecError::SettingsError(
                "Drafting cannot be overridden per session".into(),
            ));
        }
        if let Some(media) = unsupported_media(&spec.messages, || bundle.capabilities) {
            return Err(ExecError::FeatureUnsupported(media));
        }
        let id = self.next_session_id.fetch_add(1, Ordering::SeqCst);
        #[allow(clippy::arc_with_non_send_sync)]
        // Keepwarm: the cache spec rides into Session::new so a valid
        // blob SKIPS prefill entirely (the old post-creation load paid
        // full prefill and then overwrote it — the whole point missed).
        let session = Arc::new(Session::new(
            id,
            bundle.clone(),
            backend,
            self.hooks.clone(),
            settings.clone(),
            spec.messages,
            spec.persona.as_ref(),
            spec.cache.clone(),
            spec.tools.clone(),
            spec.thinking,
            spec.strict_request,
            budget,
            snapshot,
            spare,
            cancel,
        )?);
        if !cooperative {
            session.finish_prefill(cancel)?;
        }
        self.sessions.insert(id, ());
        Ok(session)
    }
    // For now, targeted stopping is handled by higher layers (chat-scoped flags).

    pub fn end_session(&self, id: SessionId) -> Result<(), ExecError> {
        // Remove from the lightweight registry.
        if self.sessions.remove(&id).is_some() {
            // Optional: emit a hook if you have/introduce one.
            // self.hooks.emit(HookEvent::SessionEnded { id });
            Ok(())
        } else {
            Err(ExecError::InvalidArg("unknown session id"))
        }
    }

    // 6) utils
    pub(crate) fn prepare_context(&self) -> crate::Result<super::SpareContext> {
        let bundle = self
            .bundle
            .load_full()
            .ok_or(crate::Error::ModelNotLoaded)?;
        let settings = self.settings();
        settings.validate()?;
        let backend = get_backend()?;
        Ok(super::SpareContext::prepare(bundle, &backend, &settings)?)
    }

    pub(crate) fn grammar_preparation(&self) -> crate::Result<GrammarPreparation> {
        let bundle = self
            .bundle
            .load_full()
            .ok_or(crate::Error::ModelNotLoaded)?;
        Ok(GrammarPreparation(Arc::downgrade(&bundle)))
    }

    pub fn is_model_loaded(&self) -> bool {
        self.bundle.load_full().is_some()
    }
    pub fn capabilities(&self) -> Capabilities {
        self.bundle
            .load_full()
            .as_deref()
            .map(|b| b.capabilities)
            .unwrap_or_else(Capabilities::empty)
    }
    pub fn does_model_support_images(&self) -> bool {
        self.capabilities().contains(Capabilities::IMAGES)
    }
    pub fn does_model_support_audio(&self) -> bool {
        self.capabilities().contains(Capabilities::AUDIO)
    }

    // stats placeholder
    pub fn stats(&self) -> ExecutionStats {
        ExecutionStats::default()
    }

    pub fn generate_embeddings(&self, inputs: &[String]) -> Result<Vec<Vec<f32>>, ExecError> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let embedder = self
            .embedder
            .load_full()
            .ok_or(ExecError::EmbedderNotLoaded)?;
        let slices: Vec<&str> = inputs.iter().map(|s| s.as_str()).collect();
        embedder.embed(&slices, false).map_err(ExecError::Other)
    }

    #[cfg(feature = "llama-dflash2")]
    pub(crate) fn release_idle_draft(&self) -> bool {
        self.bundle
            .load()
            .as_ref()
            .and_then(|b| b.draft.as_ref())
            .is_some_and(super::dflash2::DraftModel::release_idle)
    }

    pub fn unload_model(&self) {
        self.bundle.store(None); // drops when last session releases
    }
    pub fn unload_embedder(&self) {
        self.embedder.store(None);
    }
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Trait impls (Phase 2) ─────────────────────────────────────────────────
//
// Each method forwards to the existing inherent method of the same name. The
// facade's enum dispatch remains in charge until Phase 4 flips it.

use crate::backend::caps::LatencyTier;
use crate::backend::traits::{Backend, BackendSession, Embeddings, LocalBackend, Multimodal};

impl Backend for Engine {
    fn backend_name(&self) -> &'static str {
        "llamacpp"
    }
    fn load_model(&self, req: LoadRequest) -> Result<(), ExecError> {
        Engine::load_model(self, req)
    }
    fn reload_model(&self) -> Result<(), ExecError> {
        Engine::reload_model(self)
    }
    fn unload_model(&self) {
        Engine::unload_model(self)
    }
    fn is_model_loaded(&self) -> bool {
        Engine::is_model_loaded(self)
    }
    fn upload_settings(&self, settings: Settings) -> Result<(), ExecError> {
        Engine::upload_settings(self, settings)
    }
    fn settings(&self) -> Arc<Settings> {
        Engine::settings(self)
    }
    fn settings_version(&self) -> u64 {
        Engine::settings_version(self)
    }
    fn hooks(&self) -> Arc<HookBus> {
        Engine::hooks(self)
    }
    fn capabilities(&self) -> Capabilities {
        Engine::capabilities(self)
    }
    fn request_capabilities(&self) -> crate::model::RequestCapabilities {
        use crate::model::RequestCapabilities as Caps;
        let Some(_bundle) = self.bundle.load_full() else {
            return Caps::empty();
        };
        let basic = Caps::GRAMMAR | Caps::NATIVE_TOOLS;
        #[cfg(feature = "llama-dflash2")]
        if _bundle.draft.is_some() {
            return basic | Caps::SPECULATION;
        }
        let mut caps = basic | Caps::EXACT_CONTEXT | Caps::REQUEST_SCHEMA | Caps::SNAPSHOT_RESTORE;
        caps.set(Caps::ADAPTIVE_PREFILL, self.supports_cooperative_prefill());
        caps
    }
    fn stats(&self) -> ExecutionStats {
        Engine::stats(self)
    }
    fn first_token_tier(&self) -> LatencyTier {
        LatencyTier::Fast
    }
    fn bundle_architecture(&self) -> Option<String> {
        self.bundle
            .load_full()
            .and_then(|b| b.meta.architecture.clone())
    }
    fn context_window(&self) -> Option<u32> {
        self.bundle
            .load_full()
            .map(|b| self.settings().system.ctx_size.unwrap_or(b.meta.n_ctx))
            .filter(|n| *n > 0)
    }
    fn grammar_ownership(&self) -> Option<crate::model::GrammarOwnership> {
        Some(self.grammar_tracker.snapshot())
    }
    fn gpu_offload(&self) -> Option<crate::engine::GpuOffload> {
        self.bundle.load_full().map(|b| b.offload.clone())
    }
    fn start_session(&self, spec: SessionSpec) -> Result<Arc<dyn BackendSession>, ExecError> {
        let s = Engine::start_session(self, spec)?;
        Ok(s as Arc<dyn BackendSession>)
    }
    fn start_session_cancellable(
        &self,
        spec: SessionSpec,
        cancel: &AtomicBool,
    ) -> Result<Arc<dyn BackendSession>, ExecError> {
        Ok(self.start_with_cancel(spec, cancel, false, None)?)
    }
    fn supports_cooperative_prefill(&self) -> bool {
        let Some(bundle) = self.bundle.load_full() else {
            return false;
        };
        #[cfg(feature = "llama-dflash2")]
        if bundle.draft.is_some() {
            return false;
        }
        bundle.mtmd_ctx.is_none()
    }
    fn begin_session(
        &self,
        spec: SessionSpec,
        cancel: &AtomicBool,
    ) -> Result<Arc<dyn BackendSession>, ExecError> {
        let cooperative = spec.strict_request.is_none() && self.supports_cooperative_prefill();
        Ok(self.start_with_cancel(spec, cancel, cooperative, None)?)
    }
    fn end_session(&self, id: SessionId) -> Result<(), ExecError> {
        Engine::end_session(self, id)
    }
    fn as_embeddings(&self) -> Option<&dyn Embeddings> {
        Some(self)
    }
    fn as_multimodal(&self) -> Option<&dyn Multimodal> {
        Some(self)
    }
}

impl LocalBackend for Engine {
    fn n_ctx(&self) -> usize {
        self.bundle
            .load_full()
            .map(|b| b.meta.n_ctx as usize)
            .unwrap_or(0)
    }
}

impl Embeddings for Engine {
    fn load_embedder(&self, req: EmbedLoadRequest) -> Result<(), ExecError> {
        Engine::load_embedder(self, req)
    }
    fn is_embedder_loaded(&self) -> bool {
        Engine::is_embedder_loaded(self)
    }
    fn generate_embeddings(&self, inputs: &[String]) -> Result<Vec<Vec<f32>>, ExecError> {
        Engine::generate_embeddings(self, inputs)
    }
    fn unload_embedder(&self) {
        Engine::unload_embedder(self)
    }
}

impl Multimodal for Engine {
    fn supports_images(&self) -> bool {
        Engine::does_model_support_images(self)
    }
    fn supports_audio(&self) -> bool {
        Engine::does_model_support_audio(self)
    }
}

// Drop guard — consumed when session lifetime is active
#[allow(dead_code)]
struct SessionGuard {
    id: SessionId,
    engine: Weak<Engine>,
}
impl Drop for SessionGuard {
    fn drop(&mut self) {
        if let Some(engine) = self.engine.upgrade() {
            let _ = engine.sessions.remove(&self.id);
        }
    }
}

#[cfg(test)]
mod grammar_overlap;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generation::GenSpec;
    use crate::generation::TokenEvent;
    use crate::session_rt::SessionSpec;
    use crate::types::message::{Message, MessageBody, MessageContent};
    use std::path::PathBuf;

    #[test]
    fn default_engine_state() {
        let e = Engine::new();
        assert!(!e.is_model_loaded());
        assert!(!e.does_model_support_images());
        assert!(!e.does_model_support_audio());
    }

    #[test]
    fn reload_without_load_fails() {
        let e = Engine::new();
        let err = e.reload_model().unwrap_err();
        assert!(matches!(err, ExecError::ModelNotLoaded));
    }

    #[test]
    fn embedding_without_load_fails() {
        let e = Engine::new();
        assert!(!e.is_embedder_loaded());
        let err = e.generate_embeddings(&["hello".to_string()]).unwrap_err();
        matches!(err, ExecError::EmbedderNotLoaded);
    }

    #[test]
    fn settings_validation() {
        let e = Engine::new();
        let mut s = Settings::default();
        s.sampling.temperature = Some(0.7);
        s.sampling.top_p = Some(0.9);
        s.sampling.top_k = Some(50);
        e.upload_settings(s).expect("valid settings");
        assert_eq!(e.settings_version(), 1);
    }

    #[test]
    fn settings_invalid_temp() {
        let e = Engine::new();
        let mut s = Settings::default();
        s.sampling.temperature = Some(3.0);
        let err = e.upload_settings(s).unwrap_err();
        matches!(err, ExecError::SettingsError(_));
    }

    #[cfg(feature = "llama-dflash2")]
    #[test]
    #[ignore = "requires local Saluki and DFlash2 GGUFs"]
    fn dflash2_session_override_is_validated_before_context_creation() {
        let engine = Engine::new();
        let mut settings = Settings::default();
        settings.system.ctx_size = Some(512);
        settings.system.batch_size = Some(512);
        settings.system.dflash2 = Some(crate::engine::DFlash2Config {
            model_path: std::env::var("GEN2_DFLASH2_DRAFT").unwrap().into(),
            max_tokens: 5,
        });
        engine.upload_settings(settings).unwrap();
        engine
            .load_model(LoadRequest {
                model_path: std::env::var("GEN2_DFLASH2_TARGET").unwrap().into(),
                model_params: crate::engine::ModelParamsInput {
                    gpu_layers: Some(99),
                },
                ..Default::default()
            })
            .unwrap();
        let mut overrides = Settings::default();
        overrides.system.batch_size = Some(1);
        let error = engine
            .start_session(SessionSpec {
                messages: vec![Message::user("Hello")],
                overrides: Some(overrides),
                ..Default::default()
            })
            .unwrap_err();
        assert!(matches!(error, ExecError::SettingsError(_)));
        let mut changed = (*engine.settings()).clone();
        changed.system.dflash2.as_mut().unwrap().max_tokens = 4;
        assert!(matches!(
            engine.upload_settings(changed),
            Err(ExecError::SettingsError(_))
        ));
    }

    #[test]
    #[ignore = "requires a local GGUF in PIO_TEST_MODEL"]
    fn native_prefill_cancel_discards_cold_restored_and_warm_contexts() {
        use crate::engine::telemetry::HookListener;
        use crate::kv::{KvLoadSpec, KvSaveSpec};

        #[derive(Debug, Default)]
        struct CancelAtPrefill(AtomicBool);
        impl HookListener for CancelAtPrefill {
            fn on_event(&self, event: &HookEvent) {
                if matches!(event, HookEvent::SessionPrefillStart { .. }) {
                    self.0.store(true, Ordering::Release);
                }
            }
        }

        let engine = Engine::new();
        let mut settings = Settings::default();
        settings.system.ctx_size = Some(512);
        settings.system.batch_size = Some(32);
        settings.stopping.max_tokens = Some(128);
        settings.prompt.include_meta = Some(false);
        engine.upload_settings(settings).unwrap();
        engine
            .load_model(LoadRequest {
                model_path: test_model_path().expect("PIO_TEST_MODEL"),
                ..Default::default()
            })
            .unwrap();

        let listener = Arc::new(CancelAtPrefill::default());
        engine.hooks().register(listener.clone());
        let cancel = &listener.0;
        let first = SessionSpec {
            messages: vec![Message::user(" apple".repeat(210))],
            ..Default::default()
        };
        let mut strict = first.clone();
        strict.strict_request = Some(GenSpec {
            require_full_context: true,
            max_tokens: Some(8),
            speculative: Some(crate::backend::common::speculative::SpeculativeMode::Off),
            ..Default::default()
        });
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("saved.kv");
        let saved = engine.start_session(first.clone()).unwrap();
        saved.save_cache(KvSaveSpec::ToPath(path.clone())).unwrap();
        let mut restore = first.clone();
        restore.cache = Some(KvLoadSpec::Strict(path));
        restore.messages.push(Message::user(" winter".repeat(48)));
        for spec in [first.clone(), strict, restore] {
            cancel.store(false, Ordering::Release);
            let result = engine.start_session_cancellable(spec.clone(), cancel);
            assert!(matches!(result, Err(ExecError::Cancelled)), "{result:?}");
            let retry = engine.start_session(spec).unwrap();
            assert!(!retry.is_poisoned());
        }

        for (n, truncate) in [(48, false), (210, true)] {
            let suffix = vec![
                Message::assistant_structured("ok", None),
                Message::user(" winter".repeat(n)),
            ];
            let session = engine.start_session(first.clone()).unwrap();
            cancel.store(false, Ordering::Release);
            assert!(matches!(
                session.append_messages_cancellable(suffix.clone(), cancel),
                Err(ExecError::Cancelled)
            ));
            assert!(session.is_poisoned());
            assert!(session.save_cache(KvSaveSpec::InMemory).is_err());
            assert!(session.pull(GenSpec::default()).is_err());
            let fresh = engine.start_session(first.clone()).unwrap();
            assert_eq!(fresh.append_messages(suffix).unwrap() > 0, truncate);
        }
    }

    #[test]
    #[ignore = "requires a local GGUF in PIO_TEST_MODEL"]
    fn bounded_one_shot_allocates_native_kv_in_tiers() {
        use crate::kv::ContextBudget::{Demand, Fixed};
        let engine = Engine::new();
        let mut settings = Settings::default();
        settings.system.ctx_size = Some(4096);
        settings.system.gpu_layers = Some(0);
        engine.upload_settings(settings).unwrap();
        engine
            .load_model(LoadRequest {
                model_path: test_model_path().expect("PIO_TEST_MODEL"),
                ..Default::default()
            })
            .unwrap();
        for (budget, expected) in [
            (Fixed(Some(8)), 4096),
            (Demand(8), 512),
            (Demand(512), 1024),
            (Demand(1024), 2048),
            (Demand(4096), 4096),
        ] {
            let session = engine
                .start_with_context(
                    SessionSpec {
                        messages: vec![Message::user("Two plus two?")],
                        ..Default::default()
                    },
                    &AtomicBool::new(false),
                    false,
                    None,
                    None,
                    budget,
                )
                .unwrap();
            assert_eq!(session.allocated_context(), expected);
        }
    }

    #[test]
    #[ignore = "requires a local GGUF in PIO_TEST_MODEL"]
    fn turn_reserve_follows_each_cold_and_warm_cap() {
        let engine = Engine::new();
        let mut settings = Settings::default();
        settings.system.ctx_size = Some(512);
        settings.stopping.max_tokens = Some(128);
        settings.prompt.include_meta = Some(false);
        engine.upload_settings(settings).unwrap();
        engine
            .load_model(LoadRequest {
                model_path: test_model_path().expect("PIO_TEST_MODEL"),
                ..Default::default()
            })
            .unwrap();
        let engine = crate::backend::facade::Engine::LlamaCpp(engine);
        let cancel = AtomicBool::new(false);
        let start = |messages, cap| {
            engine
                .begin_cached_session(
                    SessionSpec {
                        messages,
                        ..Default::default()
                    },
                    &cancel,
                    false,
                    crate::kv::ContextBudget::Fixed(cap),
                    None,
                    None,
                )
                .unwrap()
        };
        let suffix = || {
            vec![
                Message::assistant_structured("ok", None),
                Message::user("next"),
            ]
        };
        for (n, cap, drops) in [
            (380, Some(32), false),
            (380, None, true),
            (300, Some(224), true),
            (300, None, false),
        ] {
            let first = vec![Message::user(" apple".repeat(n))];
            let mut all = first.clone();
            all.extend(suffix());
            let cold = start(all, cap);
            assert_eq!(cold.initial_messages_dropped() > 0, drops, "{n} {cap:?}");
            let warm = start(first, Some(32));
            let dropped = warm.begin_append(suffix(), &cancel, false, cap).unwrap();
            assert_eq!(dropped > 0, drops, "{n} {cap:?}");
        }
    }

    #[test]
    #[ignore = "requires a local GGUF in PIO_TEST_MODEL"]
    fn incremental_prefill_matches_synchronous_greedy_tokens() {
        let engine = Engine::new();
        let mut settings = Settings::default();
        settings.system.ctx_size = Some(512);
        settings.system.batch_size = Some(32);
        settings.stopping.max_tokens = Some(128);
        settings.prompt.include_meta = Some(false);
        engine.upload_settings(settings).unwrap();
        engine
            .load_model(LoadRequest {
                model_path: test_model_path().expect("PIO_TEST_MODEL"),
                ..Default::default()
            })
            .unwrap();
        assert!(engine.supports_cooperative_prefill());
        let cancel = AtomicBool::new(false);
        let generate = |session: &dyn BackendSession| {
            let mut puller = session
                .pull(GenSpec {
                    max_tokens: Some(6),
                    temperature: Some(0.0),
                    seed: Some(0),
                    ..Default::default()
                })
                .unwrap();
            let mut tokens = Vec::new();
            while let Some(event) = puller.next_event() {
                if let TokenEvent::Token(token) = event.unwrap() {
                    tokens.push(token.id);
                }
            }
            assert!(!tokens.is_empty());
            tokens
        };
        let finish = |session: &dyn BackendSession| {
            assert!(session.has_pending_prefill());
            assert!(session.prefill_step(&cancel).unwrap().is_pending());
            assert!(session.pull(GenSpec::default()).is_err());
            while session.prefill_step(&cancel).unwrap().is_pending() {}
            assert!(!session.has_pending_prefill());
        };
        let spec = SessionSpec {
            messages: vec![Message::user(" apple".repeat(210))],
            ..Default::default()
        };
        for n in [48, 210] {
            let sync = engine.start_session(spec.clone()).unwrap();
            let stepped = engine.begin_session(spec.clone(), &cancel).unwrap();
            finish(stepped.as_ref());
            assert_eq!(generate(sync.as_ref()), generate(stepped.as_ref()));
            let suffix = vec![
                Message::assistant_structured("ok", None),
                Message::user(" winter".repeat(n)),
            ];
            let dropped = sync.append_messages(suffix.clone()).unwrap();
            assert_eq!(stepped.begin_append(suffix, &cancel).unwrap(), dropped);
            finish(stepped.as_ref());
            assert_eq!(generate(sync.as_ref()), generate(stepped.as_ref()));
        }
    }

    #[test]
    #[ignore = "explicit pinned local strict-context/grammar qualification"]
    fn strict_native_preparation_rejects_before_prefill_and_preserves_state() {
        use crate::engine::telemetry::{HookEvent, HookListener};
        use std::sync::atomic::{AtomicUsize, Ordering};
        #[derive(Debug, Default)]
        struct Prefills(AtomicUsize);
        impl HookListener for Prefills {
            fn on_event(&self, event: &HookEvent) {
                if matches!(event, HookEvent::SessionPrefillStart { .. }) {
                    self.0.fetch_add(1, Ordering::SeqCst);
                }
            }
        }
        let engine = Engine::new();
        let mut settings = Settings::default();
        settings.system.ctx_size = Some(512);
        settings.system.batch_size = Some(64);
        settings.prompt.include_meta = Some(false);
        engine.upload_settings(settings).unwrap();
        engine
            .load_model(LoadRequest {
                model_path: std::env::var("PIO_TEST_MODEL")
                    .expect("explicit pinned model path")
                    .into(),
                model_params: crate::engine::ModelParamsInput {
                    gpu_layers: Some(99),
                },
                ..Default::default()
            })
            .unwrap();
        let prefills = Arc::new(Prefills::default());
        engine.hooks().register(prefills.clone());
        let mut request = GenSpec {
            require_full_context: true,
            max_tokens: Some(600),
            speculative: Some(crate::backend::common::speculative::SpeculativeMode::Off),
            ..Default::default()
        };
        let prepare = |request: GenSpec| {
            engine.start_session(SessionSpec {
                strict_request: Some(request),
                messages: vec![Message::user("Synthetic evidence")],
                thinking: crate::generation::ThinkingMode::Off,
                ..Default::default()
            })
        };
        assert!(matches!(
            prepare(request.clone()),
            Err(ExecError::ContextOverflow(_))
        ));
        assert_eq!(prefills.0.load(Ordering::SeqCst), 0);
        request.max_tokens = Some(16);
        request.grammar = Some(crate::backend::common::grammar::GrammarSpec::Regex(
            "[".into(),
        ));
        assert!(prepare(request.clone()).is_err());
        assert_eq!(prefills.0.load(Ordering::SeqCst), 0);
        request.grammar = Some(crate::backend::common::grammar::GrammarSpec::JsonObject);
        let session = prepare(request.clone()).unwrap();
        assert_eq!(prefills.0.load(Ordering::SeqCst), 1);
        assert!(BackendSession::as_kv_snapshot(session.as_ref()).is_none());
        assert!(session.save_cache(crate::kv::KvSaveSpec::InMemory).is_err());
        assert!(
            session
                .load_cache(crate::kv::KvLoadSpec::Lenient(std::path::PathBuf::from(
                    "must-not-open"
                )))
                .is_err()
        );
        assert!(
            session
                .append_messages(vec![Message::user("must not append")])
                .is_err()
        );
        session.pause();
        session.resume();
        let mut changed = request.clone();
        changed.max_tokens = Some(17);
        assert!(session.pull(changed).is_err());
        let mut pull = session.pull(request.clone()).unwrap();
        for event in pull.by_ref() {
            event.unwrap();
        }
        drop(pull);
        assert!(session.pull(request.clone()).is_err());
        let plain = engine
            .start_session(SessionSpec {
                messages: vec![Message::user("Legacy")],
                ..Default::default()
            })
            .unwrap();
        assert!(plain.pull(request).is_err());
    }

    // Helper: read model path from TEST_MODEL_PATH; return None if not set.
    fn test_model_path() -> Option<PathBuf> {
        // Set PIO_TEST_MODEL to a local GGUF to run the ignored smoke tests.
        // For the multimodal test, point it at a VLM text backbone, e.g.
        // Qwen3-VL-4B-Instruct-Q4_K_M.gguf.
        std::env::var("PIO_TEST_MODEL").ok().map(Into::into)
    }

    // Ignored by default: requires a local GGUF model.
    #[test]
    #[ignore]
    fn load_model_from_env() -> Result<(), Box<dyn std::error::Error>> {
        let Some(model_path) = test_model_path() else {
            return Ok(());
        };
        let e = Engine::new();
        e.load_model(LoadRequest {
            model_path,
            ..Default::default()
        })?;
        assert!(e.is_model_loaded());
        assert!(e.capabilities().contains(Capabilities::TEXT));
        Ok(())
    }

    // Ignored by default: end-to-end prompt → tokens pull.
    #[test]
    #[ignore]
    fn simple_generation_smoke() -> Result<(), Box<dyn std::error::Error>> {
        let Some(model_path) = test_model_path() else {
            return Ok(());
        };
        let e = Engine::new();
        // Keep context small to avoid large KV allocations on CI/dev
        let mut s = Settings::default();
        s.system.ctx_size = Some(512);
        s.system.batch_size = Some(16);
        s.system.threads = Some(2);
        s.system.threads_batch = Some(2);
        e.upload_settings(s)?;
        e.load_model(LoadRequest {
            model_path,
            ..Default::default()
        })?;

        let msgs = vec![Message {
            name: None,
            tool_call_id: None,
            role: "user".into(),
            body: MessageBody::Content {
                content: MessageContent::SingleText("Hello".into()),
            },
        }];
        let s = e.start_session(SessionSpec {
            messages: msgs,
            ..Default::default()
        })?;
        let mut puller = s.pull(GenSpec {
            max_tokens: Some(1000),
            ..Default::default()
        })?;

        let mut got_any = false;
        let mut steps = 0u32;
        let mut result = String::with_capacity(1024); // preallocate a bit
        for ev in puller.by_ref() {
            steps += 1;
            match ev? {
                TokenEvent::Token(tok) if !tok.text.is_empty() => {
                    got_any = true;
                    result.push_str(tok.text.as_str());
                }
                TokenEvent::Eos | TokenEvent::Stopped => break,
                TokenEvent::Paused => continue,
                _ => {}
            }
            if steps > 128 {
                break;
            }
        }
        assert!(got_any, "no tokens produced");
        Ok(())
    }

    fn test_mmproj_path() -> Option<PathBuf> {
        // Set PIO_TEST_MMPROJ to the matching mmproj GGUF for the VLM, e.g.
        // mmproj-Qwen3VL-4B-Instruct-F16.gguf.
        std::env::var("PIO_TEST_MMPROJ").ok().map(Into::into)
    }

    /// Resolve the test image. Prefer an explicit `PIO_TEST_IMAGE`; otherwise
    /// synthesize a deterministic fixture (a solid blue disc on white) so the
    /// multimodal smoke test is self-contained — no committed binary, no
    /// external asset. Returns the path plus a guard that keeps the tempdir
    /// alive for the duration of the test.
    fn test_image_path() -> Option<(PathBuf, Option<tempfile::TempDir>)> {
        if let Ok(p) = std::env::var("PIO_TEST_IMAGE") {
            return Some((p.into(), None));
        }
        let dir = tempfile::tempdir().ok()?;
        let path = dir.path().join("blue_circle.png");
        let (w, h) = (256u32, 256u32);
        let (cx, cy, r) = (w as f32 / 2.0, h as f32 / 2.0, 90.0_f32);
        let mut img = image::RgbImage::from_pixel(w, h, image::Rgb([255, 255, 255]));
        for y in 0..h {
            for x in 0..w {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                if dx * dx + dy * dy <= r * r {
                    img.put_pixel(x, y, image::Rgb([20, 60, 220]));
                }
            }
        }
        img.save(&path).ok()?;
        Some((path, Some(dir)))
    }

    /// Minimal MTMD smoke test: load mmproj, run one image+text turn.
    #[test]
    #[ignore]
    fn multimodal_image_smoke() -> Result<(), Box<dyn std::error::Error>> {
        use crate::types::message::{MessageChunk, Url};
        let (Some(model_path), Some(mmproj_path), Some((image_path, _img_guard))) =
            (test_model_path(), test_mmproj_path(), test_image_path())
        else {
            eprintln!(
                "set PIO_TEST_MODEL and PIO_TEST_MMPROJ (and optionally PIO_TEST_IMAGE) to run this test"
            );
            return Ok(());
        };

        let e = Engine::new();
        let mut s = Settings::default();
        s.system.ctx_size = Some(512);
        s.system.batch_size = Some(16);
        s.system.threads = Some(2);
        s.system.threads_batch = Some(2);
        e.upload_settings(s)?;
        e.load_model(LoadRequest {
            model_path,
            mmproj_path: Some(mmproj_path),
            ..Default::default()
        })?;
        // IMAGES capability is set only when the mmproj validates against the
        // model at load time — proving the projector is wired, not stubbed.
        assert!(e.does_model_support_images());

        // Only enforce the keyword assertion against the deterministic
        // built-in fixture (a blue disc on white); an external PIO_TEST_IMAGE
        // could depict anything.
        let using_builtin_fixture = std::env::var("PIO_TEST_IMAGE").is_err();

        let img_url = format!("file://{}", image_path.display());
        let msgs = vec![Message {
            name: None,
            tool_call_id: None,
            role: "user".into(),
            body: MessageBody::Content {
                content: MessageContent::MultipleChunks(vec![
                    MessageChunk::Text {
                        text: "What shape and what color is in this image? Answer in one short sentence.".into(),
                    },
                    MessageChunk::ImageUrl {
                        image_url: Url { url: img_url },
                    },
                ]),
            },
        }];

        let s = e.start_session(SessionSpec {
            messages: msgs,
            ..Default::default()
        })?;
        let mut puller = s.pull(GenSpec {
            max_tokens: Some(128),
            ..Default::default()
        })?;

        let mut saw_media = false;
        let mut got_any = false;
        let mut steps = 0u32;
        let mut result = String::with_capacity(1024); // preallocate a bit
        for ev in puller.by_ref() {
            steps += 1;
            match ev? {
                TokenEvent::Token(tok) if !tok.text.is_empty() => {
                    result.push_str(tok.text.as_str());
                    got_any = true;
                }
                TokenEvent::MediaBoundary(_) => {
                    saw_media = true;
                }
                TokenEvent::Eos | TokenEvent::Stopped => break,
                TokenEvent::Paused => continue,
                _ => {}
            }
            if steps > 128 {
                break;
            }
        }
        println!("VLM answer: {}", result);
        assert!(saw_media, "no media boundary observed");
        assert!(got_any, "no tokens produced");
        if using_builtin_fixture {
            let lc = result.to_lowercase();
            assert!(
                lc.contains("blue"),
                "expected the model to mention the blue color of the fixture; got: {result}"
            );
            assert!(
                lc.contains("circle") || lc.contains("round") || lc.contains("disc"),
                "expected the model to mention the round shape of the fixture; got: {result}"
            );
        }
        Ok(())
    }
    #[test]
    #[ignore]
    fn kv_cache_persist_and_reload() -> Result<(), Box<dyn std::error::Error>> {
        use tempfile::NamedTempFile;
        let Some(model_path) = test_model_path() else {
            return Ok(());
        };

        // Phase 1: engine A loads, generates, and saves a KV cache (from a fresh session)
        let e1 = Engine::new();
        let mut s = Settings::default();
        s.system.ctx_size = Some(512);
        s.system.batch_size = Some(16);
        s.system.threads = Some(2);
        s.system.threads_batch = Some(2);
        e1.upload_settings(s)?;
        e1.load_model(LoadRequest {
            model_path: model_path.clone(),
            ..Default::default()
        })?;

        // Generate briefly to confirm engine is healthy
        let msgs = vec![Message {
            name: None,
            tool_call_id: None,
            role: "user".into(),
            body: MessageBody::Content {
                content: MessageContent::SingleText("Hello".into()),
            },
        }];
        let s_gen = e1.start_session(SessionSpec {
            messages: msgs.clone(),
            ..Default::default()
        })?;
        let mut p = s_gen.pull(GenSpec {
            max_tokens: Some(8),
            ..Default::default()
        })?;
        let mut seen = 0usize;
        for ev in p.by_ref() {
            if matches!(ev?, TokenEvent::Token(_)) {
                seen += 1;
                if seen >= 2 {
                    break;
                }
            }
        }
        assert!(seen >= 1);

        // Create a fresh session with same messages and save its KV (post-prefill)
        let s_cache = e1.start_session(SessionSpec {
            messages: msgs.clone(),
            ..Default::default()
        })?;
        let tmp = NamedTempFile::new()?;
        let kv_path = tmp.path().to_path_buf();
        let snap = s_cache.save_cache(crate::kv::KvSaveSpec::ToPath(kv_path.clone()))?;
        assert!(snap.tokens_covered > 0);

        drop(s_gen);
        drop(s_cache);
        drop(e1); // simulate engine shutdown

        // Phase 2: engine B loads, starts a session, and applies the saved KV cache
        let e2 = Engine::new();
        let mut s2 = Settings::default();
        s2.system.ctx_size = Some(512);
        s2.system.batch_size = Some(16);
        s2.system.threads = Some(2);
        s2.system.threads_batch = Some(2);
        e2.upload_settings(s2)?;
        e2.load_model(LoadRequest {
            model_path,
            ..Default::default()
        })?;
        let s2 = e2.start_session(SessionSpec {
            messages: msgs,
            ..Default::default()
        })?;
        let report = s2.load_cache(crate::kv::KvLoadSpec::Strict(kv_path.clone()))?;
        assert!(report.loaded, "kv cache failed to load strictly");
        let repeated = s2.save_cache(crate::kv::KvSaveSpec::InMemory)?;
        assert_eq!(repeated.tokens_covered, snap.tokens_covered);
        assert_eq!(repeated.meta.transcript_sha256, snap.meta.transcript_sha256);

        let mut puller = s2.pull(GenSpec {
            max_tokens: Some(4),
            ..Default::default()
        })?;
        assert!(puller.any(|e| matches!(e, Ok(TokenEvent::Token(_)))));
        drop(puller);
        assert!(
            !s2.load_cache(crate::kv::KvLoadSpec::Lenient(kv_path.clone()))?
                .loaded
        );
        let decoded = NamedTempFile::new()?;
        let path = decoded.path().to_owned();
        let saved = s2.save_cache(crate::kv::KvSaveSpec::ToPath(path.clone()))?;
        let report = s2.load_cache(crate::kv::KvLoadSpec::Strict(path))?;
        assert_eq!(report.tokens_covered, saved.tokens_covered);
        let other = e2.start_session(SessionSpec {
            messages: vec![Message::user("World")],
            ..Default::default()
        })?;
        let before = other.save_cache(crate::kv::KvSaveSpec::InMemory)?;
        let declined = other.load_cache(crate::kv::KvLoadSpec::Lenient(kv_path.clone()))?;
        assert!(!declined.loaded);
        assert!(matches!(
            other.load_cache(crate::kv::KvLoadSpec::Strict(kv_path)),
            Err(ExecError::KvIncompatible(_))
        ));
        let after = other.save_cache(crate::kv::KvSaveSpec::InMemory)?;
        assert_eq!(before.meta.transcript_sha256, after.meta.transcript_sha256);
        assert_eq!(before.tokens_covered, after.tokens_covered);
        Ok(())
    }

    /// Verify that generation stops at or before max_tokens.
    #[test]
    #[ignore]
    fn generation_respects_max_tokens() -> Result<(), Box<dyn std::error::Error>> {
        let Some(model_path) = test_model_path() else {
            return Ok(());
        };
        let e = Engine::new();
        let mut s = Settings::default();
        s.system.ctx_size = Some(512);
        s.system.batch_size = Some(16);
        s.system.threads = Some(2);
        s.system.threads_batch = Some(2);
        e.upload_settings(s)?;
        e.load_model(LoadRequest {
            model_path,
            ..Default::default()
        })?;

        let msgs = vec![Message {
            name: None,
            tool_call_id: None,
            role: "user".into(),
            body: MessageBody::Content {
                content: MessageContent::SingleText("Hello".into()),
            },
        }];
        let session = e.start_session(SessionSpec {
            messages: msgs,
            ..Default::default()
        })?;
        let mut puller = session.pull(GenSpec {
            max_tokens: Some(5),
            ..Default::default()
        })?;

        let mut token_count = 0usize;
        for ev in puller.by_ref() {
            match ev? {
                TokenEvent::Token(_) => token_count += 1,
                TokenEvent::Eos | TokenEvent::Stopped => break,
                _ => {}
            }
        }
        assert!(
            token_count <= 5,
            "expected at most 5 tokens, got {}",
            token_count
        );
        Ok(())
    }

    /// Verify that calling stop() on the session yields TokenEvent::Stopped.
    #[test]
    #[ignore]
    fn generation_stop_flag() -> Result<(), Box<dyn std::error::Error>> {
        let Some(model_path) = test_model_path() else {
            return Ok(());
        };
        let e = Engine::new();
        let mut s = Settings::default();
        s.system.ctx_size = Some(512);
        s.system.batch_size = Some(16);
        s.system.threads = Some(2);
        s.system.threads_batch = Some(2);
        e.upload_settings(s)?;
        e.load_model(LoadRequest {
            model_path,
            ..Default::default()
        })?;

        let msgs = vec![Message {
            name: None,
            tool_call_id: None,
            role: "user".into(),
            body: MessageBody::Content {
                content: MessageContent::SingleText("Hello".into()),
            },
        }];
        let session = e.start_session(SessionSpec {
            messages: msgs,
            ..Default::default()
        })?;
        let mut puller = session.pull(GenSpec {
            max_tokens: Some(1000),
            ..Default::default()
        })?;

        // Consume first token then request stop
        let mut got_first = false;
        let mut got_stopped = false;
        for ev in puller.by_ref() {
            match ev? {
                TokenEvent::Token(_) if !got_first => {
                    got_first = true;
                    session.stop();
                }
                TokenEvent::Stopped => {
                    got_stopped = true;
                    break;
                }
                TokenEvent::Eos => break,
                _ => {}
            }
        }
        assert!(got_first, "should have produced at least one token");
        assert!(got_stopped, "should have received TokenEvent::Stopped");
        Ok(())
    }

    /// Pulling twice from the same session should fail with "session already consumed".
    #[test]
    #[ignore]
    fn session_consumed_on_pull() -> Result<(), Box<dyn std::error::Error>> {
        let Some(model_path) = test_model_path() else {
            return Ok(());
        };
        let e = Engine::new();
        let mut s = Settings::default();
        s.system.ctx_size = Some(512);
        s.system.batch_size = Some(16);
        s.system.threads = Some(2);
        s.system.threads_batch = Some(2);
        e.upload_settings(s)?;
        e.load_model(LoadRequest {
            model_path,
            ..Default::default()
        })?;

        let msgs = vec![Message {
            name: None,
            tool_call_id: None,
            role: "user".into(),
            body: MessageBody::Content {
                content: MessageContent::SingleText("Hello".into()),
            },
        }];
        let session = e.start_session(SessionSpec {
            messages: msgs,
            ..Default::default()
        })?;

        // First pull should succeed
        let _puller = session.pull(GenSpec::default())?;

        // Second pull should fail — state was consumed
        match session.pull(GenSpec::default()) {
            Err(err) => {
                let msg = format!("{}", err);
                assert!(
                    msg.contains("session already consumed"),
                    "unexpected error: {}",
                    msg
                );
            }
            Ok(_) => panic!("expected error on second pull, but got Ok"),
        }
        Ok(())
    }

    // ─── ADR-0036 capability smoke: vlm-llama ────────────────────────────────

    /// PERMANENT capability-smoke for the `vlm-llama` capability (ADR-0036).
    ///
    /// Drives the llama VLM path (model GGUF + matching `mmproj`) on the
    /// committed fixture `tools/vlm_parity/cat.png` with a fixed prompt, then
    /// asserts the caption objectively contains "cat" (SSS) and writes the
    /// caption to `target/captest/` (SSS+). Prints exactly one marker line:
    ///   - present: `CAPTEST vlm-llama RUN caption=…`
    ///   - absent:  `CAPTEST vlm-llama SKIP <reason>` (then returns — no fail)
    ///
    /// `#[ignore]` keeps it out of the default `cargo test`; the runner
    /// (`scripts/verify-capabilities.sh`) invokes it with `--include-ignored`
    /// and the model present.
    #[test]
    #[ignore]
    fn captest_vlm_caption() -> Result<(), Box<dyn std::error::Error>> {
        use crate::types::message::{MessageChunk, Url};

        // Fixed model location (ADR-0036 runner probe): the VLM GGUF + mmproj
        // live under ~/models/qwen3-vl-4b-gguf/.
        let model_dir = dirs::home_dir()
            .map(|h| h.join("models/qwen3-vl-4b-gguf"))
            .unwrap_or_default();
        let model_path = model_dir.join("Qwen3VL-4B-Instruct-Q4_K_M.gguf");
        let mmproj_path = model_dir.join("mmproj-Qwen3VL-4B-Instruct-F16.gguf");
        // Committed reproducible fixture (CWD = crate dir `pio-core/`).
        let image_path = PathBuf::from("../tools/vlm_parity/cat.png");

        if !model_path.exists() || !mmproj_path.exists() {
            println!(
                "CAPTEST vlm-llama SKIP model absent at {}",
                model_dir.display()
            );
            return Ok(());
        }
        if !image_path.exists() {
            println!(
                "CAPTEST vlm-llama SKIP fixture absent: {}",
                image_path.display()
            );
            return Ok(());
        }
        let image_abs = std::fs::canonicalize(&image_path)?;

        let e = Engine::new();
        let mut s = Settings::default();
        s.system.ctx_size = Some(2048);
        s.system.batch_size = Some(512);
        s.sampling.temperature = Some(0.0);
        e.upload_settings(s)?;
        e.load_model(LoadRequest {
            model_path,
            mmproj_path: Some(mmproj_path),
            ..Default::default()
        })?;
        // IMAGES capability is set only when the mmproj validates against the
        // model at load — proving the projector is wired, not stubbed.
        assert!(
            e.does_model_support_images(),
            "vlm-llama: bundle must advertise IMAGES (mmproj wired)"
        );

        let msgs = vec![Message {
            name: None,
            tool_call_id: None,
            role: "user".into(),
            body: MessageBody::Content {
                content: MessageContent::MultipleChunks(vec![
                    MessageChunk::Text {
                        text: "Describe this image in one short sentence.".into(),
                    },
                    MessageChunk::ImageUrl {
                        image_url: Url {
                            url: format!("file://{}", image_abs.display()),
                        },
                    },
                ]),
            },
        }];

        let session = e.start_session(SessionSpec {
            messages: msgs,
            ..Default::default()
        })?;
        let mut puller = session.pull(GenSpec {
            max_tokens: Some(64),
            temperature: Some(0.0),
            ..Default::default()
        })?;

        let mut caption = String::new();
        let mut steps = 0u32;
        for ev in puller.by_ref() {
            steps += 1;
            match ev? {
                TokenEvent::Token(tok) if !tok.text.is_empty() => {
                    caption.push_str(tok.text.as_str());
                }
                TokenEvent::Eos | TokenEvent::Stopped => break,
                TokenEvent::Paused => continue,
                _ => {}
            }
            if steps > 256 {
                break;
            }
        }
        let caption = caption.trim().to_string();

        // SSS+: inspectable artifact under target/captest/ (CWD = pio-core/).
        let arti_dir = PathBuf::from("../target/captest");
        let _ = std::fs::create_dir_all(&arti_dir);
        let _ = std::fs::write(arti_dir.join("vlm-llama.caption.txt"), &caption);

        // SSS: objective metric — the caption must mention a cat.
        let lc = caption.to_lowercase();
        assert!(
            lc.contains("cat") || lc.contains("kitten") || lc.contains("feline"),
            "vlm-llama: caption must mention a cat, got: {caption:?}"
        );

        println!("\nCAPTEST vlm-llama RUN caption={caption:?}");
        Ok(())
    }

    /// Embedder with empty input should return Ok(vec![]).
    #[test]
    #[ignore]
    fn embedder_empty_input() -> Result<(), Box<dyn std::error::Error>> {
        let Some(model_path) = test_model_path() else {
            return Ok(());
        };
        let e = Engine::new();
        e.load_model(LoadRequest {
            model_path: model_path.clone(),
            ..Default::default()
        })?;
        // Load embedder with the same model path (may or may not support it,
        // but the empty-input short-circuit should fire before backend errors)
        let _ = e.load_embedder(EmbedLoadRequest {
            model_path,
            kind: None,
        });

        let result = e.generate_embeddings(&[])?;
        assert!(result.is_empty(), "expected empty vec for empty input");
        Ok(())
    }
}
