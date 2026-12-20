use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::backend::Engine;
use crate::residency::ResidencyInventory;
use crate::residency_policy::ResidencyPolicy;
use crate::utilities::UtilityWorker;

use super::ChatRuntime;
use super::ControllerConfig;
use super::metrics::ControllerMetrics;

/// Turns pin weights before their chat is visible to the controller.
/// Both eviction paths reserve u64::MAX for exclusive access.
#[derive(Default)]
pub(crate) struct ControllerResidency {
    pub(super) ready: AtomicBool,
    pub(crate) embedding_width: std::sync::atomic::AtomicUsize,
    #[cfg(feature = "llama-prompt-lookup")]
    pub(super) llama_backend: AtomicBool,
    active_turns: AtomicU64,
    #[cfg(feature = "backend-llamacpp")]
    spare_generation_plus_one_or_zero: AtomicU64,
}

impl ControllerResidency {
    #[cfg(feature = "llama-prompt-lookup")]
    pub(crate) fn is_llama_backend(&self) -> bool {
        self.llama_backend.load(Ordering::Acquire)
    }

    #[cfg(feature = "backend-llamacpp")]
    pub(crate) fn spare_generation(&self) -> Option<u64> {
        self.spare_generation_plus_one_or_zero
            .load(Ordering::Acquire)
            .checked_sub(1)
    }

    pub(crate) fn pin(&self) -> crate::Result<()> {
        self.active_turns
            .fetch_update(Ordering::Acquire, Ordering::Relaxed, |n| {
                n.checked_add(1).filter(|v| *v < u64::MAX)
            })
            .map(|_| ())
            .map_err(|_| crate::Error::Busy)
    }

    pub(crate) fn unpin(&self) {
        self.active_turns.fetch_sub(1, Ordering::Release);
    }

    #[cfg(feature = "backend-llamacpp")]
    pub(crate) fn sole_pin(&self) -> bool {
        self.active_turns.load(Ordering::Acquire) == 1
    }

    pub(crate) fn idle(&self) -> bool {
        self.active_turns.load(Ordering::Acquire) == 0
    }

    pub(crate) fn claim_unload(&self) -> crate::Result<UnloadClaim<'_>> {
        self.active_turns
            .compare_exchange(0, u64::MAX, Ordering::Acquire, Ordering::Relaxed)
            .map_err(|_| crate::Error::Busy)?;
        Ok(UnloadClaim(self))
    }
}

pub(crate) struct UnloadClaim<'a>(&'a ControllerResidency);

impl Drop for UnloadClaim<'_> {
    fn drop(&mut self) {
        self.0.active_turns.store(0, Ordering::Release);
    }
}

#[cfg(feature = "backend-llamacpp")]
#[derive(Default)]
pub(super) struct SpareSlot(Option<crate::backend::llama::SpareContext>);

#[cfg(feature = "backend-llamacpp")]
impl SpareSlot {
    pub(super) fn prepared(&self, tokens: Option<usize>) -> bool {
        self.0
            .as_ref()
            .is_some_and(|spare| tokens.is_none() || spare.warmed == tokens)
    }

    pub(super) fn occupied(&self) -> bool {
        self.0.is_some()
    }

    pub(super) fn retain(
        &mut self,
        model: &ControllerResidency,
        generation: u64,
        spare: crate::backend::llama::SpareContext,
    ) -> bool {
        debug_assert!(!self.occupied());
        let Some(epoch) = generation.checked_add(1) else {
            return false;
        };
        self.0 = Some(spare);
        model
            .spare_generation_plus_one_or_zero
            .store(epoch, Ordering::Release);
        true
    }

    pub(super) fn take(
        &mut self,
        model: &ControllerResidency,
    ) -> Option<(u64, crate::backend::llama::SpareContext)> {
        self.0.as_ref()?;
        let generation = model.spare_generation();
        model
            .spare_generation_plus_one_or_zero
            .store(0, Ordering::Release);
        generation.zip(self.0.take())
    }
}

/// Mutable controller thread bundle (engine + sessions + cached caps).
pub struct ControllerState {
    pub(super) cache: crate::kv::Cache,
    pub(super) cache_model: Option<[u8; 32]>,
    #[cfg(feature = "backend-llamacpp")]
    pub(super) spare_context: SpareSlot,
    #[cfg(feature = "backend-llamacpp")]
    pub(super) reuse_queue: Option<super::queue::Queue>,
    #[cfg(feature = "backend-llamacpp")]
    pub(super) pressure_allows_spare: bool,
    pub(super) engine: Engine,
    pub(super) chats: HashMap<String, ChatRuntime>,
    pub(super) model: Arc<ControllerResidency>,
    pub(super) residency: ResidencyInventory,
    pub(super) residency_policy: ResidencyPolicy,
    pub(super) caps: crate::backend::caps::BackendCaps,
    pub(super) request_caps: Option<crate::model::RequestCapabilities>,
    /// Auxiliary runtimes — the embedder today — on their own thread.
    ///
    /// Not on `engine`, deliberately. A helper owned by the active generation
    /// backend can only exist where that backend implements it, which is why
    /// an MLX chat model could not have a llama.cpp embedder beside it. And a
    /// helper *called* on this thread stops chat token scheduling for as long
    /// as it runs. See [`crate::utilities`].
    pub(super) utilities: UtilityWorker,
    pub(super) config: ControllerConfig,
    pub(super) metrics: Arc<ControllerMetrics>,
    /// Whole-model on-disk byte size of the currently-loaded primary LLM,
    /// captured from `metadata().len()` at `LoadModel` time. Feeds the
    /// flock fit gate via `RuntimeSnapshot::loaded_model_file_bytes` so a
    /// peer can advertise the real footprint of what it has loaded.
    /// `None` when no model is loaded, or when the model path is a directory
    /// bundle (MLX/ONNX) whose file size isn't a single `metadata().len()`
    /// — honest `None` over a fabricated number (ADR doctrine).
    pub(super) loaded_model_file_bytes: Option<u64>,
    /// Unix seconds of the last observed LLM activity (a chat generating
    /// or a session starting). Drives keepwarm idle-unload — the
    /// residency slot's `last_used` reflects load time, not chat time.
    pub(super) last_llm_activity_unix: i64,
    /// Residency identity (name, estimated MB) of an LLM that keepwarm
    /// idle-unloaded, so wake-on-demand can re-admit the same runtime.
    pub(super) idle_unloaded_llm: Option<(String, u64)>,
    pub(super) last_background_start: Option<Instant>,
    pub(super) spent_deferral: Option<Instant>,
    /// When residency maintenance last ran.
    ///
    /// The tick pulls one token per call, so anything it does unconditionally
    /// runs at token frequency. Memory-pressure probing and idle eviction are
    /// housekeeping measured in seconds; doing them per token cost about a
    /// sixth of decode throughput.
    pub(super) last_maintenance: Option<Instant>,
}

impl Drop for ControllerState {
    fn drop(&mut self) {
        self.release_spare();
        self.model.ready.store(false, Ordering::Release);
    }
}

impl ControllerState {
    #[allow(dead_code)]
    pub(crate) fn new(config: ControllerConfig) -> Self {
        Self::with_engine(Engine::new(), config)
    }

    /// As [`Self::new`], but over an engine the caller built.
    ///
    /// The seam tests use to run the controller against a scripted backend.
    pub(crate) fn with_engine(engine: Engine, config: ControllerConfig) -> Self {
        Self::with_engine_and_utilities(engine, config, UtilityWorker::spawn())
    }

    /// As [`Self::with_engine`], over a utility worker the caller built.
    ///
    /// The seam a test needs to install a helper that is deliberately slow.
    /// Proving that chat scheduling survives a busy helper is impossible
    /// against the real embedder: it is either fast, or absent.
    pub(crate) fn with_engine_and_utilities(
        mut engine: Engine,
        config: ControllerConfig,
        utilities: UtilityWorker,
    ) -> Self {
        let caps = engine.backend_caps();
        Self {
            cache: Default::default(),
            cache_model: None,
            #[cfg(feature = "backend-llamacpp")]
            spare_context: Default::default(),
            #[cfg(feature = "backend-llamacpp")]
            reuse_queue: None,
            #[cfg(feature = "backend-llamacpp")]
            pressure_allows_spare: false,
            engine,
            chats: HashMap::new(),
            model: Arc::default(),
            residency: ResidencyInventory::default(),
            residency_policy: ResidencyPolicy::default(),
            caps,
            request_caps: None,
            utilities,
            config,
            metrics: Arc::new(ControllerMetrics::default()),
            loaded_model_file_bytes: None,
            last_llm_activity_unix: chrono::Utc::now().timestamp(),
            idle_unloaded_llm: None,
            last_background_start: None,
            spent_deferral: None,
            last_maintenance: None,
        }
    }

    /// On-disk byte size of `path` for a regular file, or `None` for a
    /// directory bundle (MLX safetensors / ONNX dir) or an unreadable path.
    /// Mirrors the `metadata()` read the engine already does at load
    /// (`gen2::engine::validate_model_file`); we keep only the file case so
    /// the number is real, never a partial directory total.
    pub(super) fn model_file_bytes_of(path: &std::path::Path) -> Option<u64> {
        let md = std::fs::metadata(path).ok()?;
        if md.is_dir() {
            return None;
        }
        Some(md.len())
    }

    pub(super) fn release_spare(&mut self) {
        #[cfg(feature = "backend-llamacpp")]
        {
            drop(self.spare_context.take(&self.model));
        }
    }

    pub(super) fn max_active_chats(&self) -> usize {
        self.config.max_active_chats
    }

    pub(super) fn generation_timeout(&self) -> Duration {
        self.config.generation_timeout
    }

    pub(super) fn tick_idle(&self) -> Duration {
        self.config.tick_idle
    }
}

#[cfg(test)]
mod tests {
    use super::{ControllerConfig, ControllerState};
    use crate::controller::ControllerMetricsSnapshot;

    #[test]
    fn new_controller_state_has_no_active_chats() {
        let state = ControllerState::new(ControllerConfig::default());
        assert!(state.chats.is_empty());
        assert_eq!(state.residency.loaded_runtime_count(), 0);
        assert!(state.residency_policy.llm_swap_requires_unload);
    }

    #[test]
    fn new_controller_state_metrics_start_at_zero() {
        let state = ControllerState::new(ControllerConfig::default());
        assert_eq!(
            state.metrics.snapshot(),
            ControllerMetricsSnapshot::default()
        );
    }
}
