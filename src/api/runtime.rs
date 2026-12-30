//! [`Runtime`] — what owns this machine's inference resources.
//!
//! The happy path needs no runtime at all:
//!
//! ```no_run
//! fn main() -> gen2::Result<()> {
//!     let model = gen2::load("qwen3-8b.gguf")?;
//!
//!     println!(
//!         "{}",
//!         model.generate("Why is the sky blue?").text()?
//!     );
//!
//!     Ok(())
//! }
//! ```
//!
//! A generation is configured on the builder [`Model::generate`] returns:
//!
//! ```no_run
//! # let model = gen2::load("qwen3-8b.gguf")?;
//! let response = model
//!     .generate("Write a haiku about local inference")
//!     .temperature(0.8)
//!     .max_tokens(64)
//!     .run()?;
//!
//! println!("{}", response.text());
//! println!("{:?}", response.usage());
//! # Ok::<(), gen2::Error>(())
//! ```
//!
//! Hold a [`Runtime`] yourself to load more than one model, or to reach a
//! remote OpenAI-compatible endpoint the same way:
//!
//! ```no_run
//! use gen2::Runtime;
//!
//! let runtime = Runtime::new()?;
//! let local = runtime.load("qwen3-8b.gguf")?;
//! let remote = runtime
//!     .openai()
//!     .base_url("http://localhost:11434/v1")
//!     .model("qwen3:8b")
//!     .connect()?;
//!
//! for model in [&local, &remote] {
//!     println!("{}", model.generate("hello").text()?);
//! }
//! # Ok::<(), gen2::Error>(())
//! ```

use std::collections::HashMap;
mod admission;
mod loading;
pub(crate) mod resident;
pub(crate) mod route;
use loading::{Admission, LoadKey};
pub(crate) mod host;
pub(crate) mod planning;
pub use admission::{AdmissionChecks, AdmissionLedger, LocalAdmissionReport};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::controller::ControllerConfig;
use crate::engine::Settings;
use crate::hardware::HardwareProfile;

use super::engine::{Engine, EngineBuilder};
use super::error::{Error, Result};
use super::fit;
use super::model::{Model, ModelId, ModelSourceKind};

/// Owns backends, loaded weights, and the registry of models built on them.
///
/// Cheap to clone; every clone is the same runtime. Dropping the last handle
/// — and the last [`Model`] from it — shuts the backends down.
///
/// # What a runtime is
///
/// Each loaded model runs on its own controller loop: a runtime with N models
/// holds N engines. Weights are a cache the runtime manages (api_spec.md
/// §4.2): a [`Model`] handle stays valid after its weights are evicted —
/// by [`Runtime::evict`], or automatically when loading or restoring
/// another model would exceed the memory budget, least recently used first by default
/// — and its next turn restores them. The controls are on this type and
/// documented as advanced (§4.5); the types they return are under
/// [`gen2::advanced::runtime`](crate::advanced::runtime).
#[derive(Clone)]
pub struct Runtime {
    inner: Arc<RuntimeInner>,
}

/// Shared state behind every handle to one runtime.
pub(crate) struct RuntimeInner {
    scheduler: crate::controller::Scheduling,
    kv_cache: crate::kv::Cache,
    catalog: Arc<Vec<planning::Candidate>>,
    pub(crate) history: Option<Arc<crate::planning::History>>,
    config: ControllerConfig,
    settings: Settings,
    /// Every model loaded so far, by id. Entries are never removed: a
    /// [`Model`] carries its own `Arc` to the same entry, and an evicted
    /// model keeps its entry so it can be restored.
    models: Mutex<HashMap<ModelId, Arc<Loaded>>>,
    image_models: Mutex<HashMap<ModelId, Arc<crate::image::Entry>>>,
    next_id: AtomicU64,
    next_load: AtomicU64,
    /// Serializes budget checks and publication. Loads run with a reservation.
    admission: Mutex<()>,
    pending: Mutex<Vec<Arc<loading::Pending>>>,
    dynamic_kv: bool,
    cost_based_eviction: bool,
    /// Models evicted to make room, over the runtime's life.
    evictions: AtomicU64,
    /// Reservations remain live until the decision worker drops its session.
    decision_reserved_mb: AtomicU64,
    decision_models: Mutex<Vec<crate::decision::DecisionMonitor>>,
    speech_reserved_mb: AtomicU64,
    speech_models: Mutex<Vec<crate::speech::SpeechMonitor>>,
    diarization_reserved_mb: AtomicU64,
    diarization_models: Mutex<Vec<crate::diarization::Monitor>>,
    working_memory_reserved_mb: AtomicU64,
    utility_reserved_mb: AtomicU64,
    #[cfg(feature = "resource-audit")]
    _owner: crate::advanced::ownership::Owner,
}

/// Peak working memory for a native host operation sharing this Runtime's ledger.
/// Own this guard until all associated work/buffers actually return and drop.
/// Cancellation acknowledgement alone does not release the reservation.
#[must_use = "Hold the reservation through actual worker and buffer teardown"]
pub struct WorkingMemoryReservation {
    resource: Resource,
    inner: Arc<RuntimeInner>,
    mb: u64,
    #[cfg(feature = "resource-audit")]
    _owner: crate::advanced::ownership::Owner,
}

impl WorkingMemoryReservation {
    pub(super) fn grow_to(&mut self, target_mb: u64) -> Result<()> {
        let extra_mb = target_mb.saturating_sub(self.mb);
        let runtime = Runtime {
            inner: self.inner.clone(),
        };
        runtime.charge(self.resource, extra_mb, || Error::ResourceLimit {
            requested_mb: target_mb,
        })?;
        self.mb += extra_mb;
        Ok(())
    }

    pub(super) fn split_off(&mut self, mb: u64) -> Self {
        assert!(mb > 0 && mb < self.mb);
        self.mb -= mb;
        Self {
            resource: self.resource,
            inner: self.inner.clone(),
            mb,
            #[cfg(feature = "resource-audit")]
            _owner: crate::advanced::ownership::Owner::new("reservations"),
        }
    }
}

impl Drop for WorkingMemoryReservation {
    fn drop(&mut self) {
        self.resource
            .counter(&self.inner)
            .fetch_sub(self.mb, Ordering::SeqCst);
    }
}

#[derive(Clone, Copy)]
enum Resource {
    Decision,
    Speech,
    Diarization,
    Utility,
    Working,
}

impl Resource {
    fn counter(self, inner: &RuntimeInner) -> &AtomicU64 {
        match self {
            Self::Decision => &inner.decision_reserved_mb,
            Self::Speech => &inner.speech_reserved_mb,
            Self::Diarization => &inner.diarization_reserved_mb,
            Self::Utility => &inner.utility_reserved_mb,
            Self::Working => &inner.working_memory_reserved_mb,
        }
    }
}

enum RestoreReason {
    Preload,
    OnDemand,
}

/// One model the runtime has loaded.
pub(crate) struct Loaded {
    pub(crate) session_cache: Option<crate::kv::Cache>,
    pub(crate) draft_mode: crate::planning::Speculation,
    binding: Option<planning::Binding>,
    #[cfg(feature = "backend-llamacpp")]
    pub(super) calibration_variant: std::sync::OnceLock<crate::planning::CalibrationVariant>,
    pub(crate) load_preview: Option<crate::planning::LoadPreview>,
    pub(crate) memory_plan: Option<crate::residency_policy::ModelMemoryPlan>,
    pub(crate) engine: Engine,
    pub(crate) name: Option<String>,
    pub(crate) source: ModelSourceKind,
    /// The file's header, when it was a readable GGUF. What
    /// [`Model::capabilities`] reads tool support from.
    pub(crate) header: Option<fit::ModelInfo>,
    /// Host memory the weights are estimated to hold while resident, in MB
    /// — what the runtime's ledger counts against the budget. Zero for a
    /// remote model, which holds nothing here.
    pub(crate) estimated_mb: u64,
    load_ns: AtomicU64,
    /// Whether the weights are resident, as this layer last left them. The
    /// engine is asked before a restore, so a controller-side unload is
    /// noticed too.
    resident: AtomicBool,
    residency_generation: AtomicU64,
    /// The last turn, generation, or preload — what "least recently used"
    /// orders by. `None` until first use, which sorts before any use.
    last_used: Mutex<Option<Instant>>,
    #[cfg(feature = "resource-audit")]
    _owner: crate::advanced::ownership::Owner,
}

pub(crate) struct ResidencyPin(Arc<Loaded>);

impl Drop for ResidencyPin {
    fn drop(&mut self) {
        self.0.engine.controller().model.unpin();
    }
}

impl Loaded {
    pub(crate) fn pin(self: &Arc<Self>) -> Result<ResidencyPin> {
        self.engine.controller().model.pin()?;
        Ok(ResidencyPin(self.clone()))
    }

    fn load_key(&self, id: ModelId) -> LoadKey {
        self.binding
            .clone()
            .map_or(LoadKey::Restore(id), |b| LoadKey::Planned(Box::new(b)))
    }

    fn idle(&self) -> bool {
        self.engine.controller().model.idle()
    }

    pub(crate) fn new(
        engine: Engine,
        name: Option<String>,
        source: ModelSourceKind,
        header: Option<fit::ModelInfo>,
        estimated_mb: u64,
    ) -> Self {
        Self {
            #[cfg(feature = "resource-audit")]
            _owner: crate::advanced::ownership::Owner::new("model_handles"),
            session_cache: None,
            draft_mode: crate::planning::Speculation::Off,
            binding: None,
            #[cfg(feature = "backend-llamacpp")]
            calibration_variant: std::sync::OnceLock::new(),
            load_preview: None,
            memory_plan: None,
            engine,
            name,
            source,
            header,
            estimated_mb,
            load_ns: AtomicU64::default(),
            resident: AtomicBool::new(true),
            residency_generation: AtomicU64::new(0),
            last_used: Mutex::new(None),
        }
    }

    /// Mark the model used now.
    pub(crate) fn touch(&self) {
        if let Ok(mut t) = self.last_used.lock() {
            *t = Some(Instant::now());
        }
    }

    fn last_used(&self) -> Option<Instant> {
        self.last_used.lock().ok().and_then(|t| *t)
    }

    /// Whether the weights are resident. A remote model always is: there
    /// is nothing on this machine to evict.
    pub(crate) fn is_resident(&self) -> bool {
        !self.source.is_local() || self.resident.load(Ordering::SeqCst)
    }

    pub(super) fn cpu_only(&self) -> bool {
        self.binding
            .as_ref()
            .is_some_and(planning::Binding::cpu_only)
    }

    pub(super) fn can_reuse_text_context(&self) -> bool {
        self.binding
            .as_ref()
            .is_some_and(planning::Binding::can_reuse_text_context)
    }

    /// A controller can unload idle weights before the runtime updates its
    /// ledger. Preview reads only atomics, leaving confirmation to restore.
    pub(crate) fn requires_restore(&self) -> bool {
        self.source.is_local() && (!self.is_resident() || !self.engine.controller().model_ready())
    }

    pub(crate) fn residency_generation(&self) -> u64 {
        self.residency_generation.load(Ordering::Acquire)
    }

    fn set_resident(&self, resident: bool) {
        if resident {
            self.residency_generation.fetch_add(1, Ordering::Release);
        }
        self.resident.store(resident, Ordering::SeqCst);
    }
}

impl Runtime {
    pub(crate) fn worker_signals(&self) -> Arc<host::Signals> {
        self.inner.scheduler.signals.clone()
    }

    /// Load the pinned Nemotron Q8 bundle on an admitted native CPU worker.
    pub fn load_diarizer(
        &self,
        path: impl AsRef<Path>,
        options: crate::diarization::LoadOptions,
    ) -> Result<crate::diarization::Diarizer> {
        use crate::diarization::{DiarizationBundle, DiarizationError};
        if !cfg!(feature = "backend-diar-nemo") {
            return Err(
                DiarizationError::BackendUnavailable("enable backend-diar-nemo".into()).into(),
            );
        }
        options.validate()?;
        let bundle = DiarizationBundle::open(path)?;
        let mb = options.reservation_mb;
        let reservation = self.reserve(Resource::Diarization, mb, || {
            DiarizationError::ResourceLimit(format!(
                "cannot reserve {mb} MiB alongside resident models"
            ))
            .into()
        })?;
        let model = crate::diarization::spawn(
            bundle,
            options,
            Box::new(reservation),
            self.worker_signals(),
        )?;
        self.inner
            .diarization_models
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(model.monitor());
        Ok(model)
    }
    /// Peak residency held by diarizers, including native work still stopping.
    pub fn diarization_reserved_mb(&self) -> u64 {
        self.inner.diarization_reserved_mb.load(Ordering::SeqCst)
    }
    pub fn diarization_models(&self) -> Vec<crate::diarization::Diarizer> {
        let mut models = self
            .inner
            .diarization_models
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        models.retain(|m| m.upgrade().is_some());
        models.iter().filter_map(|m| m.upgrade()).collect()
    }
    fn reserve_speech(
        &self,
        mb: u64,
        refusal: impl FnOnce() -> String,
    ) -> Result<WorkingMemoryReservation> {
        self.reserve(Resource::Speech, mb, || {
            crate::speech::SpeechError::ResourceLimit(refusal()).into()
        })
    }

    /// Load the pinned offline Bark ONNX bundle on a bounded CPU worker.
    pub fn load_transcriber(
        &self,
        path: impl AsRef<Path>,
        options: crate::speech::LoadOptions,
    ) -> Result<crate::speech::Transcriber> {
        use crate::speech::SpeechError;
        if !cfg!(feature = "backend-asr-onnx") {
            return Err(SpeechError::BackendUnavailable(
                "enable asr-dynamic or backend-asr-onnx".into(),
            )
            .into());
        }
        options.validate()?;
        let bundle = crate::speech::SpeechBundle::open(path)?;
        let mb = options.reservation_mb;
        let reservation = self.reserve_speech(mb, || {
            format!("cannot reserve {mb} MB alongside resident models")
        })?;
        let model = crate::speech::spawn(
            bundle,
            options,
            Box::new(reservation),
            self.worker_signals(),
        )?;
        self.inner
            .speech_models
            .lock()
            .map_err(|_| Error::Load("speech registry lock poisoned".into()))?
            .push(model.monitor());
        Ok(model)
    }

    /// Load the pinned multilingual Whisper base CPU model on the calling
    /// worker. Its peak reservation stays held until the native context drops.
    #[cfg(feature = "backend-asr-whisper")]
    pub fn load_whisper(
        &self,
        path: impl AsRef<Path>,
        options: crate::whisper::LoadOptions,
    ) -> Result<crate::whisper::Transcriber> {
        self.load_whisper_profile(path, crate::whisper::ModelProfile::BaseQ5_1, options)
    }

    /// Explicit pinned multilingual model selection. Tiny retains the same384MiB
    /// reservation floor until its complete native peak is separately qualified.
    #[cfg(feature = "backend-asr-whisper")]
    pub fn load_whisper_profile(
        &self,
        path: impl AsRef<Path>,
        profile: crate::whisper::ModelProfile,
        options: crate::whisper::LoadOptions,
    ) -> Result<crate::whisper::Transcriber> {
        options.validate()?;
        let bundle = crate::whisper::Bundle::open(path.as_ref(), profile)?;
        let mb = options.reservation_mb;
        let reservation = self.reserve_speech(mb, || {
            format!("cannot reserve {mb} MiB for local Whisper alongside resident models")
        })?;
        Ok(crate::whisper::Transcriber::load(
            bundle,
            options,
            Box::new(reservation),
            self.worker_signals(),
        )?)
    }

    pub fn speech_reserved_mb(&self) -> u64 {
        self.inner.speech_reserved_mb.load(Ordering::SeqCst)
    }

    /// Reserve host-selected peak working memory before allocating native media,
    /// encrypted-cache or finalization buffers. Shares model admission and live
    /// pressure checks; this never changes any model's minimum reservation.
    pub fn reserve_working_memory(&self, peak_mb: u64) -> Result<WorkingMemoryReservation> {
        if peak_mb == 0 {
            return Err(Error::InvalidRequest(
                "working memory must be positive MiB".into(),
            ));
        }
        self.reserve(Resource::Working, peak_mb, || Error::ResourceLimit {
            requested_mb: peak_mb,
        })
    }

    pub(super) fn reserve_utility(&self, mb: u64) -> Result<WorkingMemoryReservation> {
        self.reserve(Resource::Utility, mb, || Error::ResourceLimit {
            requested_mb: mb,
        })
    }

    fn reserve(
        &self,
        resource: Resource,
        mb: u64,
        denied: impl FnOnce() -> Error,
    ) -> Result<WorkingMemoryReservation> {
        self.charge(resource, mb, denied)?;
        Ok(WorkingMemoryReservation {
            #[cfg(feature = "resource-audit")]
            _owner: crate::advanced::ownership::Owner::new("reservations"),
            resource,
            inner: self.inner.clone(),
            mb,
        })
    }

    fn charge(
        &self,
        resource: Resource,
        extra_mb: u64,
        denied: impl FnOnce() -> Error,
    ) -> Result<()> {
        let mut admission = self.start_load(LoadKey::Independent, || Ok(()))?;
        if extra_mb > 0 {
            self.make_room(&mut admission, extra_mb, None)?;
        }
        if !self.can_admit(extra_mb) {
            return Err(denied());
        }
        resource
            .counter(&self.inner)
            .fetch_add(extra_mb, Ordering::SeqCst);
        Ok(())
    }

    pub fn working_memory_reserved_mb(&self) -> u64 {
        self.inner
            .working_memory_reserved_mb
            .load(Ordering::SeqCst)
            .saturating_add(self.inner.utility_reserved_mb.load(Ordering::SeqCst))
            .saturating_add(self.inner.kv_cache.reserved_mb())
    }

    /// Scheduling totals across models when shared GPU permits are enabled.
    /// A grant may cover multiple operations and is independent of request counts.
    pub fn gpu_permit_stats(&self) -> Option<crate::planning::GpuPermitStats> {
        self.inner.scheduler.gpu_permit_stats()
    }

    /// Which operations participate in this runtime's GPU permit.
    pub fn gpu_permit_scope(&self) -> crate::planning::GpuPermitScope {
        self.inner.scheduler.scope
    }

    /// Counters for completed prefill paths across this runtime's controllers.
    pub fn kv_cache_stats(&self) -> crate::kv::KvCacheStats {
        self.inner.kv_cache.stats()
    }

    /// Delete this runtime's scoped snapshots. Live sessions and unscoped
    /// environment files are outside the managed cache.
    pub fn clear_kv_cache(&self) -> Result<()> {
        self.inner
            .kv_cache
            .clear()
            .map_err(|e| Error::Load(e.to_string()))
    }

    /// Release snapshot memory and disable automatic persistence and restore.
    /// Disk files remain until expiry or an explicit clear.
    pub fn disable_kv_cache(&self) {
        self.inner.kv_cache.disable()
    }

    pub(crate) fn kv_generation(&self) -> Option<u64> {
        self.inner.kv_cache.generation()
    }

    fn auxiliary_reserved_mb(&self) -> u64 {
        self.decision_reserved_mb()
            .saturating_add(self.speech_reserved_mb())
            .saturating_add(self.diarization_reserved_mb())
            .saturating_add(self.working_memory_reserved_mb())
    }

    /// Live Bark speech handles in load order. Registry entries do not keep workers alive.
    /// Caller-owned synchronous Whisper contexts are not part of this registry;
    /// their peak memory is included in `speech_reserved_mb`.
    pub fn speech_models(&self) -> Vec<crate::speech::Transcriber> {
        self.inner
            .speech_models
            .lock()
            .map(|models| models.iter().filter_map(|m| m.upgrade()).collect())
            .unwrap_or_default()
    }

    /// Load Qwen-Image-2.1-Turbo components through the host-supplied native
    /// bridge. A conservative peak reservation covers all component weights,
    /// working buffers and retained caches until the context is evicted.
    pub fn load_image_model(
        &self,
        bundle: crate::image::ImageBundle,
        options: crate::image::ImageLoadOptions,
    ) -> Result<crate::image::ImageModel> {
        if !cfg!(feature = "backend-stable-diffusion") {
            return Err(crate::image::ImageError::BackendUnavailable(
                "enable backend-stable-diffusion".into(),
            )
            .into());
        }
        if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            return Err(crate::image::ImageError::BackendUnavailable(
                "this bridge is qualified for Apple silicon macOS only".into(),
            )
            .into());
        }
        let (bundle, files) = bundle.verify()?;
        let plan = options.plan(&files)?;
        let name = bundle
            .denoiser
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let reservation = self.reserve_image(plan.total_mb)?;
        let factory = crate::image::factory(bundle, options, files, plan.clone())?;
        self.register_image(reservation, name, plan, factory)
    }

    fn reserve_image(&self, mb: u64) -> Result<loading::Reservation<'_>> {
        let mut admission = self.start_load(LoadKey::Independent, || Ok(()))?;
        self.make_room(&mut admission, mb, None)?;
        self.require_image_admission(mb)?;
        Ok(admission.reserve(mb))
    }

    fn register_image(
        &self,
        reservation: loading::Reservation<'_>,
        name: String,
        plan: crate::image::ImageMemoryPlan,
        factory: crate::image::Factory,
    ) -> Result<crate::image::ImageModel> {
        let start = Instant::now();
        let driver = factory()?;
        let entry = Arc::new(crate::image::Entry {
            name,
            plan,
            factory,
            state: Mutex::new(Some(driver)),
            load_ns: AtomicU64::new(load_elapsed_ns(start)),
            resident: AtomicBool::new(true),
            busy: AtomicBool::new(false),
            last_used: Mutex::new(Some(Instant::now())),
        });
        let id = ModelId(self.inner.next_id.fetch_add(1, Ordering::SeqCst));
        reservation.publish(|| {
            self.inner
                .image_models
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(id, Arc::clone(&entry));
            (id, ())
        });
        Ok(crate::image::ImageModel {
            runtime: self.clone(),
            id,
            entry,
        })
    }

    /// Release an idle image context and its full peak reservation. A busy
    /// request must be cancelled and finished first; its memory stays charged.
    pub fn evict_image_model(&self, model: &crate::image::ImageModel) -> Result<()> {
        self.own_image(model)?;
        let _marker = self
            .start_load(LoadKey::Restore(model.id), || Ok(()))?
            .reserve(0);
        model.entry.unload()?;
        Ok(())
    }

    /// Restore an evicted image model. Its handle and request defaults survive.
    pub fn preload_image_model(&self, model: &crate::image::ImageModel) -> Result<()> {
        self.prepare_image(model, RestoreReason::Preload)
    }

    pub(crate) fn image_permit(
        &self,
        cancel: &crate::image::ImageCanceller,
    ) -> std::result::Result<Option<impl Drop + use<>>, crate::image::ImageError> {
        self.inner.scheduler.image_permit(cancel)
    }

    pub(crate) fn begin_image_job(&self, model: &crate::image::ImageModel) -> Result<()> {
        self.prepare_image(model, RestoreReason::OnDemand)
    }

    fn prepare_image(&self, model: &crate::image::ImageModel, reason: RestoreReason) -> Result<()> {
        self.own_image(model)?;
        let mut admission = self.start_load(LoadKey::Restore(model.id), || Ok(()))?;
        let start = matches!(reason, RestoreReason::OnDemand);
        if start && model.is_busy() {
            return Err(crate::image::ImageError::Busy.into());
        }
        let ready = || {
            if start {
                model.entry.busy.store(true, Ordering::SeqCst);
            }
            model.entry.touch();
        };
        if model.is_resident() {
            if start {
                self.make_room(&mut admission, 0, Some(model.id))?;
                self.require_image_admission(0)?;
            }
            ready();
            return Ok(());
        }
        if !start && !self.host_schedule().prewarm_allowed {
            return Err(Error::Busy);
        }
        let mb = model.entry.plan.total_mb;
        self.make_room(&mut admission, mb, Some(model.id))?;
        self.require_image_admission(mb)?;
        let reservation = admission.reserve(mb);
        let started = Instant::now();
        let driver = (model.entry.factory)()?;
        model
            .entry
            .load_ns
            .store(load_elapsed_ns(started), Ordering::Relaxed);
        reservation.publish(|| {
            let result = model.entry.restore(driver).map(|()| ready());
            (model.id, result)
        })?;
        Ok(())
    }

    pub(crate) fn finish_image_job(&self, model: &crate::image::ImageModel) {
        let _admission = self
            .inner
            .admission
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        model.entry.touch();
        model.entry.busy.store(false, Ordering::SeqCst);
    }

    fn own_image(&self, model: &crate::image::ImageModel) -> Result<()> {
        if !Arc::ptr_eq(&self.inner, &model.runtime.inner) {
            return Err(Error::InvalidRequest(format!(
                "{} belongs to another runtime",
                model.id
            )));
        }
        Ok(())
    }

    fn require_image_admission(&self, extra_mb: u64) -> Result<()> {
        if self.can_admit(extra_mb) {
            return Ok(());
        }
        Err(crate::image::ImageError::ResourceLimit(format!(
            "need {extra_mb} additional MiB; current reservations {} MiB, inference budget {} MiB",
            self.residency()
                .resident_mb()
                .saturating_add(self.auxiliary_reserved_mb()),
            self.inner
                .config
                .memory_governor()
                .budgets()
                .inference_resident_mb,
        ))
        .into())
    }

    /// Current admission limits and measured host memory, for inspection before
    /// attempting a load. The snapshot can change as other applications allocate.
    pub fn memory_snapshot(&self) -> crate::advanced::runtime::MemorySnapshot {
        self.inner.governor().snapshot().clone()
    }

    /// Load a complete offline Laya bundle on a dedicated worker.
    pub fn load_decider(
        &self,
        path: impl AsRef<Path>,
        options: crate::decision::LoadOptions,
    ) -> Result<crate::decision::DecisionModel> {
        if !cfg!(feature = "backend-laya-onnx") {
            return Err(crate::decision::DecisionError::BackendUnavailable(
                "enable backend-laya-onnx or laya-dynamic".into(),
            )
            .into());
        }
        options.validate()?;
        let bundle = crate::decision::LayaBundle::open(path)?;
        self.load_verified_decider(bundle, options)
    }

    /// Restore a stopped decision worker from the exact same bundle manifest.
    /// Call after shutdown completes; a new handle is returned to the host.
    pub fn reload_decider(
        &self,
        previous: &crate::decision::DecisionModel,
        options: crate::decision::LoadOptions,
    ) -> Result<crate::decision::DecisionModel> {
        if previous.status() != crate::decision::DecisionStatus::Unloaded {
            return Err(crate::decision::DecisionError::Busy.into());
        }
        options.validate()?;
        let bundle = crate::decision::LayaBundle::open(previous.bundle().directory())?;
        if bundle.manifest_sha256() != previous.bundle().manifest_sha256() {
            return Err(crate::decision::DecisionError::InvalidBundle(
                "manifest changed since suspension".into(),
            )
            .into());
        }
        self.load_verified_decider(bundle, options)
    }

    fn load_verified_decider(
        &self,
        bundle: crate::decision::LayaBundle,
        options: crate::decision::LoadOptions,
    ) -> Result<crate::decision::DecisionModel> {
        let _span = tracing::info_span!(
            "laya_admission",
            manifest = bundle.manifest_sha256(),
            reservation_mb = bundle.manifest().envelope.reservation_mb
        )
        .entered();
        let mb = bundle.manifest().envelope.reservation_mb;
        let reservation = self.reserve(Resource::Decision, mb, || {
            crate::decision::DecisionError::ResourceLimit(format!(
                "cannot reserve {mb} MiB alongside resident models"
            ))
            .into()
        })?;
        let model = crate::decision::spawn_worker(
            bundle,
            options,
            Box::new(reservation),
            self.worker_signals(),
        )?;
        self.inner
            .decision_models
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(model.monitor());
        Ok(model)
    }

    /// Live decision handles in load order; registry entries are weak and never
    /// keep weights alive after the application's last handle is dropped.
    pub fn decision_models(&self) -> Vec<crate::decision::DecisionModel> {
        let mut models = self
            .inner
            .decision_models
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        models.retain(|m| m.upgrade().is_some());
        models.iter().filter_map(|m| m.upgrade()).collect()
    }

    /// Memory held or reserved by decision workers, including in-flight unload.
    pub fn decision_reserved_mb(&self) -> u64 {
        self.inner.decision_reserved_mb.load(Ordering::SeqCst)
    }

    fn require_admission(&self, extra_mb: u64) -> Result<()> {
        if self.can_admit(extra_mb) {
            return Ok(());
        }
        if self.diarization_reserved_mb() > 0 {
            return Err(crate::diarization::DiarizationError::ResourceLimit(
                "resident diarizers leave insufficient memory for this model".into(),
            )
            .into());
        }
        if self.speech_reserved_mb() > 0 {
            return Err(crate::speech::SpeechError::ResourceLimit(
                "resident speech/decision workers leave insufficient memory for this model".into(),
            )
            .into());
        }
        if self.decision_reserved_mb() > 0 {
            return Err(crate::decision::DecisionError::ResourceLimit(
                "resident decisions leave insufficient memory for this model".into(),
            )
            .into());
        }
        Err(Error::ResourceLimit {
            requested_mb: extra_mb,
        })
    }
    /// A runtime with default policy.
    pub fn new() -> Result<Self> {
        Self::builder().build()
    }

    /// Configure a runtime. The knobs are deliberately few.
    pub fn builder() -> RuntimeBuilder {
        RuntimeBuilder::default()
    }

    /// Load a local model — a GGUF file, or a bundle directory a compiled
    /// backend reads — or one from the Hugging Face Hub by reference
    /// (`hf:owner/repo[:QUANT]`, see [`gen2::hf`](crate::hf)). The backend
    /// is chosen from what is there. Built-in llama.cpp loads pin this file
    /// and plan around the runtime's settings, budget and resident models.
    /// Inspect the choice with [`Model::load_explanation`].
    ///
    /// Returns once the weights are resident. A path that does not exist, or
    /// is not a model, fails here rather than at first use; so does a
    /// reference the Hub cannot serve.
    pub fn load(&self, path: impl AsRef<Path>) -> Result<Model> {
        let path = path.as_ref();
        match super::hf::resolve_model_path(path)? {
            Some(download) => self.load_downloaded(download),
            None => self.load_local(path, None, ModelSourceKind::LocalFile),
        }
    }

    /// Load a local GGUF with an explicit local vision projector, without Hub
    /// resolution. Uses the same residency/admission policy as `load`, including
    /// projector memory. A failed projector must not silently become text-only.
    pub fn load_with_projector(
        &self,
        model: impl AsRef<Path>,
        projector: impl AsRef<Path>,
    ) -> Result<Model> {
        let model = model.as_ref();
        let projector = projector.as_ref();
        if !model.is_file() || !projector.is_file() {
            return Err(Error::Load(
                "local model and projector files are required".into(),
            ));
        }
        let loaded = self.load_local(
            model,
            Some(projector.to_path_buf()),
            ModelSourceKind::LocalFile,
        )?;
        if !loaded.capabilities().images {
            self.evict(&loaded)?;
            return Err(Error::Load(
                "vision projector could not be loaded; image capability is required".into(),
            ));
        }
        Ok(loaded)
    }

    /// Load a model from the Hugging Face Hub, in typed form.
    ///
    /// The string form goes through [`Runtime::load`]; this takes an
    /// [`HfModel`](crate::hf::HfModel) built by hand — a progress hook, a
    /// cache directory of its own. Downloads what is not cached, then loads
    /// as [`Runtime::load`] would; the repo's projector, when it has one,
    /// rides along as the vision projector.
    pub fn load_hf(&self, model: super::hf::HfModel) -> Result<Model> {
        self.load_downloaded(model.download()?)
    }

    fn load_downloaded(&self, download: super::hf::HfDownload) -> Result<Model> {
        let source = ModelSourceKind::HuggingFace {
            repo: download.resolved.repo,
            file: download.resolved.file,
        };
        self.load_local(&download.model, download.mmproj, source)
    }

    /// Completed observations from oldest to newest, without invoking the model.
    pub fn execution_reports(&self) -> Vec<Arc<crate::planning::ExecutionReport>> {
        self.inner
            .history
            .as_ref()
            .map_or_else(Vec::new, |h| h.reports())
    }

    /// A retained observation for this runtime, if diagnostics are enabled.
    pub fn execution_report(
        &self,
        id: crate::planning::RequestId,
    ) -> Option<Arc<crate::planning::ExecutionReport>> {
        self.inner.history.as_ref()?.get(id)
    }

    /// Explain one recorded execution and its parent load without replaying it.
    /// Requires execution history. Returns None after eviction or before the
    /// turn ends. Controller measurements can settle after the receiver ends.
    pub fn explain_analyze(
        &self,
        id: crate::planning::RequestId,
    ) -> Option<crate::planning::ExecutionAnalysis> {
        self.inner.history.as_ref()?.analysis(id)
    }

    /// Read work and slot-release clocks without waiting for the controller.
    /// A queued cancellation that never reached the controller has no slot.
    pub fn controller_timing(
        &self,
        id: crate::planning::RequestId,
    ) -> Option<crate::planning::ControllerTiming> {
        Some(self.inner.history.as_ref()?.clock(id)?.snapshot())
    }

    /// Active scheduling waits after slot release. Absent for a queued
    /// refusal, a running turn or a report no longer retained.
    pub fn yield_stats(
        &self,
        id: crate::planning::RequestId,
    ) -> Option<crate::planning::YieldStats> {
        self.inner
            .history
            .as_ref()?
            .clock(id)?
            .yields
            .get()
            .copied()
    }

    pub(super) fn dynamic_kv(&self) -> bool {
        self.inner.dynamic_kv
    }

    pub(super) fn reuse_one_shot_contexts(&self, model: &Model) -> bool {
        self.inner
            .scheduler
            .reuse_one_shot_contexts
            .unwrap_or_else(|| model.automatic() && model.loaded().can_reuse_text_context())
    }

    pub(crate) fn prefill_policy(&self) -> crate::planning::PrefillPolicy {
        self.inner.scheduler.prefill_policy.unwrap_or_default()
    }

    pub(super) fn automatic_prefill(&self) -> bool {
        self.inner.scheduler.prefill_policy.is_none()
    }

    pub(super) fn apply_generation_defaults(&self, spec: &mut crate::generation::GenSpec) {
        self.inner.settings.apply_to_gen_spec(spec);
    }

    /// Optional resident draft decision for a retained request.
    pub fn draft_plan(&self, id: crate::planning::RequestId) -> Option<crate::planning::DraftPlan> {
        self.inner
            .history
            .as_ref()?
            .clock(id)?
            .draft
            .get()
            .map(|request| request.decision())
    }

    /// The host scheduling decision at dispatch for a retained request.
    /// Later updates can change individual steps without changing this record.
    pub fn schedule_plan(
        &self,
        id: crate::planning::RequestId,
    ) -> Option<crate::planning::SchedulePlan> {
        self.inner
            .history
            .as_ref()?
            .clock(id)?
            .schedule
            .get()
            .copied()
    }

    /// Cooperative prompt work for a retained request after its controller
    /// slot has been released. Absent if no prompt step ran.
    pub fn prefill_stats(
        &self,
        id: crate::planning::RequestId,
    ) -> Option<crate::planning::PrefillStats> {
        self.inner
            .history
            .as_ref()?
            .clock(id)?
            .prefill
            .get()
            .map(|stats| **stats)
    }

    /// Dispatch-time decision for a retained request that considered scoped
    /// restore with supplied costs. See the report's KV reuse for the outcome.
    pub fn resume_plan(
        &self,
        id: crate::planning::RequestId,
    ) -> Option<crate::planning::ResumePlan> {
        self.inner
            .history
            .as_ref()?
            .clock(id)?
            .resume
            .get()?
            .plan
            .get()
            .copied()
    }

    fn uses_gguf_planner(&self, path: &Path) -> bool {
        cfg!(feature = "backend-llamacpp")
            && path.is_file()
            && crate::backend::Engine::uses_builtin_llama(path, &self.inner.config.plugins)
    }

    fn load_local(
        &self,
        path: &Path,
        mmproj: Option<PathBuf>,
        source: ModelSourceKind,
    ) -> Result<Model> {
        if self.uses_gguf_planner(path) {
            return self.load_default(path, mmproj.as_deref(), source);
        }
        let admission = self.start_load(
            LoadKey::Local(path.into(), mmproj.clone(), source.clone()),
            || Ok(()),
        )?;
        if let Some(id) = admission.joined {
            let loaded = self
                .inner
                .models
                .lock()
                .map_err(|_| Error::Load("model registry poisoned".into()))?
                .get(&id)
                .cloned()
                .ok_or(Error::ModelNotLoaded)?;
            drop(admission);
            let model = Model::new(self.inner.clone(), id, loaded);
            self.restore(&model)?;
            return Ok(model);
        }
        self.admit_local(
            admission,
            path,
            mmproj,
            source,
            self.inner.settings.clone(),
            None,
        )
    }

    fn admit_local(
        &self,
        mut admission: Admission<'_>,
        path: &Path,
        mmproj: Option<PathBuf>,
        source: ModelSourceKind,
        mut settings: Settings,
        plan: Option<&planning::LoadPlan>,
    ) -> Result<Model> {
        let binding = plan.map(planning::LoadPlan::binding);
        let weight_mb = crate::residency_policy::estimate_resident_mb_for_path_offloaded(
            path,
            settings.system.gpu_layers,
        );
        // Make room before the weights are read, under the admission lock
        // so nothing else is admitted on the strength of the same free
        // memory. The engine's own admission check is the final say; this
        // only evicts what it can to let that succeed.
        if binding.is_none() {
            let ideal = crate::residency_policy::plan_gguf(
                path,
                mmproj.as_deref(),
                &settings,
                self.inner.config.max_active_chats,
                u64::MAX,
            )
            .map_err(Error::Load)?;
            self.make_room(
                &mut admission,
                ideal.as_ref().map_or(weight_mb, |p| p.total_mb),
                None,
            )?;
        }
        let governor = self.inner.governor();
        let ledger = self.admission_ledger()?;
        let budget = ledger.available_mb(&governor);
        let concurrent = self.inner.config.max_active_chats;
        let memory_plan = if let Some(plan) = plan {
            let mut memory = crate::residency_policy::plan_approved_gguf(
                path,
                mmproj.as_deref(),
                &settings,
                concurrent,
                budget,
            )?;
            memory.context_reduced = plan.context_reduced();
            Some(memory)
        } else {
            crate::residency_policy::plan_gguf(
                path,
                mmproj.as_deref(),
                &settings,
                concurrent,
                budget,
            )
            .map_err(Error::Load)?
        };
        let estimated_mb = memory_plan.as_ref().map_or(weight_mb, |p| p.total_mb);
        if let Some(plan) = &memory_plan {
            settings.system.ctx_size = Some(plan.context_tokens);
        }
        let draft_mode = if memory_plan.is_some() {
            settings.system.speculation()
        } else {
            crate::planning::Speculation::Off
        };
        let session_cache = self.inner.kv_cache.for_model();
        self.require_admission(estimated_mb)?;
        let reservation = admission.reserve(estimated_mb);
        let start = Instant::now();
        let engine = {
            let mut config = self.inner.config.clone();
            if binding.is_some() {
                config.plugins.clear();
            }
            let mut builder = Engine::builder()
                .scheduling(self.inner.scheduler.clone())
                .kv_cache(session_cache.clone())
                .model(path)
                .settings(settings)
                .planned(binding.is_some())
                .config(config);
            if let Some(mmproj) = mmproj {
                builder = builder.mmproj(mmproj);
            }
            builder.build()
        };
        if let Some(plan) = plan {
            plan.check_cancelled()?;
        }
        let engine = engine?;
        let elapsed_ns = load_elapsed_ns(start);
        if let Some(plan) = plan {
            let verified = plan.binding().verify(&engine, memory_plan.as_ref());
            plan.check_cancelled()?;
            verified?;
        }
        let header = fit::ModelInfo::read(path).ok();
        let name = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty());
        let mut loaded = Loaded::new(engine, name, source, header, estimated_mb);
        loaded.load_ns.store(elapsed_ns, Ordering::Relaxed);
        loaded.session_cache = Some(session_cache);
        loaded.load_preview = memory_plan.as_ref().map(|plan| {
            crate::planning::LoadSnapshot::capture(plan.clone(), &ledger, &governor).into()
        });
        loaded.draft_mode = draft_mode;
        loaded.binding = binding.cloned();
        #[cfg(feature = "backend-llamacpp")]
        if let Some(plan) = plan {
            plan.bind_calibration(&loaded, concurrent);
        }
        loaded.memory_plan = memory_plan;
        if let Some(plan) = plan {
            plan.check_cancelled()?;
        }
        Ok(reservation.publish(|| {
            let model = self.register(loaded);
            model.loaded().touch();
            (model.id(), model)
        }))
    }

    /// An engine builder carrying this runtime's settings and controller
    /// config, for the auxiliary engines (embedder, reranker) that share
    /// them.
    pub(crate) fn engine_builder(&self) -> EngineBuilder {
        Engine::builder()
            .scheduling(self.inner.scheduler.clone())
            .kv_cache(self.inner.kv_cache.clone())
            .settings(self.inner.settings.clone())
            .config(self.inner.config.clone())
    }

    /// A model served by an OpenAI-compatible endpoint.
    ///
    /// Works for the hosted API and for local servers that speak the same
    /// protocol — Ollama, llama-server, vLLM, LM Studio. Local servers need no
    /// key. Requires the `backend-external-api` feature to connect.
    ///
    /// ```no_run
    /// # let runtime = gen2::Runtime::new()?;
    /// let gpt = runtime
    ///     .openai()
    ///     .base_url("https://api.openai.com/v1")
    ///     .api_key(std::env::var("OPENAI_API_KEY").unwrap_or_default())
    ///     .model("gpt-5-mini")
    ///     .connect()?;
    /// # Ok::<(), gen2::Error>(())
    /// ```
    pub fn openai(&self) -> RemoteModelBuilder {
        RemoteModelBuilder::new(self.clone(), RemoteFormat::OpenAi)
    }

    /// A model served by an Anthropic-compatible endpoint. Same shape as
    /// [`Runtime::openai`], different wire format.
    pub fn anthropic(&self) -> RemoteModelBuilder {
        RemoteModelBuilder::new(self.clone(), RemoteFormat::Anthropic)
    }

    /// OpenAI Responses API, with explicit transcript replay and storage disabled.
    pub fn responses(&self) -> RemoteModelBuilder {
        RemoteModelBuilder::new(self.clone(), RemoteFormat::Responses)
    }

    /// Gemini streamGenerateContent. Use an API root ending in /v1beta.
    pub fn gemini(&self) -> RemoteModelBuilder {
        RemoteModelBuilder::new(self.clone(), RemoteFormat::Gemini)
    }

    /// The models this runtime has loaded, oldest first.
    pub fn models(&self) -> Vec<ModelId> {
        let mut ids: Vec<ModelId> = self
            .inner
            .models
            .lock()
            .map(|m| m.keys().copied().collect())
            .unwrap_or_default();
        ids.extend(
            self.inner
                .image_models
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .keys()
                .copied(),
        );
        ids.sort();
        ids
    }

    // ── Advanced runtime controls (api_spec.md §4.5) ────────────────────
    //
    // Below the happy path: a normal consumer loads models and runs turns,
    // and residency takes care of itself. These are for the caller who
    // wants to see or steer it.

    /// The machine this runtime detected: RAM, cores, GPU backend, VRAM.
    ///
    /// Advanced (api_spec.md §4.5). Detected once per process and cached.
    pub fn hardware(&self) -> HardwareProfile {
        HardwareProfile::cached().clone()
    }

    /// What is resident right now, model by model.
    ///
    /// Advanced (api_spec.md §4.5). A snapshot: it is stale as soon as a
    /// turn runs, and is for display and tests, not for deciding whether a
    /// model can be used — every model can, resident or not.
    pub fn residency(&self) -> ResidencySnapshot {
        let mut models: Vec<ModelResidency> = self
            .inner
            .models
            .lock()
            .map(|m| {
                m.iter()
                    .map(|(id, loaded)| ModelResidency {
                        id: *id,
                        name: loaded.name.clone(),
                        local: loaded.source.is_local(),
                        resident: loaded.is_resident(),
                        estimated_mb: loaded.estimated_mb,
                        idle_for: loaded.last_used().map(|t| t.elapsed()),
                    })
                    .collect()
            })
            .unwrap_or_default();
        models.extend(
            self.inner
                .image_models
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .map(|(id, entry)| ModelResidency {
                    id: *id,
                    name: Some(entry.name.clone()),
                    local: true,
                    resident: entry.resident.load(Ordering::SeqCst),
                    estimated_mb: entry.plan.total_mb,
                    idle_for: entry.last_used().map(|t| t.elapsed()),
                }),
        );
        models.sort_by_key(|m| m.id);
        ResidencySnapshot { models }
    }

    /// Make `model`'s weights resident now rather than on its next turn.
    ///
    /// Advanced (api_spec.md §4.5). A no-op when they already are, or for a
    /// remote model. May evict idle models to make room, as a turn would.
    pub fn preload(&self, model: &Model) -> Result<()> {
        let loaded = self.own(model)?;
        self.restore_for(model, RestoreReason::Preload)?;
        loaded.touch();
        Ok(())
    }

    /// Release `model`'s weights. The handle stays valid: its next turn or
    /// generation restores them.
    ///
    /// Advanced (api_spec.md §4.5). A no-op when they are not resident, or
    /// for a remote model. Conversations the model held are rebuilt from
    /// their sessions on that next turn, at the cost of one prefill each.
    pub fn evict(&self, model: &Model) -> Result<()> {
        let loaded = self.own(model)?;
        let _marker = self
            .start_load(loaded.load_key(model.id()), || Ok(()))?
            .reserve(0);
        Self::unload(loaded)
    }

    /// Aggregate counters over every model this runtime holds.
    ///
    /// Advanced (api_spec.md §4.5).
    pub fn stats(&self) -> RuntimeStats {
        let residency = self.residency();
        // Controller replies can wait for native work. Release the registry
        // before requesting them so ledger reads can continue.
        let models = self
            .inner
            .models
            .lock()
            .map(|models| models.values().cloned().collect::<Vec<_>>())
            .unwrap_or_default();
        let active_sessions = models
            .iter()
            .filter_map(|loaded| {
                loaded
                    .engine
                    .controller()
                    .get_controller_runtime_snapshot()
                    .ok()
            })
            .map(|snapshot| snapshot.chats.len())
            .sum();
        let (image_reserved_mb, active_image_jobs) = {
            let entries = self
                .inner
                .image_models
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            (
                entries
                    .values()
                    .filter(|entry| entry.resident.load(Ordering::SeqCst))
                    .fold(0u64, |sum, entry| sum.saturating_add(entry.plan.total_mb)),
                entries
                    .values()
                    .filter(|entry| entry.busy.load(Ordering::SeqCst))
                    .count(),
            )
        };
        RuntimeStats {
            models: residency.models.len(),
            resident_models: residency.models.iter().filter(|m| m.resident).count(),
            estimated_resident_mb: residency
                .resident_mb()
                .saturating_add(self.auxiliary_reserved_mb()),
            decision_reserved_mb: self.decision_reserved_mb(),
            speech_reserved_mb: self.speech_reserved_mb(),
            diarization_reserved_mb: self.diarization_reserved_mb(),
            working_memory_reserved_mb: self.working_memory_reserved_mb(),
            image_reserved_mb,
            active_image_jobs,
            active_sessions,
            evictions: self.inner.evictions.load(Ordering::SeqCst),
        }
    }

    /// Restore the model's weights, reclaiming idle models only where allowed.
    /// The lazy half of api_spec.md §4.2; every turn passes through here.
    pub(crate) fn restore(&self, model: &Model) -> Result<()> {
        self.restore_for(model, RestoreReason::OnDemand)
    }

    fn restore_for(&self, model: &Model, reason: RestoreReason) -> Result<()> {
        let id = model.id();
        let loaded = model.loaded();
        if !loaded.source.is_local() {
            return Ok(());
        }
        // Fast path, unlocked: the common turn on a resident model.
        if loaded.is_resident()
            && (loaded.engine.controller().model_ready() || loaded.engine.is_model_loaded())
        {
            return Ok(());
        }
        let key = loaded.load_key(id);
        let admission = self.start_load(key, || Ok(()))?;
        self.restore_locked(admission, id, loaded, reason, None, model.automatic())
    }

    fn restore_locked(
        &self,
        mut admission: Admission<'_>,
        id: ModelId,
        loaded: &Arc<Loaded>,
        reason: RestoreReason,
        plan: Option<&planning::LoadPlan>,
        allow_eviction: bool,
    ) -> Result<()> {
        let verify_request = || {
            if let Some(plan) = plan {
                let verified = plan.binding().verify_capabilities(&loaded.engine);
                plan.check_cancelled()?;
                verified?;
            }
            Ok(())
        };
        if loaded.is_resident()
            && (loaded.engine.controller().model_ready()
                || admission.outside(None, || Ok(loaded.engine.is_model_loaded()))?)
        {
            let _pin = loaded.pin()?;
            drop(admission);
            return verify_request();
        }
        loaded.set_resident(false);
        if matches!(reason, RestoreReason::Preload) && !self.host_schedule().prewarm_allowed {
            return Err(Error::Busy);
        }
        if let Some(key) = &loaded.binding {
            key.check_artifacts()?;
        }
        if loaded.binding.is_none() || allow_eviction {
            self.make_room(&mut admission, loaded.estimated_mb, Some(id))?;
        }
        self.require_admission(loaded.estimated_mb)?;
        let reservation = admission.reserve(loaded.estimated_mb);
        let start = Instant::now();
        let reload = if loaded.binding.is_some() {
            loaded.engine.reload_planned_model()
        } else {
            loaded.engine.reload_model()
        };
        let cancelled = plan.map_or(Ok(()), planning::LoadPlan::check_cancelled);
        if reload.is_err() {
            return cancelled.and(reload);
        }
        let elapsed_ns = load_elapsed_ns(start);
        let verified = cancelled
            .and_then(|()| {
                if let Some(key) = &loaded.binding {
                    key.verify(&loaded.engine, loaded.memory_plan.as_ref())?;
                }
                Ok(())
            })
            .and_then(|()| verify_request());
        if let Err(err) = verified {
            loaded.engine.unload_model()?;
            if let Some(plan) = plan {
                plan.check_cancelled()?;
            }
            return Err(err);
        }
        reservation.publish(|| {
            loaded.load_ns.store(elapsed_ns, Ordering::Relaxed);
            loaded.set_resident(true);
            (id, ())
        });
        Ok(())
    }

    /// Evict idle resident models, other than `keep`, until
    /// `extra_mb` more fits the budget or nothing evictable is left.
    ///
    /// Native teardown allows unrelated admissions. Rebuild the victim list
    /// after each release, since other charges and recency may have changed.
    fn make_room(
        &self,
        admission: &mut Admission<'_>,
        extra_mb: u64,
        keep: Option<ModelId>,
    ) -> Result<()> {
        loop {
            let governor = self.inner.governor();
            let ledger = self.admission_ledger()?;
            let checks = Self::check_admission(&ledger, extra_mb, &governor);
            if !checks.pressure_allows || checks.allows() {
                break;
            }
            let Some(mut candidates) = self.eviction_candidates(keep) else {
                break;
            };
            let Some(total) = ledger.total_mb else { break };
            let minimum = candidates
                .iter()
                .try_fold(total, |total, victim| total.checked_sub(victim.charge()))
                .and_then(|total| total.checked_add(extra_mb));
            if minimum.is_none_or(|total| total > governor.budgets().inference_resident_mb) {
                break;
            }
            self.order_victims(&mut candidates);
            let Some(victim) = candidates.first() else {
                break;
            };
            match admission.unload(victim, || true) {
                Ok(()) => {
                    self.inner.evictions.fetch_add(1, Ordering::SeqCst);
                }
                Err(Error::Busy) => break,
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }

    /// Whether `extra_mb` more resident memory fits: the runtime's ledger
    /// against the budget, and the machine's memory governor.
    fn can_admit(&self, extra_mb: u64) -> bool {
        let governor = self.inner.governor();
        self.admission_ledger()
            .is_ok_and(|ledger| Self::check_admission(&ledger, extra_mb, &governor).allows())
    }

    fn order_victims(&self, candidates: &mut [EvictionCandidate]) {
        candidates.sort_by_cached_key(|victim| {
            let cost = if self.inner.cost_based_eviction {
                let ns = match victim {
                    EvictionCandidate::Text(_, entry) => &entry.load_ns,
                    EvictionCandidate::Image(_, entry) => &entry.load_ns,
                }
                .load(Ordering::Relaxed);
                ns.checked_div(victim.charge()).unwrap_or(u64::MAX)
            } else {
                0
            };
            (cost, victim.order())
        });
    }

    /// The resident local model used longest ago, other than `keep`.
    fn least_recently_used(&self, keep: Option<ModelId>) -> Option<EvictionCandidate> {
        self.eviction_candidates(keep)?
            .into_iter()
            .min_by_key(EvictionCandidate::order)
    }

    fn eviction_candidates(&self, keep: Option<ModelId>) -> Option<Vec<EvictionCandidate>> {
        let mut candidates: Vec<_> = self
            .inner
            .models
            .lock()
            .ok()?
            .iter()
            .filter(|(id, entry)| {
                Some(**id) != keep && entry.source.is_local() && entry.is_resident() && entry.idle()
            })
            .map(|(id, entry)| EvictionCandidate::Text(*id, Arc::clone(entry)))
            .collect();
        candidates.extend(
            self.inner
                .image_models
                .lock()
                .ok()?
                .iter()
                .filter(|(id, entry)| {
                    Some(**id) != keep
                        && entry.resident.load(Ordering::SeqCst)
                        && !entry.busy.load(Ordering::SeqCst)
                })
                .map(|(id, entry)| EvictionCandidate::Image(*id, Arc::clone(entry))),
        );
        let pending = self.inner.pending.lock().ok()?;
        if !pending.is_empty() {
            candidates.retain(|victim| {
                let key = victim.key();
                !pending.iter().any(|load| load.matches(&key))
            });
        }
        Some(candidates)
    }

    /// Unload one model's weights while its key is reserved.
    fn unload(loaded: &Arc<Loaded>) -> Result<()> {
        Self::unload_if(loaded, || true)
    }

    fn unload_if(loaded: &Arc<Loaded>, allowed: impl FnOnce() -> bool) -> Result<()> {
        if !loaded.source.is_local() || !loaded.is_resident() {
            return Ok(());
        }
        let _claim = loaded.engine.controller().model.claim_unload()?;
        if !allowed() {
            return Err(Error::Busy);
        }
        loaded.engine.unload_model()?;
        loaded.set_resident(false);
        Ok(())
    }

    /// `model`'s entry, if it belongs to this runtime.
    fn own<'m>(&self, model: &'m Model) -> Result<&'m Arc<Loaded>> {
        if !model.belongs_to(&self.inner) {
            return Err(Error::InvalidRequest(format!(
                "{} belongs to another runtime",
                model.id()
            )));
        }
        Ok(model.loaded())
    }

    pub(crate) fn from_inner(inner: Arc<RuntimeInner>) -> Self {
        Self { inner }
    }

    fn register(&self, loaded: Loaded) -> Model {
        let id = ModelId(self.inner.next_id.fetch_add(1, Ordering::SeqCst));
        let loaded = Arc::new(loaded);
        if let Ok(mut models) = self.inner.models.lock() {
            models.insert(id, Arc::clone(&loaded));
        }
        Model::new(Arc::clone(&self.inner), id, loaded)
    }

    /// A model over a scripted backend, in a fresh runtime.
    ///
    /// The seam the facade's own tests use: the response mapping, the
    /// handle semantics, and what reaches the backend are contracts that do
    /// not need real weights to prove.
    #[cfg(test)]
    pub(crate) fn scripted(script: crate::test_support::Script) -> Model {
        let runtime = Self::new().expect("a default runtime always builds");
        runtime.scripted_in(script, 0)
    }

    #[cfg(test)]
    pub(crate) fn scripted_pair(&self, script: crate::test_support::Script) -> Model {
        let mut entry = Loaded::new(
            Engine::scripted(script),
            None,
            ModelSourceKind::LocalFile,
            None,
            1,
        );
        entry.draft_mode = crate::planning::Speculation::DFlash2;
        self.register(entry)
    }

    /// A scripted model in this runtime, `estimated_mb` on the ledger.
    #[cfg(test)]
    pub(crate) fn scripted_in(
        &self,
        script: crate::test_support::Script,
        estimated_mb: u64,
    ) -> Model {
        // Through the same admission as `load`, so eviction on load is
        // testable without weights.
        let mut admission = self.start_load(LoadKey::Independent, || Ok(())).unwrap();
        let engine = {
            self.make_room(&mut admission, estimated_mb, None).unwrap();
            self.require_admission(estimated_mb)
                .expect("scripted model fits its test budget");
            Engine::scripted_with_scheduling(
                script,
                self.inner.config.clone(),
                None,
                self.inner.scheduler.clone(),
            )
        };
        let model = self.register(Loaded::new(
            engine,
            Some("scripted".into()),
            ModelSourceKind::LocalFile,
            None,
            estimated_mb,
        ));
        model.loaded().touch();
        model
    }

    #[cfg(test)]
    pub(crate) fn scripted_image_in(
        &self,
        plan: crate::image::ImageMemoryPlan,
        factory: crate::image::Factory,
    ) -> Result<crate::image::ImageModel> {
        let reservation = self.reserve_image(plan.total_mb)?;
        self.register_image(reservation, "scripted image".into(), plan, factory)
    }
}

fn load_elapsed_ns(start: Instant) -> u64 {
    start.elapsed().as_nanos().try_into().unwrap_or(u64::MAX)
}

enum EvictionCandidate {
    Text(ModelId, Arc<Loaded>),
    Image(ModelId, Arc<crate::image::Entry>),
}

impl EvictionCandidate {
    fn charge(&self) -> u64 {
        match self {
            Self::Text(_, entry) => entry.estimated_mb,
            Self::Image(_, entry) => entry.plan.total_mb,
        }
    }

    fn order(&self) -> (Option<Instant>, ModelId) {
        match self {
            Self::Text(id, entry) => (entry.last_used(), *id),
            Self::Image(id, entry) => (entry.last_used(), *id),
        }
    }
    fn key(&self) -> LoadKey {
        match self {
            Self::Text(id, entry) => entry.load_key(*id),
            Self::Image(id, _) => LoadKey::Restore(*id),
        }
    }
}

/// One model's residency, from [`Runtime::residency`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ModelResidency {
    /// Which model.
    pub id: ModelId,
    /// Its display name, as [`ModelInfo::name`](super::model::ModelInfo::name).
    pub name: Option<String>,
    /// Whether the weights live on this machine at all.
    pub local: bool,
    /// Whether they are loaded right now. Always true for a remote model.
    pub resident: bool,
    /// Estimated allocation in MiB. For image models this includes the full
    /// peak workspace reservation as well as weights; this is not measured RSS.
    pub estimated_mb: u64,
    /// Time since the model last ran a turn or was preloaded; `None` if it
    /// never has.
    pub idle_for: Option<Duration>,
}

/// What a [`Runtime`] has resident (api_spec.md §4.5).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct ResidencySnapshot {
    /// Every model the runtime holds, by id, resident or not.
    pub models: Vec<ModelResidency>,
}

impl ResidencySnapshot {
    /// Whether `id`'s weights are resident. False for an unknown id.
    pub fn is_resident(&self, id: ModelId) -> bool {
        self.models.iter().any(|m| m.id == id && m.resident)
    }

    /// Ids of the models whose weights are resident, ascending.
    pub fn resident(&self) -> Vec<ModelId> {
        self.models
            .iter()
            .filter(|m| m.resident)
            .map(|m| m.id)
            .collect()
    }

    /// Estimated MB held by the resident local models.
    pub fn resident_mb(&self) -> u64 {
        self.models
            .iter()
            .filter(|m| m.local && m.resident)
            .map(|m| m.estimated_mb)
            .sum()
    }
}

/// Aggregate counters from [`Runtime::stats`] (api_spec.md §4.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct RuntimeStats {
    /// Models loaded into the runtime, resident or not.
    pub models: usize,
    /// Of those, how many have their weights resident.
    pub resident_models: usize,
    /// Estimated MB the resident local models hold.
    pub estimated_resident_mb: u64,
    /// Subset of estimated residency reserved for decision workers' peak usage.
    pub decision_reserved_mb: u64,
    /// Subset of estimated residency reserved for speech workers' peak usage.
    pub speech_reserved_mb: u64,
    /// Peak residency reserved by speaker diarization, including stopping workers.
    pub diarization_reserved_mb: u64,
    /// Host media/cache/finalization work, including stopping operations.
    pub working_memory_reserved_mb: u64,
    /// Subset of residency reserved for image component weights and peak workspace.
    pub image_reserved_mb: u64,
    /// Image jobs currently executing or waiting on the process-wide native gate.
    pub active_image_jobs: usize,
    /// Conversations the engines currently hold runtime state for, summed.
    pub active_sessions: usize,
    /// Models evicted to make room for another, over the runtime's life.
    /// Explicit [`Runtime::evict`] calls are not counted.
    pub evictions: u64,
}

impl std::fmt::Debug for Runtime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Runtime")
            .field("models", &self.models())
            .finish_non_exhaustive()
    }
}

/// Builds a [`Runtime`].
///
/// Small on purpose: nothing about backends or controllers belongs here.
#[derive(Default)]
pub struct RuntimeBuilder {
    scheduler: crate::controller::Scheduling,
    kv_cache: Option<crate::kv::KvCachePolicy>,
    catalog: Arc<Vec<planning::Candidate>>,
    history_capacity: usize,
    dynamic_kv: bool,
    cost_based_eviction: bool,
    config: ControllerConfig,
    settings: Option<Settings>,
}

impl RuntimeBuilder {
    /// Prefer evicting idle models with the lowest last successful load time
    /// per MiB released. Ties use least recent use, the default policy.
    /// Applies to automatic admission and planned idle reclamation.
    pub fn cost_based_eviction(mut self, enabled: bool) -> Self {
        self.cost_based_eviction = enabled;
        self
    }

    /// Bound pending jobs and their payload bytes on each model controller.
    /// Embedding and reranking requests share this limit until the utility
    /// worker takes them. A full queue returns [crate::Error::Busy].
    pub fn queue_limits(mut self, max_jobs: usize, max_bytes: usize) -> Self {
        self.scheduler = self.scheduler.with_queue_limits(max_jobs, max_bytes);
        self
    }

    /// Choose the scheduling tradeoff for ordinary foreground text prompts.
    /// FirstText and Throughput can increase cancellation latency during a batch.
    /// Set Responsive explicitly to keep adaptive sizing for blocking generation.
    /// Interruptible also limits preparation on idle resident sessions.
    pub fn prefill_policy(mut self, policy: crate::planning::PrefillPolicy) -> Self {
        self.scheduler.prefill_policy = Some(policy);
        self
    }

    /// Keep one cleared llama.cpp context per model for fresh greedy text
    /// generations. Automatic for ordinary text GGUF loads through [`Runtime::load`].
    /// Explicit planner requests default to off. The allocation occupies an existing session
    /// slot until another session needs it or the host revokes prewarming.
    /// Every prompt is tokenized and prefilled again.
    pub fn reuse_one_shot_contexts(mut self, enabled: bool) -> Self {
        self.scheduler.reuse_one_shot_contexts = Some(enabled);
        self
    }

    /// Size cold llama.cpp text contexts to the rendered prompt and explicit
    /// output cap. Only independent requests qualify. The full configured
    /// ceiling remains charged. Takes precedence over cleared context reuse.
    pub fn dynamic_kv(mut self, enabled: bool) -> Self {
        self.dynamic_kv = enabled;
        self
    }

    /// Share a GPU permit among generation controllers only. False disables it.
    pub fn shared_gpu_permit(mut self, enabled: bool) -> Self {
        self.scheduler = self.scheduler.with_shared_gpu_permit(enabled);
        self
    }

    /// Select participating GPU work. Replaces any earlier shared permit setting.
    pub fn gpu_permit_scope(mut self, scope: crate::planning::GpuPermitScope) -> Self {
        self.scheduler = self.scheduler.with_gpu_permit_scope(scope);
        self
    }

    /// Override environment-based KV persistence for this runtime. The memory
    /// cap is a standing reservation, released by disabling the cache.
    pub fn kv_cache(mut self, policy: crate::kv::KvCachePolicy) -> Self {
        self.kv_cache = Some(policy);
        self
    }

    /// Opt into execution reports. Zero (the default) disables collection.
    pub fn execution_history(mut self, capacity: usize) -> Self {
        self.history_capacity = capacity;
        self
    }

    /// How many conversations each model keeps warm at once before the
    /// least recently used is evicted from the cache (it is rebuilt on its
    /// next turn, at the cost of one re-read).
    pub fn max_active_sessions(mut self, n: usize) -> Self {
        self.config.max_active_chats = n.max(1);
        self
    }

    /// Sampling, stopping, and prompt settings every model starts from.
    pub fn settings(mut self, settings: Settings) -> Self {
        self.settings = Some(settings);
        self
    }

    /// Include the legacy Pio Chat identity, device and date in the built-in
    /// system prompt. Disable this for a host that supplies its own context.
    /// Does not remove host instructions, personas or model template tokens.
    /// Defaults on in 0.x and off from 1.0. Set this explicitly for a stable
    /// prompt across the migration. Call after [`Self::settings`], which replaces
    /// all prompt settings. `PIO_DISABLE_META_PROMPT=1` forces it off.
    pub fn include_meta(mut self, enabled: bool) -> Self {
        self.settings
            .get_or_insert_with(Settings::default)
            .prompt
            .include_meta = Some(enabled);
        self
    }

    /// Register a backend built outside the crate. A path the plugin claims
    /// is routed to it ahead of every built-in rule; see
    /// [`gen2::advanced::plugin`](crate::advanced::plugin).
    pub fn backend(mut self, plugin: crate::advanced::BackendPlugin) -> Self {
        self.config.plugins.push(Arc::new(plugin));
        self
    }

    /// Set the host application's resident-memory budget in MiB instead of
    /// using the automatic inference allocation. Includes chat allocations,
    /// image peak envelopes and decision reservations. Live pressure and process ceilings
    /// still apply at both runtime and controller admission. The host must
    /// leave space for its own UI and other work.
    pub(crate) fn resident_budget_mb(mut self, mb: u64) -> Self {
        self.config.resident_memory_budget_mb = Some(mb);
        self
    }

    /// Set the inference allocation shared by runtime and controller admission.
    /// Live memory pressure and process ceilings still apply; zero refuses
    /// local model admission. The value is in MiB, not decimal megabytes.
    pub fn resident_memory_budget_mb(self, mb: u64) -> Self {
        self.resident_budget_mb(mb)
    }

    /// Configure desktop headroom and a bounded paging allowance in MiB.
    /// Paging requires a reliable OS commit probe (currently Windows only).
    /// Process caps and live admission checks still apply; mobile is unchanged.
    pub fn desktop_memory_policy(mut self, system_reserve_mb: u64, max_paging_mb: u64) -> Self {
        self.config.desktop_memory_policy = crate::memory::DesktopMemoryPolicy {
            system_reserve_mb: Some(system_reserve_mb),
            max_paging_mb,
        };
        self
    }

    /// Build it. Starts nothing: backends start when a model is loaded.
    pub fn build(self) -> Result<Runtime> {
        planning::validate_catalog(&self.catalog)?;
        crate::advanced::plugin::validate_plugins(&self.config.plugins)?;
        let kv_cache =
            crate::kv::Cache::for_runtime(self.kv_cache, self.scheduler.signals.clone())?;
        let reserved = kv_cache.reserved_mb();
        let runtime = Runtime {
            inner: Arc::new(RuntimeInner {
                #[cfg(feature = "resource-audit")]
                _owner: crate::advanced::ownership::Owner::new("runtimes"),
                kv_cache,
                scheduler: self.scheduler,
                catalog: self.catalog,
                history: crate::planning::History::new(self.history_capacity),
                config: self.config,
                settings: self.settings.unwrap_or_default(),
                models: Mutex::new(HashMap::new()),
                image_models: Mutex::new(HashMap::new()),
                next_id: AtomicU64::new(0),
                next_load: AtomicU64::new(1),
                admission: Mutex::new(()),
                pending: Mutex::default(),
                dynamic_kv: self.dynamic_kv,
                cost_based_eviction: self.cost_based_eviction,
                evictions: AtomicU64::new(0),
                decision_reserved_mb: AtomicU64::new(0),
                decision_models: Mutex::new(Vec::new()),
                speech_reserved_mb: AtomicU64::new(0),
                speech_models: Mutex::new(Vec::new()),
                diarization_reserved_mb: AtomicU64::new(0),
                diarization_models: Mutex::new(Vec::new()),
                working_memory_reserved_mb: AtomicU64::new(0),
                utility_reserved_mb: AtomicU64::new(0),
            }),
        };
        if reserved > 0 && !runtime.can_admit(0) {
            return Err(Error::ResourceLimit {
                requested_mb: reserved,
            });
        }
        Ok(runtime)
    }
}

impl std::fmt::Debug for RuntimeBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RuntimeBuilder")
            .field("max_active_sessions", &self.config.max_active_chats)
            .finish_non_exhaustive()
    }
}

/// Which remote wire format a [`RemoteModelBuilder`] speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RemoteFormat {
    Responses,
    Gemini,
    OpenAi,
    Anthropic,
}

/// Connects a [`Model`] served by a remote endpoint. See
/// [`Runtime::openai`].
#[must_use = "a RemoteModelBuilder does nothing until .connect() is called"]
pub struct RemoteModelBuilder {
    runtime: Runtime,
    format: RemoteFormat,
    options: crate::cloud::Options,
    base_url: Option<String>,
    api_key: Option<String>,
    model: Option<String>,
}

impl RemoteModelBuilder {
    fn new(runtime: Runtime, format: RemoteFormat) -> Self {
        Self {
            runtime,
            format,
            options: Default::default(),
            base_url: None,
            api_key: None,
            model: None,
        }
    }

    /// The API root — `https://api.openai.com/v1`, or
    /// `http://localhost:11434/v1` for Ollama. Required.
    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = Some(url.into());
        self
    }

    /// The bearer token. Optional: a local server needs none.
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// The model the endpoint should serve — `"gpt-5-mini"`, `"qwen3:8b"`.
    /// Required: providers that serve several reject a request naming none.
    pub fn model(mut self, name: impl Into<String>) -> Self {
        self.model = Some(name.into());
        self
    }

    /// Configure provider features and bounded HTTP retries.
    pub fn options(mut self, options: crate::cloud::Options) -> Self {
        self.options = options;
        self
    }

    /// Register the model. Only Chat Completions probes /models.
    ///
    /// Credentials and model availability are checked by the first generation.
    pub fn connect(mut self) -> Result<Model> {
        let base_url = self.base_url.ok_or_else(|| {
            Error::InvalidRequest("a remote model needs .base_url(..), the API root".into())
        })?;
        let model = self.model.ok_or_else(|| {
            Error::InvalidRequest(
                "a remote model needs .model(..), the name the endpoint serves it under".into(),
            )
        })?;
        if model.trim().is_empty()
            || self.options.retries > 5
            || !(1..=600_000).contains(&self.options.timeout_ms)
        {
            return Err(Error::InvalidRequest(
                "invalid remote model, retry count or timeout".into(),
            ));
        }
        if self.format == RemoteFormat::Gemini
            && !model
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
        {
            return Err(Error::InvalidRequest(
                "expected a Gemini model ID without a path".into(),
            ));
        }
        #[cfg(feature = "backend-external-api")]
        {
            let url = reqwest::Url::parse(&base_url)
                .map_err(|_| Error::InvalidRequest("invalid API root".into()))?;
            if url.host_str() == Some("api.openai.com") && self.format == RemoteFormat::OpenAi {
                self.options.native_schema = true;
                self.options.include_usage = true;
                self.options.completion_tokens = true;
            }
            if !matches!(url.scheme(), "http" | "https")
                || url.query().is_some()
                || url.fragment().is_some()
                || url.password().is_some()
                || !url.username().is_empty()
            {
                return Err(Error::InvalidRequest(
                    "expected an HTTP(S) API root without credentials or query".into(),
                ));
            }
        }
        if self.format != RemoteFormat::OpenAi {
            self.options.native_schema = true;
        }
        let key = self.api_key.unwrap_or_default();
        let inner = &self.runtime.inner;
        let mut scheduling = inner.scheduler.clone();
        scheduling.remote = true;
        let builder = Engine::builder()
            .scheduling(scheduling)
            .kv_cache(inner.kv_cache.clone())
            .settings(inner.settings.clone())
            .config(inner.config.clone())
            .remote_model(&model);
        let builder = match self.format {
            RemoteFormat::Responses => builder.openai(base_url, key).wire_format("responses"),
            RemoteFormat::Gemini => builder.openai(base_url, key).wire_format("gemini"),
            RemoteFormat::OpenAi => builder.openai(base_url, key),
            RemoteFormat::Anthropic => builder.anthropic(base_url, key),
        };
        let mut engine = builder.build()?;
        engine.cloud = Some(self.options);
        let loaded = Loaded::new(engine, Some(model), ModelSourceKind::Remote, None, 0);
        Ok(self.runtime.register(loaded))
    }
}

impl std::fmt::Debug for RemoteModelBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemoteModelBuilder")
            .field("format", &self.format)
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "<set>"))
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::output::FinishReason;
    use crate::engine::Capabilities;
    use crate::test_support::{Script, Step};
    use crate::types::message::{FunctionDefinition, ToolSpec};

    #[test]
    fn resident_drafting_rechecks_pressure_and_drives_the_backend_spec() {
        use crate::backend::common::speculative::SpeculativeMode;
        use crate::{
            Session,
            planning::{Costs, DraftCosts, DraftReason, HostSignals, Pressure, Speculation},
        };
        use std::time::Duration;
        let mut settings = Settings::default();
        settings.sampling.temperature = Some(0.0);
        settings.stopping.max_tokens = Some(4);
        let rt = Runtime::builder()
            .settings(settings)
            .execution_history(4)
            .build()
            .unwrap();
        let script = Script::new().say(["hello"]);
        let model = rt.scripted_pair(script.clone());
        let timing = |first, per| Costs {
            first_visible: Duration::from_millis(first),
            per_token: Duration::from_millis(per),
            energy_microjoules: None,
        };
        let profile = DraftCosts {
            ordinary: timing(20, 10),
            drafted: timing(40, 5),
            expected_output_tokens: 50,
            first_visible_target: None,
        };
        let mut session = Session::new();
        for cap in [None, Some(0)] {
            let turn = model.turn(&mut session).draft_trial(Speculation::DFlash2);
            let turn = match cap {
                Some(n) => turn.max_tokens(n),
                None => turn,
            };
            assert_eq!(
                turn.explain_draft().unwrap().reason,
                DraftReason::Incompatible
            );
        }
        for arm in [Speculation::Off, Speculation::DFlash2] {
            let mut fresh = Session::new();
            let turn = model
                .turn(&mut fresh)
                .user("hi")
                .max_tokens(4)
                .greedy()
                .draft_costs(profile)
                .draft_trial(arm);
            let id = turn.request_id().unwrap();
            let plan = turn.explain_draft().unwrap();
            assert_eq!((plan.choice, plan.reason), (arm, DraftReason::Trial));
            assert_eq!(plan.output_tokens, 4);
            assert_eq!(plan.costs.expected_output_tokens, 0);
            assert_eq!(
                (plan.ordinary_time, plan.drafted_time, plan.review),
                (None, None, None)
            );
            turn.run().unwrap();
            let analysis = rt.explain_analyze(id).unwrap();
            assert_eq!(analysis.draft_at_dispatch, Some(plan));
            assert_eq!(analysis.draft, Some(plan));
            assert_eq!(
                script.specs_seen().pop().unwrap().speculative == Some(SpeculativeMode::Off),
                arm == Speculation::Off
            );
        }
        let inherited = model
            .turn(&mut session)
            .user("hi")
            .draft_trial(Speculation::DFlash2)
            .draft_costs(profile);
        let preview = inherited.explain_draft().unwrap();
        assert_eq!(preview.output_tokens, 4);
        assert_eq!(preview.reason, DraftReason::Completion);
        assert_eq!(preview.choice, Speculation::Off);
        inherited.run().unwrap();
        let inherited_spec = script.specs_seen().pop().unwrap();
        assert_eq!(inherited_spec.temperature, Some(0.0));
        assert_eq!(inherited_spec.max_tokens, Some(4));
        let mut with_tools = Session::new()
            .with_tools(crate::ToolSet::new().with(crate::ToolDefinition::new("read")));
        let offered = model
            .turn(&mut with_tools)
            .max_tokens(32)
            .draft_costs(profile);
        assert_eq!(
            offered.explain_draft().unwrap().reason,
            DraftReason::Incompatible
        );
        let suppressed = offered.tool_choice(crate::ToolChoice::None);
        assert_eq!(
            suppressed.explain_draft().unwrap().choice,
            Speculation::DFlash2
        );
        for (cap, pressure, choice, reason) in [
            (4, false, Speculation::Off, DraftReason::Completion),
            (32, false, Speculation::DFlash2, DraftReason::Completion),
            (32, true, Speculation::Off, DraftReason::HostPressure),
        ] {
            let mut session = Session::new();
            let turn = model
                .turn(&mut session)
                .user("hi")
                .max_tokens(cap)
                .greedy()
                .draft_costs(profile);
            let id = turn.request_id().unwrap();
            let preview = turn.explain_draft().unwrap();
            assert_eq!(preview.choice == Speculation::DFlash2, cap == 32);
            if pressure {
                let mut signals = HostSignals::at(Instant::now());
                signals.pressure = Some(Pressure::Constrained);
                host::publish_host_sample(&rt, signals);
            }
            turn.run().unwrap();
            let decision = rt.draft_plan(id).unwrap();
            assert_eq!((decision.choice, decision.reason), (choice, reason));
            let actual = script.specs_seen().pop().unwrap();
            assert_eq!(
                actual.speculative == Some(SpeculativeMode::Off),
                choice == Speculation::Off
            );
            assert_eq!(rt.residency().resident_mb(), 1);
        }
        let mut session = Session::new();
        assert!(model.turn(&mut session).explain_draft().is_none());
        let strict = model
            .turn(&mut session)
            .greedy()
            .full_context()
            .draft_costs(profile);
        assert_eq!(
            strict.explain_draft().unwrap().reason,
            DraftReason::Incompatible
        );
        let sampling = model
            .turn(&mut session)
            .temperature(0.7)
            .draft_costs(profile);
        assert_eq!(
            sampling.explain_draft().unwrap().reason,
            DraftReason::NonGreedy
        );
    }

    #[test]
    fn resident_calibration_keeps_sparse_turns_off_and_rejects_missing_work() {
        use crate::backend::common::speculative::SpeculativeMode;
        use crate::{
            Session,
            planning::{Costs, DraftCalibration, DraftCosts, DraftReason, Speculation},
        };
        use std::time::Duration;
        let rt = Runtime::builder().execution_history(2).build().unwrap();
        let script = Script::new().say(["hello"; 32]);
        let model = rt.scripted_pair(script.clone());
        let mut calibration = DraftCalibration::new(&model, 32).unwrap();
        let timing = |per| Costs {
            first_visible: Duration::from_millis(20),
            per_token: Duration::from_millis(per),
            energy_microjoules: None,
        };
        let costs = DraftCosts {
            ordinary: timing(10),
            drafted: timing(5),
            expected_output_tokens: 32,
            first_visible_target: None,
        };
        let mut session = Session::new();
        let turn = model
            .turn(&mut session)
            .user("hi")
            .greedy()
            .max_tokens(32)
            .draft_costs(costs)
            .calibrated_draft(&calibration, None);
        let preview = turn.explain_draft().unwrap();
        assert_eq!(preview.choice, Speculation::Off);
        assert_eq!(preview.reason, DraftReason::Unqualified);
        assert_eq!(preview.review, Some(calibration.review()));
        let ordinary = turn.request_id().unwrap();
        turn.run().unwrap();
        assert_eq!(
            script.specs_seen().pop().unwrap().speculative,
            Some(SpeculativeMode::Off)
        );
        let analysis = rt.explain_analyze(ordinary).unwrap();
        assert_eq!(analysis.draft_at_dispatch, Some(preview));
        assert_eq!(analysis.draft, Some(preview));

        let mut session = Session::new();
        let turn = model
            .turn(&mut session)
            .user("hi")
            .greedy()
            .max_tokens(32)
            .calibrated_draft(&calibration, None)
            .draft_costs(costs);
        let preview = turn.explain_draft().unwrap();
        assert_eq!(preview.choice, Speculation::DFlash2);
        assert_eq!(preview.review, None);
        let drafted = turn.request_id().unwrap();
        turn.run().unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while rt
            .controller_timing(drafted)
            .unwrap()
            .slot_released_us
            .is_none()
        {
            assert!(Instant::now() < deadline, "slot still held");
            std::thread::yield_now();
        }
        let analysis = rt.explain_analyze(drafted).unwrap();
        assert_eq!(analysis.draft, Some(preview));
        assert!(analysis.decode.unwrap().draft.is_none());
        assert!(
            calibration
                .record_pair(ordinary, drafted, true, None)
                .is_err()
        );
        assert_eq!(calibration.review().pairs, 0);
    }

    #[test]
    fn resident_profiles_expire_on_reload_including_prebuilt_turns() {
        use crate::{
            Session,
            planning::{
                DraftCalibration, DraftReason, PrefillCalibration, PrefillFallback,
                PrefillRecommendation,
            },
        };
        let rt = Runtime::builder().execution_history(4).build().unwrap();
        let model = rt.scripted_pair(Script::new().say(["hello"]));
        let draft = DraftCalibration::new(&model, 4).unwrap();
        let prefill = PrefillCalibration::new(&model).unwrap();
        let mut a = Session::new();
        let mut b = Session::new();
        let step = std::time::Duration::from_millis(50);
        let turn = model
            .turn(&mut a)
            .user("hi")
            .greedy()
            .max_tokens(4)
            .calibrated_prefill(&prefill, step);
        let other = model
            .turn(&mut b)
            .greedy()
            .max_tokens(4)
            .calibrated_draft(&draft, None);
        assert_eq!(
            turn.explain_schedule().prefill_fallback,
            Some(PrefillFallback::Unqualified)
        );
        assert_eq!(
            other.explain_draft().unwrap().reason,
            DraftReason::Unqualified
        );
        rt.evict(&model).unwrap();
        rt.preload(&model).unwrap();
        assert!(!turn.explain().requires_restore);
        assert_eq!(
            other.explain_draft().unwrap().reason,
            DraftReason::Incompatible
        );
        assert_eq!(
            turn.explain_schedule().prefill_fallback,
            Some(PrefillFallback::Incompatible)
        );
        assert_eq!(
            prefill.snapshot(&model).recommendation,
            PrefillRecommendation::Incompatible
        );
        let id = turn.request_id().unwrap();
        turn.run().unwrap();
        assert_eq!(
            rt.schedule_plan(id).unwrap().prefill_fallback,
            Some(PrefillFallback::Incompatible)
        );
    }

    #[test]
    fn resident_draft_refuses_controller_idle_restore_at_preview_and_dispatch() {
        use crate::backend::common::speculative::SpeculativeMode;
        use crate::{
            Session,
            planning::{DraftCalibration, DraftReason, Speculation},
        };

        let rt = Runtime::builder().execution_history(2).build().unwrap();
        let script = Script::new().say(["hello"]);
        let model = rt.scripted_pair(script.clone());
        let calibration = DraftCalibration::new(&model, 4).unwrap();
        let mut session = Session::new();
        let turn = model
            .turn(&mut session)
            .user("hi")
            .greedy()
            .max_tokens(4)
            .calibrated_draft(&calibration, None);
        let id = turn.request_id().unwrap();
        assert!(model.loaded().engine.is_model_loaded());
        assert!(!turn.explain().requires_restore);

        model.loaded().engine.unload_model().unwrap();
        assert!(model.loaded().is_resident());
        assert!(turn.explain().requires_restore);
        let mut other = Session::new();
        let trial = model
            .turn(&mut other)
            .greedy()
            .max_tokens(4)
            .draft_trial(Speculation::DFlash2);
        assert_eq!(
            trial.explain_draft().unwrap().reason,
            DraftReason::Incompatible
        );
        let preview = turn.explain_draft().unwrap();
        assert_eq!(preview.choice, Speculation::Off);
        assert_eq!(preview.reason, DraftReason::Incompatible);
        assert!(!model.loaded().engine.is_model_loaded());

        turn.run().unwrap();
        let analysis = rt.explain_analyze(id).unwrap();
        assert!(analysis.report.plan.requires_restore);
        assert_eq!(analysis.draft_at_dispatch, Some(preview));
        assert_eq!(
            script.specs_seen().pop().unwrap().speculative,
            Some(SpeculativeMode::Off)
        );
        assert!(model.loaded().engine.is_model_loaded());
    }

    #[test]
    fn resident_drafting_stops_when_pressure_arrives_behind_a_permit() {
        for trial in [false, true] {
            check_pressure_behind_permit(trial);
        }
    }

    fn check_pressure_behind_permit(trial: bool) {
        use crate::backend::common::speculative::SpeculativeMode;
        use crate::{
            Session,
            planning::{Costs, DraftCosts, DraftReason, HostSignals, Pressure, Speculation},
            test_support::Gate,
        };
        use std::time::Duration;
        let rt = Runtime::builder()
            .execution_history(2)
            .shared_gpu_permit(true)
            .build()
            .unwrap();
        let gate = Gate::new();
        let owner = Script::new().on_gpu().say(["held"]);
        owner.block_next_prefill(gate.clone());
        let first = rt.scripted_in(owner, 1);
        let script = Script::new().on_gpu().say(["ok"]);
        let engine = Engine::scripted_with_scheduling(
            script.clone(),
            rt.inner.config.clone(),
            None,
            rt.inner.scheduler.clone(),
        );
        let mut entry = Loaded::new(engine, None, ModelSourceKind::LocalFile, None, 1);
        entry.draft_mode = crate::planning::Speculation::DFlash2;
        let model = rt.register(entry);
        let held = first.generate("hold").stream().unwrap();
        assert!(gate.wait_until_reached());
        let mut session = Session::new();
        let turn = model
            .turn(&mut session)
            .user("next")
            .greedy()
            .max_tokens(50);
        let turn = if trial {
            turn.draft_trial(Speculation::DFlash2)
        } else {
            let costs = |ms| Costs {
                first_visible: Duration::from_millis(5),
                per_token: Duration::from_millis(ms),
                energy_microjoules: None,
            };
            turn.draft_costs(DraftCosts {
                ordinary: costs(10),
                drafted: costs(5),
                expected_output_tokens: 50,
                first_visible_target: None,
            })
        };
        let id = turn.request_id().unwrap();
        assert_eq!(turn.explain_draft().unwrap().choice, Speculation::DFlash2);
        let stream = turn.stream().unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while rt.gpu_permit_stats().unwrap().waiters == 0 {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(2));
        }
        let mut signals = HostSignals::at(Instant::now());
        signals.pressure = Some(Pressure::Constrained);
        host::publish_host_sample(&rt, signals);
        gate.open();
        assert_eq!(held.finish().unwrap().text(), "held");
        assert_eq!(stream.finish().unwrap().text(), "ok");
        assert_eq!(
            script.specs_seen().pop().unwrap().speculative,
            Some(SpeculativeMode::Off)
        );
        assert_eq!(rt.draft_plan(id).unwrap().reason, DraftReason::HostPressure);
        let analysis = rt.explain_analyze(id).unwrap();
        assert_eq!(
            analysis.draft_at_dispatch.unwrap().choice,
            Speculation::DFlash2
        );
        assert_eq!(analysis.draft, rt.draft_plan(id));
        assert!(
            analysis
                .to_string()
                .contains("Rechecked draft Off   HostPressure")
        );
        assert_eq!(script.specs_seen().len(), 1);
    }

    #[test]
    fn a_queued_deadline_can_expire_while_another_controller_holds_the_gpu() {
        use crate::{Session, test_support::Gate};
        use std::time::Duration;
        let rt = Runtime::builder()
            .queue_limits(1, 4096)
            .execution_history(4)
            .shared_gpu_permit(true)
            .build()
            .unwrap();
        let gate = Gate::new();
        assert_eq!(rt.gpu_permit_stats(), Some(Default::default()));
        assert!(Runtime::new().unwrap().gpu_permit_stats().is_none());
        let owner = Script::new().on_gpu().say(["first"]);
        owner.block_next_prefill(gate.clone());
        let first = rt.scripted_in(owner, 0);
        let peer = Script::new().on_gpu().say(["next"]);
        let second = rt.scripted_in(peer.clone(), 0);
        let mut active = Session::new();
        let running = first.turn(&mut active).user("occupy").stream().unwrap();
        assert!(gate.wait_until_reached());
        assert!(rt.gpu_permit_stats().unwrap().busy);
        let mut waiting = Session::new();
        let deadline = Instant::now() + Duration::from_millis(100);
        let turn = second
            .turn(&mut waiting)
            .user("queued")
            .start_before(deadline);
        let id = turn.request_id().unwrap();
        let stream = turn.stream().unwrap();
        let (done, result) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                let ended = stream.finish();
                let _ = done.send((Instant::now(), ended));
            });
            let observed = result.recv_timeout(Duration::from_secs(2));
            gate.open();
            let (when, ended) =
                observed.expect("deadline waited for another controller's GPU permit");
            assert!(when >= deadline);
            assert!(matches!(ended, Err(Error::DeadlineExceeded)));
        });
        assert!(waiting.is_empty(), "retry would replay the refused input");
        let report = rt.execution_report(id).unwrap();
        assert_eq!(report.outcome, crate::planning::Outcome::Refused);
        assert!(report.queue_delay_us.is_some());
        assert_eq!(rt.controller_timing(id).unwrap().started_us, None);
        assert_eq!(
            rt.explain_analyze(id).unwrap().failure_code,
            Some("deadline_exceeded")
        );
        assert_eq!(peer.count("start_session"), 0);
        assert_eq!(running.finish().unwrap().text(), "first");
        assert_eq!(
            second
                .turn(&mut waiting)
                .user("retry")
                .run()
                .unwrap()
                .text(),
            "next"
        );
        assert_eq!(peer.count("start_session"), 1);
    }

    #[cfg(feature = "tokio")]
    #[tokio::test]
    async fn queued_deadline_preserves_an_open_tool_call_without_reporting() {
        use crate::{
            Session,
            test_support::Gate,
            types::message::{Message, ToolCall},
        };
        let rt = Runtime::builder()
            .execution_history(0)
            .shared_gpu_permit(true)
            .build()
            .unwrap();
        let gate = Gate::new();
        let owner = Script::new().on_gpu().say(["first"]);
        owner.block_next_prefill(gate.clone());
        let first = rt.scripted_in(owner, 0);
        let second = rt.scripted_in(Script::new().on_gpu().say(["next"]), 0);
        let running = first.generate("occupy").stream().unwrap();
        assert!(gate.wait_until_reached());
        let mut session = Session::new();
        session.push_user("weather?");
        session.push(Message::assistant_tool_calls(vec![ToolCall {
            id: "c1".into(),
            r#type: "function".into(),
            function: FunctionDefinition {
                description: None,
                name: "weather".into(),
                arguments: serde_json::json!({}),
            },
        }]));
        let original = serde_json::to_value(&session).unwrap();
        let revision = session.revision();
        let next_id = session.next_message_id();
        let reply = Message::tool_result_for("c1", "clear");
        let turn = second
            .turn(&mut session)
            .message(reply.clone())
            .start_before(Instant::now() + std::time::Duration::from_millis(100));
        assert!(turn.request_id().is_none());
        let result = turn.stream_async().await.unwrap().finish().await;
        gate.open();
        assert!(matches!(result, Err(Error::DeadlineExceeded)));
        assert_eq!(serde_json::to_value(&session).unwrap(), original);
        assert_eq!(session.revision(), revision);
        assert_eq!(session.next_message_id(), next_id);
        assert_eq!(running.finish().unwrap().text(), "first");
        assert_eq!(
            second
                .turn(&mut session)
                .message(reply)
                .run_async()
                .await
                .unwrap()
                .text(),
            "next"
        );
        assert_eq!(session.len(), 4);
    }

    #[cfg(feature = "backend-llamacpp")]
    #[test]
    fn foreground_reclaims_the_only_queue_slot_from_a_hint_waiting_for_gpu() {
        use crate::controller::ControllerCmd;
        use crate::kv::{Cache, KvCachePolicy, PromptStatus};
        use crate::test_support::Gate;
        use std::sync::{OnceLock, mpsc};
        use std::time::Duration;

        let rt = Runtime::builder()
            .queue_limits(1, 4096)
            .shared_gpu_permit(true)
            .build()
            .unwrap();
        let gate = Gate::new();
        let owner = Script::new().on_gpu().say(["first"]);
        owner.block_next_prefill(gate.clone());
        let first = rt.scripted_in(owner, 0);
        let model = rt.scripted_in(Script::new().on_gpu().say(["next"]), 0);
        let running = first.generate("occupy").stream().unwrap();
        assert!(gate.wait_until_reached());

        let cache = Cache::for_runtime(
            Some(KvCachePolicy::memory("hint", 4096).with_shared_prompts()),
            Arc::default(),
        )
        .unwrap();
        let request = cache.prompt_request();
        let clock = Arc::new(crate::planning::ControllerClock::default());
        clock.dispatch.set(Instant::now()).unwrap();
        clock.prompt.set(request.clone()).unwrap();
        let receiver = Arc::new(OnceLock::new());
        let (tx, rx) = mpsc::sync_channel(1);
        model
            .engine()
            .send(ControllerCmd::RunTurn {
                priority: crate::Priority::Background,
                start_before: None,
                clock: Some(clock),
                receiver: Arc::downgrade(&receiver),
                chat_id: "hint".into(),
                messages: vec![crate::types::message::Message::user("hello")],
                transcript: None,
                gen_spec: Default::default(),
                thinking: Default::default(),
                tools: None,
                tx,
                cancel: request.cancel(),
            })
            .unwrap();
        let until = Instant::now() + Duration::from_secs(1);
        while rt.gpu_permit_stats().unwrap().waiters == 0 {
            assert!(Instant::now() < until);
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(matches!(
            model.generate("x".repeat(4097)).stream(),
            Err(crate::Error::Busy)
        ));
        assert!(request.report().is_none());
        let next = model.generate("replacement").stream().unwrap();
        assert!(matches!(
            rx.recv_timeout(Duration::from_secs(1)),
            Err(mpsc::RecvTimeoutError::Disconnected)
        ));
        assert_eq!(request.report().unwrap().status, PromptStatus::Busy);
        assert!(matches!(
            model.generate("overflow").stream(),
            Err(crate::Error::Busy)
        ));
        gate.open();
        assert_eq!(running.finish().unwrap().text(), "first");
        assert_eq!(next.finish().unwrap().text(), "next");
    }

    #[test]
    fn emergency_refuses_queued_turns_without_a_gpu_grant() {
        use crate::{
            Priority, Session,
            planning::{HostSignals, Pressure},
            test_support::Gate,
        };
        use std::time::Duration;

        for (priority, history) in [(Priority::Foreground, 4), (Priority::Background, 0)] {
            let rt = Runtime::builder()
                .execution_history(history)
                .queue_limits(1, 4096)
                .shared_gpu_permit(true)
                .build()
                .unwrap();
            let gate = Gate::new();
            let owner = Script::new().on_gpu().say(["first"]);
            owner.block_next_prefill(gate.clone());
            let first = rt.scripted_in(owner, 0);
            let peer = Script::new().on_gpu().say(["next"]);
            let second = rt.scripted_in(peer.clone(), 0);
            let running = first.generate("occupy").stream().unwrap();
            assert!(gate.wait_until_reached());
            let mut waiting = Session::new();
            waiting.push_user("kept");
            let before = serde_json::to_vec(&waiting).unwrap();
            let turn = second.turn(&mut waiting).user("queued").priority(priority);
            let id = turn.request_id();
            let stream = turn.stream().unwrap();
            let end = Instant::now() + Duration::from_secs(2);
            while rt.gpu_permit_stats().unwrap().waiters != 1 && Instant::now() < end {
                std::thread::yield_now();
            }
            let queued = rt.gpu_permit_stats().unwrap();
            let mut sample = HostSignals::at(Instant::now());
            sample.pressure = Some(Pressure::Emergency);
            host::publish_host_sample(&rt, sample);
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::scope(|scope| {
                scope.spawn(move || {
                    let _ = tx.send(stream.finish());
                });
                let result = rx.recv_timeout(Duration::from_secs(1));
                let status = rt.gpu_permit_stats().unwrap();
                gate.open();
                assert_eq!(queued.waiters, 1);
                assert!(matches!(result, Ok(Err(Error::Busy))), "{result:?}");
                assert_eq!(status.grants, queued.grants);
                assert!(status.busy);
            });
            assert_eq!(serde_json::to_vec(&waiting).unwrap(), before);
            if let Some(id) = id {
                let report = rt.execution_report(id).unwrap();
                assert_eq!(report.outcome, crate::planning::Outcome::Refused);
                assert!(report.queue_delay_us.is_some());
                assert_eq!(rt.controller_timing(id).unwrap().started_us, None);
                let analysis = rt.explain_analyze(id).unwrap();
                assert_eq!(analysis.failure_code, Some("busy"));
                assert_eq!(
                    analysis.emergency_action,
                    Some(crate::planning::EmergencyAction::RefusedInQueue)
                );
                assert!(analysis.to_string().contains("RefusedInQueue"));
                let next = second.turn(&mut waiting).user("retry");
                let retry_id = next.request_id().unwrap();
                assert!(matches!(next.run(), Err(Error::Busy)));
                let refused = rt.explain_analyze(retry_id).unwrap();
                assert_eq!(
                    refused.emergency_action,
                    Some(crate::planning::EmergencyAction::RefusedAtSubmission)
                );
                assert!(refused.report.queue_delay_us.is_none());
                assert_eq!(serde_json::to_vec(&waiting).unwrap(), before);
            }
            assert_eq!(peer.count("start_session"), 0);
            assert_eq!(running.finish().unwrap().text(), "first");
        }
    }

    #[test]
    fn dropping_a_queued_stream_releases_capacity_before_the_gpu_permit() {
        use crate::{Session, test_support::Gate};
        let rt = Runtime::builder()
            .queue_limits(1, 4096)
            .execution_history(4)
            .shared_gpu_permit(true)
            .build()
            .unwrap();
        let gate = Gate::new();
        let owner = Script::new().on_gpu().say(["first"]);
        owner.block_next_prefill(gate.clone());
        let first = rt.scripted_in(owner, 0);
        let peer = Script::new().on_gpu().say(["next"]);
        let second = rt.scripted_in(peer.clone(), 0);
        let running = first.generate("occupy").stream().unwrap();
        assert!(gate.wait_until_reached());
        let mut session = Session::new();
        let stream = second
            .turn(&mut session)
            .user("abandoned")
            .stream()
            .unwrap();
        let wait_for = |n| {
            let until = Instant::now() + std::time::Duration::from_secs(1);
            while rt.gpu_permit_stats().unwrap().waiters != n {
                assert!(Instant::now() < until, "expected {n} waiters");
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        };
        wait_for(1);
        drop(stream);
        wait_for(0);
        let next = second.generate("replacement").stream().unwrap();
        assert_eq!(peer.count("start_session"), 0);
        gate.open();
        assert_eq!(running.finish().unwrap().text(), "first");
        assert_eq!(next.finish().unwrap().text(), "next");
        assert_eq!(peer.count("start_session"), 1);
    }

    #[test]
    fn occupied_slot_refuses_a_queued_turn_without_committing_input() {
        use crate::Session;
        for history in [0, 8] {
            let rt = Runtime::builder()
                .max_active_sessions(1)
                .execution_history(history)
                .build()
                .unwrap();
            let model = rt.scripted_in(
                Script::new()
                    .capable_of(Capabilities::TEXT | Capabilities::MICROPHONE)
                    .say(["done"]),
                0,
            );
            let mut active = Session::new();
            let capture = model.turn(&mut active).start_microphone().unwrap();
            let mut waiting = Session::new();
            waiting.push_user("kept");
            let before = serde_json::to_vec(&waiting).unwrap();
            let turn = model.turn(&mut waiting).user("once");
            let id = turn.request_id();
            let stream = turn.stream().unwrap();
            assert!(matches!(stream.finish(), Err(Error::Busy)));
            assert_eq!(serde_json::to_vec(&waiting).unwrap(), before);
            if let Some(id) = id {
                let report = rt.execution_report(id).unwrap();
                assert_eq!(report.outcome, crate::planning::Outcome::Refused);
                assert!(report.queue_delay_us.is_some());
                let timing = rt.controller_timing(id).unwrap();
                assert_eq!(timing.started_us, None);
                assert_eq!(timing.slot_released_us, None);
            }
            drop(capture);
            assert_eq!(
                model.turn(&mut waiting).user("once").run().unwrap().text(),
                "done"
            );
            assert_eq!(waiting.len(), 3);
        }
    }

    #[test]
    fn occupied_slot_reports_microphone_refusal_before_the_response_stream() {
        use crate::Session;
        let rt = Runtime::builder()
            .max_active_sessions(1)
            .execution_history(4)
            .build()
            .unwrap();
        let model = rt.scripted_in(
            Script::new().capable_of(Capabilities::TEXT | Capabilities::MICROPHONE),
            0,
        );
        let mut active = Session::new();
        let _capture = model.turn(&mut active).start_microphone().unwrap();
        let mut waiting = Session::new();
        let turn = model.turn(&mut waiting).user("staged");
        let id = turn.request_id().unwrap();
        assert!(matches!(turn.start_microphone(), Err(Error::Busy)));
        assert_eq!(
            rt.execution_report(id).unwrap().outcome,
            crate::planning::Outcome::Refused
        );
        assert!(waiting.events().is_empty());
    }

    #[test]
    fn host_limits_busy_and_start_deadlines_are_checked_before_inference() {
        use crate::{Priority, Session};
        let rt = Runtime::builder()
            .queue_limits(1, 1024)
            .execution_history(8)
            .shared_gpu_permit(true)
            .build()
            .unwrap();
        let script = Script::new().say(["ok"]);
        let model = rt.scripted_in(script.clone(), 0);
        let mut chat = Session::new();
        let err = model
            .turn(&mut chat)
            .user("x".repeat(4096))
            .run()
            .unwrap_err();
        assert!(matches!(err, Error::Busy) && err.is_retryable());
        assert!(chat.events().is_empty());
        assert!(chat.is_empty());
        let err = model
            .turn(&mut chat)
            .user("x")
            .start_before(Instant::now())
            .run()
            .unwrap_err();
        assert!(matches!(err, Error::DeadlineExceeded));
        let mut host = crate::planning::HostSignals::at(Instant::now());
        host.paused = true;
        host::publish_host_sample(&rt, host);
        assert!(matches!(
            model
                .turn(&mut chat)
                .user("x")
                .priority(Priority::Background)
                .run(),
            Err(Error::Busy)
        ));
        assert!(chat.is_empty());
        assert_eq!(script.count("pull"), 0);
        let response = model.turn(&mut chat).user("short").run().unwrap();
        assert_eq!(response.text(), "ok");
        assert!(
            response
                .execution_report()
                .unwrap()
                .queue_delay_us
                .is_some()
        );
    }

    #[test]
    fn a_model_generates_text_and_keeps_nothing() {
        let model = Runtime::scripted(Script::new().say(["hi ", "there"]));
        let first = model.generate("x").text().expect("should generate");
        let second = model.generate("x").text().expect("should generate again");
        assert_eq!(first, "hi there");
        assert_eq!(
            second, first,
            "each generation starts fresh — a second call must not continue the first"
        );
    }

    #[test]
    fn explicit_projector_load_requires_both_local_files() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("model.gguf");
        let projector = dir.path().join("projector.gguf");
        std::fs::write(&model, b"not a model").unwrap();
        let runtime = Runtime::new().unwrap();
        let error = runtime.load_with_projector(&model, &projector).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("local model and projector files are required")
        );
        assert!(runtime.models().is_empty());
    }

    #[test]
    fn run_returns_a_structured_response() {
        let model = Runtime::scripted(Script::new().say(["done"]));
        let response = model
            .generate("x")
            .max_tokens(64)
            .run()
            .expect("should generate");
        assert_eq!(response.text(), "done");
        assert_eq!(*response.finish_reason(), FinishReason::Stop);
        assert!(response.tool_calls().is_empty());
        assert_eq!(response.reasoning(), None);
    }

    #[test]
    fn a_tool_call_comes_back_structured_with_its_own_finish_reason() {
        let model = Runtime::scripted(Script::new().program([
            Step::tool_call("get_weather", r#"{"city":"Paris"}"#),
            Step::eos(),
        ]));
        let response = model
            .generate("Weather in Paris?")
            .tools([ToolSpec {
                r#type: "function".into(),
                function: FunctionDefinition {
                    name: "get_weather".into(),
                    description: Some("Current weather".into()),
                    arguments: serde_json::json!({"type": "object"}),
                },
            }])
            .run()
            .expect("should generate");
        assert_eq!(*response.finish_reason(), FinishReason::ToolCall);
        let calls = response.tool_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments["city"], "Paris");
        assert_eq!(response.text(), "");
    }

    #[test]
    fn tools_and_system_reach_the_backend() {
        let script = Script::new().say(["ok"]);
        let model = Runtime::scripted(script.clone());
        model
            .generate("x")
            .system("Be terse.")
            .tools([ToolSpec {
                r#type: "function".into(),
                function: FunctionDefinition {
                    name: "read".into(),
                    description: None,
                    arguments: serde_json::json!({}),
                },
            }])
            .text()
            .expect("should generate");
        assert_eq!(script.tools_seen(), vec![vec!["read".to_string()]]);
        assert!(
            script.seen().iter().any(|m| m.contains("Be terse.")),
            "the system prompt must reach the backend, saw: {:?}",
            script.seen()
        );
    }

    #[test]
    fn sampling_knobs_reach_the_backend() {
        let script = Script::new().say(["ok"]);
        let model = Runtime::scripted(script.clone());
        model
            .generate("x")
            .temperature(0.3)
            .max_tokens(7)
            .seed(9)
            .top_p(0.5)
            .top_k(3)
            .text()
            .expect("should generate");
        let spec = script.specs_seen().pop().expect("one turn ran");
        assert_eq!(spec.temperature, Some(0.3));
        assert_eq!(spec.max_tokens, Some(7));
        assert_eq!(spec.seed, Some(9));
        assert_eq!(spec.top_p, Some(0.5));
        assert_eq!(spec.top_k, Some(3));
    }

    #[test]
    fn clones_are_the_same_model() {
        let model = Runtime::scripted(Script::new().say(["a"]));
        let other = model.clone();
        assert_eq!(model.id(), other.id());
        assert_eq!(model.info(), other.info());
        // And usable from another thread.
        let text = std::thread::spawn(move || other.generate("x").text())
            .join()
            .expect("thread should not panic")
            .expect("should generate");
        assert_eq!(text, "a");
    }

    #[test]
    fn info_and_capabilities_describe_the_loaded_model() {
        let model = Runtime::scripted(
            Script::new()
                .context(2048)
                .capable_of(Capabilities::TEXT | Capabilities::IMAGES),
        );
        let info = model.info();
        assert_eq!(info.context_window, Some(2048));
        assert_eq!(info.source, ModelSourceKind::LocalFile);
        assert!(info.local);
        assert_eq!(info.name.as_deref(), Some("scripted"));

        let caps = model.capabilities();
        assert!(caps.text);
        assert!(caps.images);
        assert!(!caps.audio);
        assert!(
            !caps.reasoning,
            "nothing about a scripted backend says it reasons"
        );
    }

    #[test]
    fn a_model_hands_back_the_runtime_it_lives_in() {
        let model = Runtime::scripted(Script::new());
        assert_eq!(model.runtime().models(), vec![model.id()]);
    }

    #[test]
    fn a_runtime_lists_what_it_loaded() {
        let runtime = Runtime::builder()
            .max_active_sessions(2)
            .build()
            .expect("builds");
        assert!(runtime.models().is_empty());
        let a = runtime.scripted_in(Script::new(), 0);
        let b = runtime.scripted_in(Script::new(), 0);
        assert_ne!(a.id(), b.id());
        assert_eq!(runtime.models(), vec![a.id(), b.id()]);
    }

    #[test]
    fn a_failed_load_is_an_error_and_starts_no_lingering_controller() {
        // `gen2::load` builds an engine, which starts the loop before
        // loading. If the load fails, the half-built engine must drop and
        // join it — otherwise every typo'd path leaks a thread.
        for _ in 0..8 {
            assert!(crate::load("/nonexistent/model.gguf").is_err());
        }
        let runtime = Runtime::new().expect("builds");
        assert!(runtime.load("/nonexistent/model.gguf").is_err());
        assert!(
            runtime.models().is_empty(),
            "a model that failed to load must not be registered"
        );
    }

    #[test]
    fn decision_reservations_block_chat_restore_and_release_exactly() {
        let runtime = Runtime::builder()
            .resident_memory_budget_mb(1000)
            .build()
            .unwrap();
        let chat = runtime.scripted_in(Script::new(), 800);
        Runtime::unload(chat.loaded()).unwrap();
        let reservation = runtime
            .reserve(Resource::Decision, 600, || Error::Busy)
            .unwrap();
        assert!(matches!(
            runtime.restore(&chat),
            Err(Error::Decision(
                crate::decision::DecisionError::ResourceLimit(_)
            ))
        ));
        assert_eq!(runtime.stats().decision_reserved_mb, 600);
        drop(reservation);
        runtime.restore(&chat).unwrap();
        assert_eq!(runtime.decision_reserved_mb(), 0);
    }

    #[test]
    fn reservation_arithmetic_cannot_wrap_at_a_large_host_budget() {
        let runtime = Runtime::builder()
            .resident_memory_budget_mb(u64::MAX)
            .build()
            .unwrap();
        runtime
            .inner
            .decision_reserved_mb
            .store(u64::MAX - 1, Ordering::SeqCst);
        assert!(!runtime.can_admit(2));
    }

    #[cfg(feature = "asr-dynamic")]
    #[test]
    #[ignore = "requires GEN2_BARK_BUNDLE and GEN2_ORT_LIBRARY"]
    fn emergency_during_speech_finalization_keeps_the_charge_until_release() {
        use crate::planning::{HostSignals, Pressure};
        use crate::speech::{self, SpeechStatus};
        use std::sync::mpsc;
        use std::time::{Duration, Instant};

        struct Finalize {
            entered: mpsc::Sender<()>,
            release: mpsc::Receiver<()>,
            _reservation: WorkingMemoryReservation,
        }
        impl Drop for Finalize {
            fn drop(&mut self) {
                if self.entered.send(()).is_ok() {
                    let _ = self.release.recv_timeout(Duration::from_secs(10));
                }
            }
        }

        let runtime = Runtime::builder()
            .resident_memory_budget_mb(4096)
            .build()
            .unwrap();
        let bundle =
            speech::SpeechBundle::open(std::env::var_os("GEN2_BARK_BUNDLE").unwrap()).unwrap();
        let options = speech::LoadOptions {
            native_library: Some(std::env::var_os("GEN2_ORT_LIBRARY").unwrap().into()),
            ..Default::default()
        };
        let (entered, ready) = mpsc::channel();
        let (resume, release) = mpsc::channel();
        let guard = Finalize {
            entered,
            release,
            _reservation: runtime
                .reserve_speech(options.reservation_mb, || "speech budget exhausted".into())
                .unwrap(),
        };
        let worker =
            speech::spawn(bundle, options, Box::new(guard), runtime.worker_signals()).unwrap();
        worker
            .transcribe(
                speech::Audio::mono_16khz(vec![0.; 320]).unwrap(),
                Default::default(),
            )
            .unwrap();
        worker.unload();
        ready.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(worker.status(), SpeechStatus::Stopping);
        assert!(runtime.reserve_working_memory(1).is_err());
        let mut emergency = HostSignals::at(Instant::now());
        emergency.pressure = Some(Pressure::Emergency);
        assert!(runtime.update_host_signals(emergency));
        assert_eq!(runtime.trim_idle().unwrap(), 0);
        assert_eq!(runtime.admission_ledger().unwrap().total_mb, Some(4096));
        resume.send(()).unwrap();
        worker.shutdown();
        assert_eq!(worker.status(), SpeechStatus::Unloaded);
        assert_eq!(runtime.admission_ledger().unwrap().total_mb, Some(0));
        assert!(runtime.reserve_working_memory(1).is_err());
    }

    #[test]
    fn speech_and_decision_reservations_share_chat_admission_and_release() {
        let runtime = Runtime::builder()
            .resident_memory_budget_mb(1000)
            .build()
            .unwrap();
        let chat = runtime.scripted_in(Script::new(), 800);
        Runtime::unload(chat.loaded()).unwrap();
        let speech = runtime
            .reserve(Resource::Speech, 400, || Error::Busy)
            .unwrap();
        let decision = runtime
            .reserve(Resource::Decision, 200, || Error::Busy)
            .unwrap();
        assert!(!runtime.can_admit(500));
        assert_eq!(runtime.stats().estimated_resident_mb, 600);
        assert_eq!(runtime.stats().speech_reserved_mb, 400);
        assert!(matches!(
            runtime.restore(&chat),
            Err(Error::Speech(crate::speech::SpeechError::ResourceLimit(_)))
        ));
        drop(speech);
        drop(decision);
        runtime.restore(&chat).unwrap();
        assert_eq!(runtime.stats().estimated_resident_mb, 800);
        assert_eq!(runtime.speech_reserved_mb(), 0);
    }

    #[test]
    fn working_memory_shares_model_restore_admission_and_releases_on_drop() {
        let runtime = Runtime::builder()
            .resident_memory_budget_mb(1000)
            .build()
            .unwrap();
        let chat = runtime.scripted_in(Script::new(), 800);
        let work = runtime.reserve_working_memory(256).unwrap();
        assert_eq!(runtime.stats().working_memory_reserved_mb, 256);
        assert_eq!(runtime.stats().estimated_resident_mb, 256);
        assert!(matches!(
            runtime.restore(&chat),
            Err(Error::ResourceLimit { requested_mb: 800 })
        ));
        assert!(runtime.reserve_working_memory(800).is_err());
        assert_eq!(runtime.working_memory_reserved_mb(), 256);
        drop(work);
        runtime.restore(&chat).unwrap();
        assert_eq!(runtime.stats().estimated_resident_mb, 800);
        assert_eq!(runtime.working_memory_reserved_mb(), 0);
    }

    #[test]
    fn racing_working_memory_admissions_cannot_both_spend_the_same_capacity() {
        let runtime = Runtime::builder()
            .resident_memory_budget_mb(200)
            .build()
            .unwrap();
        let start = Arc::new(std::sync::Barrier::new(3));
        let admitted = Arc::new(std::sync::Barrier::new(3));
        let release = Arc::new(std::sync::Barrier::new(3));
        let workers: Vec<_> = (0..2)
            .map(|_| {
                let runtime = runtime.clone();
                let (start, admitted, release) = (start.clone(), admitted.clone(), release.clone());
                std::thread::spawn(move || {
                    start.wait();
                    let reservation = runtime.reserve_working_memory(128);
                    admitted.wait();
                    release.wait();
                    reservation.is_ok()
                })
            })
            .collect();
        start.wait();
        admitted.wait();
        let held = runtime.working_memory_reserved_mb();
        release.wait();
        assert_eq!(held, 128);
        assert_eq!(
            workers
                .into_iter()
                .filter_map(|worker| worker.join().ok())
                .filter(|success| *success)
                .count(),
            1
        );
        assert_eq!(runtime.working_memory_reserved_mb(), 0);
    }

    #[test]
    fn working_memory_invalid_overflow_and_panic_paths_preserve_accounting() {
        let runtime = Runtime::builder()
            .resident_memory_budget_mb(1000)
            .build()
            .unwrap();
        assert!(matches!(
            runtime.reserve_working_memory(0),
            Err(Error::InvalidRequest(_))
        ));
        assert!(matches!(
            runtime.reserve_working_memory(u64::MAX),
            Err(Error::ResourceLimit { .. })
        ));
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _work = runtime.reserve_working_memory(128).unwrap();
            assert_eq!(runtime.working_memory_reserved_mb(), 128);
            panic!("synthetic native worker panic");
        }));
        assert!(outcome.is_err());
        assert_eq!(runtime.working_memory_reserved_mb(), 0);
    }

    #[test]
    fn public_host_budget_reaches_controller_and_refuses_initial_load() {
        let runtime = Runtime::builder()
            .resident_memory_budget_mb(0)
            .desktop_memory_policy(512, 1024)
            .build()
            .unwrap();
        let script = Script::new();
        let (engine, join) = crate::controller::start_controller_with_engine(
            runtime.inner.config.clone(),
            script.clone().into_engine_factory(),
        );
        assert_eq!(engine.config().resident_memory_budget_mb, Some(0));
        assert_eq!(
            engine.config().desktop_memory_policy.system_reserve_mb,
            Some(512)
        );
        assert_eq!(engine.config().desktop_memory_policy.max_paging_mb, 1024);
        let (resp, rx) = std::sync::mpsc::channel();
        engine
            .send(crate::controller::ControllerCmd::LoadModel {
                model_path: "/synthetic/not-loaded.gguf".into(),
                mmproj_path: None,
                settings: Default::default(),
                api_key: None,
                api_format: None,
                api_model: None,
                resp,
            })
            .unwrap();
        let error = rx.recv().unwrap().unwrap_err();
        engine
            .send(crate::controller::ControllerCmd::Shutdown)
            .unwrap();
        join.join().unwrap();
        assert!(error.contains("inference_budget_mb=0"), "{error}");
        assert_eq!(script.count("load_model"), 0);
    }

    #[test]
    fn a_remote_model_needs_a_url_and_a_name_before_it_connects() {
        let runtime = Runtime::new().expect("builds");
        let err = runtime.openai().model("m").connect().unwrap_err();
        assert!(err.to_string().contains("base_url"), "got: {err}");
        let err = runtime
            .openai()
            .base_url("http://127.0.0.1:1/v1")
            .connect()
            .unwrap_err();
        assert!(err.to_string().contains("model"), "got: {err}");
    }

    #[test]
    fn dropping_a_runtime_releases_the_snapshot_reservation_without_a_cycle() {
        let runtime = Runtime::builder()
            .kv_cache(crate::kv::KvCachePolicy::memory("profile", 1024 * 1024))
            .build()
            .unwrap();
        let inner = Arc::downgrade(&runtime.inner);
        let cache = runtime.inner.kv_cache.clone();
        assert_eq!(runtime.working_memory_reserved_mb(), 1);
        drop(runtime);
        assert!(inner.upgrade().is_none());
        drop(cache);
    }
}

/// One process and runtime observation across text, image, utility, and audio
/// work. Native counters are sampled separately from the admission ledger.
#[derive(Debug, serde::Serialize)]
#[non_exhaustive]
pub struct RuntimeMetrics {
    pub version: u32,
    pub admission: AdmissionLedger,
    pub memory: crate::memory::runtime_memory::MemoryUsage,
    pub host: host::HostState,
    pub device: crate::planning::DeviceStatus,
}

impl Runtime {
    /// Capture without constructing or warming any backend.
    pub fn metrics(&self) -> Result<RuntimeMetrics> {
        Ok(RuntimeMetrics {
            version: 1,
            admission: self.admission_ledger()?,
            memory: crate::memory::runtime_memory::MemoryUsage::read(),
            host: self.host_state(),
            device: crate::planning::DeviceStatus::read(),
        })
    }
}
