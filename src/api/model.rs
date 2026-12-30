//! [`Model`] — a logical inference target.

use std::sync::Arc;

use super::engine::Engine;
use super::generation::Generation;
use super::input::Input;
use super::runtime::{Loaded, Runtime, RuntimeInner};
use super::session::Session;
use super::turn::Turn;
use crate::engine::GpuOffload;

/// A model you ask to generate.
///
/// Obtained from [`Runtime::load`](super::Runtime::load),
/// [`Runtime::openai`](super::Runtime::openai), or [`gen2::load`](crate::load).
/// Cheap to clone and safe to share across threads; every clone is the same
/// model. A `Model` owns no conversation — one-shot generation uses a
/// conversation it discards, and a persistent one is a [`Session`], run
/// through [`Model::turn`].
///
/// The handle keeps its runtime alive, so a model from [`gen2::load`](crate::load)
/// needs nothing else held.
#[derive(Clone)]
pub struct Model {
    runtime: Arc<RuntimeInner>,
    id: ModelId,
    loaded: Arc<Loaded>,
    // These belong to the call, even when several handles share the same weights.
    plan: Option<Arc<HandlePlan>>,
    pub(super) handle_load_trace: Option<Arc<crate::planning::LoadTrace>>,
}

struct HandlePlan {
    source: ModelSourceKind,
    automatic: bool,
    explanation: crate::planning::Explanation,
    admission: crate::planning::LoadPreview,
}

mod request;
pub use request::{CapabilityError, RequestCapabilities, RequestSupport};

impl Model {
    pub(crate) fn history(&self) -> Option<&Arc<crate::planning::History>> {
        self.runtime.history.as_ref()
    }

    /// Selection frozen when planning this load. A later admission can find
    /// different weights resident. See [Self::load_admission] for that check.
    /// Available without history. Returns None outside the GGUF planner.
    pub fn load_explanation(&self) -> Option<&crate::planning::Explanation> {
        self.plan.as_ref().map(|plan| &plan.explanation)
    }

    /// Admission for this particular handle, even when a previous call using
    /// the same plan loaded the weights. `snapshot.already_resident` describes
    /// the admission check and stays fixed across later eviction or restore.
    /// Available without history. Returns None outside the GGUF planner.
    pub fn load_admission(&self) -> Option<&crate::planning::LoadPreview> {
        self.plan.as_ref().map(|plan| &plan.admission)
    }

    pub(super) fn record_plan(
        &mut self,
        direct_source: Option<ModelSourceKind>,
        explanation: crate::planning::Explanation,
        admission: crate::planning::LoadPreview,
    ) {
        self.plan = Some(Arc::new(HandlePlan {
            automatic: direct_source.is_some(),
            source: direct_source.unwrap_or(ModelSourceKind::LocalFile),
            explanation,
            admission,
        }));
    }

    pub(super) fn automatic(&self) -> bool {
        self.plan.as_ref().is_some_and(|plan| plan.automatic)
    }

    pub(super) fn load_preview(&self) -> Option<&crate::planning::LoadPreview> {
        self.load_admission().or(self.loaded.load_preview.as_ref())
    }

    fn source(&self) -> &ModelSourceKind {
        self.plan
            .as_ref()
            .map_or(&self.loaded.source, |plan| &plan.source)
    }

    /// Actual GGUF context and estimated host allocation selected at load time.
    /// Other formats/backends may not provide a plan. This is an estimate, not
    /// measured peak RSS. Automatic context reductions are explicit here.
    pub fn memory_plan(&self) -> Option<&crate::advanced::fit::ModelMemoryPlan> {
        self.load_admission()
            .map(|check| &check.snapshot.memory)
            .or(self.loaded.memory_plan.as_ref())
    }

    pub(crate) fn new(runtime: Arc<RuntimeInner>, id: ModelId, loaded: Arc<Loaded>) -> Self {
        Self {
            runtime,
            id,
            loaded,
            plan: None,
            handle_load_trace: None,
        }
    }

    /// Generate a reply to `input`, keeping nothing afterwards.
    ///
    /// Returns a builder; nothing runs until [`Generation::run`] or
    /// [`Generation::text`].
    ///
    /// ```no_run
    /// # let model = gen2::load("m.gguf")?;
    /// let text = model.generate("Why is the sky blue?").max_tokens(64).text()?;
    /// # Ok::<(), gen2::Error>(())
    /// ```
    pub fn generate(&self, input: impl Into<Input>) -> Generation<'_> {
        Generation::new(self, input.into())
    }

    /// One invocation of this model against a conversation (api_spec.md §11).
    ///
    /// Returns a builder: stage messages, set controls, then
    /// [`Turn::run`] or [`Turn::stream`]. The reply is appended to the
    /// session. A turn with no new message is valid — it is how a session
    /// continues after tool results were pushed.
    ///
    /// ```no_run
    /// # let model = gen2::load("m.gguf")?;
    /// let mut session = gen2::Session::new().with_system("Be concise.");
    /// let first = model.turn(&mut session).user("Explain CRDTs").run()?;
    /// let second = model.turn(&mut session).user("Now compare them to Raft").run()?;
    /// # Ok::<(), gen2::Error>(())
    /// ```
    pub fn turn<'a>(&'a self, session: &'a mut Session) -> Turn<'a> {
        Turn::new(self, session, None)
    }

    /// What this model is.
    pub fn info(&self) -> ModelInfo {
        let snapshot = self
            .engine()
            .controller()
            .get_controller_runtime_snapshot()
            .ok();
        let header = self.loaded.header.as_ref();
        ModelInfo {
            id: self.id,
            name: self.loaded.name.clone(),
            architecture: snapshot
                .as_ref()
                .and_then(|s| s.loaded_model_architecture.clone())
                .or_else(|| header.and_then(|h| h.architecture.clone())),
            context_window: snapshot.as_ref().and_then(|s| s.loaded_model_context),
            offload: snapshot.and_then(|s| s.loaded_model_offload),
            source: self.source().clone(),
            local: self.source().is_local(),
        }
    }

    /// Observe grammar object ownership without loading or restoring the model.
    /// Available after eviction on supported backends. Counts are not measured
    /// bytes, total native allocation, RSS or extra admission capacity.
    pub fn grammar_ownership(&self) -> super::Result<Option<crate::model::GrammarOwnership>> {
        self.engine()
            .controller()
            .get_controller_runtime_snapshot()
            .map(|snapshot| snapshot.grammar_ownership)
            .map_err(|_| super::Error::ControllerGone)
    }

    /// Prepare the shared grammar vocabulary of a resident llama.cpp model.
    /// Call on a worker before the first structured request. Returns true on
    /// construction and false on a cache hit. No schema, matcher or turn is created.
    ///
    /// Returns [crate::Error::Busy] when background work is deferred or the model
    /// is in use. Eviction drops the vocabulary. This call never loads weights.
    pub fn prepare_grammar(&self) -> crate::Result<bool> {
        #[cfg(not(feature = "backend-llamacpp"))]
        {
            Err(crate::Error::Unsupported(
                "grammar vocabulary preparation".into(),
            ))
        }
        #[cfg(feature = "backend-llamacpp")]
        {
            let runtime = self.runtime();
            let allowed = || runtime.host_schedule().prewarm_allowed;
            let controller = self.engine().controller();
            let _pin = self.loaded.pin()?;
            if !allowed() || !controller.model.sole_pin() {
                return Err(crate::Error::Busy);
            }
            let (resp, rx) = std::sync::mpsc::channel();
            controller
                .send_checked(crate::controller::ControllerCmd::GetGrammarPreparation { resp })?;
            let preparation = rx.recv().map_err(|_| crate::Error::ControllerGone)??;
            if !controller.model.sole_pin() || !allowed() {
                return Err(crate::Error::Busy);
            }
            preparation.run(allowed)
        }
    }

    /// Release external draft weights while keeping the target resident.
    ///
    /// Returns false for embedded heads, already released drafts and drafts
    /// pinned by live contexts. The admission reservation is retained. The
    /// next context reloads the same draft and rejects changed files.
    #[cfg(feature = "llama-dflash2")]
    pub fn release_idle_draft(&self) -> crate::Result<bool> {
        let (resp, rx) = std::sync::mpsc::channel();
        self.engine()
            .controller()
            .send_checked(crate::controller::ControllerCmd::ReleaseIdleDraft { resp })?;
        rx.recv().map_err(|_| crate::Error::ControllerGone)
    }

    /// What this model can be asked to do.
    pub fn capabilities(&self) -> ModelCapabilities {
        let engine = self.engine();
        let caps = engine.capabilities();
        let local = self.source().is_local();
        let (resp, rx) = std::sync::mpsc::channel();
        let structured_output = engine
            .controller()
            .send(crate::controller::ControllerCmd::GetActiveBackendName { resp })
            .is_ok()
            && rx
                .recv()
                .is_ok_and(|name| matches!(name, "llamacpp" | "onnx"));
        let architecture = self
            .loaded
            .header
            .as_ref()
            .and_then(|h| h.architecture.clone())
            .or_else(|| {
                engine
                    .controller()
                    .get_controller_runtime_snapshot()
                    .ok()
                    .and_then(|s| s.loaded_model_architecture)
            });
        ModelCapabilities {
            text: true,
            images: caps.contains(crate::engine::Capabilities::IMAGES),
            audio: caps.contains(crate::engine::Capabilities::AUDIO),
            microphone: caps.contains(crate::engine::Capabilities::MICROPHONE),
            video: caps.contains(crate::engine::Capabilities::VIDEO),
            speech: caps.contains(crate::engine::Capabilities::SPEECH),
            // Local backends render tool declarations through the chat
            // template; the header says whether the template has a place for
            // them. Hosted models use native tool declarations.
            tools: engine.cloud.is_some()
                || local
                    && self
                        .loaded
                        .header
                        .as_ref()
                        .map(|h| h.supports_tools)
                        .unwrap_or(true),
            reasoning: architecture
                .as_deref()
                .is_some_and(is_reasoning_architecture),
            // Report the loaded backend, not unrelated compiled features.
            // llama.cpp and ONNX GenAI enforce schemas during decoding.
            structured_output: local && structured_output
                || engine.cloud.as_ref().is_some_and(|o| o.native_schema),
        }
    }

    /// This model's id within its runtime.
    pub fn id(&self) -> ModelId {
        self.id
    }

    /// The engine serving this model.
    pub(crate) fn engine(&self) -> &Engine {
        &self.loaded.engine
    }

    /// The runtime's entry for this model.
    pub(crate) fn loaded(&self) -> &Arc<Loaded> {
        &self.loaded
    }

    /// Whether this handle came from the runtime behind `inner`.
    pub(crate) fn belongs_to(&self, inner: &Arc<RuntimeInner>) -> bool {
        Arc::ptr_eq(&self.runtime, inner)
    }

    /// Make sure the weights are resident before a turn (api_spec.md §4.2).
    ///
    /// A handle stays valid after [`Runtime::evict`](super::Runtime::evict)
    /// or an automatic eviction; the next use restores the model, evicting
    /// the least recently used other model first if the budget needs it.
    /// Marks the model used either way, for that ordering.
    pub(crate) fn ensure_resident(&self) -> super::error::Result<()> {
        Runtime::from_inner(Arc::clone(&self.runtime)).restore(self)?;
        self.loaded.touch();
        Ok(())
    }

    /// The runtime this model belongs to — the one [`gen2::load`](crate::load)
    /// made privately, or the one it was loaded into.
    pub fn runtime(&self) -> Runtime {
        Runtime::from_inner(Arc::clone(&self.runtime))
    }
}

/// Architectures whose chat template the crate knows to carry a reasoning
/// channel: Qwen3/3.5's `<think>` and Gemma 4's thought channel are the two the
/// backends' templates and `ThinkingMode` are written against.
fn is_reasoning_architecture(arch: &str) -> bool {
    matches!(
        arch,
        "qwen3"
            | "qwen3moe"
            | "qwen35"
            | "qwen3_5"
            | "qwen3_5_text"
            | "qwen3_5_moe"
            | "qwen3_5_moe_text"
            | "gemma4"
    )
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model")
            .field("id", &self.id)
            .field("name", &self.loaded.name)
            .field("source", self.source())
            .finish_non_exhaustive()
    }
}

/// Identifies a model within its [`Runtime`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize)]
pub struct ModelId(pub(crate) u64);

impl std::fmt::Display for ModelId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "model-{}", self.0)
    }
}

/// What a model is, without backend internals.
///
/// Format, quantization, and weight size for a local file are on
/// [`gen2::advanced::fit::ModelInfo`](crate::advanced::fit::ModelInfo), read from the header.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ModelInfo {
    /// Its id within the runtime.
    pub id: ModelId,
    /// A display name: the file stem for a local model, the served name for
    /// a remote one.
    pub name: Option<String>,
    /// Architecture family — `"llama"`, `"qwen3"`, `"gemma3"` — when known.
    pub architecture: Option<String>,
    /// The context window the backend allocated, in tokens. `None` for a
    /// remote model whose provider did not advertise one.
    pub context_window: Option<u32>,
    /// Where the model runs.
    pub source: ModelSourceKind,
    /// Whether inference happens on this machine.
    pub local: bool,
    /// Where the weights are: layers on the GPU, and which GPU, as the load
    /// placed them. `None` for a remote model, or a backend that does not
    /// report placement. On Apple silicon the default build reports the
    /// Metal backend (`"MTL"`, ggml's name for it) — no feature flag is
    /// involved.
    pub offload: Option<GpuOffload>,
}

/// Where a model's weights are.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ModelSourceKind {
    /// A file (or bundle directory) on this machine.
    LocalFile,
    /// A file fetched from the Hugging Face Hub by `hf:` reference and
    /// cached on this machine — see [`gen2::hf`](crate::hf).
    HuggingFace {
        /// `owner/name`.
        repo: String,
        /// The file within the repo that was loaded.
        file: String,
    },
    /// A hosted inference endpoint.
    Remote,
}

impl ModelSourceKind {
    /// Whether inference happens on this machine.
    pub fn is_local(&self) -> bool {
        matches!(self, Self::LocalFile | Self::HuggingFace { .. })
    }
}

/// What a model can be asked to do.
///
/// Runtime machinery — KV snapshots, poison detection — is not here; this is
/// the caller's view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct ModelCapabilities {
    /// Generates text. Always true.
    pub text: bool,
    /// Accepts images on the input.
    pub images: bool,
    /// Accepts audio on the input.
    pub audio: bool,
    /// Can prefill microphone audio while it is being captured.
    pub microphone: bool,
    /// Accepts prepared video, including a soundtrack.
    pub video: bool,
    /// Generates spoken audio.
    pub speech: bool,
    /// Can be offered tools and asked to call them.
    pub tools: bool,
    /// Exposes a reasoning channel the response separates from the reply.
    pub reasoning: bool,
    /// Output can be constrained to a schema during decoding.
    pub structured_output: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A UI generates off its main thread, so a `Model` has to cross threads
    /// and be shared. If this stops compiling, every such consumer breaks.
    #[test]
    fn model_is_clone_send_and_sync() {
        fn assert_all<T: Clone + Send + Sync + 'static>() {}
        assert_all::<Model>();
    }

    #[test]
    fn unsupported_grammar_ownership_is_unavailable_rather_than_zero() {
        let model = Runtime::scripted(crate::test_support::Script::default());
        assert_eq!(model.grammar_ownership().unwrap(), None);
        assert!(matches!(
            model.prepare_grammar(),
            Err(crate::Error::Unsupported(_))
        ));
    }

    #[cfg(feature = "backend-llamacpp")]
    #[test]
    fn grammar_preparation_yields_to_active_work_and_host_policy() {
        use crate::planning::{HostSignals, Pressure, Thermal};
        let model = Runtime::scripted(crate::test_support::Script::default());
        let pin = model.loaded.pin().unwrap();
        assert!(matches!(model.prepare_grammar(), Err(crate::Error::Busy)));
        drop(pin);
        for i in 0..4 {
            let mut hints = HostSignals::at(std::time::Instant::now());
            match i {
                0 => hints.power_saving = Some(true),
                1 => hints.thermal = Some(Thermal::Fair),
                2 => hints.paused = true,
                _ => hints.pressure = Some(Pressure::Constrained),
            }
            crate::api::runtime::host::publish_host_sample(&model.runtime(), hints);
            assert!(matches!(model.prepare_grammar(), Err(crate::Error::Busy)));
            assert!(model.engine().controller().model.idle());
        }
    }

    #[test]
    fn reasoning_is_claimed_only_for_families_the_crate_knows() {
        assert!(is_reasoning_architecture("qwen3"));
        assert!(is_reasoning_architecture("qwen35"));
        assert!(is_reasoning_architecture("qwen3_5_text"));
        assert!(is_reasoning_architecture("gemma4"));
        assert!(!is_reasoning_architecture("llama"));
        assert!(!is_reasoning_architecture("qwen2"));
    }
}
