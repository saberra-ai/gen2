//! The one error type the public API returns.

use thiserror::Error;

/// Stable recovery categories shared by runtime, validation and session store errors.
/// Treat unknown categories conservatively. No category authorizes automatic replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FailureKind {
    InvalidRequest,
    Unsupported,
    ResourceLimit,
    Busy,
    DeadlineExceeded,
    LoadCancelled,
    LoadFailed,
    BackendCapacity,
    GenerationFailed,
    ValidationRejected,
    Conflict,
    StorageFailed,
    Other,
}

impl FailureKind {
    /// Stable spelling for diagnostics and language bindings.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::InvalidRequest => "invalid_request",
            Self::Unsupported => "unsupported",
            Self::ResourceLimit => "resource_limit",
            Self::Busy => "busy",
            Self::DeadlineExceeded => "deadline_exceeded",
            Self::LoadCancelled => "load_cancelled",
            Self::LoadFailed => "load_failed",
            Self::BackendCapacity => "backend_capacity",
            Self::GenerationFailed => "generation_failed",
            Self::ValidationRejected => "validation_rejected",
            Self::Conflict => "conflict",
            Self::StorageFailed => "storage_failed",
            Self::Other => "other",
        }
    }
}

/// Anything that can go wrong driving the engine.
///
/// `#[non_exhaustive]` so new failure modes don't break callers' `match`es.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    #[error("model load cancelled")]
    LoadCancelled,
    #[error("native model allocation failed")]
    BackendCapacity,
    #[error("request missed its start deadline")]
    DeadlineExceeded,
    /// A required combination is unavailable before staging a turn.
    #[error(transparent)]
    Capability(#[from] crate::model::CapabilityError),
    /// No approved candidate satisfied the request during planning.
    #[error("{0}")]
    Admission(Box<crate::planning::AdmissionRefusal>),
    /// Shared Runtime memory admission refused host working memory or a model
    /// blocked by that work. No allocation or fallback is acknowledged.
    #[error("cannot reserve {requested_mb} MiB alongside resident work")]
    ResourceLimit { requested_mb: u64 },
    /// Typed speaker timeline admission, lifecycle and native execution failure.
    #[error(transparent)]
    Diarization(#[from] crate::diarization::DiarizationError),
    #[error(transparent)]
    Speech(#[from] crate::speech::SpeechError),
    /// Image validation, native execution, cancellation or memory admission.
    #[error(transparent)]
    Image(#[from] crate::image::ImageError),
    /// Typed decision validation, admission, lifecycle or native execution error.
    #[error(transparent)]
    Decision(#[from] crate::decision::DecisionError),
    /// The controller loop is gone — it panicked, or shutdown already ran.
    /// Nothing further can be sent through this engine.
    #[error("the inference controller is no longer running")]
    ControllerGone,

    /// The controller queue or all session slots are occupied. Retry later.
    #[error("the inference controller is busy")]
    Busy,

    /// A model must be loaded before generating.
    #[error("no model is loaded")]
    ModelNotLoaded,

    /// The model file could not be loaded.
    #[error("failed to load model: {0}")]
    Load(String),

    /// Generation failed. `code` is the engine's stable identifier for the
    /// failure, suitable for routing a caller to a specific recovery.
    #[error("generation failed [{code}]: {message}")]
    Generation { code: String, message: String },

    /// The model will not run on this machine at the requested context.
    ///
    /// Carries the whole verdict — what was needed, what was available, and
    /// the largest context that would have worked — so a caller can retry
    /// smaller or tell the user precisely what is wrong.
    #[error("{0}")]
    WontFit(Box<crate::api::fit::Fit>),

    /// The loaded model cannot do what was asked — images sent to a text-only
    /// model, say.
    ///
    /// Recoverable by construction: it is raised before anything is generated,
    /// so the conversation is untouched and a caller can drop the attachment,
    /// swap the model, or tell the user.
    #[error("the loaded model does not support {0}")]
    Unsupported(String),

    /// The agent's tools are misconfigured — a duplicate name, a missing
    /// description, or tools deferred with no way to find them.
    ///
    /// Distinct from [`Error::Load`], which is about the model: reporting a
    /// tool misconfiguration as "failed to load model" sends the reader to the
    /// wrong place entirely.
    #[cfg(feature = "agent")]
    #[error("tool configuration: {0}")]
    Tools(#[from] crate::api::tools::ToolConfigError),

    /// The request itself was malformed, and nothing was generated.
    ///
    /// Raised before inference — two labels that are the same, a schema that
    /// cannot be built — so the model was never asked and no tokens were
    /// spent. Distinct from [`Error::Generation`] for exactly that reason: the
    /// fix is in the caller's code, not in a retry.
    #[error("invalid request: {0}")]
    InvalidRequest(String),

    /// The model generated text that did not decode into the requested type.
    ///
    /// Deliberately not a [`Error::Generation`]: generation succeeded. What
    /// failed was reading the result as `T`, which is a different problem with
    /// a different fix — and the raw text is carried so a caller can see what
    /// the model actually said instead of guessing.
    #[error("could not read the reply as {type_name}: {message}")]
    Extraction {
        /// The Rust type the caller asked for.
        type_name: &'static str,
        /// What went wrong decoding it.
        message: String,
        /// Exactly what the model produced.
        raw: String,
    },

    /// A session mutation was refused, and the session is unchanged.
    ///
    /// Raised by the editing operations on [`Session`](crate::Session) — an
    /// id that names nothing, a projection that would show half a tool
    /// round. Nothing was generated; the fix is in the caller's edit.
    #[error("session: {0}")]
    Session(#[from] crate::api::session::SessionError),

    /// An engine-internal error surfaced verbatim.
    #[error(transparent)]
    Exec(#[from] crate::engine::ExecError),
}

impl Error {
    pub(crate) fn generation(code: String, message: String) -> Self {
        if code == "deadline_exceeded" {
            Self::DeadlineExceeded
        } else if code == "busy" {
            Self::Busy
        } else {
            Self::Generation { code, message }
        }
    }

    /// Classify the failure while retaining its original data and backend code.
    pub fn failure_kind(&self) -> FailureKind {
        use crate::{
            decision::DecisionError as Decision, diarization::DiarizationError as Diarization,
            engine::ExecError as Exec, image::ImageError as Image, model::CapabilityError,
            speech::SpeechError as Speech,
        };
        use FailureKind as Kind;
        match self {
            Self::Admission(refusal) => refusal.failure_kind(),
            Self::LoadCancelled => Kind::LoadCancelled,
            Self::BackendCapacity | Self::Exec(Exec::OutOfMemory(_)) => Kind::BackendCapacity,
            Self::DeadlineExceeded
            | Self::Decision(Decision::DeadlineExceeded)
            | Self::Diarization(Diarization::DeadlineExceeded)
            | Self::Speech(Speech::DeadlineExceeded) => Kind::DeadlineExceeded,
            Self::Unsupported(_)
            | Self::Capability(CapabilityError::Missing(_))
            | Self::Decision(Decision::BackendUnavailable(_))
            | Self::Diarization(Diarization::BackendUnavailable(_))
            | Self::Image(Image::BackendUnavailable(_))
            | Self::Speech(Speech::BackendUnavailable(_))
            | Self::Exec(
                Exec::FeatureUnsupported(_)
                | Exec::UnsupportedArchitecture(_)
                | Exec::MmprojIncompatible(_)
                | Exec::Unimplemented,
            ) => Kind::Unsupported,
            Self::ResourceLimit { .. }
            | Self::WontFit(_)
            | Self::Decision(Decision::ResourceLimit(_))
            | Self::Diarization(Diarization::ResourceLimit(_))
            | Self::Image(Image::ResourceLimit(_))
            | Self::Speech(Speech::ResourceLimit(_)) => Kind::ResourceLimit,
            Self::Busy
            | Self::Decision(Decision::Busy)
            | Self::Diarization(Diarization::Busy)
            | Self::Image(Image::Busy)
            | Self::Speech(Speech::Busy) => Kind::Busy,
            Self::Load(_)
            | Self::Decision(Decision::InvalidBundle(_))
            | Self::Diarization(Diarization::InvalidBundle(_))
            | Self::Image(Image::InvalidBundle(_))
            | Self::Speech(Speech::InvalidBundle(_))
            | Self::Exec(Exec::InvalidModelFile(_)) => Kind::LoadFailed,
            #[cfg(feature = "agent")]
            Self::Tools(_) => Kind::InvalidRequest,
            Self::InvalidRequest(_)
            | Self::Session(_)
            | Self::Capability(
                CapabilityError::Incompatible(_)
                | CapabilityError::ExactContextRequired
                | CapabilityError::OutputBudget
                | CapabilityError::ToolChoice,
            )
            | Self::Decision(Decision::InvalidRequest(_) | Decision::InputOverflow(_))
            | Self::Diarization(Diarization::InvalidAudio(_) | Diarization::InvalidState(_))
            | Self::Image(Image::InvalidRequest(_))
            | Self::Speech(Speech::InvalidAudio(_))
            | Self::Exec(Exec::InvalidArg(_) | Exec::SettingsError(_) | Exec::ContextOverflow(_)) => {
                Kind::InvalidRequest
            }
            Self::Extraction { .. } => Kind::ValidationRejected,
            Self::Generation { code, .. } => match code.as_str() {
                "context_overflow" | "invalid_request" => Kind::InvalidRequest,
                "unsupported" => Kind::Unsupported,
                "busy" => Kind::Busy,
                "deadline_exceeded" => Kind::DeadlineExceeded,
                _ => Kind::GenerationFailed,
            },
            Self::Decision(Decision::Execution(_) | Decision::InvalidOutput(_))
            | Self::Diarization(Diarization::Execution(_) | Diarization::InvalidOutput(_))
            | Self::Image(Image::Execution(_))
            | Self::Speech(Speech::Execution(_) | Speech::InvalidOutput(_))
            | Self::Exec(Exec::Generation(_) | Exec::SessionPoisoned(_) | Exec::TemplateError(_)) => {
                Kind::GenerationFailed
            }
            Self::ControllerGone
            | Self::ModelNotLoaded
            | Self::Decision(Decision::Cancelled | Decision::Unloaded)
            | Self::Diarization(Diarization::Cancelled | Diarization::Unloaded)
            | Self::Image(Image::Cancelled)
            | Self::Speech(Speech::Cancelled | Speech::Unloaded)
            | Self::Exec(
                Exec::Cancelled
                | Exec::ModelNotLoaded
                | Exec::EmbedderNotLoaded
                | Exec::KvIncompatible(_)
                | Exec::KvCorrupt(_)
                | Exec::Io(_)
                | Exec::Coded { .. }
                | Exec::Other(_),
            ) => Kind::Other,
        }
    }

    /// The engine's stable code for this failure, when it has one.
    ///
    /// Callers route on this rather than matching error text.
    pub fn code(&self) -> Option<&str> {
        match self {
            Self::Generation { code, .. } => Some(code),
            _ => self.static_code(),
        }
    }

    pub(crate) fn diagnostic_code(&self) -> &'static str {
        match self {
            Self::Generation { code, .. } => RETRYABLE_DIAGNOSTICS
                .iter()
                .chain(NOT_WORTH_RETRYING)
                .copied()
                .find(|&known| known == code)
                .unwrap_or("generation_error"),
            Self::LoadCancelled => "load_cancelled",
            Self::BackendCapacity => "backend_capacity",
            Self::ControllerGone => "controller_gone",
            Self::ModelNotLoaded => "model_not_loaded",
            Self::Load(_) => "load_failed",
            Self::Exec(_) => "execution_failed",
            _ => self.static_code().unwrap_or("unknown"),
        }
    }

    fn static_code(&self) -> Option<&'static str> {
        match self {
            Self::Admission(refusal) => Some(refusal.failure_kind().as_str()),
            Self::ResourceLimit { .. } => Some("resource_limit"),
            Self::Speech(e) => Some(e.code()),
            Self::Diarization(e) => Some(e.code()),
            Self::Image(e) => Some(e.code()),
            Self::Decision(e) => Some(e.code()),
            Self::Busy => Some("busy"),
            Self::DeadlineExceeded => Some("deadline_exceeded"),
            Self::WontFit(_) => Some("wont_fit"),
            #[cfg(feature = "agent")]
            Self::Tools(_) => Some("tool_config"),
            Self::Capability(_) => Some("request_capability"),
            Self::Unsupported(_) => Some("unsupported"),
            Self::InvalidRequest(_) => Some("invalid_request"),
            Self::Extraction { .. } => Some("extraction_failed"),
            Self::Session(_) => Some("session"),
            _ => None,
        }
    }

    /// The fit verdict, when this failure was a sizing one.
    ///
    /// `Some` means the model didn't fit — read [`Fit::max_context`] for a
    /// context that would have.
    ///
    /// [`Fit::max_context`]: crate::advanced::fit::Fit::max_context
    pub fn fit(&self) -> Option<&crate::api::fit::Fit> {
        match self {
            Self::WontFit(fit) => Some(fit),
            _ => None,
        }
    }

    /// Whether retrying the same request could plausibly succeed.
    ///
    /// A missing model or a dead controller will not fix itself. Most
    /// generation failures may be transient — but not all of them, and the
    /// exception matters: the controller distinguishes a poisoned session,
    /// whose backend state is gone, from an ordinary failure, precisely so a
    /// caller does not retry into it. Answering `true` for everything shaped
    /// like a `Generation` threw that distinction away at the API boundary.
    pub fn is_retryable(&self) -> bool {
        match self {
            Self::Busy | Self::Speech(crate::speech::SpeechError::Busy) => true,
            Self::Diarization(crate::diarization::DiarizationError::Busy) => true,
            Self::Image(crate::image::ImageError::Busy) => true,
            Self::Decision(crate::decision::DecisionError::Busy) => true,
            Self::Generation { code, .. } => !NOT_WORTH_RETRYING.contains(&code.as_str()),
            _ => false,
        }
    }
}

const RETRYABLE_DIAGNOSTICS: &[&str] = &["timeout", "unsupported"];

/// Generation failure codes for which an unchanged retry is not appropriate.
///
/// `session_poisoned` means the backend lost the session's state, so the same
/// request against the same conversation fails the same way — the caller has
/// to start the conversation over. The controller goes out of its way to
/// distinguish it from an ordinary failure, and this is where that
/// distinction has to survive.
/// A context refusal needs a different request budget. Strict grammar failures
/// need investigation rather than an implicit repeat of the same constrained
/// request; neither grants permission to generate without that constraint.
const NOT_WORTH_RETRYING: &[&str] = &[
    "session_poisoned",
    "context_overflow",
    "strict_grammar_construction_failed",
    "strict_grammar_mask_failed",
    "strict_grammar_consumption_failed",
];

/// Shorthand for the crate's public results.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_failure_names_are_independent_of_backend_codes_and_messages() {
        use FailureKind::*;
        for (kind, expected) in [
            (InvalidRequest, "invalid_request"),
            (Unsupported, "unsupported"),
            (ResourceLimit, "resource_limit"),
            (Busy, "busy"),
            (DeadlineExceeded, "deadline_exceeded"),
            (LoadCancelled, "load_cancelled"),
            (LoadFailed, "load_failed"),
            (BackendCapacity, "backend_capacity"),
            (GenerationFailed, "generation_failed"),
            (ValidationRejected, "validation_rejected"),
            (Conflict, "conflict"),
            (StorageFailed, "storage_failed"),
            (Other, "other"),
        ] {
            assert_eq!(kind.as_str(), expected);
        }
        let image = Error::Image(crate::image::ImageError::ResourceLimit("busy".into()));
        assert_eq!(image.code(), Some("image_resource_limit"));
        assert_eq!(image.failure_kind(), ResourceLimit);
        let generation = Error::Generation {
            code: "custom_failure".into(),
            message: "deadline_exceeded".into(),
        };
        assert_eq!(generation.code(), Some("custom_failure"));
        assert_eq!(generation.failure_kind(), GenerationFailed);
        assert_eq!(
            Error::Load("out of memory".into()).failure_kind(),
            LoadFailed
        );
        assert_eq!(Error::ControllerGone.failure_kind(), Other);
    }

    #[test]
    fn generation_errors_expose_their_code_for_routing() {
        let e = Error::Generation {
            code: "context_overflow".into(),
            message: "too long".into(),
        };
        assert_eq!(e.code(), Some("context_overflow"));
        assert!(!e.is_retryable());
    }

    #[test]
    fn structural_failures_are_not_retryable() {
        assert_eq!(Error::ModelNotLoaded.code(), None);
        assert!(!Error::ModelNotLoaded.is_retryable());
        assert!(!Error::ControllerGone.is_retryable());
    }

    #[test]
    fn exec_errors_convert_without_losing_their_message() {
        let e: Error = crate::engine::ExecError::ContextOverflow("4096 exceeded".into()).into();
        assert!(e.to_string().contains("4096 exceeded"));
    }

    #[test]
    fn a_poisoned_session_is_not_retryable() {
        // The controller separates this from `generation_error` so a caller
        // does not retry into a session whose state is gone. Answering `true`
        // for anything shaped like a `Generation` threw that away at the API
        // boundary.
        let poisoned = Error::Generation {
            code: "session_poisoned".into(),
            message: "session state lost".into(),
        };
        assert!(!poisoned.is_retryable());

        let transient = Error::Generation {
            code: "generation_error".into(),
            message: "the GPU hiccuped".into(),
        };
        assert!(
            transient.is_retryable(),
            "an ordinary generation failure may well succeed on a second try"
        );
    }

    #[test]
    fn nothing_outside_a_generation_failure_is_retryable() {
        assert!(!Error::ControllerGone.is_retryable());
        assert!(!Error::Load("no such file".into()).is_retryable());
    }
}
