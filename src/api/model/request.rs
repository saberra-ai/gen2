use super::Model;

bitflags::bitflags! {
    /// Requirements for [`Model::check_request`]. Combine using `|`.
    /// A loaded backend reports mechanisms supported by its current bundle.
    /// Exact token limits and grammar compilation still run before prefill.
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub struct RequestCapabilities: u32 {
        const EXACT_CONTEXT = 1 << 0;
        const GRAMMAR = 1 << 1;
        const REQUEST_SCHEMA = 1 << 2;
        /// A native tool protocol with declarations and assistant call history.
        const NATIVE_TOOLS = 1 << 3;
        /// Decoder-enforced tool use. Instructions alone do not qualify.
        const REQUIRED_TOOL = 1 << 4;
        /// Decoder-enforced use of a specific named tool.
        const NAMED_TOOL = 1 << 5;
        const IMAGES = 1 << 6;
        const AUDIO = 1 << 7;
        const MICROPHONE = 1 << 8;
        const VIDEO = 1 << 9;
        const SPEECH = 1 << 10;
        const SNAPSHOT_RESTORE = 1 << 11;
        const COOPERATIVE_PREFILL = 1 << 12;
        /// A resident speculative decoder. Eligibility still depends on sampling.
        const SPECULATION = 1 << 13;
        /// Offer tool definitions while permitting an ordinary text response.
        const TOOL_DECLARATIONS = 1 << 14;
        /// Adaptive prompt batches that accept host scheduling advice.
        const ADAPTIVE_PREFILL = 1 << 15;
        /// Enforceable utilization ceiling, beyond cooperative GPU scheduling.
        const HARD_GPU_UTILIZATION_LIMIT = 1 << 16;
        /// A completion bound even during a native call. A start deadline
        /// and cooperative cancellation alone cannot satisfy this.
        const HARD_COMPLETION_DEADLINE = 1 << 17;
    }
}

use RequestCapabilities as Caps;

/// Support for a particular combination, without allocating or restoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RequestSupport {
    /// The requested mechanisms are available. Execution checks still apply.
    Supported,
    /// The model must be resident to resolve this request.
    RequiresLoad,
    /// A known constraint rules the request out.
    Unsupported(CapabilityError),
}

/// Machine-readable refusal without input, schema or model identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CapabilityError {
    #[error("the loaded model lacks {0:?}")]
    Missing(Caps),
    #[error("incompatible request capabilities {0:?}")]
    Incompatible(Caps),
    #[error("request schemas require exact context")]
    ExactContextRequired,
    #[error("exact context requires a positive output budget")]
    OutputBudget,
    #[error("the tool choice has no matching declaration")]
    ToolChoice,
}

impl Caps {
    pub(crate) fn media(caps: crate::engine::Capabilities) -> Self {
        use crate::engine::Capabilities as Media;
        let mut result = Self::empty();
        for (source, target) in [
            (Media::IMAGES, Self::IMAGES),
            (Media::AUDIO, Self::AUDIO),
            (Media::VIDEO, Self::VIDEO),
            (Media::MICROPHONE, Self::MICROPHONE),
            (Media::SPEECH, Self::SPEECH),
        ] {
            result.set(target, caps.contains(source));
        }
        result
    }

    pub(crate) fn requirements(mut self) -> Result<Self, CapabilityError> {
        if self.contains(Self::ADAPTIVE_PREFILL) {
            self |= Self::COOPERATIVE_PREFILL;
        }
        if self.contains(Self::REQUEST_SCHEMA) {
            self |= Self::GRAMMAR | Self::EXACT_CONTEXT;
        }
        if self.intersects(Self::REQUIRED_TOOL | Self::NAMED_TOOL) {
            self |= Self::NATIVE_TOOLS;
        }
        let media = Self::IMAGES | Self::AUDIO | Self::VIDEO | Self::MICROPHONE | Self::SPEECH;
        for (requirement, conflicts) in [
            (
                Self::REQUEST_SCHEMA,
                Self::NATIVE_TOOLS | Self::TOOL_DECLARATIONS,
            ),
            (
                Self::EXACT_CONTEXT,
                media | Self::SNAPSHOT_RESTORE | Self::SPECULATION | Self::COOPERATIVE_PREFILL,
            ),
            (Self::GRAMMAR, Self::SPEECH | Self::SPECULATION),
            (Self::COOPERATIVE_PREFILL, media | Self::SPECULATION),
            (Self::SPECULATION, media),
        ] {
            if self.contains(requirement) && self.intersects(conflicts) {
                return Err(CapabilityError::Incompatible(
                    requirement | (self & conflicts),
                ));
            }
        }
        Ok(self)
    }
}

impl Model {
    /// Check a requested combination against the loaded generation without
    /// loading, reserving, touching session history, or invoking the decoder.
    pub fn check_request(&self, required: RequestCapabilities) -> crate::Result<RequestSupport> {
        let required = match required.requirements() {
            Ok(flags) => flags,
            Err(reason) => return Ok(RequestSupport::Unsupported(reason)),
        };
        let (resp, rx) = std::sync::mpsc::channel();
        self.engine()
            .controller()
            .send(crate::controller::ControllerCmd::GetRequestCapabilities { resp })
            .map_err(|_| crate::Error::ControllerGone)?;
        let Some(mut available) = rx.recv().map_err(|_| crate::Error::ControllerGone)? else {
            return Ok(RequestSupport::RequiresLoad);
        };
        if let Some(header) = &self.loaded.header {
            if !header.supports_tools {
                available.remove(Caps::TOOL_DECLARATIONS);
            }
            if !header.references_tools_and_calls() {
                available.remove(Caps::NATIVE_TOOLS | Caps::REQUIRED_TOOL | Caps::NAMED_TOOL);
            }
        }
        let missing = required - available;
        Ok(if missing.is_empty() {
            RequestSupport::Supported
        } else {
            RequestSupport::Unsupported(CapabilityError::Missing(missing))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Capabilities;
    use crate::{Runtime, Session, ToolChoice, ToolDefinition, ToolSet, test_support::Script};

    #[test]
    fn probes_are_cached_for_one_loaded_generation_only() {
        let script = Script::new()
            .request_caps(Caps::all())
            .capable_of(Capabilities::all());
        let model = Runtime::scripted(script.clone());
        for feature in Caps::all().iter() {
            assert_eq!(
                model.check_request(feature).unwrap(),
                RequestSupport::Supported,
                "{feature:?}"
            );
        }
        assert_eq!(script.count("request_capabilities"), 1);
        assert_eq!(script.count("pull"), 0);
        model.runtime().evict(&model).unwrap();
        assert_eq!(
            model.check_request(Caps::EXACT_CONTEXT).unwrap(),
            RequestSupport::RequiresLoad
        );
        assert_eq!(script.count("reload_model"), 0);
        script.clone().request_caps(Caps::GRAMMAR);
        model.ensure_resident().unwrap();
        assert!(matches!(model.check_request(Caps::REQUEST_SCHEMA).unwrap(),
            RequestSupport::Unsupported(CapabilityError::Missing(missing)) if missing.contains(Caps::REQUEST_SCHEMA | Caps::EXACT_CONTEXT)));
        assert_eq!(script.count("request_capabilities"), 2);
        assert_eq!(
            model.check_request(Caps::GRAMMAR).unwrap(),
            RequestSupport::Supported
        );
    }

    #[test]
    fn combinations_are_checked_even_when_each_feature_is_available() {
        let model = Runtime::scripted(Script::new().request_caps(Caps::all()));
        for incompatible in [
            Caps::EXACT_CONTEXT | Caps::COOPERATIVE_PREFILL,
            Caps::EXACT_CONTEXT | Caps::SNAPSHOT_RESTORE,
            Caps::EXACT_CONTEXT | Caps::SPECULATION,
            Caps::GRAMMAR | Caps::SPECULATION,
            Caps::GRAMMAR | Caps::SPEECH,
            Caps::COOPERATIVE_PREFILL | Caps::AUDIO,
            Caps::ADAPTIVE_PREFILL | Caps::AUDIO,
            Caps::ADAPTIVE_PREFILL | Caps::EXACT_CONTEXT,
            Caps::REQUEST_SCHEMA | Caps::NAMED_TOOL,
        ] {
            assert!(matches!(
                model.check_request(incompatible).unwrap(),
                RequestSupport::Unsupported(CapabilityError::Incompatible(_))
            ));
        }
    }

    #[test]
    fn effective_tools_options_and_history_are_checked_before_staging() {
        let script = Script::new()
            .request_caps(Caps::NATIVE_TOOLS | Caps::EXACT_CONTEXT)
            .capable_of(Capabilities::TEXT | Capabilities::IMAGES);
        let model = Runtime::scripted(script.clone());
        let mut session = Session::new().with_tools(ToolSet::new().with(ToolDefinition::new("a")));
        let turn = model
            .turn(&mut session)
            .user("test")
            .tool_choice(ToolChoice::named("a"));
        assert_eq!(
            turn.check_request().unwrap(),
            RequestSupport::Unsupported(CapabilityError::Missing(Caps::NAMED_TOOL))
        );
        let turn = turn.tools_override(ToolSet::new());
        assert_eq!(
            turn.check_request().unwrap(),
            RequestSupport::Unsupported(CapabilityError::ToolChoice)
        );
        let turn = turn.tool_choice(ToolChoice::None).full_context();
        assert_eq!(
            turn.check_request().unwrap(),
            RequestSupport::Unsupported(CapabilityError::OutputBudget)
        );
        assert_eq!(
            turn.max_tokens(12).check_request().unwrap(),
            RequestSupport::Supported
        );
        assert!(session.messages().is_empty());
        session.push(crate::Message::user_with_images(
            "previous",
            ["private.png".to_owned()],
        ));
        let turn = model
            .turn(&mut session)
            .user("private")
            .max_tokens(12)
            .full_context();
        assert!(matches!(
            turn.run(),
            Err(crate::Error::Capability(CapabilityError::Incompatible(_)))
        ));
        assert_eq!(session.messages().len(), 1);
        assert_eq!(script.count("pull"), 0);
    }

    #[test]
    fn declarations_alone_do_not_qualify_enforcement() {
        let model = Runtime::scripted(Script::new().request_caps(Caps::GRAMMAR));
        for feature in Caps::all().iter().filter(|f| *f != Caps::GRAMMAR) {
            assert!(
                matches!(
                    model.check_request(feature).unwrap(),
                    RequestSupport::Unsupported(CapabilityError::Missing(_))
                ),
                "{feature:?}"
            );
        }
    }
}
