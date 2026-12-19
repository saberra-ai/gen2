use super::{ControllerClock, ControllerTiming, PromptReport, PromptStatus};
use crate::controller::ControllerCmd;
use crate::generation::ThinkingMode;
use crate::kv::PromptRequest;
use crate::types::message::MessageBody;
use crate::{Model, Priority, Session};
use std::sync::{Arc, OnceLock, mpsc};
use std::time::Instant;

/// A single opportunity to prepare an input-only checkpoint. Keep the hint
/// alive until the real turn consumes it. Dropping it withdraws unused work.
#[must_use]
pub struct PromptHint {
    model: Model,
    thinking: ThinkingMode,
    clock: Arc<ControllerClock>,
    request: Arc<PromptRequest>,
    result: OnceLock<PromptReport>,
}

impl Model {
    /// Plan background prompt processing for a resident local model.
    /// Requires a scoped KV cache with shared prompts enabled. Creating a hint
    /// does not render input or start controller work.
    pub fn prompt_hint(&self) -> PromptHint {
        let cache = self.loaded().session_cache.clone().unwrap_or_default();
        PromptHint {
            model: self.clone(),
            thinking: ThinkingMode::default(),
            clock: Arc::default(),
            request: cache.prompt_request(),
            result: OnceLock::new(),
        }
    }
}

impl PromptHint {
    /// Match the reasoning policy of the eventual turn.
    pub fn reasoning(mut self, mode: ThinkingMode) -> Self {
        self.thinking = mode;
        self
    }

    /// Preview eligibility without tokenization, a native context or model loading.
    /// The controller checks the actual rendered token boundary and available slots.
    pub fn explain(&self, session: &Session) -> PromptStatus {
        use PromptStatus::*;
        let model = self.model.loaded();
        if !model.source.is_local() || !model.is_resident() || model.draft_configured {
            return Ineligible;
        }
        if !session.tools().is_empty()
            || (session.messages().is_empty() && session.system().is_none())
            || session.messages().iter().any(|m| {
                !matches!(m.role.as_str(), "system" | "user" | "assistant")
                    || matches!(m.body, MessageBody::Tool { .. })
            })
            || crate::session_rt::media_util::media_parts(session.messages().iter())
                .next()
                .is_some()
        {
            return Ineligible;
        }
        self.request.status()
    }

    /// Queue one background preparation and wait for its controller to finish.
    /// Run on a worker. No message is submitted to the conversation and no
    /// output is sampled. A repeated call returns the original result or Busy
    /// while the first call runs. A fresh hint is required for a new prediction.
    pub fn prepare(&self, session: &Session) -> PromptReport {
        use PromptStatus::*;
        if self.clock.dispatch.set(Instant::now()).is_err() {
            return self.result.get().copied().unwrap_or(PromptReport {
                status: Busy,
                tokens: 0,
                bytes: 0,
            });
        }
        let status = self.dispatch(session);
        self.request.finish(status);
        let result = self.request.report().expect("finished prompt request");
        let _ = self.result.set(result);
        result
    }

    fn dispatch(&self, session: &Session) -> PromptStatus {
        use PromptStatus::*;
        let Ok(_pin) = self.model.loaded().pin() else {
            return Busy;
        };
        let status = self.explain(session);
        if status != Eligible {
            return status;
        }
        let _ = self.clock.prompt.set(self.request.clone());
        let (tx, rx) = mpsc::sync_channel(1);
        let lifetime = Arc::new(OnceLock::new());
        let cmd = ControllerCmd::RunTurn {
            priority: Priority::Background,
            start_before: None,
            clock: Some(self.clock.clone()),
            receiver: Arc::downgrade(&lifetime),
            chat_id: Session::new().id().to_string(),
            messages: session.transcript(),
            transcript: None,
            gen_spec: Default::default(),
            thinking: self.thinking,
            tools: None,
            tx,
            cancel: self.request.cancel(),
        };
        match self.model.engine().send(cmd) {
            Err(crate::Error::Busy) => return Busy,
            Err(_) => return Failed,
            Ok(()) => {}
        }
        // The final sender belongs to the controller. Keep the residency pin
        // and receiver alive until that owner releases the temporary session.
        for _ in rx {}
        drop(lifetime);
        self.request.report().map_or(Failed, |result| result.status)
    }

    /// Timing and completed batch count for this hint alone.
    pub fn timing(&self) -> ControllerTiming {
        self.clock.snapshot()
    }

    /// Revoke this hint, including an unused checkpoint. A running native
    /// batch may still need to finish before its context is released.
    pub fn revoke(&self) {
        self.request.revoke();
    }
}

impl Drop for PromptHint {
    fn drop(&mut self) {
        self.revoke();
    }
}
