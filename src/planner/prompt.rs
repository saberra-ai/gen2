use super::{
    ControllerClock, ControllerTiming, PromptDeadline, PromptPlan, PromptReport, PromptStatus,
};
use crate::controller::ControllerCmd;
use crate::generation::ThinkingMode;
use crate::kv::PromptRequest;
use crate::types::message::MessageBody;
use crate::{Message, Model, Priority, Session};
use std::sync::{Arc, OnceLock, mpsc};
use std::time::Instant;

/// A single opportunity to prepare an input-only checkpoint. Keep the hint
/// alive until the real turn consumes it. Dropping it withdraws unused work.
#[must_use]
pub struct PromptHint {
    model: Model,
    thinking: ThinkingMode,
    deadline: Option<Instant>,
    clock: Arc<ControllerClock>,
    request: Arc<PromptRequest>,
    result: OnceLock<PromptReport>,
}

impl Model {
    /// Prepare part of the next user message on this session's idle text
    /// context. Use prepare_user_prefix on a worker and keep the hint until
    /// submission. The hint cannot be shared, saved or extended.
    pub fn resident_prompt_hint(&self) -> PromptHint {
        self.new_hint(true)
    }

    /// Plan background prompt processing for a resident local model.
    /// Requires a scoped KV cache with shared prompts enabled. Creating a hint
    /// does not render input or start controller work.
    pub fn prompt_hint(&self) -> PromptHint {
        self.new_hint(false)
    }

    fn new_hint(&self, resident: bool) -> PromptHint {
        let cache = self.loaded().session_cache.clone().unwrap_or_default();
        PromptHint {
            model: self.clone(),
            thinking: ThinkingMode::default(),
            deadline: None,
            clock: Arc::default(),
            request: cache.new_prompt_request(resident),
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

    /// Opt this preparation into local forecasts and a publication deadline.
    /// The controller checks between batches and at publication. A running
    /// native call can finish later. Each extension needs its own deadline.
    pub fn ready_by(mut self, deadline: Instant) -> Self {
        self.deadline = Some(deadline);
        self
    }

    /// Decision at the verified token boundary, if reached by a timed hint.
    /// A later deadline, pressure or memory check can still prevent publication.
    pub fn plan(&self) -> Option<PromptPlan> {
        self.request.deadline.get()?.plan()
    }

    /// Observed time from the planning boundary through a successful copy.
    /// Absent for untimed work, failures and a changed host profile.
    pub fn measured_work_us(&self) -> Option<u64> {
        self.request.deadline.get()?.measured_us()
    }

    /// Make a new, single-use hint for a longer input. Keep the parent
    /// alive until this hint publishes. An edit before the saved boundary
    /// cannot extend it. The parent's report remains unchanged.
    pub fn extend(&self) -> Self {
        Self {
            model: self.model.clone(),
            thinking: self.thinking,
            deadline: None,
            clock: Arc::default(),
            request: self.request.successor(),
            result: OnceLock::new(),
        }
    }

    /// Tokens restored from the parent or reused from the resident session.
    /// This counts worker reuse. The real turn reports its own KV reuse.
    pub fn restored_tokens(&self) -> usize {
        self.request.restored()
    }

    /// Preview eligibility without tokenization, a native context or model loading.
    /// The controller checks the actual rendered token boundary and available slots.
    pub fn explain(&self, session: &Session) -> PromptStatus {
        self.eligibility(session, None)
    }

    /// Preview a draft without committing a message or running the model.
    pub fn explain_user_prefix(&self, session: &Session, text: &str) -> PromptStatus {
        self.eligibility(session, Some(text))
    }

    fn eligibility(&self, session: &Session, text: Option<&str>) -> PromptStatus {
        use PromptStatus::*;
        if self.deadline.is_some_and(|at| Instant::now() >= at) {
            return DeadlineExceeded;
        }
        let model = self.model.loaded();
        if !model.source.is_local() || !model.is_resident() || model.draft_configured {
            return Ineligible;
        }
        if !session.tools().is_empty()
            || text.is_some_and(|s| s.trim().is_empty())
            || (text.is_none() && session.messages().is_empty() && session.system().is_none())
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
        if self.request.resident
            && (text.is_none()
                || self.request.extending()
                || !session.can_prepare_on(self.model.engine(), self.thinking))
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
        self.run(session, None)
    }

    /// Prepare an authorized prefix of a future user message on a worker.
    /// Supply the entire known text, including any part already prepared by
    /// the parent. This neither submits the turn nor changes the session.
    pub fn prepare_user_prefix(&self, session: &Session, text: &str) -> PromptReport {
        self.run(session, Some(text))
    }

    fn run(&self, session: &Session, text: Option<&str>) -> PromptReport {
        use PromptStatus::*;
        if self.clock.dispatch.set(Instant::now()).is_err() {
            return self.result.get().copied().unwrap_or(PromptReport {
                status: Busy,
                tokens: 0,
                bytes: 0,
            });
        }
        let status = self.dispatch(session, text);
        self.request.finish(status);
        let result = self.request.report().expect("finished prompt request");
        let _ = self.result.set(result);
        result
    }

    fn dispatch(&self, session: &Session, text: Option<&str>) -> PromptStatus {
        use PromptStatus::*;
        let Ok(_pin) = self.model.loaded().pin() else {
            return Busy;
        };
        let status = self.eligibility(session, text);
        if status != Eligible {
            return status;
        }
        if let Some(at) = self.deadline {
            let _ = self.request.deadline.set(PromptDeadline::new(
                at,
                self.model.id().0,
                self.model.loaded().residency_generation(),
            ));
        }
        let mut messages = if self.request.resident {
            session.pending(self.model.engine().sent_through(session.id().as_str()))
        } else {
            session.transcript()
        };
        if let Some(text) = text {
            messages.push(Message::user(text));
            let _ = self.request.user_prefix.set(());
        }
        let chat_id = if self.request.resident {
            let Some(owner) = &session.lifetime else {
                return Ineligible;
            };
            let _ = self.clock.session_owner.set(Arc::downgrade(owner));
            session.id().to_string()
        } else {
            Session::new().id().to_string()
        };
        let _ = self.clock.prompt.set(self.request.clone());
        let (tx, rx) = mpsc::sync_channel(1);
        let lifetime = Arc::new(OnceLock::new());
        let cmd = ControllerCmd::RunTurn {
            priority: Priority::Background,
            start_before: None,
            clock: Some(self.clock.clone()),
            receiver: Arc::downgrade(&lifetime),
            chat_id,
            messages,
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
