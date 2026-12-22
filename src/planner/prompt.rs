use super::{
    ControllerClock, ControllerTiming, PromptDeadline, PromptPlan, PromptReport, PromptStatus,
};
use crate::controller::ControllerCmd;
use crate::generation::ThinkingMode;
use crate::kv::PromptRequest;
use crate::types::message::{MessageBody, MessageContent};
use crate::{Message, Model, Priority, Session};
use sha2::{Digest, Sha256};
use std::sync::{Arc, OnceLock, mpsc};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PromptInput<T> {
    History,
    Opening,
    Prefix(T),
    Message(T),
}

impl<'a> PromptInput<&'a str> {
    fn text(self) -> Option<&'a str> {
        match self {
            Self::History => None,
            Self::Opening => Some(""),
            Self::Prefix(text) | Self::Message(text) => Some(text),
        }
    }

    fn lengths(self) -> PromptInput<usize> {
        match self {
            Self::History => PromptInput::History,
            Self::Opening => PromptInput::Opening,
            Self::Prefix(text) => PromptInput::Prefix(text.len()),
            Self::Message(text) => PromptInput::Message(text.len()),
        }
    }
}

#[derive(PartialEq, Eq)]
struct MessagePreview {
    context: crate::api::session::ContextFingerprint,
    user: [u8; 32],
}

impl MessagePreview {
    fn new(session: &Session, text: &str) -> Self {
        Self {
            context: session.fingerprint(),
            user: Sha256::digest(text.as_bytes()).into(),
        }
    }
}

/// A single opportunity to prepare input without sampling. Keep the hint
/// alive until the real turn consumes it. Dropping it withdraws unused work.
#[must_use]
pub struct PromptHint {
    model: Model,
    thinking: ThinkingMode,
    deadline: Option<Instant>,
    clock: Arc<ControllerClock>,
    request: Arc<PromptRequest>,
    result: OnceLock<PromptReport>,
    message: OnceLock<MessagePreview>,
}

/// A queued prefix preparation. It borrows the hint only. The application can
/// submit the real session immediately. An uncollected handle keeps the
/// model pinned. Dropping the handle before collection withdraws its work.
#[must_use]
pub struct PromptPreparation<'a> {
    hint: &'a PromptHint,
    state: Preparation,
}

/// A message preparation that owns its hint. Keep it alive through
/// submission. Dropping it withdraws any unused work.
#[must_use]
pub struct QueuedMessage {
    hint: PromptHint,
    state: Preparation,
}

impl QueuedMessage {
    /// Poll without waiting for prefill or consuming the prepared input.
    pub fn try_finish(&mut self) -> Option<PromptReport> {
        self.state.try_finish(&self.hint)
    }
}

enum Preparation {
    Ready(PromptReport),
    Pending {
        rx: mpsc::Receiver<crate::controller::ControllerEvent>,
        _pin: crate::api::runtime::ResidencyPin,
        _receiver: Arc<OnceLock<crate::kv::KvReuse>>,
    },
}

impl Preparation {
    fn try_finish(&mut self, hint: &PromptHint) -> Option<PromptReport> {
        match self {
            Preparation::Ready(report) => return Some(*report),
            Preparation::Pending { rx, .. } => loop {
                match rx.try_recv() {
                    Ok(_) => continue,
                    Err(mpsc::TryRecvError::Empty) => return None,
                    Err(mpsc::TryRecvError::Disconnected) => break,
                }
            },
        }
        Some(self.finish(hint))
    }

    fn finish(&mut self, hint: &PromptHint) -> PromptReport {
        let report = hint.complete(PromptStatus::Failed);
        *self = Preparation::Ready(report);
        report
    }
}

impl PromptPreparation<'_> {
    /// Return the same report on each poll after controller release.
    pub fn try_finish(&mut self) -> Option<PromptReport> {
        self.state.try_finish(self.hint)
    }

    /// Wait for the controller to release the preparation.
    pub fn wait(mut self) -> PromptReport {
        match &self.state {
            Preparation::Ready(report) => return *report,
            Preparation::Pending { rx, .. } => for _ in rx {},
        }
        self.state.finish(self.hint)
    }
}

impl Drop for PromptPreparation<'_> {
    fn drop(&mut self) {
        if matches!(self.state, Preparation::Pending { .. }) {
            self.hint.revoke();
            self.hint.complete(PromptStatus::Revoked);
        }
    }
}

impl Model {
    /// Prepare part of the next user message on this session's idle text
    /// context. Queue it with [`PromptHint::start_user_prefix`] and keep the
    /// hint through submission. Only this session can consume it. No snapshot
    /// is made. Use [PromptHint::extend] for a longer authorized draft.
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
            request: cache.new_prompt_request(resident.then(
                || match self.runtime().prefill_policy() {
                    super::PrefillPolicy::Interruptible => super::PrefillPolicy::Interruptible,
                    _ => super::PrefillPolicy::Responsive,
                },
            )),
            result: OnceLock::new(),
            message: OnceLock::new(),
        }
    }
}

impl PromptHint {
    /// Match the reasoning policy of the eventual turn.
    pub fn reasoning(mut self, mode: ThinkingMode) -> Self {
        self.thinking = mode;
        self
    }

    /// Set a publication deadline and use local forecasts at the token boundary.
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

    /// Observed time from the planning boundary through successful publication.
    /// Absent for untimed work, failures and a changed host profile.
    pub fn measured_work_us(&self) -> Option<u64> {
        self.request.deadline.get()?.measured_us()
    }

    /// Extend a prefix with a longer draft or finalize it as a complete
    /// message. Keep the parent alive until this hint publishes. Edits
    /// before the saved boundary and completed messages cannot be extended.
    pub fn extend(&self) -> Self {
        Self {
            model: self.model.clone(),
            thinking: self.thinking,
            deadline: None,
            clock: Arc::default(),
            request: self.request.successor(),
            result: OnceLock::new(),
            message: OnceLock::new(),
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
        self.eligibility(session, PromptInput::History)
    }

    /// Check whether this session can prepare the next user turn's opening.
    /// The template can still yield no reusable tokens at dispatch.
    pub fn explain_user_opening(&self, session: &Session) -> PromptStatus {
        self.eligibility(session, PromptInput::Opening)
    }

    /// Preview a draft without committing a message or running the model.
    pub fn explain_user_prefix(&self, session: &Session, text: &str) -> PromptStatus {
        self.eligibility(session, PromptInput::Prefix(text))
    }

    /// Preview a complete user message for the current idle session.
    /// A shared checkpoint cannot carry ready logits.
    pub fn explain_user_message(&self, session: &Session, text: &str) -> PromptStatus {
        self.eligibility(session, PromptInput::Message(text))
    }

    pub(crate) fn message_tokens(
        &self,
        model: &Model,
        session: &Session,
        staged: &[Message],
    ) -> Option<u32> {
        let preview = self.message.get()?;
        let [
            Message {
                role,
                name: None,
                tool_call_id: None,
                body:
                    MessageBody::Content {
                        content: MessageContent::SingleText(text),
                    },
            },
        ] = staged
        else {
            return None;
        };
        let owner = self.clock.session_owner.get()?.upgrade()?;
        if role != "user"
            || !Arc::ptr_eq(model.loaded(), self.model.loaded())
            || !Arc::ptr_eq(session.lifetime.as_ref()?, &owner)
            || self.clock.snapshot().slot_released_us.is_none()
            || self.request.status() != PromptStatus::Eligible
            || !self.request.owns_suffix()
            || *preview != MessagePreview::new(session, text)
        {
            return None;
        }
        self.request.report()?.tokens.try_into().ok()
    }

    fn eligibility(&self, session: &Session, input: PromptInput<&str>) -> PromptStatus {
        use PromptStatus::*;
        if self.deadline.is_some_and(|at| Instant::now() >= at) {
            return DeadlineExceeded;
        }
        let model = self.model.loaded();
        if !model.source.is_local()
            || !model.is_resident()
            || model.draft_mode != crate::planning::Speculation::Off
        {
            return Ineligible;
        }
        if matches!(input, PromptInput::Opening | PromptInput::Message(_))
            && self.request.resident_policy.is_none()
        {
            return Ineligible;
        }
        let text = input.text();
        if !session.tools().is_empty()
            || matches!(input, PromptInput::Prefix(s) | PromptInput::Message(s) if s.trim().is_empty())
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
        if self.request.resident_policy.is_some() {
            if text.is_none() {
                return Ineligible;
            }
            if !session.can_prepare_on(self.model.engine(), self.thinking) {
                return Ineligible;
            }
            if let Err(status) = self.request.check_growth(input.lengths()) {
                return status;
            }
        }
        self.request.status()
    }

    /// Queue one background preparation and wait for its controller to finish.
    /// Run on a worker. No message is submitted to the conversation and no
    /// output is sampled. A repeated call returns the original result or Busy
    /// while the first call runs. A fresh hint is required for a new prediction.
    pub fn prepare(&self, session: &Session) -> PromptReport {
        self.start(session, PromptInput::History).wait()
    }

    /// Queue the next user turn's template opening on this idle session.
    /// No user text is needed. Keep the hint alive through submission or
    /// use [Self::extend] once a prefix or complete message is available.
    pub fn start_user_opening(&self, session: &Session) -> PromptPreparation<'_> {
        self.start(session, PromptInput::Opening)
    }

    /// Queue the same work as [Self::start_user_opening] with one movable owner.
    pub fn queue_user_opening(self, session: &Session) -> QueuedMessage {
        self.queue(session, PromptInput::Opening)
    }

    /// Prepare an authorized prefix of a future user message on a worker.
    /// Supply the entire known text, including any part already prepared by
    /// the parent. This neither submits the turn nor changes the session.
    pub fn prepare_user_prefix(&self, session: &Session, text: &str) -> PromptReport {
        self.start_user_prefix(session, text).wait()
    }

    /// Queue the authorized text without waiting for native prefill. Keep the
    /// hint alive until the actual turn uses the prepared prefix.
    pub fn start_user_prefix(&self, session: &Session, text: &str) -> PromptPreparation<'_> {
        self.start(session, PromptInput::Prefix(text))
    }

    /// Prepare the complete rendered message on an idle resident context.
    /// This computes the next-token scores without sampling or committing input.
    /// Submit the same message on the same session to use the scores.
    pub fn prepare_user_message(&self, session: &Session, text: &str) -> PromptReport {
        self.start_user_message(session, text).wait()
    }

    /// Queue complete-message preparation without waiting for the worker.
    /// Keep the hint alive through submission. A prefix may be finalized
    /// with the same text via [Self::extend].
    pub fn start_user_message(&self, session: &Session, text: &str) -> PromptPreparation<'_> {
        self.start(session, PromptInput::Message(text))
    }

    /// Queue the same work as [Self::start_user_message] with one movable
    /// owner. Use this when a host stores the pending hint between calls.
    pub fn queue_user_message(self, session: &Session, text: &str) -> QueuedMessage {
        self.queue(session, PromptInput::Message(text))
    }

    fn queue(self, session: &Session, input: PromptInput<&str>) -> QueuedMessage {
        let state = self.begin(session, input);
        QueuedMessage { hint: self, state }
    }

    fn start(&self, session: &Session, input: PromptInput<&str>) -> PromptPreparation<'_> {
        PromptPreparation {
            hint: self,
            state: self.begin(session, input),
        }
    }

    fn begin(&self, session: &Session, input: PromptInput<&str>) -> Preparation {
        if self.clock.dispatch.set(Instant::now()).is_err() {
            Preparation::Ready(self.result.get().copied().unwrap_or(PromptReport {
                status: PromptStatus::Busy,
                tokens: 0,
                bytes: 0,
            }))
        } else {
            self.dispatch(session, input)
                .unwrap_or_else(|reason| Preparation::Ready(self.complete(reason)))
        }
    }

    fn complete(&self, fallback: PromptStatus) -> PromptReport {
        self.request.finish(fallback);
        let result = self.request.report().expect("finished prompt request");
        let _ = self.result.set(result);
        result
    }

    fn dispatch(
        &self,
        session: &Session,
        input: PromptInput<&str>,
    ) -> Result<Preparation, PromptStatus> {
        use PromptStatus::*;
        let pin = self.model.loaded().pin().map_err(|_| Busy)?;
        let status = self.eligibility(session, input);
        if status != Eligible {
            return Err(status);
        }
        if let Some(at) = self.deadline {
            let _ = self.request.deadline.set(PromptDeadline::new(
                at,
                self.model.id().0,
                self.model.loaded().residency_generation(),
            ));
        }
        let mut messages = if self.request.resident_policy.is_some() {
            session.pending(self.model.engine().sent_through(session.id().as_str()))
        } else {
            session.transcript()
        };
        if let PromptInput::Message(text) = input {
            let _ = self.message.set(MessagePreview::new(session, text));
        }
        let _ = self.request.input.set(input.lengths());
        if let Some(text) = input.text() {
            messages.push(Message::user(text));
        }
        let chat_id = if self.request.resident_policy.is_some() {
            let owner = session.lifetime.as_ref().ok_or(Ineligible)?;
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
        self.model.engine().send(cmd).map_err(|err| match err {
            crate::Error::Busy => Busy,
            _ => Failed,
        })?;
        Ok(Preparation::Pending {
            rx,
            _pin: pin,
            _receiver: lifetime,
        })
    }

    /// Timing and completed batch count for this hint alone.
    pub fn timing(&self) -> ControllerTiming {
        self.clock.snapshot()
    }

    /// Completed work after slot release. Compare max_step_us with the
    /// delay the host can tolerate before a foreground request takes over.
    pub fn prefill_stats(&self) -> Option<super::PrefillStats> {
        self.clock.prefill.get().map(|s| **s)
    }

    /// Revoke this hint, including an unused checkpoint. A running native
    /// batch may still need to finish before its context is released.
    pub fn revoke(&self) {
        if self.clock.dispatch.get().is_some() {
            let _ = self.clock.cancel.set(Instant::now());
        }
        self.request.revoke();
    }
}

impl Drop for PromptHint {
    fn drop(&mut self) {
        self.revoke();
    }
}
