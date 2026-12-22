use super::{ControllerCmd, Message, ToolSpec};
use crate::planning::GpuPermitScope;
use crate::types::message::{FunctionDefinition, MessageBody, MessageChunk, MessageContent};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Debug, Clone)]
pub(crate) struct Scheduling {
    pub(crate) remote: bool,
    pub(crate) reuse_one_shot_contexts: Option<bool>,
    max_jobs: usize,
    max_bytes: usize,
    pub(crate) prefill_policy: Option<crate::planning::PrefillPolicy>,
    pub(crate) signals: Arc<crate::api::runtime::host::Signals>,
    pub(crate) scope: GpuPermitScope,
    pub(super) gpu: Option<Arc<super::compute::Device>>,
}

impl Default for Scheduling {
    fn default() -> Self {
        Self {
            remote: false,
            reuse_one_shot_contexts: None,
            max_jobs: 512,
            max_bytes: 64 * 1024 * 1024,
            prefill_policy: Default::default(),
            signals: Arc::default(),
            scope: GpuPermitScope::Off,
            gpu: None,
        }
    }
}

impl Scheduling {
    pub(crate) fn take_utility_worker(&mut self) -> Option<crate::utilities::UtilityWorker> {
        if !matches!(
            self.scope,
            GpuPermitScope::GenerationAndRetrieval | GpuPermitScope::Multimodal
        ) {
            return None;
        }
        self.gpu
            .take()
            .map(crate::utilities::UtilityWorker::spawn_on)
    }

    pub(crate) fn image_permit(
        &self,
        cancel: &crate::image::ImageCanceller,
    ) -> Result<Option<super::compute::Permit>, crate::image::ImageError> {
        self.gpu
            .as_ref()
            .filter(|_| self.scope == GpuPermitScope::Multimodal)
            .map(|device| device.acquire_image(cancel))
            .transpose()
    }

    pub(crate) fn gpu_permit_stats(&self) -> Option<crate::planning::GpuPermitStats> {
        self.gpu.as_ref().map(|device| device.stats())
    }

    pub(crate) fn with_queue_limits(mut self, max_jobs: usize, max_bytes: usize) -> Self {
        self.max_jobs = max_jobs;
        self.max_bytes = max_bytes;
        self
    }

    pub(crate) fn with_shared_gpu_permit(self, enabled: bool) -> Self {
        self.with_gpu_permit_scope(if enabled {
            GpuPermitScope::Generation
        } else {
            GpuPermitScope::Off
        })
    }

    pub(crate) fn with_gpu_permit_scope(mut self, scope: GpuPermitScope) -> Self {
        self.scope = scope;
        self.gpu = (scope != GpuPermitScope::Off).then(Arc::default);
        self
    }
}

impl super::ControllerHandle {
    pub(crate) fn utility_inputs(
        &self,
        inputs: impl Iterator<Item = impl Into<String>>,
        query_bytes: usize,
        mut charge: impl FnMut(usize) -> crate::Result<()>,
    ) -> crate::Result<Vec<String>> {
        let limit = match &self.tx {
            super::CommandSender::Local { queue, .. } => {
                if queue.policy.max_jobs == 0 {
                    return Err(crate::Error::Busy);
                }
                queue
                    .policy
                    .max_bytes
                    .checked_sub(size_of::<ControllerCmd>())
                    .ok_or(crate::Error::Busy)?
            }
            super::CommandSender::Raw(_) => usize::MAX,
        };
        let mut bytes = query_bytes;
        let count = inputs.size_hint().0;
        let header = size_of::<String>();
        if bytes > limit || count > (limit - bytes) / header {
            return Err(crate::Error::Busy);
        }
        if count > 0 {
            charge(bytes + count * header)?;
        }
        let mut batch = Vec::new();
        batch
            .try_reserve_exact(count)
            .map_err(|_| crate::Error::Busy)?;
        for input in inputs {
            let text = input.into();
            bytes = bytes
                .checked_add(text.capacity())
                .ok_or(crate::Error::Busy)?;
            let slots = limit.checked_sub(bytes).ok_or(crate::Error::Busy)? / header;
            if batch.len() >= slots {
                return Err(crate::Error::Busy);
            }
            if batch.len() == batch.capacity() {
                let capacity = batch.len().saturating_mul(2).max(4).min(slots);
                charge(bytes + capacity * header)?;
                batch
                    .try_reserve_exact(capacity - batch.len())
                    .map_err(|_| crate::Error::Busy)?;
            } else {
                charge(bytes + batch.capacity() * header)?;
            }
            batch.push(text);
        }
        if batch.capacity() > (limit - bytes) / header {
            batch.shrink_to_fit();
        }
        Ok(batch)
    }
}

#[derive(Default)]
struct Usage {
    jobs: usize,
    bytes: usize,
    #[cfg(feature = "backend-llamacpp")]
    hint: Hint,
}

#[cfg(feature = "backend-llamacpp")]
#[derive(Default)]
enum Hint {
    #[default]
    Empty,
    Waiting(Arc<crate::kv::PromptRequest>, Vec<Message>),
    // Keep a single placeholder until the controller drops the old envelope.
    Cancelled,
}

#[derive(Clone)]
pub(super) struct Queue {
    pub(super) policy: Scheduling,
    usage: Arc<Mutex<Usage>>,
}

impl Queue {
    pub(super) fn new(policy: Scheduling) -> Self {
        Self {
            policy,
            usage: Arc::default(),
        }
    }

    pub(super) fn has_jobs(&self) -> bool {
        self.usage.lock().unwrap().jobs > 0
    }

    pub(super) fn contended(&self) -> bool {
        self.has_jobs()
            || self
                .policy
                .gpu_permit_stats()
                .is_some_and(|stats| stats.waiters > 0)
    }

    pub(super) fn enqueue(&self, cmd: ControllerCmd) -> crate::Result<Envelope> {
        #[cfg(feature = "backend-llamacpp")]
        let mut cmd = cmd;
        let reservation = if let Some(bytes) = job_bytes(&cmd) {
            let mut used = self.usage.lock().unwrap();
            if self.policy.max_jobs == 0 || bytes > self.policy.max_bytes {
                return Err(crate::Error::Busy);
            }
            #[cfg(feature = "backend-llamacpp")]
            let hint = if let ControllerCmd::RunTurn {
                messages,
                clock: Some(clock),
                ..
            } = &mut cmd
                && let Some(request) = clock.prompt.get()
            {
                if used.jobs != 0 || !matches!(used.hint, Hint::Empty) {
                    return Err(crate::Error::Busy);
                }
                used.hint = Hint::Waiting(request.clone(), std::mem::take(messages));
                true
            } else {
                if let Hint::Waiting(request, _) = &used.hint {
                    request.finish(crate::kv::PromptStatus::Busy);
                    used.hint = Hint::Cancelled;
                    // A waiting hint always owns the queue exclusively.
                    used.jobs = 0;
                    used.bytes = 0;
                }
                false
            };
            if used.jobs >= self.policy.max_jobs || bytes > self.policy.max_bytes - used.bytes {
                return Err(crate::Error::Busy);
            }
            used.jobs += 1;
            used.bytes += bytes;
            Some(Reservation {
                usage: Some(self.usage.clone()),
                #[cfg(feature = "backend-llamacpp")]
                hint,
                bytes,
                enqueued: Instant::now(),
            })
        } else {
            None
        };
        let native_load = match cmd {
            ControllerCmd::LoadPlannedModel { .. }
            | ControllerCmd::LoadPlannedModelWithProjector { .. }
            | ControllerCmd::ReloadPlannedModel { .. }
            | ControllerCmd::LoadModel { .. }
            | ControllerCmd::ReloadModel { .. } => crate::planning::NativeRecorder::current(),
            _ => None,
        };
        Ok(Envelope {
            cmd,
            reservation,
            native_load,
        })
    }
}

pub(crate) struct Reservation {
    usage: Option<Arc<Mutex<Usage>>>,
    #[cfg(feature = "backend-llamacpp")]
    hint: bool,
    bytes: usize,
    enqueued: Instant,
}

impl Reservation {
    fn release(&mut self) -> Option<Vec<Message>> {
        let usage = self.usage.take()?;
        let mut used = usage.lock().unwrap();
        #[cfg(feature = "backend-llamacpp")]
        let payload = if self.hint {
            match std::mem::take(&mut used.hint) {
                Hint::Cancelled => return None,
                Hint::Waiting(_, messages) => Some(messages),
                Hint::Empty => unreachable!(),
            }
        } else {
            None
        };
        #[cfg(not(feature = "backend-llamacpp"))]
        let payload = None;
        used.jobs -= 1;
        used.bytes -= self.bytes;
        payload
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.release();
    }
}

pub(super) struct Envelope {
    pub cmd: ControllerCmd,
    pub(super) native_load: Option<crate::planning::NativeRecorder>,
    reservation: Option<Reservation>,
}

impl Envelope {
    pub fn needs_scheduler(&self) -> bool {
        self.reservation.is_some()
            && !matches!(
                self.cmd,
                ControllerCmd::GenerateEmbeddings { .. } | ControllerCmd::Rerank { .. }
            )
    }

    pub fn into_immediate(self) -> (ControllerCmd, Option<Reservation>) {
        debug_assert!(!self.needs_scheduler());
        (self.cmd, self.reservation)
    }

    pub(super) fn refresh_priority(&mut self) {
        if let ControllerCmd::RunTurn {
            priority,
            clock: Some(clock),
            ..
        } = &mut self.cmd
            && let Some(handle) = clock.priority.get()
        {
            *priority = handle.get();
        }
    }

    pub(super) fn recheck_draft(&mut self, host: crate::planning::HostState) {
        if let ControllerCmd::RunTurn {
            gen_spec,
            clock: Some(clock),
            ..
        } = &mut self.cmd
            && let Some(request) = clock.draft.get()
            && request.recheck(host)
        {
            gen_spec.speculative = Some(crate::backend::common::speculative::SpeculativeMode::Off);
        }
    }

    pub fn background(&self) -> bool {
        matches!(
            self.cmd,
            ControllerCmd::RunTurn {
                priority: super::Priority::Background,
                ..
            } | ControllerCmd::SystemInfer { .. }
        )
    }

    pub(super) fn wakeup(&self, now: Instant) -> Option<Instant> {
        match &self.cmd {
            ControllerCmd::RunTurn {
                receiver, cancel, ..
            } if receiver.strong_count() == 0
                || cancel.load(std::sync::atomic::Ordering::Acquire) =>
            {
                Some(now)
            }
            ControllerCmd::RunTurn { start_before, .. } => *start_before,
            _ => None,
        }
    }

    pub fn ready(&self, background_allowed: bool) -> bool {
        if let ControllerCmd::RunTurn {
            cancel,
            start_before,
            clock,
            ..
        } = &self.cmd
        {
            if cancel.load(std::sync::atomic::Ordering::Acquire)
                || start_before.is_some_and(|deadline| Instant::now() >= deadline)
            {
                return true;
            }
            if clock
                .as_ref()
                .and_then(|c| c.priority.get())
                .is_some_and(crate::planning::PriorityHandle::is_paused)
            {
                return false;
            }
        }
        background_allowed || !self.background()
    }

    pub fn foreground_head_start_elapsed(&self) -> bool {
        const ADMISSION_AGE: std::time::Duration = std::time::Duration::from_millis(500);
        self.reservation
            .as_ref()
            .is_some_and(|r| r.enqueued.elapsed() >= ADMISSION_AGE)
    }

    pub fn stopped_by(&self, stop: &ControllerCmd) -> bool {
        let (id, flag, tx) = match &self.cmd {
            ControllerCmd::RunTurn {
                chat_id,
                cancel,
                tx,
                ..
            } => (chat_id, Some(cancel), tx),
            ControllerCmd::StartChat { chat_id, tx, .. }
            | ControllerCmd::ContinueChat { chat_id, tx, .. }
            | ControllerCmd::SystemInfer { chat_id, tx, .. } => (chat_id, None, tx),
            _ => return false,
        };
        let matches = match stop {
            ControllerCmd::Shutdown => true,
            ControllerCmd::StopChat { chat_id } => id == chat_id,
            ControllerCmd::StopTurn { chat_id, cancel } => {
                id == chat_id && flag.is_some_and(|f| Arc::ptr_eq(f, cancel))
            }
            _ => false,
        };
        if matches {
            let _ = tx.try_send(super::ControllerEvent::Stopped);
        }
        matches
    }

    pub fn dequeue(mut self) -> ControllerCmd {
        self.release_reservation();
        self.cmd
    }

    pub(super) fn refuse_local_start(&mut self, state: &super::ControllerState) -> bool {
        let now = Instant::now();
        if matches!(self.cmd, ControllerCmd::PushMicrophone { .. })
            || self.wakeup(now).is_some_and(|limit| limit <= now)
        {
            return false;
        }
        #[cfg(feature = "backend-llamacpp")]
        if let Some(request) = self.cmd.prompt() {
            request.finish(crate::kv::PromptStatus::Revoked);
            return true;
        }
        self.release_reservation();
        let (clock, tx) = match &self.cmd {
            ControllerCmd::RunTurn { clock, tx, .. } => (clock.as_deref(), tx),
            ControllerCmd::StartChat { tx, .. }
            | ControllerCmd::ContinueChat { tx, .. }
            | ControllerCmd::SystemInfer { tx, .. } => (None, tx),
            _ => unreachable!("only queued model starts reach emergency refusal"),
        };
        if let Some(clock) = clock {
            let _ = clock
                .emergency_action
                .set(crate::planning::EmergencyAction::RefusedInQueue);
        }
        super::commands::refuse_busy_start(
            state,
            clock,
            tx,
            "emergency memory pressure prevents starting local inference",
        );
        true
    }

    fn release_reservation(&mut self) {
        if let Some(mut r) = self.reservation.take() {
            if let Some(payload) = r.release()
                && let ControllerCmd::RunTurn { messages, .. } = &mut self.cmd
            {
                *messages = payload;
            }
            if let ControllerCmd::RunTurn {
                clock: Some(clock), ..
            } = &self.cmd
            {
                let _ = clock
                    .queue_delay
                    .set(u64::try_from(r.enqueued.elapsed().as_micros()).unwrap_or(u64::MAX));
            }
            tracing::debug!(target: "gen2::scheduler", queue_delay_us = r.enqueued.elapsed().as_micros() as u64, queued_bytes = r.bytes, "job dequeued");
        }
    }
}

fn json_bytes(value: &serde_json::Value) -> usize {
    use serde_json::Value;
    size_of_val(value)
        + match value {
            Value::String(text) => text.capacity(),
            Value::Array(items) => items.iter().map(json_bytes).sum(),
            Value::Object(map) => map
                .iter()
                .map(|(key, value)| key.capacity() + json_bytes(value))
                .sum(),
            _ => 0,
        }
}

fn function_bytes(function: &FunctionDefinition) -> usize {
    function.description.as_ref().map_or(0, String::capacity)
        + function.name.capacity()
        + json_bytes(&function.arguments)
}

fn messages_bytes(messages: &[Message]) -> usize {
    size_of_val(messages)
        + messages
            .iter()
            .map(|message| {
                let mut bytes = message.role.capacity()
                    + message.name.as_ref().map_or(0, String::capacity)
                    + message.tool_call_id.as_ref().map_or(0, String::capacity);
                bytes += match &message.body {
                    MessageBody::Tool { tool_calls } => {
                        size_of_val(tool_calls.as_slice())
                            + tool_calls
                                .iter()
                                .map(|call| {
                                    call.id.capacity()
                                        + call.r#type.capacity()
                                        + function_bytes(&call.function)
                                })
                                .sum::<usize>()
                    }
                    MessageBody::Content { content } => match content {
                        MessageContent::SingleText(text) => text.capacity(),
                        MessageContent::StructuredAssistant { content, reasoning } => {
                            content.capacity() + reasoning.as_ref().map_or(0, String::capacity)
                        }
                        MessageContent::MultipleChunks(chunks) => {
                            size_of_val(chunks.as_slice())
                                + chunks
                                    .iter()
                                    .map(|chunk| match chunk {
                                        MessageChunk::Text { text } => text.capacity(),
                                        MessageChunk::ImageUrl { image_url } => {
                                            image_url.url.capacity()
                                        }
                                        MessageChunk::Microphone => 0,
                                        MessageChunk::AudioPcm { samples } => {
                                            samples.capacity() * size_of::<f32>()
                                        }
                                        MessageChunk::Video { video } => {
                                            size_of_val(video.soundtrack())
                                                + size_of_val(video.frames())
                                                + video
                                                    .frames()
                                                    .iter()
                                                    .map(|image| image.source().len())
                                                    .sum::<usize>()
                                        }
                                    })
                                    .sum::<usize>()
                        }
                    },
                };
                bytes
            })
            .sum::<usize>()
}

fn tools_bytes(tools: &Option<(Vec<ToolSpec>, String)>) -> usize {
    tools.as_ref().map_or(0, |(specs, prompt)| {
        prompt.capacity()
            + size_of_val(specs.as_slice())
            + specs
                .iter()
                .map(|spec| spec.r#type.capacity() + function_bytes(&spec.function))
                .sum::<usize>()
    })
}

fn utility_bytes(inputs: &Vec<String>, query_bytes: usize) -> usize {
    size_of::<ControllerCmd>()
        + query_bytes
        + inputs.capacity() * size_of::<String>()
        + inputs.iter().map(String::capacity).sum::<usize>()
}

fn job_bytes(cmd: &ControllerCmd) -> Option<usize> {
    use crate::backend::common::grammar::GrammarSpec;
    let (id, messages, spec, extra) = match cmd {
        ControllerCmd::RunTurn {
            chat_id,
            messages,
            transcript,
            gen_spec,
            tools,
            ..
        } => (
            chat_id,
            messages,
            gen_spec,
            tools_bytes(tools) + transcript.as_deref().map_or(0, messages_bytes),
        ),
        ControllerCmd::StartChat {
            chat_id,
            messages,
            gen_spec,
            tools,
            model_id,
            ..
        } => (
            chat_id,
            messages,
            gen_spec,
            tools_bytes(tools) + model_id.as_ref().map_or(0, String::capacity),
        ),
        ControllerCmd::ContinueChat {
            chat_id,
            new_messages,
            transcript,
            gen_spec,
            tools,
            model_id,
            ..
        } => (
            chat_id,
            new_messages,
            gen_spec,
            tools_bytes(tools)
                + messages_bytes(transcript)
                + model_id.as_ref().map_or(0, String::capacity),
        ),
        ControllerCmd::SystemInfer {
            chat_id,
            messages,
            task,
            gen_spec,
            model_id,
            required_node,
            ..
        } => (
            chat_id,
            messages,
            gen_spec,
            task.label().len()
                + model_id.as_ref().map_or(0, String::capacity)
                + required_node.as_ref().map_or(0, String::capacity),
        ),
        ControllerCmd::GenerateEmbeddings { inputs, .. } => return Some(utility_bytes(inputs, 0)),
        ControllerCmd::Rerank {
            query, documents, ..
        } => {
            return Some(utility_bytes(documents, query.capacity()));
        }
        ControllerCmd::PushMicrophone {
            chat_id, samples, ..
        } => {
            return Some(
                size_of_val(cmd) + chat_id.capacity() + samples.capacity() * size_of::<f32>(),
            );
        }
        _ => return None,
    };
    let grammar = match &spec.grammar {
        Some(GrammarSpec::JsonSchema(value)) => json_bytes(value),
        Some(GrammarSpec::Regex(text) | GrammarSpec::Lark(text)) => text.capacity(),
        _ => 0,
    };
    Some(size_of_val(cmd) + id.capacity() + messages_bytes(messages) + extra + grammar)
}
