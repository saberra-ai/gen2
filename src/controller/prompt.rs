//! A hint borrows an idle slot until capture or the next real job.
use super::{ChatRunState, ChatRuntime, ControllerCmd, ControllerState, WorkloadKind};
use crate::kv::{PromptRequest, PromptStatus};
use crate::session_rt::SessionSpec;
use std::sync::Arc;
use std::time::Instant;

impl ControllerCmd {
    pub(super) fn prompt(&self) -> Option<&Arc<PromptRequest>> {
        match self {
            Self::RunTurn {
                clock: Some(clock), ..
            } => clock.prompt.get(),
            _ => None,
        }
    }
}

pub(crate) struct Retained {
    tx: std::sync::mpsc::SyncSender<super::ControllerEvent>,
    workload: WorkloadKind,
    cancel: Arc<std::sync::atomic::AtomicBool>,
}

impl ChatRuntime {
    pub(super) fn prompt(&self) -> Option<&Arc<PromptRequest>> {
        self.slot.as_ref()?.prompt()
    }

    pub(super) fn restore_resident(&mut self) -> bool {
        let ChatRunState::Preparing { retained, .. } = &mut self.state else {
            return false;
        };
        let Some(old) = retained.take() else {
            return false;
        };
        self.session.0.withdraw_prefix();
        self.state = ChatRunState::Completed(super::CompletionReason::Eos);
        self.receiver = None;
        self.cancel = old.cancel;
        self.workload = old.workload;
        self.slot = None;
        self.tx = old.tx;
        true
    }
}

/// Native capture may finish on a batch that still has pending prompt tokens.
pub(super) fn finished(request: &PromptRequest, pending: bool) -> bool {
    if request.report().is_some() {
        return true;
    }
    let status = request.status();
    if status != PromptStatus::Eligible {
        request.finish(status);
    } else if pending {
        return false;
    } else {
        request.finish(PromptStatus::Failed);
    }
    true
}

pub(super) fn start(state: &mut ControllerState, cmd: ControllerCmd, request: Arc<PromptRequest>) {
    let ControllerCmd::RunTurn {
        clock: Some(clock),
        chat_id,
        messages,
        gen_spec,
        thinking,
        tx,
        cancel,
        receiver,
        ..
    } = cmd
    else {
        unreachable!()
    };
    if finished(&request, true) {
        return;
    }
    if (!request.resident
        && (state.chats.len() >= state.max_active_chats() || state.chats.contains_key(&chat_id)))
        || state.chats.values().any(|chat| chat.state.is_in_flight())
    {
        request.finish(PromptStatus::Busy);
        return;
    }
    if !state.engine.is_model_loaded() || !state.engine.can_yield_prefill(&gen_spec, &messages) {
        request.finish(PromptStatus::Ineligible);
        return;
    }
    if request.resident {
        let Some(chat) = state.chats.get_mut(&chat_id) else {
            request.finish(PromptStatus::Ineligible);
            return;
        };
        let same_owner = chat
            .session_owner
            .as_ref()
            .zip(clock.session_owner.get())
            .is_some_and(|(a, b)| a.strong_count() > 0 && a.ptr_eq(b));
        if !same_owner
            || !matches!(
                chat.state,
                ChatRunState::Completed(super::CompletionReason::Eos)
            )
        {
            request.finish(PromptStatus::Ineligible);
            return;
        }
        let Some(slot) = clock.clone().acquire() else {
            request.finish(PromptStatus::Failed);
            return;
        };
        if !chat.session.0.stage_prefix(messages, &clock) {
            request.finish(PromptStatus::Ineligible);
            return;
        }
        chat.slot = Some(slot);
        chat.receiver = Some(receiver);
        chat.output = None;
        chat.queue_prefill(None, 0, None);
        if let ChatRunState::Preparing { retained, .. } = &mut chat.state {
            *retained = Some(Box::new(Retained {
                tx: std::mem::replace(&mut chat.tx, tx),
                workload: std::mem::replace(&mut chat.workload, WorkloadKind::BackgroundChat),
                // Observe hint revocation between batches. Aborting native decode
                // would invalidate the conversation's committed context too.
                cancel: std::mem::take(&mut chat.cancel),
            }));
        }
        return;
    }
    let Some(cache) = state
        .cache_model
        .and_then(|model| state.cache.prompts(model))
    else {
        request.finish(PromptStatus::Disabled);
        return;
    };
    let Some(slot) = clock.acquire() else {
        request.finish(PromptStatus::Failed);
        return;
    };
    let spec = SessionSpec {
        messages,
        thinking,
        ..Default::default()
    };
    state.release_spare();
    let session = match state
        .engine
        .begin_prompt_preparation(spec, &cancel, cache, request.clone())
    {
        Ok(session) => session,
        Err(crate::engine::ExecError::FeatureUnsupported(_)) => {
            request.finish(PromptStatus::Ineligible);
            return;
        }
        Err(_) => {
            finished(&request, false);
            return;
        }
    };
    let mut runtime = ChatRuntime {
        session_owner: None,
        receiver: Some(receiver),
        output: None,
        slot: Some(slot),
        session,
        tx,
        workload: WorkloadKind::BackgroundChat,
        cancel,
        last_used: Instant::now(),
        last_gen_spec: gen_spec,
        state: ChatRunState::Idle,
        health: Default::default(),
    };
    if finished(&request, runtime.session.has_pending_prefill()) {
        super::lifecycle::finalize_runtime_session(&state.engine, runtime, &state.metrics, None);
        return;
    }
    runtime.queue_prefill(None, 0, None);
    state.chats.insert(chat_id, runtime);
}

#[test]
fn a_hint_never_evicts_the_only_resident_chat() {
    use crate::controller::{ControllerConfig, Priority};
    use crate::kv::{Cache, KvCachePolicy};
    use crate::test_support::{Script, harness::Harness};
    use std::sync::{OnceLock, mpsc};
    use std::time::Duration;

    let harness = Harness::with_config(
        Script::new().say(["ok"]),
        ControllerConfig {
            max_active_chats: 1,
            ..Default::default()
        },
    );
    harness.load_model().unwrap();
    harness.start_chat("resident").collect_to_end();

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
    harness.send(ControllerCmd::RunTurn {
        priority: Priority::Background,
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
    });
    assert!(matches!(
        rx.recv_timeout(Duration::from_secs(2)),
        Err(mpsc::RecvTimeoutError::Disconnected)
    ));
    assert_eq!(request.report().unwrap().status, PromptStatus::Busy);
    let (resp, check) = mpsc::channel();
    harness.send(ControllerCmd::IsChatLoaded {
        chat_id: "resident".into(),
        resp,
    });
    assert!(check.recv_timeout(Duration::from_secs(2)).unwrap());
}
