//! Controller lifecycle helpers — runtime outcome, session teardown,
//! puller attachment, eviction, load-request shaping, ephemeral session
//! setup. Moved out of `mod.rs` in Phase 6 for readability; no behavior
//! change, same `pub(super)` visibility.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::SyncSender;
use std::time::Instant;

use super::{
    ChatRunState, ChatRuntime, CompletionReason, ControllerEvent, FailureReason, SystemTask,
    WorkloadKind, metrics, scheduler,
};
use crate::backend::Engine;
use crate::engine::LoadRequest;
use crate::engine::Settings;
use crate::generation::GenSpec;
use crate::session_rt::SessionSpec;
use crate::types::message::Message;

/// Terminal outcome for a chat runtime.
pub(super) enum RuntimeOutcome {
    Completed(CompletionReason),
    Failed(FailureReason),
}

pub(super) fn runtime_outcome_from_state(chat: &ChatRuntime) -> RuntimeOutcome {
    match &chat.state {
        ChatRunState::Completed(r) => RuntimeOutcome::Completed(*r),
        ChatRunState::Failed(f) => RuntimeOutcome::Failed(*f),
        _ => RuntimeOutcome::Completed(CompletionReason::StoppedByUser),
    }
}

/// End engine session bookkeeping for a session id (no `ControllerEvent`).
pub(super) fn deregister_and_end_session(engine: &Engine, sid: u64) {
    engine.hooks().deregister(sid);
    let _ = engine.end_session(sid);
}

/// Stop inference, notify UI, drop hooks, and end the engine session — one path.
pub(super) fn finalize_runtime_session(
    engine: &Engine,
    mut chat: ChatRuntime,
    metrics: &metrics::ControllerMetrics,
    terminal_event: Option<ControllerEvent>,
) {
    #[cfg(feature = "backend-llamacpp")]
    let terminal_event = if let Some(request) = chat.prompt() {
        if request.report().is_none() {
            request.finish(crate::kv::PromptStatus::Revoked);
        }
        None
    } else {
        terminal_event
    };
    let sid = chat.session.id();
    chat.session.stop();
    deregister_and_end_session(engine, sid);
    drop(chat.state);
    drop(chat.session);
    drop(chat.slot);
    if let Some(event) = terminal_event {
        metrics::emit_must_deliver(metrics, &chat.tx, event);
    }
}

pub(super) fn stop_background_work(state: &mut super::ControllerState) {
    for (_, chat) in state.chats.extract_if(|_, chat| {
        chat.should_tick() && !matches!(chat.workload, WorkloadKind::PrimaryChat)
    }) {
        if let Some(slot) = &chat.slot
            && !chat.cancel.load(Ordering::Acquire)
        {
            slot.note_emergency_cancellation();
        }
        let event = if chat.workload.is_system_task() {
            ControllerEvent::Error {
                code: "cancelled".into(),
                message: "system inference stopped under emergency memory pressure".into(),
            }
        } else {
            ControllerEvent::Stopped
        };
        finalize_runtime_session(&state.engine, chat, &state.metrics, Some(event));
    }
}

/// Remove a runtime from the map (if present) and finalize its engine session once.
pub(super) fn terminate_runtime(
    engine: &Engine,
    chats: &mut HashMap<String, ChatRuntime>,
    chat_id: &str,
    outcome: RuntimeOutcome,
    metrics: &metrics::ControllerMetrics,
) {
    if let Some(chat) = chats.remove(chat_id) {
        terminate_runtime_owned(engine, chat, outcome, metrics);
    }
}

/// Finalize an owned runtime: record terminal outcome if not already terminal, then teardown.
pub(super) fn terminate_runtime_owned(
    engine: &Engine,
    mut chat: ChatRuntime,
    outcome: RuntimeOutcome,
    metrics: &metrics::ControllerMetrics,
) {
    let terminal_attempted = chat.one_shot() && chat.state.is_terminal();
    let terminal_event = if terminal_attempted
        || matches!(
            chat.state,
            ChatRunState::Completed(CompletionReason::ReceiverDropped)
        ) {
        None
    } else if chat.state.is_capturing_microphone()
        && matches!(outcome, RuntimeOutcome::Failed(FailureReason::Timeout))
    {
        metrics.generation_timeouts.fetch_add(1, Ordering::Relaxed);
        Some(super::backend_failure(microphone_timeout()))
    } else {
        Some(ControllerEvent::Stopped)
    };
    if !chat.state.is_terminal() {
        chat.state = match outcome {
            RuntimeOutcome::Completed(r) => ChatRunState::Completed(r),
            RuntimeOutcome::Failed(f) => ChatRunState::Failed(f),
        };
    }
    match outcome {
        RuntimeOutcome::Completed(CompletionReason::Evicted) => {
            metrics.evictions.fetch_add(1, Ordering::Relaxed);
        }
        RuntimeOutcome::Completed(CompletionReason::ModelReloaded) => {
            metrics
                .model_reload_terminations
                .fetch_add(1, Ordering::Relaxed);
        }
        _ => {}
    }
    finalize_runtime_session(engine, chat, metrics, terminal_event);
}

pub(super) fn microphone_timeout() -> crate::engine::ExecError {
    crate::engine::ExecError::Coded {
        code: "timeout".into(),
        message: "microphone capture timed out waiting for audio".into(),
    }
}

/// Enter [`ChatRunState::Generating`] with a fresh puller (Start / Continue / Resume).
pub(super) fn attach_generating_puller(
    chat: &mut ChatRuntime,
    puller: crate::generation::TokenPuller,
    pull_spec: GenSpec,
) {
    let last_gen_spec = pull_spec.clone();
    chat.last_gen_spec = last_gen_spec;
    chat.state = ChatRunState::Generating {
        puller,
        gen_started: Instant::now(),
        pending_speech: None,
        last_gen_spec: pull_spec,
    };
}

pub(super) fn apply_generation_defaults(engine: &Engine, mut spec: GenSpec) -> GenSpec {
    let defaults = engine.settings();
    defaults.apply_to_gen_spec(&mut spec);
    spec
}

pub(super) fn build_load_request(
    model_path: PathBuf,
    mmproj_path: Option<PathBuf>,
    settings: &Settings,
) -> LoadRequest {
    let mut req = LoadRequest {
        model_path,
        mmproj_path,
        ..Default::default()
    };
    req.ctx_params.n_ctx = settings.system.ctx_size;
    req.ctx_params.threads = settings.system.threads;
    req.model_params.gpu_layers = settings.system.gpu_layers;
    req
}

pub(super) fn evict_lru(chats: &mut HashMap<String, ChatRuntime>) -> Option<(String, ChatRuntime)> {
    let views = scheduler::views(chats);
    scheduler::pick_eviction_target(&views).and_then(|k| chats.remove_entry(&k))
}

/// Shared logic for ephemeral (auto-cleaning) sessions: title generation,
/// compaction summaries, suggestions, etc.
#[allow(clippy::too_many_arguments)]
pub(super) fn start_ephemeral(
    engine: &mut Engine,
    chats: &mut HashMap<String, ChatRuntime>,
    chat_id: String,
    task: SystemTask,
    suffix: &str,
    messages: Vec<Message>,
    gen_spec: GenSpec,
    thinking: crate::generation::ThinkingMode,
    metrics: Arc<metrics::ControllerMetrics>,
    tx: SyncSender<ControllerEvent>,
) {
    // Ensure unique chat_id (don't collide with live chats).
    let base = format!("{chat_id}::{suffix}");
    let chat_id = if chats.contains_key(&base) {
        use std::time::{SystemTime, UNIX_EPOCH};
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock before UNIX epoch")
            .as_millis();
        format!("{base}:{ts}")
    } else {
        base
    };

    let gen_spec = apply_generation_defaults(engine, gen_spec);

    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let cooperative = engine.can_yield_prefill(&gen_spec, &messages);
    match engine.begin_cached_session(
        SessionSpec {
            strict_request: gen_spec.require_full_context.then(|| gen_spec.clone()),
            messages,
            thinking,
            ..Default::default()
        },
        &cancel,
        cooperative,
        crate::kv::ContextBudget::Fixed(gen_spec.max_tokens),
        #[cfg(feature = "backend-llamacpp")]
        None,
        #[cfg(feature = "backend-llamacpp")]
        None,
    ) {
        Err(e) => {
            metrics::emit_must_deliver(metrics.as_ref(), &tx, super::backend_failure(e));
        }
        Ok(session) => {
            let sid = session.id();
            engine.hooks().register_with_id(
                sid,
                Arc::new(super::observability::Forwarder {
                    sid,
                    tx: tx.clone(),
                    metrics: metrics.clone(),
                }),
            );
            let mut runtime = ChatRuntime {
                session_owner: None,
                slot: None,
                receiver: None,
                output: None,
                session,
                tx,
                workload: WorkloadKind::SystemTask(task),
                cancel,
                last_used: Instant::now(),
                last_gen_spec: gen_spec.clone(),
                state: ChatRunState::Idle,
                health: Default::default(),
            };
            if runtime.session.has_pending_prefill() {
                runtime.queue_prefill(None, 0, None);
            } else {
                match runtime.session.pull(gen_spec.clone()) {
                    Ok(puller) => attach_generating_puller(&mut runtime, puller, gen_spec),
                    Err(e) => {
                        finalize_runtime_session(
                            engine,
                            runtime,
                            &metrics,
                            Some(super::backend_failure(e)),
                        );
                        return;
                    }
                }
            }
            chats.insert(chat_id, runtime);
        }
    }
}
