//! Command dispatch and generation tick — split by domain (PR4).

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::engine::{EmbedLoadRequest, ExecError};
use crate::generation::{GenSpec, TokenEvent};

use crate::residency::{ResidentRuntime, RuntimeKind};
use crate::residency_policy::{
    estimate_resident_mb_for_path, estimate_resident_mb_for_path_offloaded,
};
use crate::session_rt::SessionSpec;
use crate::types::message::{Message, MessageBody, MessageChunk, MessageContent};

use super::lifecycle::{
    RuntimeOutcome, apply_generation_defaults, attach_generating_puller, build_load_request,
    deregister_and_end_session, evict_lru, microphone_timeout, runtime_outcome_from_state,
    start_ephemeral, terminate_runtime, terminate_runtime_owned,
};
use super::metrics::{emit_best_effort, emit_must_deliver};
use super::observability::{EmitResult, Forwarder};
use super::state::ControllerState;
use super::{
    ChatRunState, ChatRuntime, CompletionReason, ControlFlow, ControllerCmd, ControllerEvent,
    FailureReason, WorkloadKind, scheduler, state_transitions,
};

/// One rung of the model-load fallback ladder.
struct LoadRung {
    label: &'static str,
    drop_mmproj: bool,
    cpu_only: bool,
}

impl LoadRung {
    fn apply(&self, settings: &crate::engine::Settings) -> crate::engine::Settings {
        let mut s = settings.clone();
        if self.cpu_only {
            s.system.gpu_layers = Some(0);
        }
        s
    }
}

/// The ladder for a load request: as-requested, then (when a projector is
/// present) without the mmproj, then CPU-only weights (both degradations
/// combined on the last rung — each rung is strictly safer than the one
/// before). CPU-only is skipped when the caller already requested it.
fn load_fallback_rungs(settings: &crate::engine::Settings, has_mmproj: bool) -> Vec<LoadRung> {
    let mut rungs = vec![LoadRung {
        label: "requested",
        drop_mmproj: false,
        cpu_only: false,
    }];
    if has_mmproj {
        rungs.push(LoadRung {
            label: "no-mmproj",
            drop_mmproj: true,
            cpu_only: false,
        });
    }
    if settings.system.gpu_layers != Some(0) {
        rungs.push(LoadRung {
            label: "cpu-only",
            drop_mmproj: has_mmproj,
            cpu_only: true,
        });
    }
    rungs
}

#[derive(Debug)]
enum LoadAttemptError {
    Plan(crate::Error),
    Denied { requested_mb: u64, message: String },
    Backend(ExecError),
}

impl LoadAttemptError {
    fn into_planned(self, message: impl FnOnce(&ExecError) -> String) -> crate::Error {
        match self {
            Self::Plan(error) => error,
            Self::Denied { requested_mb, .. } => crate::Error::ResourceLimit { requested_mb },
            Self::Backend(ExecError::OutOfMemory(_)) => crate::Error::BackendCapacity,
            Self::Backend(ExecError::Cancelled) => crate::Error::LoadCancelled,
            Self::Backend(error) => crate::Error::Load(message(&error)),
        }
    }

    fn legacy_message(self) -> String {
        match self {
            Self::Denied { message, .. } | Self::Plan(crate::Error::Load(message)) => message,
            Self::Plan(error) => error.to_string(),
            Self::Backend(error) => error.to_string(),
        }
    }
}

fn load_error_is_fatal(e: &crate::engine::ExecError) -> bool {
    use crate::engine::ExecError as E;
    matches!(
        e,
        E::InvalidModelFile(_)
            | E::UnsupportedArchitecture(_)
            | E::SettingsError(_)
            | E::InvalidArg(_)
            | E::FeatureUnsupported(_)
            | E::ModelNotLoaded
    )
}

/// One load attempt with a concrete config — the pre-ladder body of
/// `ControllerCmd::LoadModel`, unchanged in behavior: residency estimate →
/// admission → settings upload (deferred for lazily-created backends) →
/// engine load → residency registration.
#[allow(clippy::too_many_arguments)]
fn attempt_load(
    state: &mut ControllerState,
    model_path: std::path::PathBuf,
    mmproj_path: Option<std::path::PathBuf>,
    settings: crate::engine::Settings,
    api_key: Option<String>,
    api_format: Option<String>,
    api_model: Option<String>,
    planned: bool,
    loaded_file_bytes: &mut Option<u64>,
) -> Result<(), LoadAttemptError> {
    let mut settings = settings;
    if state.residency_policy.llm_swap_requires_unload && state.residency.llm.is_some() {
        state.engine.unload_model();
        let _ = state.residency.unload(RuntimeKind::Llm);
    }
    let governor = state.config.memory_governor();
    let budget = crate::residency_policy::available_for_model_mb(&governor).min(
        governor
            .budgets()
            .inference_resident_mb
            .saturating_sub(state.residency.total_estimated_mb()),
    );
    let concurrent = state.config.max_active_chats;
    let memory_plan = if planned {
        Some(
            crate::residency_policy::plan_approved_gguf(
                &model_path,
                mmproj_path.as_deref(),
                &settings,
                concurrent,
                budget,
            )
            .map_err(LoadAttemptError::Plan)?,
        )
    } else {
        crate::residency_policy::plan_gguf(
            &model_path,
            mmproj_path.as_deref(),
            &settings,
            concurrent,
            budget,
        )
        .map_err(crate::Error::Load)
        .map_err(LoadAttemptError::Plan)?
    };
    if let Some(plan) = &memory_plan {
        settings.system.ctx_size = Some(plan.context_tokens);
    }
    let mut load_req = build_load_request(model_path, mmproj_path, &settings);
    load_req.api_key = api_key;
    load_req.api_format = api_format;
    load_req.api_model = api_model;
    *loaded_file_bytes = ControllerState::model_file_bytes_of(&load_req.model_path);
    let runtime_name = load_req.model_path.display().to_string();
    // Offloaded weights live in VRAM, not host RAM — don't deny a
    // GPU-bound model on a RAM-tight host (residency_policy.rs).
    let estimated_mb = memory_plan.as_ref().map_or_else(
        || {
            estimate_resident_mb_for_path_offloaded(
                &load_req.model_path,
                load_req.model_params.gpu_layers,
            )
        },
        |plan| plan.total_mb,
    );
    if !state
        .residency
        .can_admit(RuntimeKind::Llm, estimated_mb, &governor)
    {
        return Err(LoadAttemptError::Denied {
            requested_mb: estimated_mb,
            message: format!(
                "llm admission denied by residency policy: model_mb={estimated_mb}, inference_budget_mb={}, process_mb={}, process_soft_limit_mb={}, available_mb={}, pressure={:?}",
                governor.budgets().inference_resident_mb,
                governor.snapshot().estimated_process_mb,
                governor.budgets().process_soft_limit_mb,
                governor.snapshot().available_memory_mb,
                governor.pressure(),
            ),
        });
    }
    // Lazily-created backends (external-api, or a no-eager-init
    // build) have no backend to accept settings before the first
    // load — `upload_settings` returns ModelNotLoaded. Defer and
    // re-apply after `load_model` instantiates the backend, so
    // the caller's full settings (sampling etc. — the LoadRequest
    // only carries ctx/threads/gpu_layers) are never dropped.
    let deferred_settings = match state.engine.upload_settings(settings.clone()) {
        Ok(()) => None,
        Err(crate::engine::ExecError::ModelNotLoaded) => Some(settings),
        Err(e) => return Err(LoadAttemptError::Backend(e)),
    };
    state
        .engine
        .load_model_with(load_req, &state.config.plugins)
        .map_err(LoadAttemptError::Backend)?;
    if let Some(settings) = deferred_settings {
        state
            .engine
            .upload_settings(settings)
            .map_err(LoadAttemptError::Backend)?;
    }
    let admitted = state.residency.admit(
        ResidentRuntime::new(
            RuntimeKind::Llm,
            runtime_name,
            estimated_mb,
            chrono::Utc::now().timestamp(),
        ),
        &governor,
    );
    if !admitted {
        state.engine.unload_model();
        return Err(LoadAttemptError::Denied {
            requested_mb: estimated_mb,
            message: "llm residency registration denied after load".into(),
        });
    }
    Ok(())
}

/// Keepwarm: persist quiesced chats. An in-flight turn has partial input or
/// output in KV that a later transcript cannot reconstruct.
fn save_all_chat_kv(state: &ControllerState) {
    use crate::kv::store;
    if !state.cache.environment() || state.chats.is_empty() {
        return;
    }
    let dir = store::kv_dir();
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    for (chat_id, chat) in state.chats.iter() {
        if chat.state.is_in_flight() {
            continue;
        }
        let path = store::path_for_chat(&dir, chat_id);
        match chat
            .session
            .save_cache(crate::kv::KvSaveSpec::ToPath(path.clone()))
        {
            Ok(snap) => tracing::info!(
                target: "gen2::kv::keepwarm",
                chat_id = %chat_id,
                tokens = snap.tokens_covered,
                path = %path.display(),
                "saved chat KV for keepwarm"
            ),
            Err(e) => tracing::warn!(
                target: "gen2::kv::keepwarm",
                chat_id = %chat_id,
                error = ?e,
                "failed to save chat KV"
            ),
        }
    }
    store::enforce_budget(&dir);
}

/// Release whatever the residency policy just evicted.
///
/// One place rather than two loops, so a helper added later cannot be
/// remembered in the pressure path and forgotten in the idle one.
fn unload_evicted_helper(state: &mut ControllerState, kind: RuntimeKind) {
    match kind {
        RuntimeKind::Embedder => state.utilities.unload_embedder(),
        RuntimeKind::Reranker => state.utilities.unload_reranker(),
        // The LLM is not the worker's, and Stt/Tts have no runtime yet.
        RuntimeKind::Llm | RuntimeKind::Stt | RuntimeKind::Tts => {}
    }
}

/// Keepwarm idle-unload: when enabled (`PIO_LLM_IDLE_UNLOAD_SECS`), a
/// quiesced LLM past the idle budget saves its chats' KV and unloads —
/// freeing the memory while the saved state makes the next request a
/// sub-second resume instead of a cold prefill.
/// Memory-pressure eviction and idle unloading. See [`MAINTENANCE_INTERVAL`]
/// for why this is not on the per-token path.
fn run_residency_maintenance(state: &mut ControllerState) {
    let active_foreground = if state.chats.is_empty() {
        None
    } else {
        Some(RuntimeKind::Llm)
    };
    let governor = state.config.memory_governor();
    #[cfg(feature = "backend-llamacpp")]
    {
        state.pressure_allows_spare =
            governor.pressure() == crate::memory::MemoryPressureLevel::Normal;
        if !state.pressure_allows_spare {
            state.release_spare();
        }
    }
    let evicted_for_pressure = state
        .residency
        .unload_for_pressure(&governor, active_foreground);
    for runtime in evicted_for_pressure {
        unload_evicted_helper(state, runtime.kind);
    }
    let evicted_idle = state
        .residency
        .evict_idle_helpers(chrono::Utc::now().timestamp(), &state.residency_policy);
    maybe_idle_unload_llm(state);
    for runtime in evicted_idle {
        unload_evicted_helper(state, runtime.kind);
    }
}

/// Keepwarm idle-unload: when enabled (`PIO_LLM_IDLE_UNLOAD_SECS`), a
/// quiesced LLM past the idle budget saves its chats' KV and unloads —
/// freeing the memory while the saved state makes the next request a
/// sub-second resume instead of a cold prefill.
pub(super) fn maybe_idle_unload_llm(state: &mut ControllerState) {
    if !state.cache.environment() || state.residency.llm.is_none() {
        return;
    }
    let Some(timeout) = std::env::var("PIO_LLM_IDLE_UNLOAD_SECS")
        .ok()
        .and_then(|v| v.parse::<i64>().ok())
        .filter(|t| *t > 0)
    else {
        return;
    };
    let now = chrono::Utc::now().timestamp();
    let any_active = state.chats.values().any(|c| c.state.is_in_flight());
    if any_active {
        state.last_llm_activity_unix = now;
        return;
    }
    if now - state.last_llm_activity_unix < timeout {
        return;
    }
    idle_unload_llm(state, now);
}

fn idle_unload_llm(state: &mut ControllerState, now: i64) {
    let model = state.model.clone();
    let Ok(_claim) = model.claim_unload() else {
        return;
    };
    state.release_spare();
    model.ready.store(false, Ordering::Release);
    tracing::info!(
        target: "gen2::kv::keepwarm",
        idle_secs = now - state.last_llm_activity_unix,
        "idle-unloading LLM (keepwarm)"
    );
    save_all_chat_kv(state);
    for (_, chat) in state.chats.drain() {
        terminate_runtime_owned(
            &state.engine,
            chat,
            RuntimeOutcome::Completed(CompletionReason::Evicted),
            state.metrics.as_ref(),
        );
    }
    state.engine.unload_model();
    if let Some(rt) = state.residency.unload(RuntimeKind::Llm) {
        state.idle_unloaded_llm = Some((rt.name, rt.estimated_resident_mb));
    }
    state.loaded_model_file_bytes = None;
}

/// Keepwarm wake: an idle-unloaded model reloads on demand when a chat
/// arrives. The backend retains its last LoadRequest across unload, and
/// the saved residency identity re-admits the same runtime.
fn maybe_wake_llm(state: &mut ControllerState) {
    if state.engine.is_model_loaded() {
        return;
    }
    let Some(_) = state.idle_unloaded_llm.as_ref() else {
        return;
    };
    match reload_with_admission(state) {
        Ok(()) => {
            state.model.ready.store(true, Ordering::Release);
            tracing::info!(
                target: "gen2::kv::keepwarm",
                "woke idle-unloaded LLM on demand"
            );
        }
        Err(e) => tracing::warn!(
            target: "gen2::kv::keepwarm",
            error = ?e,
            "failed to wake idle-unloaded LLM"
        ),
    }
}

/// Re-admit an unloaded model before allocating its weights. Keep the saved
/// identity on refusal so the caller can retry after memory becomes available.
fn reload_with_admission(state: &mut ControllerState) -> Result<(), LoadAttemptError> {
    state.release_spare();
    let governor = state.config.memory_governor();
    let pending = state.idle_unloaded_llm.clone();
    if let Some((_, mb)) = &pending
        && !state.residency.can_admit(RuntimeKind::Llm, *mb, &governor)
    {
        return Err(LoadAttemptError::Denied {
            requested_mb: *mb,
            message: "llm reload admission denied by residency policy".into(),
        });
    }
    state.request_caps = None;
    state.cache_model = pending
        .as_ref()
        .and_then(|(path, _)| state.cache.model_key(std::path::Path::new(path)));
    state
        .engine
        .reload_model()
        .map_err(LoadAttemptError::Backend)?;
    if let Some((name, mb)) = pending {
        let now = chrono::Utc::now().timestamp();
        if !state.residency.admit(
            ResidentRuntime::new(RuntimeKind::Llm, name.clone(), mb, now),
            &governor,
        ) {
            state.engine.unload_model();
            return Err(LoadAttemptError::Denied {
                requested_mb: mb,
                message: "llm reload residency registration denied".into(),
            });
        }
        state.loaded_model_file_bytes =
            ControllerState::model_file_bytes_of(std::path::Path::new(&name));
        state.idle_unloaded_llm = None;
        state.last_llm_activity_unix = now;
    }
    Ok(())
}

#[cfg(test)]
mod memory_admission_tests {
    use super::*;

    #[test]
    fn readiness_is_final_when_the_command_replies_before_the_next_controller_tick() {
        let script = crate::test_support::Script::new();
        let mut state =
            ControllerState::with_engine((script.into_engine_factory())(), Default::default());
        let (resp, rx) = std::sync::mpsc::channel();
        let _ = dispatch_cmd(
            ControllerCmd::LoadModel {
                model_path: "/scripted/model.gguf".into(),
                settings: Default::default(),
                api_key: None,
                api_model: None,
                api_format: None,
                mmproj_path: None,
                resp,
            },
            &mut state,
        );
        rx.try_recv().unwrap().unwrap();
        assert!(state.model.ready.load(Ordering::Acquire));
        let (resp, rx) = std::sync::mpsc::channel();
        let _ = dispatch_cmd(ControllerCmd::UnloadModel { resp }, &mut state);
        rx.try_recv().unwrap();
        assert!(!state.model.ready.load(Ordering::Acquire));
        let (resp, rx) = std::sync::mpsc::channel();
        let _ = dispatch_cmd(ControllerCmd::ReloadPlannedModel { resp }, &mut state);
        rx.try_recv().unwrap().unwrap();
        assert!(state.model.ready.load(Ordering::Acquire));
    }

    #[cfg(feature = "backend-llamacpp")]
    #[test]
    fn idle_unload_and_turn_pins_exclude_each_other_before_chat_dispatch() {
        let script = crate::test_support::Script::new();
        let mut state = ControllerState::with_engine(
            (script.clone().into_engine_factory())(),
            Default::default(),
        );
        let path = "/synthetic/idle.gguf";
        state
            .engine
            .load_model(build_load_request(path.into(), None, &Default::default()))
            .unwrap();
        state.residency.llm = Some(ResidentRuntime::new(RuntimeKind::Llm, path, 1, 0));
        let model = state.model.clone();
        model.ready.store(true, Ordering::Release);
        let now = state.last_llm_activity_unix + 1;

        model.pin().unwrap();
        idle_unload_llm(&mut state, now);
        assert!(script.is_loaded());
        assert!(model.ready.load(Ordering::Acquire));
        model.unpin();

        let eviction = model.claim_unload().unwrap();
        idle_unload_llm(&mut state, now);
        assert_eq!(script.count("unload_model"), 0);
        drop(eviction);

        let gate = crate::test_support::Gate::new();
        script.block_next_unload(gate.clone());
        std::thread::scope(|scope| {
            scope.spawn(|| {
                assert!(gate.wait_until_reached());
                let pin = model.pin();
                gate.open();
                assert!(matches!(pin, Err(crate::Error::Busy)));
            });
            idle_unload_llm(&mut state, now);
        });
        model.pin().unwrap();
        assert!(!script.is_loaded());
        assert!(!model.ready.load(Ordering::Acquire));
        maybe_wake_llm(&mut state);
        assert!(script.is_loaded());
        assert!(model.ready.load(Ordering::Acquire));
        model.unpin();
        drop(state);
        assert!(!model.ready.load(Ordering::Acquire));
    }

    #[test]
    fn planned_load_preserves_the_refused_charge_before_allocation() {
        let dir = tempfile::tempdir().unwrap();
        let path = crate::test_support::local_gguf::hybrid_header(dir.path());
        let script = crate::test_support::Script::new();
        let mut state = ControllerState::with_engine(
            (script.clone().into_engine_factory())(),
            crate::controller::ControllerConfig {
                resident_memory_budget_mb: Some(0),
                ..Default::default()
            },
        );
        let settings = crate::engine::Settings::default();
        let expected = crate::residency_policy::inspect_gguf_plan(
            &path,
            &settings,
            state.config.max_active_chats,
            0,
        )
        .unwrap()
        .unwrap()
        .total_mb;
        let (resp, rx) = std::sync::mpsc::channel();
        let _ = handle_model_command(
            &mut state,
            ControllerCmd::LoadPlannedModel {
                model_path: path,
                settings,
                resp,
            },
        );
        let err = rx.recv().unwrap().unwrap_err();
        assert!(
            matches!(err, crate::Error::ResourceLimit { requested_mb } if requested_mb == expected),
            "{err:?}"
        );
        assert_eq!(script.count("load_model"), 0);
        assert!(state.residency.llm.is_none());
    }

    #[test]
    fn refused_reload_does_not_allocate_and_keeps_identity_for_retry() {
        let script = crate::test_support::Script::new();
        let mut state = ControllerState::with_engine(
            (script.clone().into_engine_factory())(),
            crate::controller::ControllerConfig {
                resident_memory_budget_mb: Some(0),
                ..Default::default()
            },
        );
        let identity = ("/synthetic/saved.gguf".into(), 256);
        state.idle_unloaded_llm = Some(identity.clone());
        let (resp, rx) = std::sync::mpsc::channel();
        let _ = dispatch_cmd(ControllerCmd::ReloadModel { resp }, &mut state);
        assert_eq!(
            rx.recv().unwrap().unwrap_err(),
            "llm reload admission denied by residency policy"
        );
        let (resp, rx) = std::sync::mpsc::channel();
        let _ = dispatch_cmd(ControllerCmd::ReloadPlannedModel { resp }, &mut state);
        assert!(matches!(
            rx.recv().unwrap(),
            Err(crate::Error::ResourceLimit { requested_mb: 256 })
        ));
        assert_eq!(script.count("reload_model"), 0);
        assert_eq!(state.idle_unloaded_llm, Some(identity));
        assert!(state.residency.llm.is_none());
    }
}

// Receiving a load reply permits immediate planning on another thread.
// Publish the actual engine state before waking that reader, even on a
// refused replacement that leaves the previous model intact.
fn publish_readiness(state: &ControllerState) {
    state
        .model
        .ready
        .store(state.engine.is_model_loaded(), Ordering::Release);
}

fn finish_model_load(state: &mut ControllerState, loaded_file_bytes: Option<u64>) {
    for (_, chat) in state.chats.drain() {
        terminate_runtime_owned(
            &state.engine,
            chat,
            RuntimeOutcome::Completed(CompletionReason::ModelReloaded),
            state.metrics.as_ref(),
        );
    }
    state.engine.hooks().clear();
    state.caps = state.engine.backend_caps();
    #[cfg(feature = "llama-prompt-lookup")]
    {
        let llama = matches!(state.engine, crate::backend::Engine::LlamaCpp(_));
        #[cfg(test)]
        let llama = llama || matches!(state.engine, crate::backend::Engine::Fake(_));
        state.model.llama_backend.store(llama, Ordering::Release);
    }
    state.loaded_model_file_bytes = loaded_file_bytes;
}

fn load_planned_model(
    state: &mut ControllerState,
    model_path: std::path::PathBuf,
    mmproj_path: Option<std::path::PathBuf>,
    settings: crate::engine::Settings,
    resp: std::sync::mpsc::Sender<crate::Result<()>>,
) -> ControlFlow {
    state.request_caps = None;
    save_all_chat_kv(state);
    state.cache_model = state.cache.model_key(&model_path);
    let mut bytes = None;
    let result = attempt_load(
        state,
        model_path,
        mmproj_path,
        settings,
        None,
        None,
        None,
        true,
        &mut bytes,
    )
    .map_err(|err| err.into_planned(|error| format!("{error:?}")));
    if result.is_ok() {
        finish_model_load(state, bytes);
    }
    publish_readiness(state);
    let _ = resp.send(result);
    ControlFlow::Continue
}

fn handle_model_command(state: &mut ControllerState, cmd: ControllerCmd) -> ControlFlow {
    state.release_spare();
    match cmd {
        ControllerCmd::LoadPlannedModel {
            model_path,
            settings,
            resp,
        } => load_planned_model(state, model_path, None, settings, resp),
        ControllerCmd::LoadPlannedModelWithProjector {
            model_path,
            mmproj_path,
            settings,
            resp,
        } => load_planned_model(state, model_path, Some(mmproj_path), settings, resp),
        ControllerCmd::LoadModel {
            model_path,
            mmproj_path,
            settings,
            api_key,
            api_format,
            api_model,
            resp,
        } => {
            state.request_caps = None;
            // Capture the loaded LLM's whole-model byte size on success so the
            // remote fit gate can source a real footprint (Part A of VRAM-aware
            // routing). Computed from the same path the engine stats at load
            // (`metadata().len()` in `engine::validate_model_file`); replaced on
            // every successful reload, cleared on failure.
            let mut loaded_file_bytes: Option<u64> = None;
            // Keepwarm: the incoming load will unload the current model
            // (swap policy) — persist quiesced chats' KV first so their
            // conversations resume warm if this model comes back.
            save_all_chat_kv(state);
            state.cache_model = state.cache.model_key(&model_path);
            // Fallback ladder: retry a failed load with progressively safer
            // configs before surfacing an error. Rung 1 drops the mmproj (a
            // broken vision projector shouldn't brick text chat); rung 2 moves
            // weights to CPU (rescues VRAM/Metal buffer-alloc failures).
            // Fatal classes (corrupt file, unsupported arch, bad settings,
            // admission denials) never retry — see `load_error_is_fatal`.
            let rungs = load_fallback_rungs(&settings, mmproj_path.is_some());
            let mut rung_history: Vec<String> = Vec::new();
            let mut succeeded_as: Option<crate::engine::LoadOutcome> = None;
            let mut r: Result<(), String> = Err("load ladder never ran".into());
            for (rung_idx, rung) in rungs.iter().enumerate() {
                let attempt_settings = rung.apply(&settings);
                let attempt_mmproj = if rung.drop_mmproj {
                    None
                } else {
                    mmproj_path.clone()
                };
                let attempt = attempt_load(
                    state,
                    model_path.clone(),
                    attempt_mmproj,
                    attempt_settings,
                    api_key.clone(),
                    api_format.clone(),
                    api_model.clone(),
                    false,
                    &mut loaded_file_bytes,
                );
                match attempt {
                    Ok(()) => {
                        let mut outcome = crate::engine::LoadOutcome::default();
                        if rung.drop_mmproj {
                            outcome
                                .degraded
                                .push(crate::engine::Degraded::VisionProjector);
                        }
                        if rung.cpu_only {
                            outcome.degraded.push(crate::engine::Degraded::GpuOffload);
                        }
                        succeeded_as = Some(outcome);
                        if rung_idx > 0 {
                            tracing::warn!(
                                target: "gen2::load_ladder",
                                rung = rung.label,
                                history = ?rung_history,
                                "model load rescued by fallback rung"
                            );
                        }
                        r = Ok(());
                        break;
                    }
                    Err(failure) => {
                        let (message, fatal) = match failure {
                            LoadAttemptError::Backend(error) => {
                                (format!("{error:?}"), load_error_is_fatal(&error))
                            }
                            other => (other.legacy_message(), true),
                        };
                        rung_history.push(format!("{}: {}", rung.label, message));
                        tracing::warn!(
                            target: "gen2::load_ladder",
                            rung = rung.label,
                            fatal,
                            error = %message,
                            "model load attempt failed"
                        );
                        r = Err(if rung_history.len() > 1 || rung_idx + 1 == rungs.len() {
                            format!(
                                "model load failed after {} attempt(s): [{}]",
                                rung_history.len(),
                                rung_history.join(" | ")
                            )
                        } else {
                            message
                        });
                        if fatal {
                            break;
                        }
                    }
                }
            }
            if r.is_ok() {
                finish_model_load(state, loaded_file_bytes);
            }
            // Report what the load actually did. A ladder that rescues a
            // failing load is the right instinct, and `Ok(())` alone cannot
            // say whether the caller got the projector and the offload it
            // asked for.
            publish_readiness(state);
            let _ = resp.send(r.map(|()| succeeded_as.unwrap_or_default()));
            ControlFlow::Continue
        }
        ControllerCmd::ApplySettings { settings, resp } => {
            state.request_caps = None;
            let active = state
                .chats
                .values()
                .filter(|c| c.state.is_in_flight())
                .count();
            if active > 0 {
                tracing::info!(
                    active_chats = active,
                    "settings updated with active chats; changes take effect on next generation"
                );
            }
            let res = state
                .engine
                .upload_settings(settings)
                .map_err(|e| format!("{:?}", e));
            let _ = resp.send(res);
            ControlFlow::Continue
        }
        ControllerCmd::LoadReranker { model_path, resp } => {
            // Same shape as the embedder: admission, load, register — a helper
            // is a helper, and giving reranking its own memory policy would
            // mean two policies to keep in step.
            let estimated_mb = estimate_resident_mb_for_path(&model_path);
            let name = model_path.display().to_string();
            let governor = state.config.memory_governor();
            if !state
                .residency
                .can_admit(RuntimeKind::Reranker, estimated_mb, &governor)
            {
                let _ = resp.send(Err("reranker admission denied by residency policy".into()));
                return ControlFlow::Continue;
            }
            let res = state.utilities.load_reranker(model_path, estimated_mb);
            if res.is_ok() {
                let admitted = state.residency.admit(
                    ResidentRuntime::new(
                        RuntimeKind::Reranker,
                        name,
                        estimated_mb,
                        chrono::Utc::now().timestamp(),
                    ),
                    &governor,
                );
                if !admitted {
                    state.utilities.unload_reranker();
                    let _ = resp.send(Err(
                        "reranker residency registration denied after load".into()
                    ));
                    return ControlFlow::Continue;
                }
            }
            let _ = resp.send(res);
            ControlFlow::Continue
        }
        ControllerCmd::LoadEmbedder {
            model_path,
            kind,
            resp,
        } => {
            let estimated_mb = estimate_resident_mb_for_path(&model_path);
            let name = model_path.display().to_string();
            let governor = state.config.memory_governor();
            if !state
                .residency
                .can_admit(RuntimeKind::Embedder, estimated_mb, &governor)
            {
                let _ = resp.send(Err("embedder admission denied by residency policy".into()));
                return ControlFlow::Continue;
            }
            // The worker owns it, so the embedder no longer has to be
            // implemented by whichever backend holds the chat model.
            let res = state
                .utilities
                .load_embedder(EmbedLoadRequest { model_path, kind }, estimated_mb);
            if let Ok(width) = res {
                let admitted = state.residency.admit(
                    ResidentRuntime::new(
                        RuntimeKind::Embedder,
                        name,
                        estimated_mb,
                        chrono::Utc::now().timestamp(),
                    ),
                    &governor,
                );
                if !admitted {
                    state.utilities.unload_embedder();
                    let _ = resp.send(Err(
                        "embedder residency registration denied after load".into()
                    ));
                    return ControlFlow::Continue;
                }
                state.model.embedding_width.store(width, Ordering::Release);
            }
            let _ = resp.send(res.map(|_| ()));
            ControlFlow::Continue
        }
        _ => unreachable!("handle_model_command: non-model cmd"),
    }
}

#[cfg(feature = "backend-llamacpp")]
fn prepare_context(
    state: &mut ControllerState,
    generation: u64,
    warmup_tokens: Option<usize>,
) -> crate::Result<bool> {
    use crate::Error;

    let unsupported = || Error::Unsupported("one-shot context preparation".into());
    let Some(queue) = &state.reuse_queue else {
        return Err(unsupported());
    };
    let crate::backend::Engine::LlamaCpp(engine) = &state.engine else {
        return Err(unsupported());
    };
    if !engine.is_model_loaded() || !state.model.ready.load(Ordering::Acquire) {
        return Err(Error::ModelNotLoaded);
    }
    if !state.engine.supports_cooperative_prefill()
        || engine.settings().system.has_draft()
        || state
            .cache_model
            .and_then(|model| state.cache.prompts(model))
            .is_some()
    {
        return Err(unsupported());
    }
    if state.chats.len() >= state.max_active_chats()
        || state.chats.values().any(|chat| chat.state.is_in_flight())
    {
        return Err(Error::Busy);
    }

    let on_gpu = state.engine.gpu_offload().is_some_and(|gpu| gpu.on_gpu());
    if warmup_tokens.is_some() && !on_gpu {
        return Err(Error::Unsupported("GPU inference preparation".into()));
    }
    let device = queue.policy.gpu.as_ref().filter(|_| on_gpu);
    let settings = engine.settings_version();
    let mut allowed = || {
        state.pressure_allows_spare =
            state.config.memory_governor().pressure() == crate::memory::MemoryPressureLevel::Normal;
        state.pressure_allows_spare
            && queue.policy.signals.schedule().prewarm_allowed
            && state.cache.prewarm_generation() == generation
            && engine.settings_version() == settings
            && state.model.sole_pin()
            && !queue.has_jobs()
            && (warmup_tokens.is_none() || device.is_none_or(|gpu| gpu.stats().waiters == 0))
    };
    if !allowed() {
        if !state.pressure_allows_spare {
            state.release_spare();
        }
        return Err(Error::Busy);
    }
    if state.model.spare_generation() != Some(generation) {
        drop(state.spare_context.take(&state.model));
    } else if state.spare_context.prepared(warmup_tokens) {
        return Ok(false);
    }

    let _permit = device.map(|gpu| gpu.try_prepare_context()).transpose()?;
    let mut spare = match state.spare_context.take(&state.model) {
        Some((_, spare)) => spare,
        None => engine.prepare_context()?,
    };
    if let Some(tokens) = warmup_tokens {
        spare = spare.warmup(tokens, &mut allowed)?;
    }
    if !allowed() || !state.spare_context.retain(&state.model, generation, spare) {
        return Err(Error::Busy);
    }
    Ok(true)
}

fn handle_status_command(state: &mut ControllerState, cmd: ControllerCmd) -> ControlFlow {
    match cmd {
        ControllerCmd::IsModelLoaded { resp } => {
            let _ = resp.send(state.engine.is_model_loaded());
            ControlFlow::Continue
        }
        #[cfg(feature = "backend-llamacpp")]
        ControllerCmd::GetGrammarPreparation { resp } => {
            let _ = resp.send(state.engine.grammar_preparation());
            ControlFlow::Continue
        }
        #[cfg(feature = "llama-dflash2")]
        ControllerCmd::ReleaseIdleDraft { resp } => {
            let released = matches!(&state.engine, crate::backend::Engine::LlamaCpp(engine) if engine.release_idle_draft());
            let _ = resp.send(released);
            ControlFlow::Continue
        }
        ControllerCmd::GetRequestCapabilities { resp } => {
            let caps = state.engine.is_model_loaded().then(|| {
                *state
                    .request_caps
                    .get_or_insert_with(|| state.engine.request_capabilities())
            });
            let _ = resp.send(caps);
            ControlFlow::Continue
        }
        ControllerCmd::GetCapabilities { resp } => {
            let _ = resp.send(state.engine.capabilities());
            ControlFlow::Continue
        }
        ControllerCmd::UnloadModel { resp } => {
            state.release_spare();
            // Every live runtime holds the weights (llama.cpp's bundle is
            // released when its last session is), so unloading with chats
            // resident frees nothing. Retire them; a caller's next turn
            // rebuilds from the transcript it carries.
            let ids: Vec<String> = state.chats.keys().cloned().collect();
            for chat_id in ids {
                terminate_runtime(
                    &state.engine,
                    &mut state.chats,
                    &chat_id,
                    RuntimeOutcome::Completed(CompletionReason::Evicted),
                    state.metrics.as_ref(),
                );
            }
            state.engine.unload_model();
            // Keep the identity so a reload re-admits the same runtime.
            if let Some(rt) = state.residency.unload(RuntimeKind::Llm) {
                state.idle_unloaded_llm = Some((rt.name, rt.estimated_resident_mb));
            }
            state.loaded_model_file_bytes = None;
            publish_readiness(state);
            let _ = resp.send(());
            ControlFlow::Continue
        }
        ControllerCmd::ReloadModel { resp } => {
            let result = reload_with_admission(state).map_err(LoadAttemptError::legacy_message);
            publish_readiness(state);
            let _ = resp.send(result);
            ControlFlow::Continue
        }
        ControllerCmd::ReloadPlannedModel { resp } => {
            let result =
                reload_with_admission(state).map_err(|err| err.into_planned(ToString::to_string));
            publish_readiness(state);
            let _ = resp.send(result);
            ControlFlow::Continue
        }
        ControllerCmd::GetActiveBackendName { resp } => {
            let _ = resp.send(state.engine.active_backend_name());
            ControlFlow::Continue
        }
        ControllerCmd::IsEmbedderLoaded { resp } => {
            // The worker is the authority now: asking the generation backend
            // would report on a helper it no longer owns.
            let _ = resp.send(state.utilities.status().embedder.is_some());
            ControlFlow::Continue
        }
        ControllerCmd::GetUtilityStatus { resp } => {
            let _ = resp.send(state.utilities.status());
            ControlFlow::Continue
        }
        ControllerCmd::IsMmprojLoaded { resp } => {
            let supports_images = state.engine.does_model_support_images();
            let _ = resp.send(supports_images);
            ControlFlow::Continue
        }
        ControllerCmd::IsChatLoaded { chat_id, resp } => {
            let loaded = state.chats.contains_key(&chat_id);
            let _ = resp.send(loaded);
            ControlFlow::Continue
        }
        ControllerCmd::GetControllerMetrics { resp } => {
            let _ = resp.send(state.metrics.snapshot());
            ControlFlow::Continue
        }
        ControllerCmd::GetControllerRuntimeSnapshot { resp } => {
            let _ = resp.send(super::runtime_snapshot::build_runtime_snapshot(state));
            ControlFlow::Continue
        }
        ControllerCmd::GetControllerObservabilitySnapshot { resp } => {
            let _ = resp.send(super::observability_snapshot::build_observability_snapshot(
                state,
            ));
            ControlFlow::Continue
        }
        _ => unreachable!("handle_status_command: non-status cmd"),
    }
}

fn has_microphone(messages: &[Message]) -> bool {
    messages.iter().any(|message| {
        matches!(&message.body, MessageBody::Content { content: MessageContent::MultipleChunks(chunks) }
            if chunks.iter().any(|chunk| matches!(chunk, MessageChunk::Microphone)))
    })
}

/// A fresh turn acknowledges the full prompt. Continuations acknowledge
/// only the newly appended messages. Stop immediately on a disconnected
/// channel so teardown cannot count the same failed delivery twice.
fn acknowledge_prompt(
    metrics: &super::metrics::ControllerMetrics,
    chat: &mut ChatRuntime,
    dropped: usize,
    delivered: Option<usize>,
) -> bool {
    let send = |event| emit_must_deliver(metrics, &chat.tx, event);
    let result = if dropped > 0
        && matches!(
            send(ControllerEvent::ContextTruncated(dropped)),
            EmitResult::Disconnected
        ) {
        EmitResult::Disconnected
    } else if let Some(delivered) = delivered {
        send(ControllerEvent::Accepted { delivered })
    } else {
        return true;
    };
    match result {
        EmitResult::Sent => true,
        EmitResult::Full => !chat.state.is_capturing_microphone(),
        EmitResult::Disconnected => {
            chat.state = ChatRunState::Completed(CompletionReason::ReceiverDropped);
            false
        }
    }
}

fn attach_user_turn(
    chat: &mut ChatRuntime,
    spec: GenSpec,
    microphone: bool,
) -> Result<(), ExecError> {
    if microphone {
        ExecError::check_cancelled(&chat.cancel)?;
        if !chat.session.is_capturing_microphone() {
            return Err(ExecError::FeatureUnsupported(
                "incremental microphone input",
            ));
        }
        chat.last_gen_spec = spec;
        chat.state = ChatRunState::CapturingMicrophone;
    } else {
        #[cfg(not(feature = "llama-prompt-lookup"))]
        let pull_spec = spec.clone();
        #[cfg(feature = "llama-prompt-lookup")]
        let lookup = chat
            .slot
            .as_mut()
            .and_then(|slot| slot.lookup_at_decode(|| chat.session.0.kv_reuse()))
            .filter(|_| {
                use crate::planning::PromptLookupPolicy;
                PromptLookupPolicy::for_spec(&spec, spec.max_tokens, true)
                    == PromptLookupPolicy::TryLookup
            });
        #[cfg(feature = "llama-prompt-lookup")]
        let pull_spec = {
            let mut pull_spec = spec.clone();
            if lookup.is_some() {
                pull_spec.speculative =
                    Some(crate::backend::common::speculative::SpeculativeMode::Pld);
            }
            pull_spec
        };
        let mut puller = chat
            .session
            .pull_cancellable(pull_spec, chat.cancel.clone())?;
        if chat.one_shot() {
            puller.0.discard_after_turn();
        }
        #[cfg(feature = "llama-dflash2")]
        if let Some(per_token) = chat
            .slot
            .as_ref()
            .and_then(crate::planning::Slot::draft_baseline)
        {
            puller.0.set_draft_baseline(per_token);
        }
        #[cfg(feature = "llama-prompt-lookup")]
        if let Some(plan) = lookup {
            if !chat.one_shot() {
                puller.0.retain_prompt_lookup();
            }
            if let Some(width) = plan.width {
                puller.0.set_prompt_lookup_width(width);
            }
            if let Some(us) = plan.block_budget_us {
                puller.0.set_prompt_lookup_budget(us);
            }
        }
        attach_generating_puller(chat, puller, spec);
    }
    chat.last_used = Instant::now();
    Ok(())
}

fn handle_microphone_command<T>(
    state: &mut ControllerState,
    chat_id: &str,
    resp: std::sync::mpsc::Sender<Result<T, ExecError>>,
    work: impl FnOnce(&mut ChatRuntime) -> Result<T, ExecError>,
) {
    let timeout = state.generation_timeout();
    let Some(chat) = state
        .chats
        .get_mut(chat_id)
        .filter(|chat| chat.state.is_capturing_microphone())
    else {
        let _ = resp.send(Err(ExecError::InvalidArg(
            "no microphone capture is active",
        )));
        return;
    };
    if chat.last_used.elapsed() >= timeout {
        let _ = resp.send(Err(microphone_timeout()));
        terminate_runtime(
            &state.engine,
            &mut state.chats,
            chat_id,
            RuntimeOutcome::Failed(FailureReason::Timeout),
            state.metrics.as_ref(),
        );
        return;
    }

    let (result, failed) = match catch_unwind(AssertUnwindSafe(|| work(chat))) {
        Ok(result) => {
            let failed = result.is_err()
                && (!chat.session.is_capturing_microphone() || chat.session.is_poisoned());
            (result, failed)
        }
        Err(_) => (
            Err(ExecError::SessionPoisoned(
                "microphone prefill panicked".into(),
            )),
            true,
        ),
    };
    if result.is_ok() {
        chat.last_used = Instant::now();
    }
    let reply_dropped = resp.send(result).is_err();
    if failed || reply_dropped {
        let outcome = if failed {
            RuntimeOutcome::Failed(FailureReason::GenerationError)
        } else {
            RuntimeOutcome::Completed(CompletionReason::ReceiverDropped)
        };
        terminate_runtime(
            &state.engine,
            &mut state.chats,
            chat_id,
            outcome,
            state.metrics.as_ref(),
        );
    }
}

fn admit_slot(
    state: &mut ControllerState,
    clock: Option<&crate::planning::ControllerClock>,
    tx: &std::sync::mpsc::SyncSender<ControllerEvent>,
) -> bool {
    if state.chats.len() < state.max_active_chats() {
        return true;
    }
    if let Some((_k, victim)) = evict_lru(&mut state.chats) {
        terminate_runtime_owned(
            &state.engine,
            victim,
            RuntimeOutcome::Completed(CompletionReason::Evicted),
            state.metrics.as_ref(),
        );
        return true;
    }
    refuse_busy_start(state, clock, tx, "all session slots are occupied");
    false
}

pub(super) fn refuse_busy_start(
    state: &ControllerState,
    clock: Option<&crate::planning::ControllerClock>,
    tx: &std::sync::mpsc::SyncSender<ControllerEvent>,
    message: &str,
) {
    if let Some(clock) = clock {
        let _ = clock.refused_start.set(());
    }
    emit_must_deliver(
        state.metrics.as_ref(),
        tx,
        ControllerEvent::Error {
            code: "busy".into(),
            message: message.into(),
        },
    );
}

fn handle_chat_command(
    state: &mut ControllerState,
    cmd: ControllerCmd,
    cancel: Arc<AtomicBool>,
    receiver: Option<std::sync::Weak<std::sync::OnceLock<crate::kv::KvReuse>>>,
    workload: WorkloadKind,
    clock: Option<Arc<crate::planning::ControllerClock>>,
) -> ControlFlow {
    match cmd {
        ControllerCmd::StartChat {
            chat_id,
            messages,
            gen_spec,
            thinking,
            // The model id is a routing-only fence consumed upstream at the
            // remote dispatch seam; the controller serves with its loaded model.
            model_id: _,
            // Routing-only fit-gate size consumed at the remote seam.
            model_size_bytes: _,
            tools,
            tx,
        } => {
            let pull_spec = apply_generation_defaults(&state.engine, gen_spec);
            if let Some(chat) = state.chats.get(&chat_id) {
                if !chat.state.allows_user_pull_start() {
                    emit_must_deliver(
                        state.metrics.as_ref(),
                        &tx,
                        ControllerEvent::Error {
                            code: "generation_error".into(),
                            message: "chat already has an active turn".into(),
                        },
                    );
                    return ControlFlow::Continue;
                }

                // `StartChat` means "this is the conversation", not "add to
                // whatever you have". The caller only sends it when its own
                // state says the conversation must be built afresh — after an
                // edit, a clear, a model swap, or a tool-set change — and the
                // messages it carries are the authoritative transcript.
                //
                // Appending the last of them to a runtime that still holds the
                // old history, which is what this used to do, leaves the model
                // working from messages the caller deleted, and silently drops
                // the tools and thinking mode the new prefix was supposed to
                // carry. Retire the runtime and build it again below.
                if let Some(stale) = state.chats.remove(&chat_id) {
                    terminate_runtime_owned(
                        &state.engine,
                        stale,
                        RuntimeOutcome::Completed(CompletionReason::Evicted),
                        state.metrics.as_ref(),
                    );
                }
            }
            if !admit_slot(state, clock.as_deref(), &tx) {
                return ControlFlow::Continue;
            }
            let session_owner = clock.as_ref().and_then(|c| c.session_owner.get()).cloned();
            let output = super::OutputWindow::for_turn(clock.as_deref());
            let slot = clock.and_then(|c| c.acquire());
            // Keepwarm: wake an idle-unloaded model, then a saved KV blob
            // for this chat resumes without re-prefilling the whole
            // history. Lenient — any identity or transcript mismatch
            // falls back to the cold path inside the backend.
            maybe_wake_llm(state);
            let microphone = has_microphone(&messages);
            let cache =
                if !microphone && !pull_spec.require_full_context && state.cache.environment() {
                    let dir = crate::kv::store::kv_dir();
                    let cand = crate::kv::store::candidate_for_chat(&dir, &chat_id);
                    if cand.is_none() {
                        tracing::info!(
                            target: "gen2::kv::keepwarm",
                            chat_id = %chat_id,
                            "no KV candidate for chat — cold start"
                        );
                    }
                    cand.map(crate::kv::KvLoadSpec::Lenient)
                } else {
                    None
                };
            state.last_llm_activity_unix = chrono::Utc::now().timestamp();
            // How much of the caller's conversation this runtime will hold, so
            // the acknowledgement can correct a stale delivered-count rather
            // than leaving the next turn to send a suffix the backend lacks.
            let delivered_count = messages.len();
            let cooperative = state.engine.can_yield_prefill(&pull_spec, &messages);
            let model_key = state.cache_model.filter(|_| cooperative && tools.is_none());
            #[cfg(feature = "backend-llamacpp")]
            let prompts = model_key.and_then(|key| state.cache.prompts(key));
            #[cfg(feature = "backend-llamacpp")]
            let mut slot = slot;
            #[cfg(feature = "backend-llamacpp")]
            let spare = {
                let spare = state.spare_context.take(&state.model);
                if let Some(queue) = &state.reuse_queue
                    && let Some(slot) = slot.as_mut()
                    && slot.may_reuse_context()
                    && matches!(state.engine, crate::backend::Engine::LlamaCpp(_))
                    && pull_spec.temperature == Some(0.0)
                    && ((cooperative && pull_spec.grammar.is_none())
                        || (pull_spec.require_full_context
                            && matches!(
                                pull_spec.grammar,
                                Some(crate::backend::common::grammar::GrammarSpec::JsonSchema(_))
                            )
                            && state.engine.supports_cooperative_prefill()))
                    && tools.is_none()
                    && cache.is_none()
                    && prompts.is_none()
                    && slot.resume().is_none()
                    && queue.policy.signals.schedule().prewarm_allowed
                {
                    let prewarm_generation = state.cache.prewarm_generation();
                    slot.reusable_context = Some(crate::planning::ContextLease {
                        settings_version: state.engine.settings_version(),
                        prewarm_generation,
                    });
                    spare.and_then(|(generation, context)| {
                        (generation == prewarm_generation).then_some(context)
                    })
                } else {
                    None
                }
            };
            let resume = slot.as_ref().and_then(crate::planning::Slot::resume);
            let start = |_snapshot: Option<(&[u8], [u8; 32])>| {
                #[cfg(feature = "backend-llamacpp")]
                let restore = match _snapshot {
                    Some((bytes, key)) => Some(crate::kv::Restore::Exact(bytes, key)),
                    None => prompts.map(crate::kv::Restore::Prompt),
                };
                let result = state.engine.begin_cached_session(
                    SessionSpec {
                        strict_request: pull_spec.require_full_context.then(|| pull_spec.clone()),
                        messages,
                        thinking,
                        cache,
                        tools,
                        ..Default::default()
                    },
                    &cancel,
                    cooperative,
                    slot.as_ref().map_or(
                        crate::kv::ContextBudget::Fixed(pull_spec.max_tokens),
                        |slot| slot.context_budget(pull_spec.max_tokens),
                    ),
                    #[cfg(feature = "backend-llamacpp")]
                    restore,
                    #[cfg(feature = "backend-llamacpp")]
                    spare,
                );
                let stale = result.as_ref().is_ok_and(|session| {
                    matches!(
                        session.0.kv_reuse(),
                        crate::kv::KvReuse::Miss(crate::kv::KvMiss::Incompatible)
                    )
                });
                (result, stale)
            };
            let (session, disk_miss) = state.cache.restore(model_key, &chat_id, resume, start);
            match session {
                Err(e) => {
                    emit_must_deliver(state.metrics.as_ref(), &tx, super::backend_failure(e));
                }
                Ok(session) => {
                    // Every backend exposes initial_messages_dropped() via trait default 0 —
                    // no need to gate on backend-specific caps flag.
                    let dropped = session.initial_messages_dropped();
                    let sid = session.id();
                    state.engine.hooks().register_with_id(
                        sid,
                        Arc::new(Forwarder {
                            sid,
                            tx: tx.clone(),
                            metrics: state.metrics.clone(),
                        }),
                    );
                    let mut runtime = ChatRuntime {
                        session_owner,
                        receiver,
                        output,
                        slot,
                        session,
                        tx,
                        workload,
                        cancel,
                        last_used: Instant::now(),
                        last_gen_spec: pull_spec.clone(),
                        state: ChatRunState::Idle,
                        health: Default::default(),
                    };
                    if runtime.session.has_pending_prefill() {
                        runtime.queue_prefill(Some(delivered_count), dropped, disk_miss);
                        state.chats.insert(chat_id, runtime);
                        return ControlFlow::Continue;
                    }
                    match attach_user_turn(&mut runtime, pull_spec, microphone) {
                        Err(e) => {
                            deregister_and_end_session(&state.engine, sid);
                            drop(runtime.session);
                            emit_must_deliver(
                                state.metrics.as_ref(),
                                &runtime.tx,
                                super::backend_failure(e),
                            );
                        }
                        Ok(()) => {
                            state.cache.record(
                                runtime.session.0.kv_reuse(),
                                disk_miss,
                                runtime.receiver.as_ref(),
                            );
                            if !acknowledge_prompt(
                                &state.metrics,
                                &mut runtime,
                                dropped,
                                Some(delivered_count),
                            ) {
                                terminate_runtime_owned(
                                    &state.engine,
                                    runtime,
                                    RuntimeOutcome::Completed(CompletionReason::ReceiverDropped),
                                    state.metrics.as_ref(),
                                );
                                return ControlFlow::Continue;
                            }
                            let evicted = state.chats.insert(chat_id, runtime);
                            if let Some(evicted_chat) = evicted {
                                terminate_runtime_owned(
                                    &state.engine,
                                    evicted_chat,
                                    RuntimeOutcome::Completed(CompletionReason::Evicted),
                                    state.metrics.as_ref(),
                                );
                            }
                        }
                    }
                }
            }
            ControlFlow::Continue
        }
        ControllerCmd::ContinueChat {
            chat_id,
            new_messages,
            transcript,
            gen_spec,
            thinking,
            tools,
            // Routing hints for a remote dispatch. The local loop already
            // knows which model it has, but they are carried through when a
            // missing runtime forces a rebuild below.
            model_id,
            model_size_bytes,
            tx,
        } => {
            if gen_spec.require_full_context {
                emit_must_deliver(
                    state.metrics.as_ref(),
                    &tx,
                    ControllerEvent::Error {
                        code: "unsupported".into(),
                        message: "Full context requests require a fresh complete transcript."
                            .into(),
                    },
                );
                return ControlFlow::Continue;
            }
            state.release_spare();
            let microphone = has_microphone(&new_messages);
            if let Some(chat) = state.chats.get_mut(&chat_id) {
                if !chat.state.allows_user_pull_start() || (microphone && chat.state.is_paused()) {
                    emit_must_deliver(
                        state.metrics.as_ref(),
                        &tx,
                        ControllerEvent::Error {
                            code: "generation_error".into(),
                            message: "chat cannot start a new turn in its current state".into(),
                        },
                    );
                    return ControlFlow::Continue;
                }
                chat.session_owner = clock.as_ref().and_then(|c| c.session_owner.get()).cloned();
                chat.output = super::OutputWindow::for_turn(clock.as_deref());
                let slot = clock.and_then(|c| c.acquire());
                chat.workload = workload;
                chat.cancel = cancel;
                chat.receiver = receiver;
                chat.tx = tx.clone();
                // The stats forwarder was registered with the first turn's
                // channel; point it at this turn's, or every continuation's
                // `FinalStats` lands on a receiver that is gone.
                let sid = chat.session.id();
                state.engine.hooks().deregister(sid);
                state.engine.hooks().register_with_id(
                    sid,
                    Arc::new(Forwarder {
                        sid,
                        tx: tx.clone(),
                        metrics: state.metrics.clone(),
                    }),
                );
                let appended = new_messages.len();
                let spec = apply_generation_defaults(&state.engine, gen_spec);
                let cooperative = state.engine.can_yield_prefill(&spec, &new_messages);
                let prepared = chat
                    .session
                    .begin_append(new_messages, &chat.cancel, cooperative, spec.max_tokens)
                    .and_then(|dropped| {
                        chat.slot = slot;
                        #[cfg(feature = "backend-llamacpp")]
                        if dropped == 0
                            && let Some(slot) = &chat.slot
                        {
                            slot.observe_append(|| chat.session.0.retained_prefill_window());
                        }
                        if chat.session.has_pending_prefill() {
                            chat.last_gen_spec = spec;
                            chat.queue_prefill(Some(appended), dropped, None);
                            return Ok(None);
                        }
                        attach_user_turn(chat, spec, microphone).map(|()| Some(dropped))
                    });
                if prepared.is_err() {
                    chat.slot = None;
                }
                match prepared {
                    Ok(None) => {}
                    Ok(Some(dropped)) => {
                        state
                            .cache
                            .record(chat.session.0.kv_reuse(), None, chat.receiver.as_ref());
                        if !acknowledge_prompt(&state.metrics, chat, dropped, Some(appended)) {
                            terminate_runtime(
                                &state.engine,
                                &mut state.chats,
                                &chat_id,
                                RuntimeOutcome::Completed(CompletionReason::ReceiverDropped),
                                state.metrics.as_ref(),
                            );
                        }
                    }
                    Err(ExecError::Cancelled) => {
                        terminate_runtime(
                            &state.engine,
                            &mut state.chats,
                            &chat_id,
                            RuntimeOutcome::Completed(CompletionReason::StoppedByUser),
                            state.metrics.as_ref(),
                        );
                    }
                    Err(e) => {
                        emit_must_deliver(state.metrics.as_ref(), &tx, super::backend_failure(e));
                        if microphone {
                            terminate_runtime(
                                &state.engine,
                                &mut state.chats,
                                &chat_id,
                                RuntimeOutcome::Failed(FailureReason::StartSessionFailed),
                                state.metrics.as_ref(),
                            );
                        }
                    }
                }
            } else {
                // The runtime is gone — evicted for capacity, unloaded when
                // idle, or lost to a reload. None of that is the caller's
                // doing, and a conversation it still holds must not stop
                // working because of it. Rebuild from the transcript it sent
                // and carry on; the cost is one prefill.
                let mut full = transcript;
                full.extend(new_messages);
                tracing::debug!(
                    chat_id = %chat_id,
                    messages = full.len(),
                    "continue found no runtime — rebuilding from the caller's transcript"
                );
                // With the conversation's own reasoning policy and tools:
                // both are pinned when a runtime starts, so a rebuild that
                // defaulted them would answer without the tools it was
                // offered, or think when it was told not to.
                return handle_chat_command(
                    state,
                    ControllerCmd::StartChat {
                        chat_id,
                        messages: full,
                        gen_spec,
                        thinking,
                        model_id,
                        model_size_bytes,
                        tools,
                        tx,
                    },
                    cancel,
                    receiver,
                    workload,
                    clock,
                );
            }
            ControlFlow::Continue
        }
        ControllerCmd::PushMicrophone {
            chat_id,
            samples,
            resp,
        } => {
            handle_microphone_command(state, &chat_id, resp, |chat| {
                chat.session.push_microphone(&samples)
            });
            ControlFlow::Continue
        }
        ControllerCmd::CommitMicrophone { chat_id, resp } => {
            handle_microphone_command(state, &chat_id, resp, |chat| {
                let samples = chat.session.commit_microphone()?;
                let spec = chat.last_gen_spec.clone();
                let puller = chat
                    .session
                    .pull_cancellable(spec.clone(), chat.cancel.clone())?;
                attach_generating_puller(chat, puller, spec);
                Ok(samples)
            });
            ControlFlow::Continue
        }
        ControllerCmd::StopChat { chat_id } => {
            terminate_runtime(
                &state.engine,
                &mut state.chats,
                &chat_id,
                RuntimeOutcome::Completed(CompletionReason::StoppedByUser),
                state.metrics.as_ref(),
            );
            ControlFlow::Continue
        }
        ControllerCmd::PauseChat { chat_id } => {
            if let Some(chat) = state.chats.get_mut(&chat_id) {
                // These low-level commands have no reply channel. Refuse the
                // unsupported operation without changing a live strict stream.
                if matches!(chat.state, ChatRunState::Preparing { .. })
                    || chat.state.is_capturing_microphone()
                    || chat.last_gen_spec.require_full_context
                    || chat.last_gen_spec.output_mode != crate::generation::OutputMode::Text
                {
                    tracing::warn!("pause/resume unsupported for this request; use cancellation");
                    return ControlFlow::Continue;
                }
                chat.session.pause();
                chat.state = match std::mem::replace(&mut chat.state, ChatRunState::Idle) {
                    ChatRunState::Generating {
                        puller,
                        last_gen_spec,
                        ..
                    } => {
                        drop(puller);
                        chat.last_gen_spec = last_gen_spec.clone();
                        ChatRunState::Paused { last_gen_spec }
                    }
                    other => other,
                };
            }
            ControlFlow::Continue
        }
        ControllerCmd::ResumeChat { chat_id } => {
            if let Some(chat) = state.chats.get_mut(&chat_id) {
                // These low-level commands have no reply channel. Refuse the
                // unsupported operation without changing a live strict stream.
                if matches!(chat.state, ChatRunState::Preparing { .. })
                    || chat.state.is_capturing_microphone()
                    || chat.last_gen_spec.require_full_context
                    || chat.last_gen_spec.output_mode != crate::generation::OutputMode::Text
                {
                    tracing::warn!("pause/resume unsupported for this request; use cancellation");
                    return ControlFlow::Continue;
                }
                chat.session.resume();
                if !chat.state.is_generating() {
                    let spec = match &chat.state {
                        ChatRunState::Paused { last_gen_spec } => last_gen_spec.clone(),
                        _ => chat.last_gen_spec.clone(),
                    };
                    match chat
                        .session
                        .pull_cancellable(spec.clone(), chat.cancel.clone())
                    {
                        Ok(puller) => {
                            attach_generating_puller(chat, puller, spec);
                        }
                        Err(e) => {
                            emit_must_deliver(
                                state.metrics.as_ref(),
                                &chat.tx,
                                super::backend_failure(e),
                            );
                        }
                    }
                }
            }
            ControlFlow::Continue
        }
        _ => unreachable!("handle_chat_command: non-chat cmd"),
    }
}

fn handle_system_command(state: &mut ControllerState, cmd: ControllerCmd) -> ControlFlow {
    state.release_spare();
    match cmd {
        ControllerCmd::SystemInfer {
            task,
            chat_id,
            messages,
            gen_spec,
            thinking,
            // Routing hints for a remote dispatch; the local loop already
            // knows which model it has (see StartChat).
            model_id: _,
            model_size_bytes: _,
            required_node: _,
            tx,
        } => {
            if !admit_slot(state, None, &tx) {
                return ControlFlow::Continue;
            }
            let label = task.label().to_string();
            start_ephemeral(
                &mut state.engine,
                &mut state.chats,
                chat_id,
                task,
                &label,
                messages,
                gen_spec,
                thinking,
                state.metrics.clone(),
                tx,
            );
            ControlFlow::Continue
        }
        _ => unreachable!("handle_system_command: non-system cmd"),
    }
}

fn handle_utility_command(
    state: &mut ControllerState,
    cmd: ControllerCmd,
    pending: Option<super::QueueReservation>,
) -> ControlFlow {
    match cmd {
        ControllerCmd::GenerateEmbeddings { inputs, resp } => {
            // Handed to the utility worker, which answers `resp` itself. This
            // thread does not wait: embedding a long batch here would stop
            // chat token scheduling for the whole call, and the helpers still
            // to come — transcription, OCR — take seconds rather than
            // milliseconds.
            match state
                .utilities
                .embed_forwarding(inputs, resp.clone(), pending)
            {
                Ok(()) => {
                    // Touched on acceptance rather than completion. The reply
                    // never comes back through here, so this is the last
                    // moment the controller knows the helper was used — and a
                    // request in flight is exactly when eviction would hurt.
                    state
                        .residency
                        .touch(RuntimeKind::Embedder, chrono::Utc::now().timestamp());
                }
                Err(e) => {
                    let _ = resp.send(Err(e));
                }
            }
            ControlFlow::Continue
        }
        ControllerCmd::Rerank {
            query,
            documents,
            resp,
        } => {
            match state
                .utilities
                .rerank_forwarding(query, documents, resp.clone(), pending)
            {
                Ok(()) => {
                    state
                        .residency
                        .touch(RuntimeKind::Reranker, chrono::Utc::now().timestamp());
                }
                Err(e) => {
                    let _ = resp.send(Err(e));
                }
            }
            ControlFlow::Continue
        }
        ControllerCmd::WarmModel { model_dir } => {
            state.release_spare();
            state.engine.warm_model(model_dir);
            ControlFlow::Continue
        }
        ControllerCmd::Shutdown => ControlFlow::Break,
        _ => unreachable!("handle_utility_command: non-utility cmd"),
    }
}

pub(super) fn dispatch_cmd(cmd: ControllerCmd, state: &mut ControllerState) -> ControlFlow {
    dispatch_immediate(cmd, state, None)
}

pub(super) fn dispatch_immediate(
    cmd: ControllerCmd,
    state: &mut ControllerState,
    pending_utility: Option<super::QueueReservation>,
) -> ControlFlow {
    match cmd {
        ControllerCmd::LoadPlannedModel { .. }
        | ControllerCmd::LoadPlannedModelWithProjector { .. }
        | ControllerCmd::LoadModel { .. }
        | ControllerCmd::ApplySettings { .. }
        | ControllerCmd::LoadEmbedder { .. }
        | ControllerCmd::LoadReranker { .. } => handle_model_command(state, cmd),
        #[cfg(feature = "backend-llamacpp")]
        ControllerCmd::PrepareContext {
            generation,
            warmup_tokens,
            resp,
        } => {
            let _ = resp.send(prepare_context(state, generation, warmup_tokens));
            ControlFlow::Continue
        }
        #[cfg(feature = "backend-llamacpp")]
        ControllerCmd::GetGrammarPreparation { .. } => handle_status_command(state, cmd),
        #[cfg(feature = "llama-dflash2")]
        ControllerCmd::ReleaseIdleDraft { .. } => handle_status_command(state, cmd),
        ControllerCmd::IsModelLoaded { .. }
        | ControllerCmd::GetRequestCapabilities { .. }
        | ControllerCmd::GetCapabilities { .. }
        | ControllerCmd::UnloadModel { .. }
        | ControllerCmd::ReloadModel { .. }
        | ControllerCmd::ReloadPlannedModel { .. }
        | ControllerCmd::GetActiveBackendName { .. }
        | ControllerCmd::IsEmbedderLoaded { .. }
        | ControllerCmd::GetUtilityStatus { .. }
        | ControllerCmd::IsMmprojLoaded { .. }
        | ControllerCmd::IsChatLoaded { .. }
        | ControllerCmd::GetControllerMetrics { .. }
        | ControllerCmd::GetControllerRuntimeSnapshot { .. }
        | ControllerCmd::GetControllerObservabilitySnapshot { .. } => {
            handle_status_command(state, cmd)
        }
        ControllerCmd::CheckpointChat {
            chat_id,
            cancel,
            reply,
            generation,
            done,
        } => {
            if let Some(chat) = state.chats.get(&chat_id)
                && Arc::ptr_eq(&cancel, &chat.cancel)
                && !cancel.load(Ordering::Acquire)
                && matches!(chat.state, ChatRunState::Completed(CompletionReason::Eos))
                && let Some(model) = state.cache_model
                && let Some(size) = chat.session.0.snapshot_size()
            {
                state.cache.save(model, &chat_id, generation, size, |key| {
                    chat.session
                        .0
                        .checkpoint(&reply, key)
                        .ok()
                        .map(|snapshot| snapshot.bytes)
                });
            }
            let _ = done.send(());
            ControlFlow::Continue
        }
        ControllerCmd::RunTurn {
            priority,
            start_before,
            clock,
            receiver,
            chat_id,
            messages,
            transcript,
            gen_spec,
            thinking,
            tools,
            tx,
            cancel,
        } => {
            if cancel.load(Ordering::Acquire) || receiver.strong_count() == 0 {
                emit_must_deliver(state.metrics.as_ref(), &tx, ControllerEvent::Stopped);
                return ControlFlow::Continue;
            }
            if start_before.is_some_and(|deadline| std::time::Instant::now() >= deadline) {
                if let Some(clock) = clock {
                    let _ = clock.refused_start.set(());
                }
                emit_must_deliver(
                    state.metrics.as_ref(),
                    &tx,
                    ControllerEvent::Error {
                        code: "deadline_exceeded".into(),
                        message: "request missed its start deadline".into(),
                    },
                );
                return ControlFlow::Continue;
            }
            let cmd = match transcript {
                None => ControllerCmd::StartChat {
                    chat_id,
                    messages,
                    gen_spec,
                    thinking,
                    tools,
                    tx,
                    model_id: None,
                    model_size_bytes: None,
                },
                Some(transcript) => ControllerCmd::ContinueChat {
                    chat_id,
                    new_messages: messages,
                    transcript,
                    gen_spec,
                    thinking,
                    tools,
                    tx,
                    model_id: None,
                    model_size_bytes: None,
                },
            };
            let _native = clock
                .as_ref()
                .and_then(|c| c.native.get())
                .map(crate::planning::NativeRecorder::enter);
            handle_chat_command(state, cmd, cancel, Some(receiver), priority.into(), clock)
        }
        ControllerCmd::StopTurn { chat_id, cancel } => {
            if state
                .chats
                .get(&chat_id)
                .is_some_and(|chat| !chat.state.is_terminal() && Arc::ptr_eq(&chat.cancel, &cancel))
            {
                terminate_runtime(
                    &state.engine,
                    &mut state.chats,
                    &chat_id,
                    RuntimeOutcome::Completed(CompletionReason::StoppedByUser),
                    state.metrics.as_ref(),
                );
            }
            ControlFlow::Continue
        }
        ControllerCmd::StartChat { .. }
        | ControllerCmd::ContinueChat { .. }
        | ControllerCmd::PushMicrophone { .. }
        | ControllerCmd::CommitMicrophone { .. }
        | ControllerCmd::StopChat { .. }
        | ControllerCmd::PauseChat { .. }
        | ControllerCmd::ResumeChat { .. } => handle_chat_command(
            state,
            cmd,
            Arc::default(),
            None,
            WorkloadKind::PrimaryChat,
            None,
        ),
        ControllerCmd::SystemInfer { .. } => handle_system_command(state, cmd),
        ControllerCmd::GenerateEmbeddings { .. }
        | ControllerCmd::Rerank { .. }
        | ControllerCmd::WarmModel { .. }
        | ControllerCmd::Shutdown => handle_utility_command(state, cmd, pending_utility),
    }
}

pub(super) fn expire_generation(
    id: &str,
    chat: &mut ChatRuntime,
    timeout: Duration,
    metrics: &super::metrics::ControllerMetrics,
) -> bool {
    let Some(started) = chat.state.generation_started_at() else {
        return false;
    };
    let elapsed = started.elapsed();
    if elapsed <= timeout {
        return false;
    }
    tracing::warn!(chat_id = %id, elapsed_secs = elapsed.as_secs(), "generation timed out");
    emit_must_deliver(
        metrics,
        &chat.tx,
        ControllerEvent::Error {
            code: "timeout".into(),
            message: format!("generation timed out after {}s", timeout.as_secs()),
        },
    );
    metrics.generation_timeouts.fetch_add(1, Ordering::Relaxed);
    chat.state = ChatRunState::Failed(FailureReason::Timeout);
    if !chat.one_shot() {
        chat.slot = None;
    }
    true
}

/// How often residency maintenance runs.
///
/// It probes memory pressure and evicts idle runtimes — decisions measured in
/// seconds. The tick it used to live in pulls one token per call, so it ran at
/// token frequency, and a `getrusage`, two eviction scans and a clock read on
/// every token cost roughly a sixth of decode throughput. Frequent enough that
/// pressure is still noticed promptly, rare enough to be free.
pub(super) const MAINTENANCE_INTERVAL: Duration = Duration::from_millis(250);

fn pull_event(
    puller: &mut crate::generation::TokenPuller,
    stats: Option<&mut crate::planning::DecodeStats>,
) -> std::thread::Result<Option<Result<TokenEvent, ExecError>>> {
    let Some(stats) = stats else {
        return catch_unwind(AssertUnwindSafe(|| puller.next()));
    };
    let start = Instant::now();
    let event = catch_unwind(AssertUnwindSafe(|| {
        puller
            .0
            .next_measured(&mut stats.draft, &mut stats.first_sample)
    }));
    stats.observe(start.elapsed().as_micros().try_into().unwrap_or(u64::MAX));
    event
}

pub(super) fn tick_active_chats(
    state: &mut ControllerState,
    tick_busy: Duration,
    plan: crate::planning::SchedulePlan,
    queue: &super::queue::Queue,
) -> Option<Instant> {
    let mut foreground_completion = None;
    let generation_timeout = state.generation_timeout();
    let due = state
        .last_maintenance
        .is_none_or(|at| at.elapsed() >= MAINTENANCE_INTERVAL);
    if due {
        state.last_maintenance = Some(Instant::now());
        let expired: Vec<_> = state
            .chats
            .iter()
            .filter(|(_, chat)| {
                chat.state.is_capturing_microphone()
                    && chat.last_used.elapsed() >= generation_timeout
            })
            .map(|(id, _)| id.clone())
            .collect();
        for id in expired {
            terminate_runtime(
                &state.engine,
                &mut state.chats,
                &id,
                RuntimeOutcome::Failed(FailureReason::Timeout),
                state.metrics.as_ref(),
            );
        }
        run_residency_maintenance(state);
    }

    let metrics = state.metrics.clone();
    let metrics_ref = metrics.as_ref();
    let selected = scheduler::tick_order(
        &scheduler::views(&state.chats),
        Instant::now(),
        state.last_background_start,
    )
    .into_iter()
    .find(|id| state.chats[id].can_tick(&plan));
    super::record_yields(
        state,
        &plan,
        super::SchedulingStep::Tick(selected.as_deref()),
    );
    let primary_ready = selected
        .as_ref()
        .is_some_and(|id| !matches!(state.chats[id].workload, WorkloadKind::PrimaryChat))
        && state
            .chats
            .values()
            .any(|chat| matches!(chat.workload, WorkloadKind::PrimaryChat) && chat.can_tick(&plan));
    let quiet = selected.as_ref().is_some_and(|id| {
        let chat = &state.chats[id];
        matches!(chat.state, ChatRunState::Preparing { .. })
            && matches!(chat.workload, WorkloadKind::PrimaryChat)
            && chat
                .slot
                .as_ref()
                .is_some_and(|s| s.prefill_policy() != Default::default())
            && !state
                .chats
                .iter()
                .any(|(other, c)| other != id && c.should_tick())
            && !queue.contended()
    });
    #[cfg(feature = "llama-prompt-lookup")]
    let lookup_allowed = selected.as_ref().and_then(|id| {
        let chat = &state.chats[id];
        let slot = chat.slot.as_ref()?;
        let dispatch = slot.lookup_plan()?;
        chat.state.is_generating().then(|| {
            plan.prewarm_allowed
                && (dispatch.lookup_selection.is_none()
                    || (dispatch.host == plan.host
                        && slot.priority() != Some(crate::Priority::Background)))
                && !state
                    .chats
                    .iter()
                    .any(|(other, c)| other != id && c.state.is_in_flight())
                && !queue.contended()
        })
    });
    let keys = selected.into_iter();
    let mut to_remove: Vec<String> = Vec::new();

    for id in keys {
        if let Some(chat) = state.chats.get_mut(&id) {
            if !chat.should_tick() {
                continue;
            }
            let _native = chat
                .slot
                .as_ref()
                .and_then(crate::planning::Slot::native_scope);
            chat.last_used = Instant::now();
            if chat.cancel.load(Ordering::Acquire) {
                to_remove.push(id);
                continue;
            }
            let background = !matches!(chat.workload, WorkloadKind::PrimaryChat);
            if background {
                state.last_background_start = primary_ready.then_some(chat.last_used);
                state.spent_deferral = plan.final_background_window();
            }
            if let ChatRunState::Preparing {
                windows,
                delivered,
                dropped,
                disk_miss,
                ..
            } = chat.state
            {
                let step = catch_unwind(AssertUnwindSafe(|| {
                    let plan = chat.slot.as_ref().map_or(plan, |slot| {
                        let mut plan = plan;
                        if quiet
                            && !matches!(
                                slot.prefill_policy(),
                                crate::planning::PrefillRequest::Fixed(policy)
                                    if !policy.requires_metal()
                            )
                        {
                            plan.cpu_prefill =
                                state.engine.gpu_offload().is_some_and(|o| !o.on_gpu());
                        }
                        slot.prefill_schedule(plan, quiet, || {
                            chat.session.0.measured_prefill_window()
                        })
                    });
                    let plan = if background { windows.plan(plan) } else { plan };
                    let windowed = background && plan.final_background_window().is_some();
                    let start = (windowed
                        || chat.slot.as_ref().is_some_and(|slot| {
                            slot.observed() || plan.prefill_trial || plan.prefill_review.is_some()
                        }))
                    .then(Instant::now);
                    let (progress, overlap) = queue.policy.signals.measure_overlap(
                        background
                            && chat
                                .slot
                                .as_ref()
                                .is_some_and(crate::planning::Slot::observed),
                        || chat.session.prefill_scheduled(&chat.cancel, plan),
                    );
                    let count = progress.as_ref().ok().and_then(|(_, n)| *n);
                    if let ChatRunState::Preparing { windows, .. } = &mut chat.state {
                        if !windowed {
                            *windows = Default::default();
                        } else if let (Some(start), Some(tokens)) = (start, count) {
                            let elapsed_us =
                                start.elapsed().as_micros().try_into().unwrap_or(u64::MAX);
                            windows.observe(&plan, tokens, elapsed_us);
                        }
                    }
                    if let (Some(start), Some(slot)) = (start, &mut chat.slot) {
                        slot.step(start, plan, count, overlap);
                    }
                    let pending = progress?.0.is_pending();
                    #[cfg(feature = "backend-llamacpp")]
                    if chat.prompt().is_some() {
                        return Ok(!pending);
                    }
                    if pending {
                        return Ok(false);
                    }
                    let spec = chat.last_gen_spec.clone();
                    attach_user_turn(chat, spec, false)?;
                    Ok(true)
                }))
                .unwrap_or_else(|_| {
                    Err(ExecError::SessionPoisoned(
                        "prompt preparation panicked".into(),
                    ))
                });
                #[cfg(feature = "backend-llamacpp")]
                if let Some(request) = chat.prompt() {
                    if request.resident_policy.is_some() && matches!(step, Ok(true)) {
                        request.publish_resident();
                    }
                    if super::prompt::finished(request, matches!(step, Ok(false)))
                        && (step.is_err() || !chat.restore_resident())
                    {
                        to_remove.push(id);
                    }
                    continue;
                }
                match step {
                    Ok(false) => chat.last_used = Instant::now(),
                    Ok(true) => {
                        if delivered.is_some() {
                            state.cache.record(
                                chat.session.0.kv_reuse(),
                                disk_miss,
                                chat.receiver.as_ref(),
                            );
                        }
                        if !acknowledge_prompt(metrics_ref, chat, dropped, delivered) {
                            to_remove.push(id);
                        }
                    }
                    Err(error) => {
                        let failed = state.chats.remove(&id).unwrap();
                        super::lifecycle::finalize_runtime_session(
                            &state.engine,
                            failed,
                            metrics_ref,
                            Some(super::backend_failure(error)),
                        );
                    }
                }
                continue;
            }
            if expire_generation(&id, chat, generation_timeout, metrics_ref) {
                if scheduler::should_cleanup(&chat.schedule_view()) {
                    to_remove.push(id.clone());
                }
                continue;
            }
            if let ChatRunState::Generating { pending_speech, .. } = &mut chat.state
                && let Some(chunk) = pending_speech.take()
            {
                match chat.tx.try_send(ControllerEvent::Speech(chunk)) {
                    Ok(()) => chat.last_used = Instant::now(),
                    Err(std::sync::mpsc::TrySendError::Full(ControllerEvent::Speech(chunk))) => {
                        *pending_speech = Some(chunk);
                        continue;
                    }
                    Err(std::sync::mpsc::TrySendError::Disconnected(_)) => {
                        metrics_ref
                            .receiver_disconnects
                            .fetch_add(1, Ordering::Relaxed);
                        chat.state = ChatRunState::Completed(CompletionReason::ReceiverDropped);
                        if scheduler::should_cleanup(&chat.schedule_view()) {
                            to_remove.push(id.clone());
                        } else {
                            chat.slot = None;
                        }
                        continue;
                    }
                    Err(std::sync::mpsc::TrySendError::Full(_)) => unreachable!(),
                }
            }

            let step = {
                let puller = match &mut chat.state {
                    ChatRunState::Generating { puller, .. } => puller,
                    _ => continue,
                };
                #[cfg(feature = "llama-prompt-lookup")]
                if let Some(allowed) = lookup_allowed {
                    puller.0.set_prompt_lookup_allowed(allowed);
                }
                let mut stats = chat.slot.as_mut().and_then(crate::planning::Slot::decode);
                let (event, overlap) = queue
                    .policy
                    .signals
                    .measure_overlap(background && stats.is_some(), || {
                        pull_event(puller, stats.as_deref_mut())
                    });
                if let Some(stats) = stats {
                    stats.deferral_overlap_us = stats.deferral_overlap_us.saturating_add(overlap);
                }
                event
            };
            if chat.cancel.load(Ordering::Acquire) {
                to_remove.push(id);
                continue;
            }
            let mut receiver_dead = false;
            let mut emit = |event: ControllerEvent| {
                if event.is_data()
                    && let Some(output) = &chat.output
                {
                    output.reserve();
                }
                let r = match event {
                    ControllerEvent::Token(t) => {
                        emit_best_effort(metrics_ref, &chat.tx, ControllerEvent::Token(t))
                    }
                    ControllerEvent::MediaBoundary(b) => {
                        emit_best_effort(metrics_ref, &chat.tx, ControllerEvent::MediaBoundary(b))
                    }
                    other => emit_must_deliver(metrics_ref, &chat.tx, other),
                };
                if let EmitResult::Disconnected = r {
                    receiver_dead = true;
                }
                r
            };

            match step {
                Err(_panic) => {
                    chat.health.decode_panics = chat.health.decode_panics.saturating_add(1);
                    emit(ControllerEvent::Error {
                        code: "session_poisoned".into(),
                        message: "inference panic: session state lost; restart chat".into(),
                    });
                    chat.state = ChatRunState::Failed(FailureReason::SessionPoisoned);
                    metrics_ref
                        .session_poisonings
                        .fetch_add(1, Ordering::Relaxed);
                }
                Ok(Some(Ok(TokenEvent::Token(tok)))) => {
                    // Successful token — reset consecutive-error streak.
                    chat.health.consecutive_errors = 0;
                    if !tok.text.is_empty() {
                        emit(ControllerEvent::Token(tok.text));
                        chat.last_used = std::time::Instant::now();
                    }
                }
                Ok(Some(Ok(TokenEvent::Eos))) => {
                    if matches!(emit(ControllerEvent::Eos), EmitResult::Sent) {
                        if matches!(chat.workload, WorkloadKind::PrimaryChat) {
                            foreground_completion = Some(Instant::now());
                        }
                        #[cfg(feature = "backend-llamacpp")]
                        if !state.spare_context.occupied()
                            && let Some(lease) = chat.slot.as_ref().and_then(|s| s.reusable_context)
                            && lease.settings_version == state.engine.settings_version()
                            && lease.prewarm_generation == state.cache.prewarm_generation()
                            && matches!(
                                (
                                    chat.last_gen_spec.require_full_context,
                                    chat.session.0.kv_reuse()
                                ),
                                (false, crate::kv::KvReuse::Cold)
                                    | (
                                        true,
                                        crate::kv::KvReuse::Miss(crate::kv::KvMiss::Unsupported)
                                    )
                            )
                            && queue.policy.signals.schedule().prewarm_allowed
                            && state.pressure_allows_spare
                            && let ChatRunState::Generating { puller, .. } = &mut chat.state
                            && let Some(spare) = puller.0.take_spare_context()
                        {
                            state.spare_context.retain(
                                &state.model,
                                lease.prewarm_generation,
                                spare,
                            );
                        }
                    }
                    chat.state = ChatRunState::Completed(CompletionReason::Eos);
                }
                Ok(Some(Ok(TokenEvent::Stopped))) => {
                    emit(ControllerEvent::Stopped);
                    chat.state = ChatRunState::Completed(CompletionReason::StoppedByUser);
                }
                Ok(Some(Ok(TokenEvent::Speech(chunk)))) if chat.output.is_some() => {
                    emit(ControllerEvent::Speech(chunk));
                }
                Ok(Some(Ok(TokenEvent::Speech(chunk)))) => {
                    if let ChatRunState::Generating { pending_speech, .. } = &mut chat.state {
                        *pending_speech = Some(chunk);
                    }
                }
                Ok(Some(Ok(TokenEvent::MediaBoundary(boundary)))) => {
                    emit(ControllerEvent::MediaBoundary(boundary));
                }
                Ok(Some(Ok(TokenEvent::ToolDelta { id, name, delta }))) => {
                    emit(ControllerEvent::ToolDelta { id, name, delta });
                }
                Ok(Some(Ok(TokenEvent::ToolCall(tc)))) => {
                    emit(ControllerEvent::ToolCall(tc));
                    chat.last_used = std::time::Instant::now();
                }
                Ok(Some(Ok(TokenEvent::Paused))) => {}
                Ok(Some(Ok(TokenEvent::Special(_)))) => {}
                Ok(Some(Err(e))) => {
                    // Update generic session health: backend poison signal +
                    // error counter. Any backend whose is_poisoned() defaults
                    // to false (non-llama) surfaces only the error counter.
                    chat.health.poisoned_by_backend = chat.session.is_poisoned();
                    chat.health.consecutive_errors =
                        chat.health.consecutive_errors.saturating_add(1);
                    let (event, failure) = if chat.health.is_unhealthy() {
                        (
                            ControllerEvent::Error {
                                code: "session_poisoned".into(),
                                message: format!("session state lost: {:?}", e),
                            },
                            FailureReason::SessionPoisoned,
                        )
                    } else {
                        (super::backend_failure(e), FailureReason::GenerationError)
                    };
                    emit(event);
                    chat.state = ChatRunState::Failed(failure);
                    if matches!(failure, FailureReason::SessionPoisoned) {
                        metrics_ref
                            .session_poisonings
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }
                Ok(None) => {
                    emit(ControllerEvent::Stopped);
                    chat.state = ChatRunState::Completed(CompletionReason::StoppedByUser);
                }
            }
            let st = std::mem::replace(&mut chat.state, ChatRunState::Idle);
            chat.state = state_transitions::apply_receiver_disconnect_override(receiver_dead, st);
            if scheduler::should_cleanup(&chat.schedule_view()) {
                to_remove.push(id.clone());
            } else if chat.state.is_terminal() {
                chat.slot = None;
            }
        }
    }

    for id in to_remove.drain(..) {
        if let Some(chat) = state.chats.remove(&id) {
            let outcome = runtime_outcome_from_state(&chat);
            terminate_runtime_owned(&state.engine, chat, outcome, metrics_ref);
        }
    }

    // Zero is the default and means "do not pace"; sleeping for it is not
    // free. `thread::sleep(Duration::ZERO)` still enters the kernel and yields
    // the thread, and being rescheduled can cost a scheduler quantum — paid
    // once per token, because the tick pulls one.
    if !tick_busy.is_zero() && !state.chats.is_empty() {
        std::thread::sleep(tick_busy);
    }
    foreground_completion
}

#[cfg(test)]
fn scripted_foreground(
    capacity: usize,
    clock: Option<Arc<crate::planning::ControllerClock>>,
) -> (ControllerState, std::sync::mpsc::Receiver<ControllerEvent>) {
    let script = crate::test_support::Script::new().say([]);
    let mut state =
        ControllerState::with_engine((script.into_engine_factory())(), Default::default());
    let (resp, loaded) = std::sync::mpsc::channel();
    let _ = dispatch_cmd(
        ControllerCmd::LoadModel {
            model_path: "/scripted/model.gguf".into(),
            settings: Default::default(),
            mmproj_path: None,
            api_key: None,
            api_format: None,
            api_model: None,
            resp,
        },
        &mut state,
    );
    loaded.try_recv().unwrap().unwrap();
    let (tx, events) = std::sync::mpsc::sync_channel(capacity);
    let _ = handle_chat_command(
        &mut state,
        ControllerCmd::StartChat {
            chat_id: "foreground".into(),
            messages: vec![Message::user("hello")],
            gen_spec: GenSpec::default(),
            thinking: Default::default(),
            model_id: None,
            model_size_bytes: None,
            tools: None,
            tx,
        },
        Arc::default(),
        None,
        WorkloadKind::PrimaryChat,
        clock,
    );
    (state, events)
}

#[test]
fn one_shot_timeout_releases_the_chat_with_one_terminal_event() {
    for blocked in [false, true] {
        let mut plan = crate::planning::HostState::default().schedule();
        plan.one_shot = true;
        let clock = Arc::new(crate::planning::ControllerClock::default());
        clock.schedule.set(plan).unwrap();
        if blocked {
            clock.output_slots.set(Arc::default()).unwrap();
        }
        let (mut state, events) = scripted_foreground(16, Some(clock));
        let chat = state.chats.get_mut("foreground").unwrap();
        let ChatRunState::Generating { gen_started, .. } = &mut chat.state else {
            panic!("expected immediate generation");
        };
        *gen_started = Instant::now() - Duration::from_secs(1);
        state.config.generation_timeout = Duration::ZERO;
        if blocked {
            super::refresh_active_turns(&mut state, false);
        } else {
            let queue = super::queue::Queue::new(Default::default());
            tick_active_chats(&mut state, Duration::ZERO, plan, &queue);
        }
        assert!(state.chats.is_empty());
        let terminal = events
            .try_iter()
            .filter(|e| {
                matches!(
                    e,
                    ControllerEvent::Error { .. } | ControllerEvent::Stopped | ControllerEvent::Eos
                )
            })
            .collect::<Vec<_>>();
        assert!(
            matches!(terminal.as_slice(), [ControllerEvent::Error { code, .. }] if code == "timeout")
        );
    }
}

#[test]
fn host_handoff_requires_delivery_of_the_foreground_reply() {
    for capacity in [0, 16] {
        let (mut state, events) = scripted_foreground(capacity, None);
        let plan = crate::planning::HostState::default().schedule();
        let queue = super::queue::Queue::new(Default::default());
        let completions = (0..3)
            .filter_map(|_| tick_active_chats(&mut state, Duration::ZERO, plan, &queue))
            .count();
        let delivered = events.try_iter().any(|e| matches!(e, ControllerEvent::Eos));
        assert_eq!(delivered, capacity > 0);
        assert_eq!(completions, usize::from(delivered));
    }
}

#[cfg(test)]
mod ladder_tests {
    use super::*;
    use crate::engine::{ExecError, Settings};

    #[test]
    fn rungs_full_ladder_with_mmproj_and_gpu() {
        let rungs = load_fallback_rungs(&Settings::default(), true);
        let labels: Vec<_> = rungs.iter().map(|r| r.label).collect();
        assert_eq!(labels, vec!["requested", "no-mmproj", "cpu-only"]);
        // Last rung is strictly safest: both degradations.
        assert!(rungs[2].drop_mmproj && rungs[2].cpu_only);
    }

    #[test]
    fn rungs_no_mmproj_skips_projector_rung() {
        let rungs = load_fallback_rungs(&Settings::default(), false);
        let labels: Vec<_> = rungs.iter().map(|r| r.label).collect();
        assert_eq!(labels, vec!["requested", "cpu-only"]);
    }

    #[test]
    fn rungs_cpu_request_has_no_cpu_rung() {
        let mut s = Settings::default();
        s.system.gpu_layers = Some(0);
        let rungs = load_fallback_rungs(&s, false);
        let labels: Vec<_> = rungs.iter().map(|r| r.label).collect();
        assert_eq!(labels, vec!["requested"]);
    }

    #[test]
    fn cpu_rung_zeroes_gpu_layers_only() {
        let mut s = Settings::default();
        s.system.gpu_layers = Some(99);
        s.system.ctx_size = Some(4096);
        let rung = LoadRung {
            label: "cpu-only",
            drop_mmproj: false,
            cpu_only: true,
        };
        let out = rung.apply(&s);
        assert_eq!(out.system.gpu_layers, Some(0));
        assert_eq!(out.system.ctx_size, Some(4096), "other settings untouched");
    }

    #[test]
    fn fatal_classes_never_retry() {
        for e in [
            ExecError::InvalidModelFile("bad magic".into()),
            ExecError::UnsupportedArchitecture("qwen35".into()),
            ExecError::SettingsError("nope".into()),
            ExecError::ModelNotLoaded,
        ] {
            assert!(load_error_is_fatal(&e), "{e:?} must be fatal");
        }
    }

    #[test]
    fn oom_class_retries() {
        for e in [
            ExecError::OutOfMemory("metal buffer".into()),
            ExecError::Io("mmap failed".into()),
            ExecError::MmprojIncompatible("clip mismatch"),
        ] {
            assert!(!load_error_is_fatal(&e), "{e:?} must be retryable");
        }
    }
}

#[cfg(test)]
mod decode_tests {
    use super::*;
    use crate::backend::{TokenPuller, TokenPullerDyn};
    use crate::planning::{DecodeStats, DraftStats};

    #[cfg(feature = "llama-prompt-lookup")]
    #[test]
    fn prompt_lookup_yields_to_live_host_pressure_and_gpu_waiters() {
        use crate::controller::{
            compute::Client,
            queue::{Queue, Scheduling},
        };
        use crate::planning::{ControllerClock, HostState, PromptLookupPolicy};
        use std::{cell::RefCell, rc::Rc};

        struct Probe {
            allowed: Option<bool>,
            pulls: Rc<RefCell<Vec<bool>>>,
        }
        impl TokenPullerDyn for Probe {
            fn set_prompt_lookup_allowed(&mut self, allowed: bool) {
                self.allowed = Some(allowed);
            }
            fn next_event(&mut self) -> Option<Result<TokenEvent, ExecError>> {
                self.pulls.borrow_mut().push(self.allowed.take().unwrap());
                Some(Ok(TokenEvent::Special("tick")))
            }
        }
        let mut plan = HostState::default().schedule();
        plan.one_shot = true;
        plan.prompt_lookup = Some(PromptLookupPolicy::TryLookup);
        let clock = Arc::new(ControllerClock::default());
        clock.schedule.set(plan).unwrap();
        let (mut state, _events) = scripted_foreground(16, Some(clock));
        let chat = state.chats.get_mut("foreground").unwrap();
        let ChatRunState::Generating { puller, .. } = &mut chat.state else {
            panic!("expected immediate generation");
        };
        let pulls = Rc::new(RefCell::new(Vec::new()));
        *puller = TokenPuller(Box::new(Probe {
            allowed: None,
            pulls: pulls.clone(),
        }));
        let queue = Queue::new(Scheduling::default().with_shared_gpu_permit(true));
        let device = queue.policy.gpu.clone().unwrap();
        let _permit = device.try_prepare_context().unwrap();
        let mut waiter = Client::new(device);
        let mut tick = |plan| tick_active_chats(&mut state, Duration::ZERO, plan, &queue);
        tick(plan);
        plan.prewarm_allowed = false;
        tick(plan);
        plan.prewarm_allowed = true;
        assert!(waiter.try_acquire(crate::Priority::Foreground).is_none());
        tick(plan);
        waiter.withdraw();
        tick(plan);
        assert_eq!(*pulls.borrow(), [true, false, false, true]);
    }

    struct Ordinary(bool);

    impl TokenPullerDyn for Ordinary {
        fn next_event(&mut self) -> Option<Result<TokenEvent, ExecError>> {
            assert!(!self.0);
            self.0 = true;
            Some(Err(ExecError::ModelNotLoaded))
        }
    }

    #[test]
    fn observed_pulls_count_errors_and_panics_without_changing_results() {
        let mut puller = TokenPuller(Box::new(Ordinary(false)));
        let mut stats = DecodeStats::default();
        assert!(matches!(
            pull_event(&mut puller, Some(&mut stats)),
            Ok(Some(Err(ExecError::ModelNotLoaded)))
        ));
        assert!(pull_event(&mut puller, Some(&mut stats)).is_err());
        assert_eq!(stats.pulls, 2);
        assert!(stats.first_us <= stats.max_us && stats.max_us <= stats.total_us);
        assert!(stats.draft.is_none());
    }

    #[test]
    fn unobserved_pulls_skip_sample_timing_and_an_end_token_needs_no_advance() {
        use crate::planning::FirstSample;
        struct Terminal;
        impl TokenPullerDyn for Terminal {
            fn next_event(&mut self) -> Option<Result<TokenEvent, ExecError>> {
                Some(Ok(TokenEvent::Eos))
            }

            fn next_measured(
                &mut self,
                _: &mut Option<DraftStats>,
                first: &mut Option<FirstSample>,
            ) -> Option<Result<TokenEvent, ExecError>> {
                *first = Some(FirstSample {
                    sample_us: 0,
                    advance_us: None,
                });
                None
            }
        }
        let mut stream = TokenPuller(Box::new(Terminal));
        assert!(matches!(
            pull_event(&mut stream, None),
            Ok(Some(Ok(TokenEvent::Eos)))
        ));
        let mut stats = DecodeStats::default();
        assert!(pull_event(&mut stream, Some(&mut stats)).unwrap().is_none());
        assert_eq!(stats.pulls, 1);
        let sample = stats.first_sample.unwrap();
        assert_eq!(sample.advance_us, None);
    }

    struct Speculative;

    impl TokenPullerDyn for Speculative {
        fn next_event(&mut self) -> Option<Result<TokenEvent, ExecError>> {
            None
        }

        fn next_observed(
            &mut self,
            draft: &mut Option<DraftStats>,
        ) -> Option<Result<TokenEvent, ExecError>> {
            let stats = draft.get_or_insert_default();
            stats.blocks += 1;
            stats.proposed += 3;
            stats.verified += 2;
            stats.accepted += 1;
            self.next_event()
        }
    }

    #[test]
    fn observed_terminal_pull_retains_draft_work() {
        let mut puller = TokenPuller(Box::new(Speculative));
        let mut stats = DecodeStats::default();
        assert!(pull_event(&mut puller, Some(&mut stats)).unwrap().is_none());
        assert_eq!(stats.pulls, 1);
        assert!(stats.first_sample.is_none());
        let draft = stats.draft.unwrap();
        assert_eq!(
            (draft.blocks, draft.proposed, draft.verified, draft.accepted),
            (1, 3, 2, 1)
        );
    }
}
