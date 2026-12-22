use crate::memory::{MachineMemoryTier, MemoryPressureLevel};

/// Residency sizing helpers and context-budget policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextBudget {
    pub max_context_tokens: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidencyPolicy {
    pub helper_idle_timeout_secs: u64,
    pub llm_swap_requires_unload: bool,
}

impl Default for ResidencyPolicy {
    fn default() -> Self {
        Self {
            helper_idle_timeout_secs: 300,
            llm_swap_requires_unload: true,
        }
    }
}

pub fn default_context_budget_for_tier(tier: MachineMemoryTier) -> ContextBudget {
    let max_context_tokens = match tier {
        MachineMemoryTier::MobileConstrained => 4_096,
        MachineMemoryTier::DesktopConstrained => 8_192,
        MachineMemoryTier::DesktopMainstream => 16_384,
        MachineMemoryTier::DesktopPower => 24_576,
        MachineMemoryTier::Workstation => 32_768,
    };
    ContextBudget { max_context_tokens }
}

pub fn effective_context_budget(
    tier: MachineMemoryTier,
    pressure: MemoryPressureLevel,
    multimodal_active: bool,
) -> ContextBudget {
    let mut max_context_tokens = default_context_budget_for_tier(tier).max_context_tokens;

    max_context_tokens = match pressure {
        MemoryPressureLevel::Normal => max_context_tokens,
        MemoryPressureLevel::Constrained => max_context_tokens.saturating_mul(3) / 4,
        MemoryPressureLevel::Severe | MemoryPressureLevel::Emergency => {
            max_context_tokens.saturating_mul(1) / 2
        }
    };

    if multimodal_active {
        max_context_tokens = max_context_tokens.saturating_mul(3) / 4;
    }

    ContextBudget {
        max_context_tokens: max_context_tokens.max(2048),
    }
}

use crate::hardware::GpuBackend;

/// Estimated peak host allocation for a GGUF, not a measured RSS guarantee.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ModelMemoryPlan {
    /// Combined host estimate for model weights and any vision projector.
    pub weights_mb: u64,
    pub context_mb: u64,
    pub working_mb: u64,
    pub total_mb: u64,
    pub context_tokens: u32,
    pub concurrent_sessions: usize,
    pub context_reduced: bool,
    pub admission_budget_mb: u64,
}

impl ModelMemoryPlan {
    pub(crate) fn utility_scratch_mb(path: &std::path::Path, context: u32) -> u64 {
        match crate::api::fit::ModelInfo::read(path) {
            Ok(info) => Self::estimate(&info, 0, context, 1, false, None).total_mb,
            Err(_) => estimate_resident_mb_for_path(path).saturating_add(500),
        }
    }

    fn estimate(
        info: &crate::api::fit::ModelInfo,
        weights_mb: u64,
        context: u32,
        concurrent: usize,
        vision: bool,
        cache_type: Option<&str>,
    ) -> Self {
        let mib = 1024 * 1024;
        let fixed = info.memory_needed(0);
        // Projector weights alone omit native vision compute buffers. The
        // 512px LFM CPU qualification peaked at 3506 MiB against a 2718 MiB
        // text-style plan. Reserve another GiB for vision; this is a heuristic,
        // not a measured bound for every projector or image resolution.
        let working_mb = fixed
            .saturating_sub(info.file_bytes)
            .div_ceil(mib)
            .max(500)
            .saturating_add(if vision { 1024 } else { 0 });
        let context_mb = info
            .admission_kv_bytes(context, cache_type)
            .saturating_mul(concurrent.max(1) as u64)
            .div_ceil(mib);
        Self {
            weights_mb,
            context_mb,
            working_mb,
            total_mb: weights_mb
                .saturating_add(context_mb)
                .saturating_add(working_mb),
            context_tokens: context,
            concurrent_sessions: concurrent.max(1),
            context_reduced: false,
            admission_budget_mb: 0,
        }
    }

    fn select(
        info: &crate::api::fit::ModelInfo,
        weights_mb: u64,
        requested: Option<u32>,
        concurrent: usize,
        budget_mb: u64,
        vision: bool,
        cache_type: Option<&str>,
    ) -> Result<Self, String> {
        let plan = Self::candidate(
            info, weights_mb, requested, concurrent, budget_mb, vision, cache_type,
        );
        plan.check_budget(budget_mb)
    }

    fn apply_android_text_budget(&mut self, bytes: u64) {
        // SmolLM2-135M Q4_0 on arm64 Android, 1K context, batch 128.
        // 207 MiB measured incremental high water including weights and KV.
        self.weights_mb = bytes.div_ceil(1 << 20);
        self.working_mb = 256;
        self.total_mb = self.weights_mb + self.working_mb + self.context_mb;
    }

    fn check_budget(self, budget_mb: u64) -> Result<Self, String> {
        let plan = self;
        let concurrent = plan.concurrent_sessions;
        if plan.total_mb <= budget_mb {
            Ok(plan)
        } else {
            Err(format!(
                "model admission denied: weights_mb={}, context_mb={}, working_mb={}, total_mb={}, available_for_model_mb={budget_mb}, context_tokens={}, sessions={concurrent}",
                plan.weights_mb,
                plan.context_mb,
                plan.working_mb,
                plan.total_mb,
                plan.context_tokens,
            ))
        }
    }

    fn candidate(
        info: &crate::api::fit::ModelInfo,
        weights_mb: u64,
        requested: Option<u32>,
        concurrent: usize,
        budget_mb: u64,
        vision: bool,
        cache_type: Option<&str>,
    ) -> Self {
        let initial = requested.unwrap_or(4096.min(info.train_context.unwrap_or(4096)));
        let mut context = initial;
        loop {
            let mut plan =
                Self::estimate(info, weights_mb, context, concurrent, vision, cache_type);
            plan.context_reduced = context < initial;
            plan.admission_budget_mb = budget_mb;
            if plan.total_mb <= budget_mb || requested.is_some() || context <= 2048 {
                return plan;
            }
            context = (context / 2).max(2048);
        }
    }
}

/// Plan supported GGUFs against live host headroom. An explicitly requested
/// context is never silently reduced. Other formats retain their backend policy.
pub(crate) fn plan_gguf(
    path: &std::path::Path,
    projector: Option<&std::path::Path>,
    settings: &crate::engine::Settings,
    concurrent: usize,
    budget_mb: u64,
) -> Result<Option<ModelMemoryPlan>, String> {
    plan_gguf_inner(path, projector, settings, concurrent, budget_mb, false)
}

/// The same selection rules, retaining the final candidate on budget refusal.
pub(crate) fn inspect_gguf_plan(
    path: &std::path::Path,
    settings: &crate::engine::Settings,
    concurrent: usize,
    budget_mb: u64,
) -> Result<Option<ModelMemoryPlan>, String> {
    plan_gguf_inner(path, None, settings, concurrent, budget_mb, true)
}

pub(crate) fn plan_approved_gguf(
    path: &std::path::Path,
    projector: Option<&std::path::Path>,
    settings: &crate::engine::Settings,
    concurrent: usize,
    budget_mb: u64,
) -> crate::Result<ModelMemoryPlan> {
    let plan = plan_gguf_inner(path, projector, settings, concurrent, budget_mb, true)
        .map_err(crate::Error::Load)?
        .ok_or_else(|| crate::Error::Load("cannot read approved model header".into()))?;
    if plan.total_mb > budget_mb {
        return Err(crate::Error::ResourceLimit {
            requested_mb: plan.total_mb,
        });
    }
    Ok(plan)
}

pub(crate) fn plan_gguf_inner(
    path: &std::path::Path,
    projector: Option<&std::path::Path>,
    settings: &crate::engine::Settings,
    concurrent: usize,
    budget_mb: u64,
    retain_denied: bool,
) -> Result<Option<ModelMemoryPlan>, String> {
    let info = match crate::api::fit::ModelInfo::read(path) {
        Ok(info) => info,
        // Invalid declared geometry must not discard the context/working plan
        // and quietly fall back to a cheaper weights-only reservation.
        Err(crate::Error::Exec(crate::engine::ExecError::InvalidModelFile(reason))) => {
            return Err(reason);
        }
        Err(_) => return Ok(None),
    };
    inspect_header(
        path,
        projector,
        &info,
        settings,
        concurrent,
        budget_mb,
        retain_denied,
    )
    .map(Some)
}

fn gguf_weights_mb(path: &std::path::Path, bytes: u64, gpu_layers: Option<u32>) -> u64 {
    if path
        .parent()
        .is_some_and(|dir| dir.join("genai_config.json").is_file())
    {
        return estimate_resident_mb_for_path_offloaded(path, gpu_layers);
    }
    let backend = crate::hardware::HardwareProfile::cached()
        .gpu_backend
        .clone();
    resident_mb_from_file_mb(bytes.div_ceil(1024 * 1024), backend, gpu_layers)
}

pub(crate) fn inspect_header(
    path: &std::path::Path,
    projector: Option<&std::path::Path>,
    info: &crate::api::fit::ModelInfo,
    settings: &crate::engine::Settings,
    concurrent: usize,
    budget_mb: u64,
    retain_denied: bool,
) -> Result<ModelMemoryPlan, String> {
    let weights = gguf_weights_mb(path, info.file_bytes, settings.system.gpu_layers)
        .saturating_add(projector.map_or(0, |p| {
            estimate_resident_mb_for_path_offloaded(p, settings.system.gpu_layers)
        }));
    plan_from_header(
        info,
        weights,
        projector.is_some(),
        settings,
        concurrent,
        budget_mb,
        retain_denied,
    )
}

fn lookup_working_mb(info: &crate::api::fit::ModelInfo, concurrent: usize, paired: bool) -> u64 {
    if cfg!(feature = "llama-prompt-lookup")
        && !paired
        && matches!(info.architecture.as_deref(), Some("llama" | "qwen3"))
    {
        use crate::backend::common::speculative::{LOOKUP_ROWS, LOOKUP_VOCAB_LIMIT};
        let extra_logits = (LOOKUP_ROWS - 1) * LOOKUP_VOCAB_LIMIT * size_of::<f32>();
        let host_and_device_mb = (2 * extra_logits).div_ceil(1 << 20) as u64;
        return (host_and_device_mb + 1).saturating_mul(concurrent.max(1) as u64);
    }
    0
}

// The generic fallback floors (256 MiB weights plus 500 MiB scratch) are
// for uncharacterized models. Narrow the estimate only for measured dense
// CPU geometry with a bounded single text session. Never change the live
// governor's quota, pressure or process checks.
fn compact_android_text(
    info: &crate::api::fit::ModelInfo,
    settings: &crate::engine::Settings,
    concurrent: usize,
    paired: bool,
) -> bool {
    let m = &info.metadata;
    !paired
        && concurrent == 1
        && matches!(settings.system.ctx_size, Some(1..=1024))
        && matches!(settings.system.batch_size, Some(1..=128))
        && matches!(settings.system.threads, Some(1..=4))
        && settings
            .system
            .threads_batch
            .is_none_or(|n| (1..=4).contains(&n))
        && matches!(settings.system.gpu_layers, None | Some(0))
        && (80 << 20..=96 << 20).contains(&info.file_bytes)
        && m.architecture.as_deref() == Some("llama")
        && m.file_type == Some(2)
        && m.embedding_length == Some(576)
        && m.feed_forward_length == Some(1536)
        && m.vocab_size == Some(49152)
        && m.block_count == Some(30)
        && m.head_count == Some(9)
        && m.head_count_kv == Some(3)
        && m.key_length.is_none_or(|k| k == 64)
        && m.value_length.is_none_or(|k| k == 64)
        && m.expert_count.is_none()
        && m.head_count_kv_per_layer.is_none()
}

fn plan_from_header(
    info: &crate::api::fit::ModelInfo,
    weights: u64,
    has_projector: bool,
    settings: &crate::engine::Settings,
    concurrent: usize,
    budget_mb: u64,
    retain_denied: bool,
) -> Result<ModelMemoryPlan, String> {
    if settings.system.kv_cache_type.as_deref() == Some("q8_0")
        && crate::bundle::gguf::incompatible_q8_width(&info.metadata)
    {
        return Err("q8_0 requires key and value head widths divisible by 32".into());
    }
    // Draft weights are shared, but every session owns a second context and
    // target-feature buffers. Reserve these before selecting the target plan.
    // This is conservative sizing, not an RSS bound (as with the target plan).
    let draft_plan = settings
        .system
        .dflash2
        .as_ref()
        .map(|draft| {
            let info = crate::api::fit::ModelInfo::read(&draft.model_path)
                .map_err(|e| format!("cannot plan DFlash2 draft: {e}"))?;
            let mut plan = ModelMemoryPlan::estimate(
                &info,
                estimate_resident_mb_for_path_offloaded(
                    &draft.model_path,
                    settings.system.gpu_layers,
                ),
                settings.system.ctx_size.unwrap_or(4096),
                concurrent,
                false,
                None, // The draft uses native F16 defaults even for a Q8_0 target.
            );
            // Feature extraction and selector buffers also belong to each context.
            plan.working_mb = plan.working_mb.saturating_mul(concurrent.max(1) as u64);
            plan.total_mb = plan
                .weights_mb
                .saturating_add(plan.context_mb)
                .saturating_add(plan.working_mb);
            Ok::<_, String>(plan)
        })
        .transpose()?;
    let lookup_mb = lookup_working_mb(info, concurrent, has_projector || draft_plan.is_some());
    let extra_mb = lookup_mb.saturating_add(draft_plan.as_ref().map_or(0, |p| p.total_mb));
    let compact = cfg!(all(target_os = "android", target_arch = "aarch64"))
        && compact_android_text(
            info,
            settings,
            concurrent,
            has_projector || draft_plan.is_some(),
        )
        && crate::hardware::HardwareProfile::cached().gpu_backend == GpuBackend::Cpu
        && weights == 256;
    let mut plan = if retain_denied || compact {
        ModelMemoryPlan::candidate(
            info,
            weights,
            settings.system.ctx_size,
            concurrent,
            budget_mb.saturating_sub(extra_mb),
            has_projector,
            settings.system.kv_cache_type.as_deref(),
        )
    } else {
        ModelMemoryPlan::select(
            info,
            weights,
            settings.system.ctx_size,
            concurrent,
            budget_mb.saturating_sub(extra_mb),
            has_projector,
            settings.system.kv_cache_type.as_deref(),
        )?
    };
    if compact {
        plan.apply_android_text_budget(info.file_bytes);
        if !retain_denied {
            plan = plan.check_budget(budget_mb.saturating_sub(extra_mb))?;
        }
    }
    plan.working_mb = plan.working_mb.saturating_add(lookup_mb);
    plan.total_mb = plan.total_mb.saturating_add(lookup_mb);
    if let Some(draft) = draft_plan {
        plan.weights_mb = plan.weights_mb.saturating_add(draft.weights_mb);
        plan.context_mb = plan.context_mb.saturating_add(draft.context_mb);
        plan.working_mb = plan.working_mb.saturating_add(draft.working_mb);
        plan.total_mb = plan.total_mb.saturating_add(draft.total_mb);
    }
    plan.admission_budget_mb = budget_mb;
    Ok(plan)
}

pub(crate) fn available_for_model_mb(governor: &crate::memory::MemoryGovernor) -> u64 {
    governor.budgets().inference_resident_mb.min(
        governor
            .budgets()
            .process_soft_limit_mb
            .saturating_sub(governor.snapshot().estimated_process_mb)
            .saturating_sub(1),
    )
}

fn onnx_bundle_directory(path: &std::path::Path) -> Option<&std::path::Path> {
    let directory = if path.is_dir() { path } else { path.parent()? };
    directory
        .join("genai_config.json")
        .is_file()
        .then_some(directory)
}

fn bundle_bytes(directory: &std::path::Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return 0;
    };
    entries.flatten().fold(0u64, |bytes, entry| {
        let additional = match entry.file_type() {
            Ok(kind) if kind.is_dir() => bundle_bytes(&entry.path()),
            // Follow file symlinks to count linked external weights, but never
            // recurse through directory symlinks (cycles or unrelated trees).
            _ => std::fs::metadata(entry.path())
                .ok()
                .filter(|md| md.is_file())
                .map(|md| md.len())
                .unwrap_or(0),
        };
        bytes.saturating_add(additional)
    })
}

fn file_mb_of(path: &std::path::Path) -> u64 {
    let bytes = onnx_bundle_directory(path)
        .map(bundle_bytes)
        .unwrap_or_else(|| std::fs::metadata(path).ok().map(|md| md.len()).unwrap_or(0));
    bytes.saturating_add(1024 * 1024 - 1) / (1024 * 1024)
}

/// Estimate resident memory for a local runtime path.
///
/// Conservative, GPU-agnostic: assumes **no** offload (all weights in host RAM).
/// Used for runtimes we don't model GPU offload for (e.g. embedders). For LLM
/// loads that may offload to VRAM, use [`estimate_resident_mb_for_path_offloaded`].
pub fn estimate_resident_mb_for_path(path: &std::path::Path) -> u64 {
    resident_mb_from_file_mb(file_mb_of(path), GpuBackend::Cpu, Some(0))
}

/// Host memory charged for model weights. On Metal the GPU shares system RAM,
/// so offload never reduces the charge below the file size. Discrete GPU
/// estimates include the non-offloaded layers and a fixed host allowance.
pub fn estimate_resident_mb_for_path_offloaded(
    path: &std::path::Path,
    gpu_layers: Option<u32>,
) -> u64 {
    // ONNX placement comes from the bundle's execution providers, not ggml
    // layer offload. In particular, a CPU bundle stays in RAM on a Metal host.
    if onnx_bundle_directory(path).is_some() {
        return resident_mb_from_file_mb(file_mb_of(path), GpuBackend::Cpu, Some(0));
    }
    let backend = crate::hardware::HardwareProfile::cached()
        .gpu_backend
        .clone();
    resident_mb_from_file_mb(file_mb_of(path), backend, gpu_layers)
}

/// Pure host-resident estimate (testable without a real file or hardware). See
/// [`estimate_resident_mb_for_path_offloaded`].
///
/// `gpu_layers`: `None` = auto (all layers offloaded **iff** a GPU backend is
/// present); `Some(0)` = CPU-only; `Some(n)` = offload `n` layers.
pub(crate) fn resident_mb_from_file_mb(
    file_mb: u64,
    gpu_backend: GpuBackend,
    gpu_layers: Option<u32>,
) -> u64 {
    const MIN_ESTIMATE_MB: u64 = 256;
    // Host RAM that stays resident even under full GPU offload: KV-cache + compute
    // scratch + the CPU-mapped metadata buffer.
    const GPU_HOST_OVERHEAD_MB: u64 = 384;

    // No GPU backend → every weight is resident in host RAM, whatever gpu_layers says.
    if gpu_backend == GpuBackend::Cpu {
        return file_mb.max(MIN_ESTIMATE_MB);
    }

    // Same layer-count proxy as the auto-tune path (service_impl.rs:457).
    let est_layers = ((file_mb / 100) as u32).clamp(12, 80) as u64;
    let offloaded = match gpu_layers {
        None => est_layers, // auto = offload all layers to VRAM
        Some(n) => (n as u64).min(est_layers),
    };
    if offloaded == 0 {
        // Explicit CPU-only even though a GPU is present — respect it.
        return file_mb.max(MIN_ESTIMATE_MB);
    }
    let resident_layers = est_layers.saturating_sub(offloaded);
    let resident_weights_mb = file_mb.saturating_mul(resident_layers) / est_layers.max(1);
    let estimate = resident_weights_mb
        .saturating_add(GPU_HOST_OVERHEAD_MB)
        .max(MIN_ESTIMATE_MB);
    if gpu_backend == GpuBackend::Metal {
        estimate.max(file_mb)
    } else {
        estimate
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn planning_model() -> crate::api::fit::ModelInfo {
        crate::api::fit::ModelInfo {
            file_bytes: 2000 * 1024 * 1024,
            architecture: Some("llama".into()),
            quantization: None,
            parameters: None,
            train_context: Some(8192),
            supports_tools: false,
            references_tool_calls: false,
            metadata: crate::types::ModelMetadata {
                architecture: Some("llama".into()),
                block_count: Some(32),
                head_count_kv: Some(8),
                embedding_length: Some(4096),
                head_count: Some(32),
                ..Default::default()
            },
        }
    }

    #[test]
    fn measured_arm64_text_envelope_still_obeys_budget() {
        let mut info = planning_model();
        info.file_bytes = 91_893_088;
        let m = &mut info.metadata;
        m.file_type = Some(2);
        m.embedding_length = Some(576);
        m.feed_forward_length = Some(1536);
        m.vocab_size = Some(49152);
        m.block_count = Some(30);
        m.head_count = Some(9);
        m.head_count_kv = Some(3);
        let mut settings = crate::engine::Settings::default();
        settings.system.ctx_size = Some(1024);
        settings.system.batch_size = Some(128);
        settings.system.threads = Some(4);
        settings.system.gpu_layers = Some(0);
        assert!(compact_android_text(&info, &settings, 1, false));
        let mut plan = ModelMemoryPlan::estimate(&info, 256, 1024, 1, false, None);
        plan.apply_android_text_budget(info.file_bytes);
        assert_eq!(plan.total_mb, 367);
        assert!(plan.clone().check_budget(366).is_err());
        assert!(plan.check_budget(367).is_ok());
        assert!(!compact_android_text(&info, &settings, 2, false));
        assert!(!compact_android_text(&info, &settings, 1, true));
        settings.system.ctx_size = Some(1025);
        assert!(!compact_android_text(&info, &settings, 1, false));
        settings.system.ctx_size = Some(1024);
        info.metadata.file_type = None;
        assert!(!compact_android_text(&info, &settings, 1, false));
    }

    #[test]
    fn lookup_reserves_extra_rows_only_for_unpaired_target_families() {
        let mut info = planning_model();
        let mut settings = crate::engine::Settings::default();
        settings.system.ctx_size = Some(4096);
        for arch in [Some("llama"), Some("qwen3"), Some("qwen35"), None] {
            info.architecture = arch.map(String::from);
            let extra = if cfg!(feature = "llama-prompt-lookup")
                && matches!(arch, Some("llama" | "qwen3"))
            {
                18
            } else {
                0
            };
            assert_eq!(lookup_working_mb(&info, 2, true), 0);
            let plan = |budget, preview| {
                plan_from_header(&info, 2000, false, &settings, 2, budget, preview)
            };
            let exact = plan(u64::MAX, false).unwrap();
            assert_eq!(exact.working_mb, 500 + extra);
            let budget = exact.total_mb;
            let admitted = plan(budget, false).unwrap();
            assert_eq!(admitted.total_mb, budget);
            assert_eq!(admitted.admission_budget_mb, budget);
            assert!(plan(budget - 1, false).is_err());
            let denied = plan(budget - 1, true).unwrap();
            assert_eq!(denied.total_mb, budget);
            assert_eq!(denied.admission_budget_mb, budget - 1);
        }
    }

    #[test]
    fn q8_admission_pads_each_session_and_preserves_exact_context() {
        let info = planning_model();
        let mut settings = crate::engine::Settings::default();
        settings.system.ctx_size = Some(4097);
        settings.system.kv_cache_type = Some("q8_0".into());
        // 4352 cells × 32 layers × 8 heads × (4 K + 4 V) blocks × 34 bytes.
        let plan = |sessions, budget| {
            plan_from_header(&info, 2000, false, &settings, sessions, budget, false)
        };
        let scratch = if cfg!(feature = "llama-prompt-lookup") {
            9
        } else {
            0
        };
        let budget = 3078 + scratch * 2;
        let exact = plan(2, budget).unwrap();
        assert_eq!((exact.context_tokens, exact.context_mb), (4097, 578));
        assert_eq!(exact.working_mb, 500 + scratch * 2);
        assert_eq!(exact.total_mb, budget);
        assert!(plan(2, budget - 1).is_err());
        assert_eq!(plan(1, 2789 + scratch).unwrap().context_mb, 289);
        assert_eq!(info.memory_needed(4096) - info.memory_needed(0), 512 << 20);
        assert_eq!(
            info.admission_kv_bytes(u32::MAX, Some("q8_0")),
            69632_u64 << 32
        );
    }

    #[test]
    fn q8_requires_verified_dense_block_geometry() {
        let mut info = planning_model();
        let cost = |info: &crate::api::fit::ModelInfo| info.admission_kv_bytes(256, Some("q8_0"));
        info.metadata.key_length = Some(64);
        assert_eq!(cost(&info), 256 * 32 * 8 * (2 + 4) * 34);
        info.metadata.key_length = Some(48);
        assert_eq!(cost(&info), info.admission_kv_bytes(256, None));
        info.metadata.key_length = None;
        info.metadata.head_count_kv_per_layer = Some(vec![8; 32]);
        assert_eq!(cost(&info), 32 << 20);
        info.metadata.head_count_kv_per_layer = None;
        info.metadata.architecture = Some("lfm2".into());
        assert_eq!(cost(&info), 32 << 20);
        info.metadata.architecture = Some("llama".into());
        info.metadata.block_count = Some(u64::MAX);
        assert_eq!(cost(&info), u64::MAX);
        info.metadata.block_count = None;
        assert_eq!(cost(&info), 32 << 20);
    }

    #[test]
    fn approved_model_keeps_its_context_at_the_admission_boundary() {
        let dir = tempfile::tempdir().unwrap();
        let path = crate::test_support::local_gguf::hybrid_header(dir.path());
        let mut settings = crate::engine::Settings::default();
        settings.system.ctx_size = Some(8192);
        let plan = plan_approved_gguf(&path, None, &settings, 1, u64::MAX).unwrap();
        let budget = plan.total_mb;
        let exact = plan_approved_gguf(&path, None, &settings, 1, budget).unwrap();
        assert_eq!(exact.context_tokens, 8192);
        assert_eq!(exact.total_mb, budget);
        assert!(matches!(
            plan_approved_gguf(&path, None, &settings, 1, budget - 1),
            Err(crate::Error::ResourceLimit { requested_mb }) if requested_mb == budget
        ));
        std::fs::remove_file(&path).unwrap();
        assert!(matches!(
            plan_approved_gguf(&path, None, &settings, 1, budget),
            Err(crate::Error::Load(_))
        ));
    }

    #[test]
    fn invalid_explicit_geometry_cannot_select_weights_only_fallback() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("bad-width.gguf");
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3_u32.to_le_bytes());
        bytes.extend_from_slice(&0_u64.to_le_bytes());
        bytes.extend_from_slice(&1_u64.to_le_bytes());
        let key = b"qwen3.attention.key_length";
        bytes.extend_from_slice(&(key.len() as u64).to_le_bytes());
        bytes.extend_from_slice(key);
        bytes.extend_from_slice(&4_u32.to_le_bytes()); // UINT32
        bytes.extend_from_slice(&0_u32.to_le_bytes()); // Invalid declared width
        std::fs::write(&path, bytes).unwrap();
        assert!(
            plan_gguf(&path, None, &Default::default(), 1, 4000)
                .unwrap_err()
                .contains("must be positive")
        );
        assert!(matches!(
            plan_approved_gguf(&path, None, &Default::default(), 1, 0),
            Err(crate::Error::Load(_))
        ));
    }

    #[test]
    fn explicit_key_value_widths_charge_both_sessions_without_reducing_working_floor() {
        let mut info = planning_model();
        info.metadata.block_count = Some(28);
        info.metadata.embedding_length = Some(1024);
        info.metadata.head_count = Some(16);
        info.metadata.head_count_kv = Some(8);
        info.metadata.key_length = Some(128);
        info.metadata.value_length = Some(128);
        let plan = ModelMemoryPlan::select(&info, 2000, Some(2048), 2, 4000, false, None).unwrap();
        assert_eq!(plan.context_mb, 448);
        assert_eq!(plan.working_mb, 500);
        assert_eq!(plan.total_mb, 2948);
        assert!(ModelMemoryPlan::select(&info, 2000, Some(2048), 2, 2947, false, None).is_err());
    }

    #[test]
    fn admission_counts_context_working_memory_and_concurrency() {
        let info = planning_model();
        let plan = ModelMemoryPlan::select(&info, 2000, Some(4096), 1, 4000, false, None).unwrap();
        assert_eq!(
            (
                plan.weights_mb,
                plan.context_mb,
                plan.working_mb,
                plan.total_mb
            ),
            (2000, 512, 500, 3012)
        );
        let more = ModelMemoryPlan::select(&info, 2000, Some(4096), 2, 4000, false, None).unwrap();
        assert_eq!(more.total_mb, 3524);
        assert!(ModelMemoryPlan::select(&info, 2000, None, 3, 3000, false, None).is_err());
    }

    #[test]
    fn only_automatic_context_can_shrink_and_too_large_still_fails() {
        let info = planning_model();
        let plan = ModelMemoryPlan::select(&info, 2000, None, 1, 2800, false, None).unwrap();
        assert_eq!(plan.context_tokens, 2048);
        assert!(plan.context_reduced);
        assert!(ModelMemoryPlan::select(&info, 2000, Some(4096), 1, 2800, false, None).is_err());
        assert!(ModelMemoryPlan::select(&info, 2000, None, 1, 2200, false, None).is_err());
        assert!(ModelMemoryPlan::select(&info, 2000, None, 1, 0, false, None).is_err());
    }

    #[test]
    fn vision_buffers_are_reserved_before_admission() {
        let info = planning_model();
        let text = ModelMemoryPlan::select(&info, 2500, Some(4096), 1, 5000, false, None).unwrap();
        let vision = ModelMemoryPlan::select(&info, 2500, Some(4096), 1, 5000, true, None).unwrap();
        assert_eq!(vision.working_mb, text.working_mb + 1024);
        assert_eq!(vision.total_mb, text.total_mb + 1024);
        assert!(
            ModelMemoryPlan::select(&info, 2500, Some(4096), 1, text.total_mb, true, None).is_err()
        );
    }

    #[test]
    fn context_budget_grows_with_tier() {
        let mobile = default_context_budget_for_tier(MachineMemoryTier::MobileConstrained);
        let desk = default_context_budget_for_tier(MachineMemoryTier::DesktopMainstream);
        let work = default_context_budget_for_tier(MachineMemoryTier::Workstation);
        assert!(mobile.max_context_tokens < desk.max_context_tokens);
        assert!(desk.max_context_tokens < work.max_context_tokens);
    }

    #[test]
    fn residency_policy_defaults_to_helper_eviction_and_llm_swap_unload() {
        let policy = ResidencyPolicy::default();
        assert!(policy.helper_idle_timeout_secs > 0);
        assert!(policy.llm_swap_requires_unload);
    }

    // ── GPU-offload aware host-RAM estimate (the RTX-GPU-brain fix) ──────────
    // Repro: a ~2 GB model bound for a 10 GB GPU on a 15 GB host that's down to
    // ~2.5 GB free. The CPU estimate (full file size) trips `can_admit` →
    // "admission denied" → 500 before llama runs. The offload-aware estimate
    // counts only the non-offloaded weights + host overhead.
    const TIGHT_BUDGET_MB: u64 = 1536; // a real desktop-tier inference_resident_mb

    #[test]
    fn cpu_backend_is_full_file_size_regardless_of_layers() {
        // No GPU → every weight resident, even with auto/explicit "offload" asked.
        assert_eq!(resident_mb_from_file_mb(2000, GpuBackend::Cpu, None), 2000);
        assert_eq!(
            resident_mb_from_file_mb(2000, GpuBackend::Cpu, Some(999)),
            2000
        );
        assert!(resident_mb_from_file_mb(2000, GpuBackend::Cpu, None) > TIGHT_BUDGET_MB);
    }

    #[test]
    fn gpu_auto_offload_drops_host_estimate_below_tight_budget() {
        // THE RTX REPRO: 2 GB model, CUDA host, gpu_layers == None (the real default
        // on a GPU desktop — config.rs:994). Weights go to VRAM, so only host
        // overhead stays resident → it ADMITS where the CPU full-file estimate denies.
        let cuda_auto = resident_mb_from_file_mb(2000, GpuBackend::Cuda, None);
        assert!(
            cuda_auto <= TIGHT_BUDGET_MB,
            "auto offload on a GPU host should fit a tight budget, got {cuda_auto}MB"
        );
        assert!(cuda_auto < resident_mb_from_file_mb(2000, GpuBackend::Cpu, None));
        assert!(
            cuda_auto >= 256,
            "must stay above MIN floor, got {cuda_auto}"
        );
        // Explicit "all layers" lands at the same place.
        assert_eq!(
            cuda_auto,
            resident_mb_from_file_mb(2000, GpuBackend::Cuda, Some(999))
        );
    }

    #[test]
    fn gpu_explicit_zero_layers_is_full_file() {
        // A GPU is present but the user forced CPU-only (gpu_layers = 0): respect it.
        assert_eq!(
            resident_mb_from_file_mb(2000, GpuBackend::Cuda, Some(0)),
            2000
        );
    }

    #[test]
    fn partial_offload_scales_between_cpu_and_full() {
        // est_layers(2000MB) = clamp(20,12,80) = 20; offloading 10 leaves ~half
        // the weights resident.
        let half = resident_mb_from_file_mb(2000, GpuBackend::Cuda, Some(10));
        let cpu = resident_mb_from_file_mb(2000, GpuBackend::Cpu, None);
        let full = resident_mb_from_file_mb(2000, GpuBackend::Cuda, None);
        assert!(
            half > full && half < cpu,
            "partial={half} full={full} cpu={cpu}"
        );
    }

    #[test]
    fn tiny_fixtures_floor_to_minimum() {
        // CPU path floors at MIN_ESTIMATE_MB (256).
        assert_eq!(resident_mb_from_file_mb(10, GpuBackend::Cpu, None), 256);
        // Offloaded path always carries host overhead, so it floors at
        // GPU_HOST_OVERHEAD_MB (384) even for a 0-byte fixture.
        assert_eq!(resident_mb_from_file_mb(0, GpuBackend::Cuda, None), 384);
    }

    #[test]
    fn metal_offload_never_discounts_shared_memory() {
        for layers in [None, Some(0), Some(2), Some(999)] {
            assert!(resident_mb_from_file_mb(2000, GpuBackend::Metal, layers) >= 2000);
        }
        assert_eq!(resident_mb_from_file_mb(2000, GpuBackend::Cuda, None), 384);
    }

    #[test]
    fn effective_context_budget_shrinks_under_pressure() {
        let normal = effective_context_budget(
            MachineMemoryTier::DesktopMainstream,
            MemoryPressureLevel::Normal,
            false,
        );
        let severe = effective_context_budget(
            MachineMemoryTier::DesktopMainstream,
            MemoryPressureLevel::Severe,
            false,
        );
        assert!(severe.max_context_tokens < normal.max_context_tokens);
    }

    // ── Monotonicity ────────────────────────────────────────────────────────

    #[test]
    fn a_larger_model_file_never_needs_less_resident_memory() {
        // Holds for every offload setting, including the layer-count proxy's
        // clamp boundaries at 1200 MB (12 layers) and 8000 MB (80 layers),
        // where a naive `file_mb * resident/est` could step backwards.
        for backend in [GpuBackend::Cpu, GpuBackend::Metal, GpuBackend::Cuda] {
            for layers in [None, Some(0), Some(1), Some(10), Some(40), Some(999)] {
                let mut previous = 0;
                for file_mb in [
                    0u64, 1, 100, 500, 1_100, 1_199, 1_200, 1_201, 2_000, 4_000, 7_900, 8_000,
                    8_100, 20_000, 60_000,
                ] {
                    let resident = resident_mb_from_file_mb(file_mb, backend.clone(), layers);
                    assert!(
                        resident >= previous,
                        "a {file_mb} MB file estimated {resident} MB resident on {backend:?} \
                         with gpu_layers={layers:?}, below the {previous} MB a smaller file \
                         needed — admission would let a bigger model in where a smaller one \
                         was denied",
                    );
                    previous = resident;
                }
            }
        }
    }

    #[test]
    fn offloading_more_layers_never_raises_the_host_resident_estimate() {
        // Within the offloading regime only. `Some(0)` is a different model —
        // "run on the CPU" — priced without the GPU host overhead, so it is
        // not the zero end of this ladder; see the test below.
        for backend in [GpuBackend::Metal, GpuBackend::Cuda] {
            for file_mb in [500u64, 2_000, 8_000, 20_000] {
                let mut previous = u64::MAX;
                for layers in [Some(1), Some(4), Some(12), Some(40), Some(999), None] {
                    let resident = resident_mb_from_file_mb(file_mb, backend.clone(), layers);
                    assert!(
                        resident <= previous,
                        "a {file_mb} MB file on {backend:?} needed {resident} MB of host RAM \
                         with gpu_layers={layers:?}, more than the {previous} MB it needed with \
                         fewer layers offloaded — weights move to VRAM, they don't duplicate",
                    );
                    previous = resident;
                }
            }
        }
    }

    #[test]
    fn the_cpu_only_estimate_omits_the_host_overhead_the_offload_estimate_charges() {
        // Not a monotonicity break so much as two different price lists: the
        // CPU-only branch charges weights alone (line 121/132), while any
        // offload adds GPU_HOST_OVERHEAD_MB for KV + compute scratch + the
        // CPU-mapped metadata buffer. Those costs exist on a CPU-only load
        // too, so the CPU estimate is the *less* conservative of the two, and
        // for a small model, offloading a single layer can raise the estimate
        // rather than lower it. Pinned because admission reads these numbers:
        // if the CPU branch ever starts charging overhead, this is the test
        // that says the relationship changed on purpose.
        let cpu_only = resident_mb_from_file_mb(500, GpuBackend::Metal, Some(0));
        let one_layer_offloaded = resident_mb_from_file_mb(500, GpuBackend::Metal, Some(1));
        assert_eq!(cpu_only, 500, "CPU-only is priced at the weights alone");
        assert!(
            one_layer_offloaded > cpu_only,
            "expected the offload branch's fixed host overhead to dominate for a small model",
        );
    }

    #[test]
    fn onnx_bundle_estimate_includes_external_weights_and_never_assumes_metal_offload() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("genai_config.json"), b"{}").unwrap();
        let graph = directory.path().join("model.onnx");
        std::fs::write(&graph, b"graph").unwrap();
        std::fs::File::create(directory.path().join("model.onnx.data"))
            .unwrap()
            .set_len(600 * 1024 * 1024)
            .unwrap();
        assert!(estimate_resident_mb_for_path_offloaded(directory.path(), None) >= 600);
        assert!(estimate_resident_mb_for_path_offloaded(&graph, None) >= 600);
        #[cfg(unix)]
        {
            let external = tempfile::tempdir().unwrap();
            let weights = external.path().join("weights.data");
            let linked = directory.path().join("model.onnx.data");
            std::fs::rename(&linked, &weights).unwrap();
            std::os::unix::fs::symlink(&weights, &linked).unwrap();
            assert!(estimate_resident_mb_for_path_offloaded(directory.path(), None) >= 600);
        }
    }

    #[test]
    fn a_missing_file_is_estimated_at_the_floor_rather_than_free() {
        // `file_mb_of` reports 0 for a path it can't stat. That must not read
        // as "this model costs nothing" and wave the load through admission.
        let absent = std::path::Path::new("/nonexistent/model-that-was-never-downloaded.gguf");
        assert!(
            estimate_resident_mb_for_path(absent) >= 256,
            "an unreadable model file must still be charged the minimum estimate",
        );
    }

    #[test]
    fn worse_pressure_never_raises_the_context_budget() {
        use MachineMemoryTier::*;
        for tier in [
            MobileConstrained,
            DesktopConstrained,
            DesktopMainstream,
            DesktopPower,
            Workstation,
        ] {
            for multimodal in [false, true] {
                let mut previous = u32::MAX;
                for pressure in [
                    MemoryPressureLevel::Normal,
                    MemoryPressureLevel::Constrained,
                    MemoryPressureLevel::Severe,
                    MemoryPressureLevel::Emergency,
                ] {
                    let budget =
                        effective_context_budget(tier, pressure, multimodal).max_context_tokens;
                    assert!(
                        budget <= previous,
                        "{tier:?} under {pressure:?} (multimodal={multimodal}) allowed {budget} \
                         tokens, more than the {previous} it allowed under lighter pressure",
                    );
                    assert!(
                        budget >= 2_048,
                        "{tier:?} under {pressure:?} shrank the context to {budget}, below the \
                         floor a session needs to be usable at all",
                    );
                    previous = budget;
                }
            }
        }
    }

    #[test]
    fn multimodal_context_budget_is_lower_than_text_only() {
        let text_only = effective_context_budget(
            MachineMemoryTier::DesktopPower,
            MemoryPressureLevel::Normal,
            false,
        );
        let multimodal = effective_context_budget(
            MachineMemoryTier::DesktopPower,
            MemoryPressureLevel::Normal,
            true,
        );
        assert!(multimodal.max_context_tokens < text_only.max_context_tokens);
    }
}
