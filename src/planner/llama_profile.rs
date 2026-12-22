use crate::api::FileModelInfo;
use crate::engine::Settings;
use crate::hardware::{GpuBackend, HardwareProfile, platform_defaults};

/// Fill unset llama.cpp execution settings for a single resident context.
/// Pass the returned settings to the runtime before loading the model.
/// Explicit overrides, including CPU-only execution, and sampling are preserved.
///
/// Metal shares the host budget. For dedicated GPUs this estimates placement
/// with equal-sized blocks after reserving context and scratch space. Unknown
/// VRAM falls back to CPU. Runtime admission and native attention capability
/// checks still apply. These are initial estimates, not measured throughput.
pub fn llama_settings(
    model: &FileModelInfo,
    hw: &HardwareProfile,
    mut settings: Settings,
) -> Settings {
    let defaults = platform_defaults(hw).system;
    let system = &mut settings.system;
    let context = *system.ctx_size.get_or_insert_with(|| {
        defaults
            .ctx_size
            .unwrap_or(4096)
            .min(model.max_context(hw))
            .max(1)
    });
    let total = model
        .metadata
        .block_count
        .and_then(|n| u32::try_from(n).ok())
        .filter(|&n| n > 0)
        .and_then(|n| n.checked_add(1)); // Include the output layer.
    let layers = *system.gpu_layers.get_or_insert_with(|| {
        let Some(total) = total else { return 0 };
        if crate::hardware::is_ios_simulator() || model.file_bytes == 0 {
            return 0;
        }
        let required = model.memory_needed(context);
        match hw.gpu_backend {
            GpuBackend::Cpu => 0,
            GpuBackend::Metal => {
                if required <= hw.inference_budget_bytes() {
                    total
                } else {
                    0
                }
            }
            GpuBackend::Cuda | GpuBackend::Vulkan => {
                let overhead = required.saturating_sub(model.file_bytes);
                let available = hw.vram_bytes.saturating_sub(overhead).min(model.file_bytes);
                (u128::from(available) * u128::from(total) / u128::from(model.file_bytes)) as u32
            }
        }
    });
    let cores = defaults.threads.unwrap_or(1);
    // Full offload leaves the CPU mostly dispatching work during decode.
    let fully_offloaded = total.is_some_and(|n| layers >= n);
    system
        .threads
        .get_or_insert(if fully_offloaded { cores.min(4) } else { cores });
    system.threads_batch.get_or_insert(cores);
    system.batch_size.get_or_insert_with(|| {
        let draft = system
            .dflash2
            .as_ref()
            .map_or(0, |d| d.max_tokens.saturating_add(1));
        defaults
            .batch_size
            .unwrap_or(512)
            .min(context)
            .max(u32::try_from(draft).unwrap_or(u32::MAX))
    });
    // True selects llama.cpp's graph-aware Auto policy, including for Q8 KV.
    system.flash_attn.get_or_insert(true);
    settings
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(backend: GpuBackend) -> (FileModelInfo, HardwareProfile) {
        let model = FileModelInfo::from_metadata(
            4 << 30,
            crate::types::ModelMetadata {
                block_count: Some(15),
                context_length: Some(4096),
                ..Default::default()
            },
            false,
        );
        (
            model,
            HardwareProfile {
                gpu_backend: backend,
                total_ram_bytes: 32 << 30,
                cpu_cores: 12,
                vram_bytes: 0,
            },
        )
    }

    #[test]
    fn cpu_and_unknown_vram_stay_on_host() {
        for backend in [GpuBackend::Cpu, GpuBackend::Vulkan] {
            let (model, hw) = fixture(backend);
            let s = llama_settings(&model, &hw, Settings::default()).system;
            assert_eq!(s.gpu_layers, Some(0));
            assert_eq!(s.threads, Some(8));
            assert_eq!(s.ctx_size, Some(4096));
        }
    }

    #[test]
    fn dedicated_gpu_reserves_context_and_metal_shares_host_memory() {
        if crate::hardware::is_ios_simulator() {
            return;
        }
        let (model, mut hw) = fixture(GpuBackend::Cuda);
        hw.vram_bytes = model.memory_needed(4096) - model.file_bytes / 2;
        // Fix the context used to charge KV. An unset window would shrink
        // when the dedicated GPU cannot hold all weights.
        let mut requested = Settings::default();
        requested.system.ctx_size = Some(4096);
        let partial = llama_settings(&model, &hw, requested).system;
        assert_eq!(partial.ctx_size, Some(4096));
        assert_eq!(partial.gpu_layers, Some(8));
        assert_eq!(partial.threads, Some(8));
        hw.gpu_backend = GpuBackend::Metal;
        hw.vram_bytes = 0;
        let full = llama_settings(&model, &hw, Settings::default()).system;
        assert_eq!(full.gpu_layers, Some(16));
        assert_eq!((full.threads, full.threads_batch), (Some(4), Some(8)));
        assert_eq!(full.flash_attn, Some(true));
    }

    #[test]
    fn preserves_overrides_and_sampling() {
        let (model, hw) = fixture(GpuBackend::Metal);
        let mut s = Settings::default();
        s.system.gpu_layers = Some(0);
        s.system.threads = Some(2);
        s.system.flash_attn = Some(false);
        s.sampling.temperature = Some(0.0);
        let tuned = llama_settings(&model, &hw, s);
        assert_eq!(tuned.system.gpu_layers, Some(0));
        assert_eq!(tuned.system.threads, Some(2));
        assert_eq!(tuned.system.flash_attn, Some(false));
        assert_eq!(tuned.sampling.temperature, Some(0.0));
    }
}
