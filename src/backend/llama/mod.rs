//! llama-cpp-2 inference backend.

mod bundle;
#[cfg(feature = "llama-dflash2")]
mod dflash2;
pub mod embedder;
pub(crate) mod engine;
/// iOS runtime memory-budgeting (jetsam-aware load preflight).
///
/// The module compiles on every platform so its PURE helpers (headroom math,
/// quant/param ceiling) can be unit-tested off-iOS, but the iOS FFI
/// (`os_proc_available_memory`) and the `preflight_ios` entry point are
/// individually `#[cfg(target_os = "ios")]`-gated, and the loader only *calls*
/// them under `#[cfg(target_os = "ios")]`. Off-iOS nothing here runs, so
/// desktop/flagship behavior is byte-identical; the helpers are dead code off
/// iOS (silenced below).
#[cfg_attr(not(target_os = "ios"), allow(dead_code))]
mod ios_memory;
pub mod llama_config;
pub(crate) mod loader;
mod media;
mod puller;
mod session;
mod tokenizer_adapter;

pub use bundle::ModelBundle;
pub use engine::Engine;
pub use puller::TokenPuller;
pub(crate) use session::{DecodeState, SessionCtxCell};
pub use session::{Session, SpareContext};

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) fn arm_batch_identity() -> &'static str {
    // SAFETY: Both ggml queries read compile-time feature bits and require no backend initialization.
    let (i8mm, dotprod) = unsafe {
        (
            llama_cpp_sys_2::ggml_cpu_has_matmul_int8(),
            llama_cpp_sys_2::ggml_cpu_has_dotprod(),
        )
    };
    if i8mm != 0 {
        ":arm-batch-8x8-v1"
    } else if dotprod != 0 {
        ":arm-batch-8x4-v1"
    } else {
        ":arm-batch-generic-v1"
    }
}

fn timed<T>(phase: crate::planning::NativePhase, work: impl FnOnce() -> T) -> T {
    timed_submission(phase, |_| (work(), None))
}

fn timed_submission<T>(
    phase: crate::planning::NativePhase,
    work: impl FnOnce(bool) -> (T, Option<u64>),
) -> T {
    use crate::planning::NativeRecorder;
    let debug = tracing::enabled!(target: "gen2::llama::blocking", tracing::Level::DEBUG);
    if !debug && !NativeRecorder::active() {
        return work(false).0;
    }
    let start = std::time::Instant::now();
    let (result, submitted_tokens) = work(true);
    let elapsed_us = start.elapsed().as_micros().try_into().unwrap_or(u64::MAX);
    NativeRecorder::observe(phase, elapsed_us, submitted_tokens);
    if debug {
        tracing::debug!(target: "gen2::llama::blocking", phase = phase.as_str(), elapsed_us);
    }
    result
}
