#![cfg(all(feature = "backend-llamacpp", target_os = "macos"))]

#[path = "support/metal.rs"]
mod metal;

use gen2::{Runtime, planning::KvType};
use llama_cpp_2::{
    context::params::{KvCacheType, LlamaContextParams},
    llama_backend::LlamaBackend,
    llama_batch::LlamaBatch,
    model::{AddBos, LlamaModel, params::LlamaModelParams},
};

#[test]
#[ignore = "requires a fresh macOS process and a local Metal PIO_TEST_MODEL"]
fn metal_allocation_lifetime() {
    let path = std::path::PathBuf::from(std::env::var_os("PIO_TEST_MODEL").unwrap());
    let allocated = metal::allocation_probe();
    let sample = |phase: &str| {
        let bytes = allocated().unwrap();
        println!("allocation {phase} {bytes}");
        bytes
    };
    let kind = match std::env::var("GEN2_METAL_KV").unwrap().as_str() {
        "f16" => KvType::F16,
        "q8" => KvType::Q8,
        _ => panic!("set GEN2_METAL_KV to f16 or q8"),
    };
    sample("initial");
    match std::env::var("GEN2_METAL_PATH").unwrap().as_str() {
        "short" => direct(&path, kind, 8, sample),
        "long" => direct(&path, kind, 32, sample),
        "runtime" => managed(&path, kind, sample).unwrap(),
        _ => panic!("set GEN2_METAL_PATH to short, long or runtime"),
    }
}

fn direct(path: &std::path::Path, kind: KvType, words: usize, sample: impl Fn(&str) -> usize) {
    let kv = match kind {
        KvType::F16 => KvCacheType::F16,
        KvType::Q8 => KvCacheType::Q8_0,
    };
    let backend = LlamaBackend::init().unwrap();
    sample("backend");
    assert!(backend.supports_gpu_offload());
    assert!(!llama_cpp_2::list_llama_ggml_backend_devices().is_empty());
    sample("devices");
    for _ in 0..3 {
        let model =
            LlamaModel::load_from_file(&backend, path, &LlamaModelParams::default()).unwrap();
        let loaded = sample("loaded");
        let params = LlamaContextParams::default()
            .with_type_k(kv)
            .with_type_v(kv)
            .with_n_batch(64)
            .with_n_ubatch(64)
            .with_n_ctx(std::num::NonZeroU32::new(512));
        let mut ctx = model.new_context(&backend, params).unwrap();
        sample("context");
        let mut batch = LlamaBatch::new(512, 1);
        let tokens = model
            .str_to_token(&" hello".repeat(words), AddBos::Always)
            .unwrap();
        println!("prompt_tokens {}", tokens.len());
        batch.add_sequence(&tokens, 0, false).unwrap();
        ctx.decode(&mut batch).unwrap();
        sample("prompt");
        for pos in tokens.len()..tokens.len() + 7 {
            let (id, logit) = ctx
                .get_logits()
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();
            assert!(logit.is_finite());
            batch.clear();
            batch
                .add(
                    llama_cpp_2::token::LlamaToken(id as i32),
                    pos as i32,
                    &[0],
                    true,
                )
                .unwrap();
            ctx.decode(&mut batch).unwrap();
            if pos == tokens.len() {
                sample("first_step");
            }
        }
        sample("decoded");
        drop((batch, ctx));
        sample("context_dropped");
        drop(model);
        assert!(sample("model_dropped") < loaded);
    }
    drop(backend);
    sample("backend_dropped");
}

fn managed(
    path: &std::path::Path,
    kind: KvType,
    sample: impl Fn(&str) -> usize,
) -> gen2::Result<()> {
    for _ in 0..3 {
        let runtime = Runtime::builder().resident_memory_budget_mb(9216).build()?;
        sample("runtime");
        let model = runtime.load_with(path).context(512).kv_type(kind).load()?;
        assert!(model.info().offload.is_some_and(|d| d.on_gpu()));
        let loaded = sample("loaded");
        let reply = model
            .generate("Reply with the single word hello.")
            .max_tokens(8)
            .temperature(0.)
            .run()?;
        assert!(!reply.text().is_empty());
        sample("decoded");
        runtime.evict(&model)?;
        assert_eq!(runtime.admission_ledger()?.total_mb, Some(0));
        assert!(sample("evicted") < loaded);
        drop((reply, model, runtime));
        sample("runtime_dropped");
    }
    Ok(())
}
