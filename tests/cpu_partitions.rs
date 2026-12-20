#![cfg(all(
    feature = "backend-llamacpp",
    target_os = "macos",
    target_arch = "aarch64"
))]

use llama_cpp_2::{
    context::params::LlamaContextParams,
    llama_backend::LlamaBackend,
    llama_batch::LlamaBatch,
    model::{LlamaModel, params::LlamaModelParams},
    token::LlamaToken,
};
use std::{env, num::NonZeroU32};

#[test]
#[ignore = "requires a pinned GGUF and Apple silicon with CPU repacking"]
fn cpu_logits_agree_across_prompt_partitions() {
    let path = env::var_os("PIO_TEST_MODEL").unwrap();
    let pins: serde_json::Value =
        serde_json::from_str(include_str!("../benches/fixtures/embedded/models.json")).unwrap();
    let name = env::var("GEN2_FIRST_TEXT_MODEL").unwrap_or_else(|_| "qwen3-0.6b".into());
    assert!(matches!(
        name.as_str(),
        "qwen3-0.6b" | "llama-3.2-3b-instruct"
    ));
    let hash = hex::decode(pins[&name]["sha256"].as_str().unwrap())
        .unwrap()
        .try_into()
        .unwrap();
    gen2::planning::Candidate::verified_local(name, &path, hash).unwrap();
    let backend = LlamaBackend::init().unwrap();
    let model = LlamaModel::load_from_file(
        &backend,
        &path,
        &LlamaModelParams::default()
            .with_n_gpu_layers(0)
            .with_devices(&[])
            .unwrap(),
    )
    .unwrap();
    let params = LlamaContextParams::default()
        .with_n_threads(4)
        .with_n_threads_batch(4)
        .with_n_batch(128)
        .with_n_ctx(NonZeroU32::new(2048));
    let mut ctx = model.new_context(&backend, params).unwrap();
    let mut batch = LlamaBatch::new(128, 1);
    let mut reference = None;
    for widths in [
        &[1; 60][..],
        &[60],
        &[8, 7, 9, 10, 9, 10, 7],
        &[8, 11, 9, 10, 9, 10, 3],
        &[8, 11, 10, 11, 10, 9, 1],
    ] {
        ctx.clear_kv_cache();
        let mut pos = 0;
        for &width in widths {
            batch.clear();
            for _ in 0..width {
                batch
                    .add(LlamaToken(1000 + 53 * pos), pos, &[0], pos == 59)
                    .unwrap();
                pos += 1;
            }
            ctx.decode(&mut batch).unwrap();
        }
        assert_eq!(pos, 60);
        let logits = ctx.get_logits();
        assert!(!logits.is_empty() && logits.iter().all(|v| v.is_finite()));
        let expected = reference.get_or_insert_with(|| logits.to_vec());
        assert_eq!(logits.len(), expected.len());
        let different = logits
            .iter()
            .zip(expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!(
            "widths={widths:?} scores={} different={different}",
            logits.len()
        );
        assert_eq!(different, 0, "prompt partition {widths:?}");
    }
}
