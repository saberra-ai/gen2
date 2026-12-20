use super::{Result, Runtime, host, owners, record};
use gen2::advanced::ownership;
use llama_cpp_2::{
    llama_backend::LlamaBackend,
    model::{LlamaModel, params::LlamaModelParams},
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{env, fs::File, io::Read, time::Instant};

pub(super) fn run() -> Result<()> {
    let mut args = env::args().skip(2);
    let mode = args
        .next()
        .ok_or("expected inspect, vocab, native or managed")?;
    let cycles: u32 = args.next().ok_or("expected cycle count")?.parse()?;
    if cycles == 0 || args.next().is_some() || env::var("GEN2_SOAK_HEAP").as_deref() != Ok("1") {
        return Err("expected GEN2_SOAK_HEAP=1 and a positive cycle count".into());
    }
    let path = env::var("PIO_TEST_MODEL")?;
    let mut hash = Sha256::new();
    let mut bytes = 0u64;
    {
        let mut source = File::open(&path)?;
        let mut buffer = [0; 16384];
        loop {
            let n = source.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            hash.update(&buffer[..n]);
            bytes += n as u64;
        }
    }
    let id = uuid::Uuid::new_v4();
    println!(
        "{}",
        json!({"run_id":id,"reload_only":mode,"cycles":cycles,
        "model_sha256":hex::encode(hash.finalize()),"model_bytes":bytes,
        "native":env!("GEN2_LLAMA_REVISION"),"debug":cfg!(debug_assertions)})
    );

    let sample =
        |cycle, elapsed: std::time::Duration, operation: serde_json::Value| -> Result<()> {
            let (rss, high, descriptors, threads) = host()?;
            record(
                json!({"run_id":id,"cycle":cycle,"operation_us":elapsed.as_micros(),
            "operation":operation,"owners":owners(),"rss_kib":rss,"peak_rss_kib":high,
            "descriptors":descriptors,"threads":threads}),
                true,
            )
        };
    match mode.as_str() {
        "native" | "vocab" => {
            let mut backend = LlamaBackend::init()?;
            backend.void_logs();
            let params = LlamaModelParams::default()
                .with_use_mlock(true)
                .with_n_gpu_layers(0)
                .with_vocab_only(mode == "vocab");
            for cycle in 0..=cycles {
                let start = Instant::now();
                let model = LlamaModel::load_from_file(&backend, &path, &params)?;
                let vocab = model.n_vocab();
                assert!(vocab > 0);
                drop(model);
                sample(
                    cycle,
                    start.elapsed(),
                    json!({
                        "n_vocab":vocab, "vocab_only":params.vocab_only(), "gpu_layers":params.n_gpu_layers()
                    }),
                )?;
            }
        }
        "inspect" | "managed" => {
            let runtime = Runtime::builder().resident_memory_budget_mb(4096).build()?;
            let model = if mode == "managed" {
                Some(
                    runtime
                        .load_with(&path)
                        .context(2048)
                        .gpu_layers(0)
                        .load()?,
                )
            } else {
                None
            };
            for cycle in 0..=cycles {
                let start = Instant::now();
                let (charge, offload) = if let Some(model) = &model {
                    runtime.preload(model)?;
                    let placement = model.info().offload.unwrap();
                    assert_eq!(placement.layers, 0);
                    let total = runtime.admission_ledger()?.total_mb.unwrap();
                    assert!((1..=4096).contains(&total));
                    runtime.evict(model)?;
                    (Some(total), Some(placement))
                } else {
                    assert_eq!(
                        runtime.inspect_local_admission(&path)?.ledger.total_mb,
                        Some(0)
                    );
                    (None, None)
                };
                let elapsed = start.elapsed();
                let idle = runtime.admission_ledger()?.total_mb;
                assert_eq!(idle, Some(0));
                assert_eq!(runtime.stats().resident_models, 0);
                sample(
                    cycle,
                    elapsed,
                    json!({
                        "resident_mb":charge,"offload":offload,"idle_mb":idle
                    }),
                )?;
            }
        }
        _ => return Err("expected inspect, vocab, native or managed".into()),
    }
    for (name, count) in ownership::snapshot() {
        assert_eq!(count.created, count.released, "{name}");
    }
    let (rss, high, descriptors, threads) = host()?;
    record(
        json!({"run_id":id,"teardown":true,"owners":owners(),"rss_kib":rss,
        "peak_rss_kib":high,"descriptors":descriptors,"threads":threads}),
        true,
    )
}
