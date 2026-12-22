#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Event, Model, Priority, Runtime,
    model::ThinkingMode,
    planning::{GpuPermitScope, PrefillPolicy},
};
use serde_json::{Value, json};
use std::env;
use std::time::{Duration, Instant};

#[test]
fn existing_permit_settings_still_control_only_generation() -> gen2::Result<()> {
    use GpuPermitScope::*;
    let off = Runtime::builder().build()?;
    assert_eq!(off.gpu_permit_scope(), Off);
    assert!(off.gpu_permit_stats().is_none());
    for enabled in [false, true] {
        let rt = Runtime::builder()
            .gpu_permit_scope(GenerationAndRetrieval)
            .shared_gpu_permit(enabled)
            .build()?;
        assert_eq!(
            rt.gpu_permit_scope(),
            if enabled { Generation } else { Off }
        );
        assert_eq!(rt.gpu_permit_stats().is_some(), enabled);
    }
    Ok(())
}

#[test]
#[ignore = "requires GPU offload, GEN2_TEST_EMBEDDER and GEN2_TEST_RERANKER"]
fn retrieval_grants_follow_native_batches() -> gen2::Result<()> {
    let rt = Runtime::builder()
        .gpu_permit_scope(GpuPermitScope::GenerationAndRetrieval)
        .build()?;
    let embed = rt.load_embedder(env::var_os("GEN2_TEST_EMBEDDER").unwrap())?;
    let rank = rt.load_reranker(env::var_os("GEN2_TEST_RERANKER").unwrap())?;
    let stats = || {
        let stats = rt.gpu_permit_stats().unwrap();
        assert!(!stats.busy && stats.waiters == 0);
        stats
    };
    assert_eq!(stats().grants, 0);
    let vectors = embed.embed(["apple"; 17])?;
    let first = stats();
    let results = rank.rerank("apple", ["apple pie", "railway", "bicycle"])?;
    let second = stats();
    println!("embedding {first:?}\nranking {second:?}");
    assert_eq!(vectors.len(), 17);
    assert_eq!(results[0].index, 0);
    assert_eq!(first.grants, 3);
    assert_eq!(first.retrieval_grants, 3);
    assert_eq!(second.grants, 6);
    assert_eq!(second.retrieval_grants, 6);
    assert!(embed.embed_one("bad\0input").is_err());
    assert!(rank.rerank("bad\0query", ["apple"]).is_err());
    assert_eq!(stats().grants, 6);
    assert_eq!(embed.embed_one("apple")?.len(), vectors[0].len());
    assert_eq!(rank.rerank("apple", ["apple pie"])?.len(), 1);
    assert_eq!(stats().grants, 8);
    Ok(())
}

fn foreground(model: &Model) -> gen2::Result<Value> {
    let input = format!(
        "Repeat this sequence. Respond with only the sequence.\n{}",
        ["apple"; 16].join(" ")
    );
    let start = Instant::now();
    let mut stream = model
        .generate(input)
        .reasoning(ThinkingMode::Off)
        .priority(Priority::Foreground)
        .greedy()
        .max_tokens(4)
        .stream()?;
    let visible = loop {
        if let Event::TextDelta(text) = stream.next().expect("missing text")?
            && !text.is_empty()
        {
            break start.elapsed().as_micros();
        }
    };
    let response = stream.finish()?;
    let finished = start.elapsed().as_micros();
    assert_eq!(response.text(), "apple apple apple apple");
    let report = response.execution_report().unwrap();
    assert_eq!(report.completion_tokens, Some(4));
    Ok(json!({"visible_us":visible,"finished_us":finished,
        "prompt":report.prompt_tokens,"output":report.completion_tokens,"queue_us":report.queue_delay_us}))
}

#[test]
#[ignore = "requires Qwen3 0.6B, Qwen3 Embedding, BGE and GEN2_RETRIEVAL_PERMIT"]
fn foreground_during_retrieval() -> gen2::Result<()> {
    let scope = match env::var("GEN2_RETRIEVAL_PERMIT").unwrap().as_str() {
        "true" => GpuPermitScope::GenerationAndRetrieval,
        "false" => GpuPermitScope::Off,
        "multimodal" => GpuPermitScope::Multimodal,
        _ => panic!("expected true, false or multimodal"),
    };
    let shared = scope != GpuPermitScope::Off;
    let rt = Runtime::builder()
        .gpu_permit_scope(scope)
        .max_active_sessions(1)
        .include_meta(false)
        .prefill_policy(PrefillPolicy::FirstText)
        .reuse_one_shot_contexts(true)
        .execution_history(8)
        .resident_memory_budget_mb(8192)
        .build()?;
    let model = rt
        .load_with(env::var_os("PIO_TEST_MODEL").unwrap())
        .context(4096)
        .load()?;
    assert!(
        model
            .info()
            .offload
            .as_ref()
            .is_some_and(|gpu| gpu.on_gpu())
    );
    let embed = rt.load_embedder(env::var_os("GEN2_TEST_EMBEDDER").unwrap())?;
    let rank = rt.load_reranker(env::var_os("GEN2_TEST_RERANKER").unwrap())?;
    let texts = vec!["apple".to_string(); 384];
    let docs = vec!["apple pie".to_string(); 192];
    let query = "apple";
    let vector = embed.embed_one("apple")?;
    let score = rank.rerank(query, ["apple pie"])?[0].score;
    foreground(&model)?;
    let idle: Vec<_> = (0..10)
        .map(|_| foreground(&model))
        .collect::<gen2::Result<_>>()?;
    let settle = Instant::now();
    while rt.stats().active_sessions > 0 || rt.gpu_permit_stats().is_some_and(|s| s.busy) {
        assert!(settle.elapsed() < Duration::from_secs(5));
        std::thread::yield_now();
    }
    let before = rt.gpu_permit_stats();
    let resident = rt.working_memory_reserved_mb();
    let embedding = embed.memory_plan(&texts);
    let ranking = rank.memory_plan(query, &docs);
    let expected = embedding.peak_mb + ranking.peak_mb;
    let inspection = rt.inspect_resources(&[embedding.additional_mb(), ranking.additional_mb()])?;
    assert!(inspection.allows());
    assert_eq!(
        inspection.projected_ledger_mb,
        Some(expected + model.memory_plan().unwrap().total_mb)
    );
    let start = Instant::now();
    let (busy, embedding_us, ranking_us) = std::thread::scope(|scope| -> gen2::Result<_> {
        let a = scope.spawn(|| (embed.embed(&texts), start.elapsed().as_micros()));
        let b = scope.spawn(|| (rank.rerank(query, &docs), start.elapsed().as_micros()));
        while rt.working_memory_reserved_mb() < expected {
            assert!(
                !a.is_finished() && !b.is_finished() && start.elapsed() < Duration::from_secs(10)
            );
            std::thread::sleep(Duration::from_micros(100));
        }
        assert_eq!(rt.admission_ledger()?.utility_reserved_mb, expected);
        std::thread::sleep(Duration::from_millis(20));
        let mut busy = Vec::new();
        for _ in 0..10 {
            let mut row = foreground(&model)?;
            row["both_running"] = json!(!a.is_finished() && !b.is_finished());
            row["retrieval_grants"] = json!(rt.gpu_permit_stats().map(|s| s.retrieval_grants));
            busy.push(row);
        }
        let (vectors, embedding_us) = a.join().unwrap();
        let (scores, ranking_us) = b.join().unwrap();
        let vectors = vectors?;
        assert_eq!(vectors.len(), texts.len());
        for item in vectors {
            assert_eq!(item.len(), vector.len());
            let dot: f32 = vector.iter().zip(item).map(|(x, y)| x * y).sum();
            assert!((dot - 1.0).abs() < 0.001);
        }
        let scores = scores?;
        assert_eq!(scores.len(), docs.len());
        for (index, item) in scores.iter().enumerate() {
            assert_eq!(item.index, index);
            assert!((item.score - score).abs() < 0.001);
        }
        Ok((busy, embedding_us, ranking_us))
    })?;
    assert_eq!(rt.working_memory_reserved_mb(), resident);
    let after = rt.gpu_permit_stats();
    if shared {
        let stats = after.unwrap();
        assert!(stats.contended_grants > 0);
        assert_eq!(
            stats.retrieval_grants - before.unwrap().retrieval_grants,
            48 + 192
        );
        assert!(stats.grants >= before.unwrap().grants + 48 + 192 + 10);
        assert!(!stats.busy && stats.waiters == 0);
    } else {
        assert!(after.is_none());
    }
    println!(
        "measure {}",
        json!({"shared":shared, "before":before, "after":after,
        "idle":idle, "busy":busy, "embedding_us":embedding_us, "ranking_us":ranking_us,
        "device":format!("{:?}", model.info().offload),"native":env!("GEN2_LLAMA_REVISION"),
        "scope":rt.gpu_permit_scope(),"utility_peak_mb":expected,"texts":texts.len(),"documents":docs.len(),
        "debug":cfg!(debug_assertions)})
    );
    Ok(())
}
