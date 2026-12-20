#![cfg(feature = "backend-llamacpp")]

use gen2::Runtime;
use std::time::Instant;

#[test]
#[ignore = "requires a local GEN2_TEST_EMBEDDER GGUF"]
fn packed_documents_match_independent_embeddings() -> gen2::Result<()> {
    let runtime = Runtime::builder().resident_memory_budget_mb(4096).build()?;
    let model = runtime.load_embedder(std::env::var_os("GEN2_TEST_EMBEDDER").unwrap())?;
    let words = [
        "apple", "book", "water", "red", "house", "car", "forest", "tree",
    ];
    let docs: Vec<_> = words
        .iter()
        .map(|word| format!(" {word}").repeat(384))
        .collect();
    let plan = model.memory_plan(&docs);
    assert_eq!(plan.resident_mb, runtime.working_memory_reserved_mb());
    assert_eq!(model.memory_plan(&[]).peak_mb, plan.resident_mb);
    assert_eq!(
        plan.peak_mb,
        plan.resident_mb + plan.scratch_mb + plan.request_mb
    );
    assert!(plan.scratch_mb > 0 && plan.request_mb > 0);
    println!("memory {}", serde_json::to_string(&plan).unwrap());
    let started = Instant::now();
    let packed = model.embed(&docs)?;
    let packed_ms = started.elapsed().as_millis();
    assert_eq!(runtime.working_memory_reserved_mb(), plan.resident_mb);
    assert_eq!(packed.len(), docs.len());
    let mut lowest = 1.0_f64;
    for (index, (prompt, vector)) in docs.iter().zip(&packed).enumerate() {
        let single = model.embed_one(prompt)?;
        assert!(!vector.is_empty());
        assert_eq!(single.len(), vector.len());
        let dot = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum::<f64>()
        };
        let cosine = dot(&single, vector) / (dot(&single, &single) * dot(vector, vector)).sqrt();
        assert!(cosine > 0.999, "wrong vector at {index}, cosine {cosine}");
        lowest = lowest.min(cosine);
    }
    println!(
        "documents={} width={} packed_ms={packed_ms} min_cosine={lowest}",
        docs.len(),
        packed[0].len()
    );
    drop(model);
    assert_eq!(runtime.working_memory_reserved_mb(), 0);
    Ok(())
}

#[test]
#[ignore = "requires a local GEN2_TEST_RERANKER GGUF"]
fn ranking_releases_work_before_returning_scores() -> gen2::Result<()> {
    let runtime = Runtime::builder().resident_memory_budget_mb(4096).build()?;
    let model = runtime.load_reranker(std::env::var_os("GEN2_TEST_RERANKER").unwrap())?;
    let query = "Where did the cat sleep?";
    let documents =
        ["The cat slept on a chair.", "Snow fell in the mountains."].map(|s| s.repeat(64));
    let plan = model.memory_plan(query, &documents);
    assert_eq!(plan.resident_mb, runtime.working_memory_reserved_mb());
    assert_eq!(model.memory_plan(query, &[]).peak_mb, plan.resident_mb);
    assert_eq!(
        plan.peak_mb,
        plan.resident_mb + plan.scratch_mb + plan.request_mb
    );
    assert!(plan.scratch_mb > 0 && plan.request_mb > 0);
    println!("memory {}", serde_json::to_string(&plan).unwrap());
    let results = model.rerank(query, &documents)?;
    assert_eq!(runtime.working_memory_reserved_mb(), plan.resident_mb);
    drop(model);
    assert_eq!(runtime.working_memory_reserved_mb(), 0);
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].index, 0);
    assert!(results[0].score > results[1].score);
    Ok(())
}
