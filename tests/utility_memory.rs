#![cfg(feature = "backend-llamacpp")]

use gen2::{Runtime, planning::MemoryPeaks};
use std::sync::Barrier;
use std::time::Duration;

const MIB: u64 = 1 << 20;

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| {
        x.iter()
            .zip(y)
            .map(|(&u, &v)| f64::from(u) * f64::from(v))
            .sum::<f64>()
    };
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

#[cfg(target_os = "macos")]
fn allocation_probe() -> impl Fn() -> Option<usize> {
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions};

    let device = MTLCreateSystemDefaultDevice().expect("requires Metal on macOS");
    let before = device.currentAllocatedSize();
    let size = 4 * MIB as usize;
    let buffer = device
        .newBufferWithLength_options(size, MTLResourceOptions::StorageModeShared)
        .unwrap();
    let delta = device.currentAllocatedSize().checked_sub(before).unwrap();
    assert!(delta >= size);
    drop(buffer);
    println!("device {} probe_bytes={delta}", device.name());
    move || Some(device.currentAllocatedSize())
}

#[cfg(not(target_os = "macos"))]
fn allocation_probe() -> impl Fn() -> Option<usize> {
    || None
}

#[test]
#[ignore = "requires GEN2_TEST_EMBEDDER and GEN2_TEST_RERANKER GGUFs"]
fn concurrent_utility_peaks() -> gen2::Result<()> {
    let allocated = allocation_probe();
    let runtime = Runtime::builder().resident_memory_budget_mb(4096).build()?;
    let embedder = runtime.load_embedder(std::env::var_os("GEN2_TEST_EMBEDDER").unwrap())?;
    let reranker = runtime.load_reranker(std::env::var_os("GEN2_TEST_RERANKER").unwrap())?;
    let loaded = allocated();
    let texts: Vec<_> = ["apple", "railway"]
        .into_iter()
        .cycle()
        .take(512)
        .map(String::from)
        .collect();
    let query = "Where did the cat sleep?";
    let docs: Vec<_> = ["The cat slept on a chair. ", "Snow fell in the mountains. "]
        .into_iter()
        .cycle()
        .take(8)
        .map(|s| s.repeat(4096))
        .collect();
    let embed = embedder.memory_plan(&texts);
    let rank = reranker.memory_plan(query, &docs);
    assert!(embed.request_mb > 1 && rank.request_mb > 1);
    let resident = embed.resident_mb + rank.resident_mb;
    let expected = embed.peak_mb + embed.request_mb + rank.peak_mb;
    assert_eq!(runtime.working_memory_reserved_mb(), resident);
    let mut peaks = MemoryPeaks::default();
    let mut device_peak = loaded;
    let mut overlap = 0;
    let mut denied = false;
    let mut samples = 0;
    let start = Barrier::new(4);
    let (left, right, scores) = std::thread::scope(|scope| -> gen2::Result<_> {
        let encode = || {
            start.wait();
            embedder.embed(&texts)
        };
        let a = scope.spawn(encode);
        let b = scope.spawn(encode);
        let c = scope.spawn(|| {
            start.wait();
            reranker.rerank(query, &docs)
        });
        start.wait();
        while !a.is_finished() || !b.is_finished() || !c.is_finished() {
            peaks.sample(&runtime)?;
            device_peak = device_peak.max(allocated());
            samples += 1;
            if runtime.working_memory_reserved_mb() == expected {
                overlap += 1;
                if !denied {
                    let excess = 4096 - expected + 1;
                    denied = matches!(
                        runtime.reserve_working_memory(excess),
                        Err(gen2::Error::ResourceLimit { requested_mb }) if requested_mb == excess
                    );
                }
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        Ok((a.join().unwrap()?, b.join().unwrap()?, c.join().unwrap()?))
    })?;
    assert_eq!(runtime.working_memory_reserved_mb(), resident);
    let reference = [
        embedder.embed_one(&texts[0])?,
        embedder.embed_one(&texts[1])?,
    ];
    drop((embedder, reranker));
    assert_eq!(runtime.working_memory_reserved_mb(), 0);
    println!(
        "memory {}",
        serde_json::json!({
            "embedding": embed, "ranking": rank, "expected_mb": expected,
            "peaks": peaks, "metal_loaded": loaded, "metal_peak": device_peak,
            "metal_after": allocated(), "overlap": overlap, "samples": samples, "denied": denied
        })
    );
    assert!(overlap > 0 && denied);
    assert_eq!(peaks.managed_bytes, Some(expected * MIB));
    assert_eq!((left.len(), right.len()), (texts.len(), texts.len()));
    assert!(cosine(&reference[0], &reference[1]) < 0.999);
    for (i, row) in left.iter().chain(&right).enumerate() {
        assert_eq!(row.len(), 768);
        let similarity = cosine(row, &reference[i % 2]);
        assert!(
            similarity > 0.999,
            "wrong vector at {i}, cosine {similarity}"
        );
    }
    assert_eq!(scores.len(), docs.len());
    let mut indices: Vec<_> = scores.iter().map(|s| s.index).collect();
    indices.sort_unstable();
    assert_eq!(indices, (0..docs.len()).collect::<Vec<_>>());
    assert!(scores[..4].iter().all(|s| s.index % 2 == 0));
    assert!(scores[3].score > scores[4].score);
    Ok(())
}
