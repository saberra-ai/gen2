#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Runtime,
    advanced::runtime::MemoryUsage,
    model::ThinkingMode,
    planning::{Candidate, ContextPolicy, KvType, Task},
};
use std::{env, time::Duration};
use uuid::Uuid;

#[test]
#[cfg(target_os = "macos")]
fn live_usage_reports_resident_footprint_and_heap() {
    let usage = MemoryUsage::read();
    assert!(usage.resident_bytes.unwrap() > 0);
    assert!(usage.footprint_bytes.unwrap() > 0);
    assert!(usage.heap_used_bytes.unwrap() > 0);
    assert!(usage.heap_allocated_bytes >= usage.heap_used_bytes);
}

#[test]
#[ignore = "requires PIO_TEST_MODEL and GEN2_FIRST_TEXT_MODEL from embedded models.json"]
fn reviewed_kv_selection_and_native_memory() -> gen2::Result<()> {
    let path = env::var_os("PIO_TEST_MODEL").unwrap();
    let name = env::var("GEN2_FIRST_TEXT_MODEL").unwrap();
    let pins: serde_json::Value =
        serde_json::from_str(include_str!("../benches/fixtures/embedded/models.json")).unwrap();
    let digest = hex::decode(pins[&name]["sha256"].as_str().unwrap())
        .unwrap()
        .try_into()
        .unwrap();
    let task = Uuid::from_u128(130);
    let mut reviewed = vec![];
    let mut charges = vec![];
    for (id, kv) in [("full", KvType::F16), ("compact", KvType::Q8)] {
        let candidate = Candidate::verified_local(id, &path, digest)?
            .gpu_layers(29)
            .kv_type(kv);
        let mut before = None;
        for dynamic in [false, true] {
            let rt = Runtime::builder()
                .dynamic_kv(dynamic)
                .max_active_sessions(1)
                .build()?;
            let request = rt.auto().candidates([candidate.clone()]).context(4096);
            let preview = request.plan()?;
            let estimate = preview.explanation().candidates[0]
                .admission
                .as_ref()
                .unwrap()
                .snapshot
                .memory
                .clone();
            assert!(rt.inspect_resources(&[estimate.total_mb])?.allows());
            let base = MemoryUsage::read();
            let mut peak = base;
            let mut samples = 0;
            let (model, answers) = std::thread::scope(|scope| {
                let work = scope.spawn(|| -> gen2::Result<_> {
                    let model = preview.load()?;
                    let mut answers = Vec::new();
                    for word in ["apple", "blue", "winter", "river"] {
                        let request = model
                            .generate(format!(
                                "Repeat the following word, and nothing else: {word}"
                            ))
                            .greedy()
                            .reasoning(ThinkingMode::Off)
                            .max_tokens(12);
                        assert_eq!(
                            request.explain_blocking_schedule().context_policy
                                == Some(ContextPolicy::DemandSized),
                            dynamic
                        );
                        let response = request.run()?;
                        assert!(response.usage().completion_tokens > 0);
                        answers.push(
                            response.text().trim().trim_end_matches('.').to_lowercase() == word,
                        );
                    }
                    Ok((model, answers))
                });
                while !work.is_finished() {
                    let usage = MemoryUsage::read();
                    peak.resident_bytes = peak.resident_bytes.max(usage.resident_bytes);
                    peak.footprint_bytes = peak.footprint_bytes.max(usage.footprint_bytes);
                    peak.device_bytes = peak.device_bytes.max(usage.device_bytes);
                    peak.heap_used_bytes = peak.heap_used_bytes.max(usage.heap_used_bytes);
                    peak.heap_allocated_bytes =
                        peak.heap_allocated_bytes.max(usage.heap_allocated_bytes);
                    samples += 1;
                    std::thread::sleep(Duration::from_millis(2));
                }
                work.join().unwrap()
            })?;
            assert!(samples > 0);
            assert_eq!(rt.admission_ledger()?.total_mb, Some(estimate.total_mb));
            assert_eq!(model.info().offload.unwrap().layers, 29);
            let after = MemoryUsage::read();
            eprintln!(
                "KV_TRIAL {}",
                serde_json::json!({
                    "model": name, "kv": id, "dynamic": dynamic, "estimate": estimate,
                    "samples": samples, "base": base, "peak":peak, "after":after, "passes": answers,
                })
            );
            if let (Some(start), Some(peak)) = (base.device_bytes, peak.device_bytes) {
                assert!(peak > start);
                assert!(peak - start <= estimate.total_mb * (1 << 20));
            }
            if dynamic {
                assert_eq!(before.as_ref(), Some(&answers));
            } else {
                reviewed.push(candidate.clone().reviewed_workload(
                    task,
                    &model,
                    &[(0, answers[0]), (1, answers[1])],
                    &[(2, answers[2]), (3, answers[3])],
                )?);
                charges.push(estimate.total_mb);
                before = Some(answers);
            }
            rt.evict(&model)?;
            assert_eq!(rt.admission_ledger()?.total_mb, Some(0));
        }
    }
    assert!(charges[1] < charges[0]);
    let rt = Runtime::builder()
        .max_active_sessions(1)
        .catalog(reviewed)
        .build()?;
    let select = || rt.auto().task(Task::Workload(task)).min_quality(100);
    let plan = select().context(4096).memory_budget_mb(charges[1]).plan()?;
    assert_eq!(plan.explanation().selected(), Some("compact"));
    assert!(select().context(2048).plan().is_err());
    assert!(
        select()
            .context(4096)
            .memory_budget_mb(charges[1])
            .kv_type(KvType::F16)
            .plan()
            .is_err()
    );
    let model = plan.load()?;
    assert_eq!(model.memory_plan().unwrap().total_mb, charges[1]);
    Ok(())
}
