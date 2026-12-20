use super::*;
use gen2::planning::{KvType, PrefillPolicy};
use std::sync::{Arc, Mutex};
use tracing::{Subscriber, field::Field};
use tracing_subscriber::{Layer, layer::SubscriberExt};

#[derive(Clone, Default)]
struct Allocation(Arc<Mutex<Vec<String>>>);

impl<S: Subscriber> Layer<S> for Allocation {
    fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        if event.metadata().target() == "llama-cpp-2"
            && *event.metadata().level() == tracing::Level::INFO
        {
            event.record(&mut |field: &Field, value: &dyn std::fmt::Debug| {
                if field.name() == "message" {
                    let line = format!("{value:?}");
                    if line.contains("cells,") && line.contains("seqs), K (") {
                        self.0.lock().unwrap().push(line);
                    }
                }
            });
        }
    }
}

#[test]
#[ignore = "requires a pinned Metal GGUF and fresh GEN2_LATENCY_OUTPUT"]
fn retained_precision() {
    let log = Allocation::default();
    tracing::subscriber::set_global_default(tracing_subscriber::registry().with(log.clone()))
        .unwrap();
    let mut file = File::create_new(env::var_os("GEN2_LATENCY_OUTPUT").unwrap()).unwrap();
    let trials: usize = env::var("PIO_SCHEDULER_TRIALS").map_or(34, |s| s.parse().unwrap());
    assert!((1..=1000).contains(&trials));
    let path = env::var_os("PIO_TEST_MODEL").unwrap();
    let name = env::var("GEN2_FIRST_TEXT_MODEL").unwrap();
    let pins: Value =
        serde_json::from_str(include_str!("../../benches/fixtures/embedded/models.json")).unwrap();
    let hash = pins[&name]["sha256"].as_str().unwrap();
    let digest = hex::decode(hash).unwrap().try_into().unwrap();
    let variants = [("f16", KvType::F16, 448), ("q8_0", KvType::Q8, 238)];
    let runtime = Runtime::builder()
        .execution_history(8)
        .max_active_sessions(1)
        .kv_cache(KvCachePolicy::disabled())
        .catalog(variants.map(|(id, kind, _)| {
            Candidate::verified_local(id, &path, digest)
                .unwrap()
                .gpu_layers(29)
                .kv_type(kind)
        }))
        .build()
        .unwrap();
    let mut models = variants.map(|(id, kind, mb)| {
        let model = runtime
            .auto()
            .task(Task::Assistant)
            .context(4096)
            .kv_type(kind)
            .load()
            .unwrap();
        let offload = model.info().offload.unwrap();
        assert_eq!(offload.backend.as_deref(), Some("MTL"));
        assert_eq!(offload.layers, 29);
        assert_eq!(model.memory_plan().unwrap().context_mb, mb);
        let single = history(&model, 1).1;
        assert_eq!(history(&model, ADDITION).1 - single, ADDITION - 1);
        let allocations = std::mem::take(&mut *log.0.lock().unwrap());
        assert!(!allocations.is_empty(), "missing native cache size");
        for line in &allocations {
            assert!(
                line.contains(&format!("K ({id})")) && line.contains(&format!("V ({id})")),
                "{line}"
            );
        }
        let profile = json!({"model":name,"sha256":hash,"offload":offload,
            "native":env!("GEN2_LLAMA_REVISION"),"debug":cfg!(debug_assertions),
            "context_mb":mb,"allocation":allocations[0],"history":HISTORY,"addition":ADDITION});
        (id, model, HISTORY + 1 - single, profile)
    });
    let mut reference = None;
    for trial in 0..=trials {
        for (id, model, repeats, profile) in &models {
            let (mut chat, seed) = seed_reply(model, *repeats, PrefillPolicy::FirstText);
            assert_eq!(seed.usage().total_tokens() as usize, HISTORY);
            let mut result = foreground(model, &mut chat, trial, id);
            let Some(KvReuse::WarmAppend(kept)) = result.reuse else {
                panic!("unexpected reuse {:?}", result.reuse);
            };
            assert!((HISTORY - ADDITION..=HISTORY).contains(&kept));
            assert_eq!(result.sample["correct"], true);
            assert_eq!(result.sample["prefill"]["steps"], 1);
            assert_eq!(
                result.sample["prefill"]["max_adaptive_tokens"],
                result.prompt as usize - kept
            );
            assert_eq!(result.completion, 1);
            let observed = (seed.text(), result.text, result.prompt, kept);
            assert_eq!(reference.get_or_insert_with(|| observed.clone()), &observed);
            result.sample["profile"] = profile.clone();
            writeln!(file, "{}", result.sample).unwrap();
        }
        models.reverse();
    }
}
