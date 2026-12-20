#![cfg(all(feature = "backend-llamacpp", target_os = "macos"))]

use gen2::{Runtime, planning::Candidate};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use tracing::{Subscriber, field::Field};
use tracing_subscriber::{Layer, layer::SubscriberExt};

#[derive(Clone, Default)]
struct Compilations(Arc<AtomicUsize>);

impl<S: Subscriber> Layer<S> for Compilations {
    fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        if event.metadata().target() == "llama-cpp-2" {
            event.record(&mut |field: &Field, value: &dyn std::fmt::Debug| {
                if field.name() == "message"
                    && format!("{value:?}").contains("using embedded metal library")
                {
                    self.0.fetch_add(1, Ordering::Relaxed);
                }
            });
        }
    }
}

#[test]
#[ignore = "requires the pinned Qwen GGUF, embedded Metal, CMake 3.19+ and a fresh process"]
fn only_the_first_metal_load_compiles_the_library() {
    assert_eq!(option_env!("GEN2_LAZY_METAL"), Some("1"));
    assert_eq!(option_env!("GEN2_MAPPED_VOCAB"), Some("1"));
    let hits = Compilations::default();
    tracing::subscriber::set_global_default(tracing_subscriber::registry().with(hits.clone()))
        .unwrap();
    let models: serde_json::Value =
        serde_json::from_str(include_str!("../benches/fixtures/embedded/models.json")).unwrap();
    let hash = hex::decode(models["qwen3-0.6b"]["sha256"].as_str().unwrap())
        .unwrap()
        .try_into()
        .unwrap();
    let candidate =
        Candidate::verified_local("qwen", std::env::var_os("PIO_TEST_MODEL").unwrap(), hash)
            .unwrap();
    for (layers, count) in [(0, 0), (29, 1), (0, 1), (29, 1)] {
        let runtime = Runtime::builder()
            .catalog([candidate.clone()])
            .build()
            .unwrap();
        let model = runtime
            .auto()
            .context(2048)
            .gpu_layers(layers)
            .load()
            .unwrap();
        let offload = model.info().offload.unwrap();
        assert_eq!(offload.layers, layers);
        if layers > 0 {
            assert_eq!(offload.backend.as_deref(), Some("MTL"));
        }
        let reply = model
            .generate("Say hello in English")
            .greedy()
            .reasoning(gen2::model::ThinkingMode::Off)
            .max_tokens(8)
            .run()
            .unwrap();
        assert!(!reply.text().is_empty());
        assert_eq!(hits.0.load(Ordering::Relaxed), count);
    }
}
