#![cfg(all(feature = "backend-llamacpp", target_os = "macos"))]

use gen2::{Runtime, planning::Candidate};
use std::sync::{Arc, Mutex};
use tracing::{Subscriber, field::Field};
use tracing_subscriber::{Layer, layer::SubscriberExt};

#[derive(Clone, Default)]
struct Libraries(Arc<Mutex<Vec<&'static str>>>);

impl<S: Subscriber> Layer<S> for Libraries {
    fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        if event.metadata().target() == "llama-cpp-2" {
            event.record(&mut |field: &Field, value: &dyn std::fmt::Debug| {
                if field.name() != "message" {
                    return;
                }
                let message = format!("{value:?}");
                if message.contains("using embedded metal library") {
                    self.0
                        .lock()
                        .unwrap()
                        .push(if message.contains("(precompiled)") {
                            "precompiled"
                        } else {
                            "source"
                        });
                }
            });
        }
    }
}

#[test]
#[ignore = "requires the pinned Qwen GGUF, embedded Metal, CMake 3.19+ and a fresh process"]
fn only_the_first_metal_turn_initializes_the_library() {
    assert_eq!(option_env!("GEN2_LAZY_METAL"), Some("1"));
    assert_eq!(option_env!("GEN2_MAPPED_VOCAB"), Some("1"));
    assert_eq!(option_env!("GEN2_FIXED_REPACK"), Some("1"));
    let hits = Libraries::default();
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
        assert_eq!(hits.0.lock().unwrap().len(), count);
    }
    if let Ok(expected) = std::env::var("GEN2_TEST_METAL_LIBRARY") {
        assert_eq!(hits.0.lock().unwrap()[0], expected);
    }
}
