use super::*;
use crate::backend::llama::engine::Engine;
use crate::engine::{LoadRequest, ModelParamsInput};
use crate::generation::ThinkingMode;
use crate::session_rt::SessionSpec;
use sha2::{Digest, Sha256};

const PROMPT: &str = "Write a complete Python implementation of a thread-safe LRU cache with get, put, eviction, capacity validation and unit tests. Explain the design briefly, then provide the full code.";

#[test]
#[ignore = "requires pinned Qwen3 0.6B on Metal"]
fn replay_prompt_partitions() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let digest = hex::decode("ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a")?;
    crate::planning::Candidate::verified_local("qwen3-0.6b", &path, digest.try_into().unwrap())?;
    let engine = Engine::new();
    let mut settings = Settings::default();
    settings.system.ctx_size = Some(8192);
    settings.system.batch_size = Some(512);
    settings.system.threads = Some(4);
    settings.system.threads_batch = Some(4);
    settings.system.gpu_layers = Some(99);
    settings.system.flash_attn = Some(true);
    settings.system.kv_cache_type = Some("q8_0".into());
    settings.prompt.include_meta = Some(false);
    engine.upload_settings(settings)?;
    engine.load_model(LoadRequest {
        model_path: path.into(),
        model_params: ModelParamsInput {
            gpu_layers: Some(99),
        },
        ..Default::default()
    })?;
    let cancel = AtomicBool::new(false);
    let mut shapes = vec![vec![8, 16, 24], vec![48]];
    for second in 8usize..=16 {
        for third in 8..=(second * 2).min(39 - second) {
            let last = 40 - second - third;
            if last <= third * 2 {
                shapes.push(vec![8, second, third, last]);
            }
        }
    }
    let mut replies = std::collections::BTreeMap::new();
    let mut prompt = None;
    for shape in shapes.iter().chain(shapes.iter().rev()) {
        let session = engine.start_with_cancel(
            SessionSpec {
                messages: vec![Message::user(PROMPT)],
                thinking: ThinkingMode::Off,
                ..Default::default()
            },
            &cancel,
            true,
            None,
        )?;
        let mut tokens = Vec::new();
        for &size in shape {
            {
                let mut state = session.state.lock();
                let data = state.as_mut().unwrap();
                let p = data.prefill.as_mut().unwrap();
                assert_eq!(p.tokens.len(), 48);
                if p.cursor == 0 {
                    assert_eq!(
                        data.ctx_cell.borrow_owner().offload.backend.as_deref(),
                        Some("MTL")
                    );
                    tokens = p.tokens.iter().map(|t| t.0).collect();
                }
                p.limit = size;
            }
            let batch = if shape.len() == 1 {
                Batch::FirstText(crate::planning::FIRST_TEXT_BATCH)
            } else {
                Batch::Responsive(None)
            };
            let (_, used) = session.advance_prefill(&cancel, batch, false)?;
            assert_eq!(used, Some(size));
        }
        let mut answer = String::new();
        let mut n = 0;
        for event in session.pull(GenSpec {
            max_tokens: Some(64),
            temperature: Some(0.0),
            seed: Some(42),
            ..Default::default()
        })? {
            if let TokenEvent::Token(t) = event? {
                n += 1;
                answer.push_str(&t.text);
            }
        }
        assert_eq!(n, 64);
        let token_hash = hex::encode(Sha256::digest(serde_json::to_vec(&tokens)?));
        assert_eq!(
            prompt.get_or_insert_with(|| token_hash.clone()),
            &token_hash
        );
        let hash = hex::encode(Sha256::digest(answer.as_bytes()));
        if let Some(previous) = replies.insert(shape, hash.clone()) {
            assert_eq!(hash, previous, "repeated split {shape:?}");
        }
        println!(
            "SHAPE {}",
            serde_json::json!({"batches":shape,"tokens":n,"prompt":token_hash,"sha256":hash})
        );
        engine.end_session(session.id)?;
    }
    Ok(())
}
