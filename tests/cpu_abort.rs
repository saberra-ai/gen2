#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Event, Runtime, Session, advanced::generation::Settings, model::ThinkingMode, planning::Outcome,
};
use llama_cpp_2::{
    DecodeError,
    context::params::LlamaContextParams,
    llama_backend::LlamaBackend,
    llama_batch::LlamaBatch,
    model::{AddBos, LlamaModel, params::LlamaModelParams},
};
use std::{
    env,
    num::NonZeroU32,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

fn load_cpu(backend: &LlamaBackend) -> LlamaModel {
    LlamaModel::load_from_file(
        backend,
        env::var_os("PIO_TEST_MODEL").unwrap(),
        &LlamaModelParams::default().with_n_gpu_layers(0),
    )
    .unwrap()
}

fn params() -> LlamaContextParams {
    LlamaContextParams::default()
        .with_n_threads(4)
        .with_n_threads_batch(4)
        .with_n_batch(128)
        .with_n_ctx(NonZeroU32::new(512))
}

#[test]
#[ignore = "requires a local CPU GGUF in PIO_TEST_MODEL and a fresh process"]
fn native_abort_is_scoped_to_one_decode() {
    let backend = LlamaBackend::init().unwrap();
    check_native_abort(&backend, load_cpu(&backend));
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires an embedded Metal build, a pinned GGUF and a fresh process"]
fn metal_abort_is_scoped_to_one_decode() {
    assert_eq!(option_env!("GEN2_METAL_CHECKPOINTS"), Some("1"));
    let backend = LlamaBackend::init().unwrap();
    let model = LlamaModel::load_from_file(
        &backend,
        env::var_os("PIO_TEST_MODEL").unwrap(),
        &LlamaModelParams::default().with_n_gpu_layers(99),
    )
    .unwrap();
    check_native_abort(&backend, model);
}

fn check_native_abort(backend: &LlamaBackend, model: LlamaModel) {
    let mut ctx = model.new_context(backend, params()).unwrap();
    let tokens = model
        .str_to_token(&" apple".repeat(64), AddBos::Always)
        .unwrap();
    let mut batch = LlamaBatch::new(128, 1);
    batch.add_sequence(&tokens, 0, false).unwrap();
    let stopped = AtomicBool::new(true);
    assert_eq!(
        ctx.decode_cancellable(&mut batch, &stopped),
        Err(DecodeError::Unknown(2))
    );
    ctx.clear_kv_cache();
    ctx.decode(&mut batch).unwrap();
    let reference = ctx.get_logits().to_vec();
    assert!(reference.iter().any(|x| x.is_finite()));
    let live = AtomicBool::new(false);
    ctx.clear_kv_cache();
    ctx.decode_cancellable(&mut batch, &live).unwrap();
    assert_eq!(ctx.get_logits(), reference);
    live.store(true, Ordering::Release);
    ctx.clear_kv_cache();
    ctx.decode(&mut batch).unwrap();
    assert_eq!(ctx.get_logits(), reference);
}

#[test]
#[ignore = "requires a local CPU GGUF in PIO_TEST_MODEL and a fresh process"]
fn cpu_cancellation_preserves_the_next_turn() {
    let mut settings = Settings::default();
    settings.system.threads = Some(4);
    settings.system.threads_batch = Some(4);
    let runtime = Runtime::builder()
        .settings(settings)
        .execution_history(4)
        .max_active_sessions(1)
        .build()
        .unwrap();
    let model = runtime
        .load_with(env::var_os("PIO_TEST_MODEL").unwrap())
        .gpu_layers(0)
        .context(2048)
        .load()
        .unwrap();
    assert_eq!(model.info().offload.unwrap().layers, 0);
    for prefill in [true, false] {
        let mut chat = Session::new();
        let input = if prefill {
            " apple".repeat(128)
        } else {
            "Count from 1 to 500, one number per line.".into()
        };
        let turn = model
            .turn(&mut chat)
            .user(input)
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(128);
        let stop = turn.canceller();
        let mut stream = turn.stream().unwrap();
        if prefill {
            let start = Instant::now();
            while stop.controller_timing().unwrap().cooperative_steps == 0 {
                assert!(start.elapsed() < Duration::from_secs(10));
                std::thread::sleep(Duration::from_micros(100));
            }
        } else {
            assert!(stream.any(|e| matches!(e.unwrap(), Event::TextDelta(t) if !t.is_empty())));
        }
        stop.cancel();
        let reply = stream.finish().unwrap();
        let report = reply.execution_report().unwrap();
        assert_eq!(report.outcome, Outcome::Cancelled);
        assert_eq!(report.text_events == 0, prefill);

        let mut fresh = Session::from_messages(chat.messages().iter().cloned());
        let follow_up = |chat: &mut Session| {
            let stream = model
                .turn(chat)
                .user("Say hello.")
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(8)
                .stream()
                .unwrap();
            stop.cancel();
            let reply = stream.finish().unwrap();
            let report = reply.execution_report().unwrap();
            assert_ne!(report.outcome, Outcome::Cancelled);
            assert!(!reply.text().trim().is_empty());
            (
                reply.text().to_owned(),
                report.prompt_tokens,
                report.completion_tokens,
            )
        };
        assert_eq!(follow_up(&mut chat), follow_up(&mut fresh));
    }
}

#[test]
#[ignore = "requires a fresh GEN2_LATENCY_OUTPUT and local CPU GGUF in PIO_TEST_MODEL"]
fn uninterrupted_cpu_decode() {
    use std::io::Write;
    let mut out = std::fs::File::create_new(env::var_os("GEN2_LATENCY_OUTPUT").unwrap()).unwrap();
    let backend = LlamaBackend::init().unwrap();
    llama_cpp_2::send_logs_to_tracing(Default::default());
    let model = load_cpu(&backend);
    let mut ctx = model.new_context(&backend, params()).unwrap();
    let prompt = model
        .str_to_token(&" apple".repeat(16), AddBos::Always)
        .unwrap();
    let live = AtomicBool::new(false);
    let mut batch = LlamaBatch::new(128, 1);
    for trial in 0..=30 {
        let mut reference = None;
        for poll in [trial % 2 == 1, trial % 2 == 0] {
            ctx.clear_kv_cache();
            batch.clear();
            batch.add_sequence(&prompt, 0, false).unwrap();
            let mut output = Vec::with_capacity(9);
            let mut prefill_us = 0;
            let mut decode_us = 0;
            for step in 0..=8 {
                let start = Instant::now();
                if poll {
                    ctx.decode_cancellable(&mut batch, &live).unwrap();
                } else {
                    ctx.decode(&mut batch).unwrap();
                }
                let scores = ctx.get_logits();
                let elapsed = start.elapsed().as_micros();
                if step == 0 {
                    prefill_us = elapsed;
                } else {
                    decode_us += elapsed;
                }
                let (id, score) = scores
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap();
                assert!(score.is_finite());
                output.push(id);
                if step < 8 {
                    batch.clear();
                    batch
                        .add(
                            llama_cpp_2::token::LlamaToken(id as i32),
                            (prompt.len() + step) as i32,
                            &[0],
                            true,
                        )
                        .unwrap();
                }
            }
            assert_eq!(reference.get_or_insert_with(|| output.clone()), &output);
            let row = serde_json::json!({"trial":trial,"poll":poll,"prefill_us":prefill_us,"decode_us":decode_us,"prompt":prompt.len(),"output":output});
            writeln!(out, "{row}").unwrap();
        }
    }
}
