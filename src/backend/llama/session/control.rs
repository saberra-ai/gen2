use super::{LlamaBatch, Session};
use crate::{
    Event, Message, Model, Runtime, Session as Conversation,
    backend::llama::engine::Engine,
    engine::{LoadRequest, Settings},
    generation::{OutputMode, ThinkingMode},
    session_rt::SessionSpec,
};
use std::{
    ops::DerefMut,
    time::{Duration, Instant},
};

const PROMPT: &str = "Write the first chapter of a 2000 word adventure story about a riverboat crossing a stormy sea. Use detailed English prose and dialogue. Begin with the first sentence of the chapter.";
const TOKENS: usize = 128;
struct Trace {
    text: String,
    prompt_tokens: usize,
    elapsed: Duration,
    offload: crate::engine::GpuOffload,
}

fn direct(engine: &Engine) -> Trace {
    let session = engine
        .start_session(SessionSpec {
            messages: vec![Message::user(PROMPT)],
            thinking: ThinkingMode::Off,
            ..Default::default()
        })
        .unwrap();
    let model = &session.bundle.model;
    let mut sampler =
        Session::sampler_from_settings(&session.settings, &session.bundle, OutputMode::Text);
    let mut decoder = encoding_rs::UTF_8.new_decoder();
    let mut batch = LlamaBatch::new(1, 1);
    let mut state = session.state.lock();
    let state = state.as_mut().unwrap();
    let prompt_tokens = state.cur_pos as usize;
    let trace = state.ctx_cell.with_dependent_mut(|_, ctx| {
        let ctx = ctx.deref_mut();
        let mut text = String::new();
        let mut start = None;
        for i in 0..TOKENS {
            let token = sampler.sample(ctx, -1);
            assert!(
                !model.is_eog_token(token),
                "control ended at {i} before the decode window"
            );
            batch.clear();
            batch
                .add(token, (prompt_tokens + i) as i32, &[0], true)
                .unwrap();
            ctx.decode(&mut batch).unwrap();
            let piece = model
                .token_to_piece(token, &mut decoder, false, None)
                .unwrap();
            if i == 0 {
                assert!(!piece.is_empty(), "first token must be visible");
                start = Some(Instant::now());
            }
            text.push_str(&piece);
        }
        Trace {
            text,
            prompt_tokens,
            elapsed: start.unwrap().elapsed(),
            offload: session.bundle.offload.clone(),
        }
    });
    engine.end_session(session.id).unwrap();
    trace
}

fn embedded(model: &Model) -> Trace {
    let mut conversation = Conversation::new();
    let mut stream = model
        .turn(&mut conversation)
        .user(PROMPT)
        .reasoning(ThinkingMode::Off)
        .greedy()
        .max_tokens(TOKENS)
        .stream()
        .unwrap();
    let mut start = None;
    let mut elapsed = Duration::ZERO;
    let mut text = String::new();
    let mut events = 0;
    for item in stream.by_ref() {
        if let Event::TextDelta(piece) = item.unwrap()
            && !piece.is_empty()
        {
            let now = Instant::now();
            elapsed = now.duration_since(*start.get_or_insert(now));
            events += 1;
            text.push_str(&piece);
        }
    }
    let response = stream.finish().unwrap();
    assert_eq!(response.usage().completion_tokens, TOKENS as u32);
    assert_eq!(
        events, TOKENS,
        "expected one visible delivery per native token"
    );
    Trace {
        text,
        prompt_tokens: response.usage().prompt_tokens as usize,
        elapsed,
        offload: model.info().offload.unwrap(),
    }
}

#[test]
#[ignore = "matched native decode control, requires PIO_TEST_MODEL and an idle reference device"]
fn paired_sampled_decode() {
    let reps: usize = std::env::var("GEN2_CONTROL_PAIRS").map_or(10, |s| s.parse().unwrap());
    assert!((1..=1000).contains(&reps));
    paired_decode(control_settings(), reps);
}

#[test]
#[ignore = "matched native frequency penalty control, requires PIO_TEST_MODEL"]
fn paired_penalty_decode() {
    let mut settings = control_settings();
    settings.sampling.penalty_last_n = Some(64);
    settings.sampling.penalty_freq = Some(0.8);
    paired_decode(settings, 0);
}

fn control_settings() -> Settings {
    let mut settings = Settings::default();
    settings.system.ctx_size = Some(2048);
    settings.system.batch_size = Some(32);
    settings.system.threads = Some(4);
    settings.system.threads_batch = Some(4);
    settings.prompt.include_meta = Some(false);
    settings.sampling.temperature = Some(0.0);
    settings
}

fn paired_decode(settings: Settings, timed_pairs: usize) {
    let model_path = std::path::PathBuf::from(std::env::var_os("PIO_TEST_MODEL").unwrap());
    let runtime = Runtime::builder()
        .settings(settings.clone())
        .max_active_sessions(1)
        .build()
        .unwrap();
    let model = runtime.load(&model_path).unwrap();
    let engine = Engine::new();
    engine.upload_settings(settings).unwrap();
    engine
        .load_model(LoadRequest {
            model_path,
            ..Default::default()
        })
        .unwrap();
    for index in 0..=timed_pairs {
        let (control, public) = if index % 2 == 0 {
            (direct(&engine), embedded(&model))
        } else {
            let trial = embedded(&model);
            (direct(&engine), trial)
        };
        assert_eq!(control.offload, public.offload);
        assert_eq!(control.prompt_tokens, public.prompt_tokens);
        if control.text != public.text {
            let offset = control
                .text
                .bytes()
                .zip(public.text.bytes())
                .take_while(|(native, public)| native == public)
                .count();
            panic!("native and public greedy output first differ at byte offset {offset}");
        }
        if index != 0 {
            println!(
                "sampled {}",
                serde_json::json!({
                    "version":1, "offload":public.offload, "pair":index, "native_first":index%2==0,
                    "prompt_tokens":control.prompt_tokens, "decode_intervals":TOKENS-1,
                    "native_us":control.elapsed.as_micros(), "embedded_us":public.elapsed.as_micros(),
                    "native_revision":option_env!("GEN2_LLAMA_REVISION"), "optimized":!cfg!(debug_assertions),
                })
            );
        }
    }
}

#[test]
#[ignore = "fixed-row greedy sampling control, requires PIO_TEST_MODEL"]
fn paired_greedy_sampling() {
    use crate::backend::llama::puller::{Sampler, greedy};
    use std::hint::black_box;

    const CALLS: usize = 100;
    let engine = Engine::new();
    engine.upload_settings(control_settings()).unwrap();
    engine
        .load_model(LoadRequest {
            model_path: std::env::var_os("PIO_TEST_MODEL").unwrap().into(),
            ..Default::default()
        })
        .unwrap();
    let session = engine
        .start_session(SessionSpec {
            messages: vec![Message::user(PROMPT)],
            thinking: ThinkingMode::Off,
            ..Default::default()
        })
        .unwrap();
    let spec = super::GenSpec {
        temperature: Some(0.0),
        ..Default::default()
    };
    let settings = session.settings.with_gen_spec_overrides(&spec);
    let direct = cfg!(feature = "llama-direct-greedy");
    let selected = Session::build_sampler_and_grammar(
        &settings,
        &spec,
        &session.bundle,
        &std::sync::atomic::AtomicBool::new(false),
    )
    .unwrap();
    assert!(matches!(
        (direct, selected),
        (true, Sampler::Greedy) | (false, Sampler::Native(_))
    ));
    let mut native = Session::sampler_from_settings(&settings, &session.bundle, OutputMode::Text);
    let guard = session.state.lock();
    let state = guard.as_ref().unwrap();
    let row = state.logits_i;
    assert!(row >= 0);
    state.ctx_cell.with_dependent(|_, ctx| {
        let expected = native.sample(ctx, row).0;
        let mut measure = |use_native: bool| {
            let start = Instant::now();
            for _ in 0..CALLS {
                let id = if use_native {
                    native.sample(ctx, black_box(row)).0
                } else {
                    greedy::argmax(black_box(ctx.get_logits_ith(black_box(row))))
                };
                assert!(black_box(id) == expected);
            }
            start.elapsed().as_nanos()
        };
        measure(true);
        measure(false);
        let mut pairs = Vec::with_capacity(20);
        for i in 0..20 {
            let native_first = i % 2 == 0;
            let first = measure(native_first);
            let second = measure(!native_first);
            let (native_ns, greedy_ns) = if native_first { (first, second) } else { (second, first) };
            pairs.push(serde_json::json!({ "native_first": native_first, "native_ns": native_ns, "greedy_ns": greedy_ns }));
        }
        println!("{}", serde_json::json!({
            "benchmark":"paired_greedy_sampling", "calls_per_series":CALLS,
            "scope":"fixed_row_microprobe", "llama_direct_greedy":direct,
            "vocab_size":ctx.get_logits_ith(row).len(), "optimized":!cfg!(debug_assertions),
            "pairs":pairs
        }));
    });
    drop(guard);
    engine.end_session(session.id).unwrap();
}

#[test]
#[ignore = "paired grammar sampling on a real logit row, requires PIO_TEST_MODEL"]
fn paired_grammar_candidates() {
    use crate::backend::{common::grammar::GrammarSpec, llama::puller::grammar_candidates};
    use llama_cpp_2::token::{LlamaToken, data::LlamaTokenData, data_array::LlamaTokenDataArray};
    use std::hint::black_box;

    const CALLS: usize = 32;
    let engine = Engine::new();
    let mut settings = control_settings();
    settings.sampling.penalty_last_n = Some(64);
    settings.sampling.penalty_freq = Some(0.8);
    engine.upload_settings(settings.clone()).unwrap();
    engine
        .load_model(LoadRequest {
            model_path: std::env::var_os("PIO_TEST_MODEL").unwrap().into(),
            ..Default::default()
        })
        .unwrap();
    let session = engine
        .start_session(SessionSpec {
            messages: vec![Message::user("Choose a color. Green, blue or red?")],
            thinking: ThinkingMode::Off,
            ..Default::default()
        })
        .unwrap();
    let bundle = &session.bundle;
    let matcher = || {
        bundle
            .grammar
            .matcher(
                || super::grammar_vocab_from_model(&bundle.model),
                GrammarSpec::Regex("(green|blue|red)".into()),
            )
            .unwrap()
    };
    let mut reference = matcher();
    let mut candidate = matcher();
    let guard = session.state.lock();
    let state = guard.as_ref().unwrap();
    let logits = state
        .ctx_cell
        .with_dependent(|_, ctx| ctx.get_logits_ith(state.logits_i).to_vec());
    let bias = Session::architecture_logit_bias(bundle, crate::generation::OutputMode::Text);
    let mut chain = Session::sampler_from_settings_antiloop(&settings, bundle, bias);
    let mut dense = || {
        let mut copy = black_box(&logits).clone();
        reference.apply_mask(&mut copy).unwrap();
        LlamaTokenDataArray::from_iter(
            copy.iter()
                .enumerate()
                .map(|(i, &x)| LlamaTokenData::new(LlamaToken(i as i32), x, 0.0)),
            false,
        )
    };
    let mut sparse = || grammar_candidates(&mut candidate, black_box(&logits), true).unwrap();
    let size = sparse().data.len();
    assert!((2..logits.len() / 8).contains(&size));
    // Hold the matcher at the first choice. Exercise accepted-token penalties
    // before comparing the same sampler state in both timed calls.
    let mut selected = None;
    for _ in 0..8 {
        let mut a = dense();
        let mut b = sparse();
        chain.apply(&mut a);
        chain.apply(&mut b);
        let token = a.selected_token().unwrap();
        assert_eq!(b.selected_token(), Some(token));
        chain.accept(token);
        selected = Some(token);
    }
    let mut expected = dense();
    chain.apply(&mut expected);
    let expected = expected.selected_token().unwrap();
    let mut measure = |compact: bool| {
        let start = Instant::now();
        for _ in 0..CALLS {
            let mut data = if compact { sparse() } else { dense() };
            chain.apply(&mut data);
            assert_eq!(black_box(data.selected_token()), Some(expected));
        }
        start.elapsed().as_nanos()
    };
    measure(false);
    measure(true);
    let pairs=(0..30).map(|i| {
        let compact_first=i%2==1;
        let a=measure(compact_first);
        let b=measure(!compact_first);
        let (dense_ns,sparse_ns)=if compact_first {(b,a)}else{(a,b)};
        serde_json::json!({"compact_first":compact_first,"dense_ns":dense_ns,"sparse_ns":sparse_ns})
    }).collect::<Vec<_>>();
    println!(
        "GRAMMAR_PROBE {}",
        serde_json::json!({
            "vocab":logits.len(),"compact":size,"calls":CALLS,"pairs":pairs,
            "optimized":!cfg!(debug_assertions),"native":env!("GEN2_LLAMA_REVISION"),
            "expected":expected.0,"last_accepted":selected.unwrap().0
        })
    );
    drop(guard);
    engine.end_session(session.id).unwrap();
}

#[cfg(feature = "llama-prompt-lookup")]
#[test]
#[ignore = "requires a greedy copy-capable PIO_TEST_MODEL"]
fn lookup_drains_after_permission_is_withdrawn() {
    use crate::backend::{TokenPullerDyn, common::speculative::SpeculativeMode};
    use crate::generation::{GenSpec, TokenEvent};
    let engine = Engine::new();
    let mut settings = control_settings();
    settings.sampling.penalty_last_n = Some(64);
    engine.upload_settings(settings).unwrap();
    engine
        .load_model(LoadRequest {
            model_path: std::env::var_os("PIO_TEST_MODEL").unwrap().into(),
            ..Default::default()
        })
        .unwrap();
    let run = |mode, discard, allow| {
        let sequence = ["apple"; 16].join(" ");
        let prompt = format!("Repeat this sequence. Respond with only the sequence.\n{sequence}");
        let session = engine
            .start_session(SessionSpec {
                messages: vec![Message::user(prompt)],
                thinking: ThinkingMode::Off,
                ..Default::default()
            })
            .unwrap();
        let mut puller = session
            .pull(GenSpec {
                max_tokens: Some(16),
                speculative: mode,
                penalty_freq: Some(0.01),
                ..Default::default()
            })
            .unwrap();
        if discard {
            puller.discard_after_turn();
        }
        let mut ids = Vec::new();
        let mut draft = None;
        let mut first = None;
        loop {
            puller.set_prompt_lookup_allowed(allow && draft.is_none());
            match puller
                .next_measured(&mut draft, &mut first)
                .unwrap()
                .unwrap()
            {
                TokenEvent::Token(t) => {
                    if ids.is_empty() {
                        assert!(draft.is_none());
                        assert!(first.unwrap().advance_us.is_some());
                    }
                    ids.push(t.id);
                }
                TokenEvent::Eos => break,
                other => panic!("unexpected event {other:?}"),
            }
        }
        drop(puller);
        if draft.is_some() {
            assert!(session.state.lock().is_none());
        }
        engine.end_session(session.id).unwrap();
        (ids, draft)
    };
    let (expected, stats) = run(None, true, true);
    assert_eq!(stats, None);
    for (discard, allow) in [(false, true), (true, false), (true, true)] {
        let (ids, stats) = run(Some(SpeculativeMode::Pld), discard, allow);
        assert_eq!(ids, expected);
        if discard && allow {
            let stats = stats.unwrap();
            assert_eq!(stats.blocks, 1);
            assert!(stats.accepted > 0);
        } else {
            assert_eq!(stats, None);
        }
    }
}

#[cfg(feature = "llama-prompt-lookup")]
#[test]
#[ignore = "requires a greedy copy-capable PIO_TEST_MODEL"]
fn retained_lookup_discards_undelivered_verified_tokens() {
    use crate::{
        backend::{TokenPullerDyn, common::speculative::SpeculativeMode},
        generation::{GenSpec, TokenEvent},
    };
    let engine = Engine::new();
    engine.upload_settings(control_settings()).unwrap();
    engine
        .load_model(LoadRequest {
            model_path: std::env::var_os("PIO_TEST_MODEL").unwrap().into(),
            ..Default::default()
        })
        .unwrap();
    let open = || {
        let sequence = ["apple"; 16].join(" ");
        let prompt = format!("Repeat this sequence. Respond with only the sequence.\n{sequence}");
        engine
            .start_session(SessionSpec {
                messages: vec![Message::user(prompt)],
                thinking: ThinkingMode::Off,
                ..Default::default()
            })
            .unwrap()
    };
    let control = open();
    let ordinary = |session: &Session, n| {
        session
            .pull(GenSpec {
                max_tokens: Some(n),
                ..Default::default()
            })
            .unwrap()
            .filter_map(|event| match event.unwrap() {
                TokenEvent::Token(t) => Some(t.id),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    let expected = ordinary(&control, 16);
    assert_eq!(expected.len(), 16);
    engine.end_session(control.id).unwrap();
    for extra in 0..=1 {
        let session = open();
        let start = session.state.lock().as_ref().unwrap().cur_pos;
        let mut tokens = session
            .pull(GenSpec {
                max_tokens: Some(16),
                speculative: Some(SpeculativeMode::Pld),
                ..Default::default()
            })
            .unwrap();
        tokens.retain_prompt_lookup();
        let (mut draft, mut first) = (None, None);
        let mut ids = Vec::new();
        let mut remaining = extra;
        loop {
            tokens.set_prompt_lookup_allowed(draft.is_none());
            let TokenEvent::Token(t) = tokens
                .next_measured(&mut draft, &mut first)
                .unwrap()
                .unwrap()
            else {
                panic!("expected copy token")
            };
            ids.push(t.id);
            if let Some(stats) = draft {
                assert!(stats.accepted > extra);
                if remaining == 0 {
                    break;
                }
                remaining -= 1;
            }
        }
        drop(tokens);
        {
            let state = session.state.lock();
            let state = state.as_ref().unwrap();
            assert_eq!(
                state
                    .generated
                    .iter()
                    .map(|token| token.0 as u32)
                    .collect::<Vec<_>>(),
                ids
            );
            assert_eq!(state.cur_pos, start + ids.len() as i32);
            assert_eq!(
                state.ctx_cell.borrow_dependent().kv_cache_seq_pos_max(0),
                state.cur_pos - 1
            );
        }
        ids.extend(ordinary(&session, 16 - ids.len()));
        assert_eq!(ids, expected);
        engine.end_session(session.id).unwrap();
    }
}

#[test]
#[ignore = "paired native backend greedy sampling, requires PIO_TEST_MODEL and an idle reference device"]
fn paired_backend_greedy() {
    use super::{LlamaContext, LlamaSampler, context_params};
    use crate::backend::llama::engine::get_backend;
    use sha2::{Digest, Sha256};
    use std::sync::atomic::AtomicBool;

    const WARMUPS: usize = 2;
    const CHECKPOINTS: [usize; 3] = [1, 16, 64];
    let reps: usize = std::env::var("GEN2_CONTROL_PAIRS").map_or(10, |s| s.parse().unwrap());
    assert!((1..=1000).contains(&reps));
    let engine = Engine::new();
    let settings = control_settings();
    engine.upload_settings(settings.clone()).unwrap();
    engine
        .load_model(LoadRequest {
            model_path: std::env::var_os("PIO_TEST_MODEL").unwrap().into(),
            ..Default::default()
        })
        .unwrap();
    let session = engine
        .start_with_cancel(
            SessionSpec {
                messages: vec![Message::user(PROMPT)],
                thinking: ThinkingMode::Off,
                ..Default::default()
            },
            &AtomicBool::new(false),
            true,
            None,
        )
        .unwrap();
    let bundle = session.bundle.clone();
    let prefill = session.state.lock().take().unwrap().prefill.unwrap();
    assert_eq!(prefill.cursor, 0);
    let prompt = prefill.tokens;
    assert!((1..=128).contains(&prompt.len()));
    engine.end_session(session.id).unwrap();
    drop(session);

    let backend = get_backend().unwrap();
    let params = || context_params(&settings, 2048, 128).with_output_limits(1, 1);
    let greedy = || LlamaSampler::chain_simple([LlamaSampler::greedy()]);
    let mut sampler = greedy();
    let mut control = bundle.model.new_context(&backend, params()).unwrap();
    let mut trial = bundle
        .model
        .new_context_with_samplers(&backend, params(), [(0, greedy())])
        .unwrap();
    let digest = |ids: &[i32]| hex::encode(Sha256::digest(serde_json::to_vec(ids).unwrap()));
    let prompt_sha256 = digest(&prompt.iter().map(|t| t.0).collect::<Vec<_>>());

    let measure = |ctx: &mut LlamaContext<'_>, mut host: Option<&mut LlamaSampler>| {
        ctx.clear_kv_cache();
        ctx.synchronize();
        let mut batch = LlamaBatch::new(prompt.len(), 1);
        batch.add_sequence(&prompt, 0, false).unwrap();
        let mut ids = Vec::with_capacity(64);
        let mut us = [0; CHECKPOINTS.len()];
        let start = Instant::now();
        for (elapsed, target) in us.iter_mut().zip(CHECKPOINTS) {
            while ids.len() < target {
                ctx.decode(&mut batch).unwrap();
                let token = match &mut host {
                    Some(sampler) => sampler.sample(ctx, -1),
                    None => ctx.sampled_token_ith(-1).expect("missing backend sample"),
                };
                assert!(
                    !bundle.model.is_eog_token(token),
                    "EOG at token {}",
                    ids.len() + 1
                );
                ids.push(token.0);
                if ids.len() == target {
                    *elapsed = start.elapsed().as_micros();
                }
                batch.clear();
                batch
                    .add(token, (prompt.len() + ids.len() - 1) as i32, &[0], true)
                    .unwrap();
            }
        }
        (ids, us)
    };

    for index in 0..WARMUPS + reps {
        let (first, (expected, control_us), (actual, trial_us)) = if index % 2 == 0 {
            (
                "control",
                measure(&mut control, Some(&mut sampler)),
                measure(&mut trial, None),
            )
        } else {
            let result = measure(&mut trial, None);
            ("trial", measure(&mut control, Some(&mut sampler)), result)
        };
        assert_eq!(expected, actual, "greedy tokens differ in pair {index}");
        println!(
            "BACKEND {}",
            serde_json::json!({
                "index":index, "warmup":index < WARMUPS, "first":first,
                "backend":bundle.offload.backend.as_deref().unwrap_or("CPU"),
                "offload":bundle.offload, "native_revision":option_env!("GEN2_LLAMA_REVISION"),
                "optimized":!cfg!(debug_assertions), "prompt_tokens":prompt.len(),
                "prompt_sha256":prompt_sha256, "reply_sha256":digest(&actual),
                "control_us":control_us, "trial_us":trial_us,
            })
        );
    }
}

#[test]
#[ignore = "native title logits, requires PIO_TEST_SECOND_MODEL (Llama 3.2 3B Q4_K_M) on Metal"]
fn title_native_logits() {
    use super::{LlamaSampler, LlamaToken, context_params};
    use crate::backend::llama::engine::get_backend;
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::{fs::File, io::Write};

    const PARTITIONS: [&[usize]; 10] = [
        &[8, 8, 8, 8, 8, 8, 8, 3],
        &[8, 8, 8, 8, 8, 8, 9, 2],
        &[8, 8, 8, 8, 8, 8, 10, 1],
        &[8, 8, 8, 8, 8, 8, 11],
        &[8, 8, 8, 9, 8, 9, 8, 1],
        &[8, 8, 9, 8, 8, 8, 8, 2],
        &[8, 9, 8, 9, 8, 9, 8],
        &[16, 16, 16, 11],
        &[32, 27],
        &[59],
    ];
    let path = std::env::var_os("PIO_TEST_SECOND_MODEL").unwrap();
    let file = hex::encode(crate::planning::artifact_digest(path.as_ref()).unwrap());
    assert_eq!(
        file,
        "6c99cc00ae910f6a532a80022cb4bc1939094527a089c29294b841c0bd87f74d"
    );
    let backend = get_backend().unwrap();
    let mut settings = control_settings();
    settings.system.batch_size = Some(128);
    settings.system.kv_cache_type = Some("f16".into());
    let bundle = crate::backend::llama::loader::build_bundle(
        &backend,
        &LoadRequest {
            model_path: path.into(),
            ..Default::default()
        },
        &settings,
        Default::default(),
    )
    .unwrap();
    assert_eq!(bundle.offload.backend.as_deref(), Some("MTL"));
    assert_eq!((bundle.offload.layers, bundle.offload.total), (29, 29));
    let prompt_ids: Vec<i32> = serde_json::from_str(include_str!(
        "../../../../benches/fixtures/embedded/llama-title-tokens.json"
    ))
    .unwrap();
    assert_eq!(prompt_ids.len(), 59);
    let vocab = 0..bundle.model.n_vocab();
    assert!(prompt_ids.iter().all(|id| vocab.contains(id)));
    let prompt = prompt_ids
        .iter()
        .copied()
        .map(LlamaToken)
        .collect::<Vec<_>>();
    let params = context_params(&settings, 2048, 128).with_output_limits(1, 1);
    let mut ctx = bundle.model.new_context(&backend, params).unwrap();
    let mut batch = LlamaBatch::new(128, 1);
    let mut output = File::create_new(std::env::var_os("GEN2_LOGITS_OUTPUT").unwrap()).unwrap();
    for group in 0..12 {
        let mut order = PARTITIONS;
        order.rotate_left(group % PARTITIONS.len());
        for partition in order {
            ctx.clear_kv_cache();
            ctx.synchronize();
            let mut sampler = LlamaSampler::chain_simple([LlamaSampler::greedy()]);
            let mut batches = Vec::new();
            let mut start = 0;
            for &width in partition {
                batch.clear();
                let chunk = &prompt[start..start + width];
                for (offset, &token) in chunk.iter().enumerate() {
                    let pos = start + offset;
                    batch
                        .add(token, pos as i32, &[0], pos + 1 == prompt.len())
                        .unwrap();
                }
                ctx.decode(&mut batch).unwrap();
                batches.push(batch.n_tokens());
                start += width;
                if start < prompt.len() {
                    ctx.synchronize();
                }
            }

            assert_eq!(start, prompt.len());
            let mut steps = Vec::new();
            let mut token_ids = Vec::new();
            let mut text = String::new();
            let mut decoder = encoding_rs::UTF_8.new_decoder();
            for step in 0..3 {
                let logits = ctx.get_logits_ith(batch.n_tokens() - 1);
                let mut digest = Sha256::new();
                let mut top = [(0, f32::NEG_INFINITY); 2];
                for (id, &value) in logits.iter().enumerate() {
                    digest.update(value.to_le_bytes());
                    if value > top[1].1 {
                        top[1] = (id as i32, value);
                        if value > top[0].1 {
                            top.swap(0, 1);
                        }
                    }
                }
                let sha256 = hex::encode(digest.finalize());
                let candidates = top.map(|(id, logit)| {
                    assert!(logit.is_finite());
                    let piece = bundle
                        .model
                        .token_to_piece(
                            LlamaToken(id),
                            &mut encoding_rs::UTF_8.new_decoder(),
                            true,
                            None,
                        )
                        .unwrap();
                    json!({"id":id, "piece":piece, "logit":logit})
                });
                let token = sampler.sample(&ctx, -1);
                assert_eq!(token.0, top[0].0);
                token_ids.push(token.0);
                text.push_str(
                    &bundle
                        .model
                        .token_to_piece(token, &mut decoder, false, None)
                        .unwrap(),
                );
                steps.push(
                    json!({"step":step, "top":candidates, "sha256":sha256, "token_id":token.0}),
                );
                if step < 2 {
                    batch.clear();
                    batch
                        .add(token, (prompt.len() + step) as i32, &[0], true)
                        .unwrap();
                    ctx.decode(&mut batch).unwrap();
                }
            }
            writeln!(
                output,
                "{}",
                json!({
                    "group":group, "file":file, "batches":batches, "offload":bundle.offload,
                    "native_revision":env!("GEN2_LLAMA_REVISION"), "prompt_ids":prompt_ids,
                    "steps":steps, "token_ids":token_ids, "text":text,
                })
            )
            .unwrap();
        }
    }
}
