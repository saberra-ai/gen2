#![cfg(feature = "backend-llamacpp")]

#[path = "draft_pair/native.rs"]
mod native;
#[path = "draft_pair/archive.rs"]
mod replay;

use llama_cpp_2::{
    context::{LlamaContext, params::LlamaContextParams},
    llama_backend::LlamaBackend,
    model::{AddBos, LlamaModel, params::LlamaModelParams},
    token::LlamaToken,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    env,
    fs::File,
    io::{Read, Write},
    num::NonZeroU32,
    path::PathBuf,
    time::Instant,
};

const TARGET: &str = "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597";
const DRAFT: &str = "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a";
const STORY: &str = "Write the first chapter of a 2000 word adventure story about a riverboat crossing a stormy sea. Use detailed English prose and dialogue. Begin with the first sentence of the chapter.";
const ESSAY: &str = "Explain how a lighthouse keeper could use sound and light to estimate the distance to an approaching ship in fog. Describe the limitations of the method in three detailed paragraphs.";
const CODE: &str = "Write a Python function that computes the moving average of a sequence without recomputing the entire window. Include a docstring and three unit tests.";
const TASKS: [(&str, usize); 8] = [
    ("Return only the word blue.", 16),
    (
        "Repeat this sequence. Respond with only the sequence.\napple apple apple apple apple apple apple apple apple apple apple apple apple apple apple apple",
        16,
    ),
    (STORY, 16),
    (ESSAY, 16),
    (STORY, 128),
    (ESSAY, 128),
    (CODE, 128),
    (STORY, 512),
];

#[derive(Default, Debug, Serialize, Deserialize)]
struct Trace {
    tokens: Vec<i32>,
    ended: bool,
    first_us: u64,
    complete_us: u64,
    draft_us: u64,
    verify_us: u64,
    max_block_us: u64,
    target_calls: usize,
    draft_calls: usize,
    verified: usize,
    accepted: usize,
    rewinds: usize,
    block_tokens: Vec<usize>,
}

#[derive(Serialize, Deserialize)]
struct Sample {
    task: usize,
    prompt_tokens: usize,
    cap: usize,
    width: usize,
    text: String,
    trace: Trace,
}

#[derive(Serialize, Deserialize)]
struct Run {
    target: String,
    draft: String,
    native: String,
    device: String,
    launch: usize,
    target_load_us: u64,
    draft_load_us: u64,
    samples: Vec<Sample>,
}

fn artifact(key: &str, sha: &str) -> PathBuf {
    let path = PathBuf::from(env::var_os(key).unwrap());
    let mut input = File::open(&path).unwrap();
    let mut hash = Sha256::new();
    let mut buf = vec![0; 1 << 20];
    loop {
        let n = input.read(&mut buf).unwrap();
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    assert_eq!(hex::encode(hash.finalize()), sha);
    path
}

fn prompt_tokens(model: &LlamaModel, user: &str) -> Vec<LlamaToken> {
    let rendered = format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n");
    let ids = model.str_to_token(&rendered, AddBos::Never).unwrap();
    assert_eq!(ids[0].0, 151644);
    assert!(ids.len() < 512);
    ids
}

fn text(model: &LlamaModel, ids: &[i32]) -> String {
    let mut decoder = encoding_rs::UTF_8.new_decoder();
    ids.iter()
        .map(|id| {
            model
                .token_to_piece(LlamaToken(*id), &mut decoder, false, None)
                .unwrap()
        })
        .collect()
}

fn context<'a>(backend: &LlamaBackend, model: &'a LlamaModel, rows: u32) -> LlamaContext<'a> {
    let params = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(2048))
        .with_n_batch(512)
        .with_n_ubatch(512)
        .with_output_limits(rows, rows);
    model.new_context(backend, params).unwrap()
}

fn order(task: usize, launch: usize) -> [usize; 4] {
    let mut widths = [0, 1, 2, 4];
    widths.rotate_left((task + launch) % 4);
    widths
}

#[test]
#[ignore = "pinned Qwen3 4B target, 0.6B draft and a fresh GEN2_PAIR_OUTPUT path"]
fn live_draft_pair() {
    if cfg!(debug_assertions) {
        panic!("use --release");
    }
    let launch = env::var("GEN2_PAIR_LAUNCH")
        .unwrap()
        .parse::<usize>()
        .unwrap();
    assert!((1..=3).contains(&launch));
    let device = env::var("GEN2_PAIR_DEVICE").unwrap();
    let mut output = File::create_new(env::var_os("GEN2_PAIR_OUTPUT").unwrap()).unwrap();
    let paths = [
        artifact("GEN2_PAIR_TARGET", TARGET),
        artifact("PIO_TEST_MODEL", DRAFT),
    ];
    let backend = LlamaBackend::init().unwrap();
    assert!(backend.supports_gpu_offload());
    let params = LlamaModelParams::default().with_n_gpu_layers(u32::MAX);
    let [(target, target_load_us), (draft, draft_load_us)] = paths.map(|path| {
        let start = Instant::now();
        let model = LlamaModel::load_from_file(&backend, path, &params).unwrap();
        (model, start.elapsed().as_micros() as u64)
    });
    assert_eq!((target.n_layer(), draft.n_layer()), (36, 28));
    assert_eq!(target.n_vocab(), draft.n_vocab());
    assert_eq!(target.token_eos(), draft.token_eos());
    let mut big = context(&backend, &target, 5);
    let mut small = context(&backend, &draft, 1);
    let mut run = Run {
        target: TARGET.into(),
        draft: DRAFT.into(),
        native: env!("GEN2_LLAMA_REVISION").into(),
        device,
        launch,
        target_load_us,
        draft_load_us,
        samples: Vec::new(),
    };
    for (index, (prompt, cap)) in
        std::iter::once(("Name ten forest birds in alphabetical order.", 16))
            .chain(TASKS)
            .enumerate()
    {
        let ids = prompt_tokens(&target, prompt);
        assert_eq!(ids, prompt_tokens(&draft, prompt));
        for width in order(index.saturating_sub(1), launch) {
            for ctx in [&mut big, &mut small] {
                ctx.synchronize();
                ctx.clear_kv_cache();
                assert_eq!(ctx.kv_cache_seq_pos_max(0), -1);
            }
            let trace = native::generate(
                &mut big,
                (width > 0).then_some(&mut small),
                &ids,
                cap,
                width,
            );
            if index == 0 {
                continue;
            }
            let task = index - 1;
            let text = text(&target, &trace.tokens);
            eprintln!(
                "task {task} width {width} tokens {} first {} end {} count {}/{} {:?}",
                trace.tokens.len(),
                trace.first_us,
                trace.complete_us,
                trace.accepted,
                trace.verified,
                text.chars().take(60).collect::<String>()
            );
            run.samples.push(Sample {
                task,
                cap,
                width,
                prompt_tokens: ids.len(),
                text,
                trace,
            });
        }
    }
    serde_json::to_writer(&mut output, &run).unwrap();
    output.flush().unwrap();
}

fn archive(launch: usize) -> Run {
    let root =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("benches/results/embedded/draft-pair");
    serde_json::from_reader(File::open(root.join(format!("launch-{launch}.json"))).unwrap())
        .unwrap()
}

fn arm(run: &Run, task: usize, width: usize) -> &Sample {
    run.samples
        .iter()
        .find(|v| v.task == task && v.width == width)
        .unwrap()
}

fn first_difference(a: &Trace, b: &Trace) -> Option<usize> {
    a.tokens
        .iter()
        .zip(&b.tokens)
        .position(|(x, y)| x != y)
        .or_else(|| {
            (a.tokens.len() != b.tokens.len() || a.ended != b.ended)
                .then_some(a.tokens.len().min(b.tokens.len()))
        })
}

#[derive(Serialize, Deserialize)]
struct Boundary {
    task: usize,
    rows: usize,
    position: usize,
    plain_id: i32,
    other_id: i32,
    plain_score: f32,
    other_score: f32,
    sampled_id: i32,
}

#[test]
#[ignore = "pinned target, launch 1 archive and a fresh GEN2_BOUNDARY_OUTPUT"]
fn replay_target_prefixes() {
    use llama_cpp_2::{llama_batch::LlamaBatch, sampling::LlamaSampler};
    let run = archive(1);
    let mut output = File::create_new(env::var_os("GEN2_BOUNDARY_OUTPUT").unwrap()).unwrap();
    let path = artifact("GEN2_PAIR_TARGET", TARGET);
    let backend = LlamaBackend::init().unwrap();
    let params = LlamaModelParams::default().with_n_gpu_layers(u32::MAX);
    let model = LlamaModel::load_from_file(&backend, path, &params).unwrap();
    let mut ctx = context(&backend, &model, 5);
    let mut probes = Vec::new();
    let mut batch = LlamaBatch::new(512, 1);
    for (task, (prompt, cap)) in TASKS
        .into_iter()
        .enumerate()
        .filter(|(_, (_, cap))| *cap == 128)
    {
        let plain = &arm(&run, task, 0).trace;
        let other = &arm(&run, task, 2).trace;
        let Some(position) = first_difference(plain, other) else {
            continue;
        };
        let plain_id = plain.tokens[position];
        let other_id = other.tokens[position];
        let prompt = prompt_tokens(&model, prompt);
        for rows in [1, 2, 3, 5] {
            ctx.synchronize();
            ctx.clear_kv_cache();
            let mut greedy = LlamaSampler::greedy();
            batch.clear();
            batch.add_sequence(&prompt, 0, false).unwrap();
            ctx.decode(&mut batch).unwrap();
            assert_eq!(greedy.sample(&ctx, -1).0, plain.tokens[0]);
            for (index, chunk) in plain.tokens[..cap - 1].chunks(rows).enumerate() {
                let offset = index * rows;
                batch.clear();
                for (j, token) in chunk.iter().enumerate() {
                    batch
                        .add(
                            LlamaToken(*token),
                            (prompt.len() + offset + j) as i32,
                            &[0],
                            true,
                        )
                        .unwrap();
                }
                ctx.decode(&mut batch).unwrap();
                if offset + chunk.len() >= position {
                    let row = (position - 1 - offset) as i32;
                    let sampled_id = greedy.sample(&ctx, row).0;
                    let logits = ctx.get_logits_ith(row);
                    probes.push(Boundary {
                        task,
                        rows,
                        position,
                        plain_id,
                        other_id,
                        plain_score: logits[plain_id as usize],
                        other_score: logits[other_id as usize],
                        sampled_id,
                    });
                    break;
                }
            }
        }
    }
    assert!(!probes.is_empty());
    serde_json::to_writer_pretty(&mut output, &probes).unwrap();
}
