#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Event, Message, Model, Runtime, Session,
    advanced::runtime::{KvCachePolicy, KvReuse},
    model::ThinkingMode,
    planning::{Candidate, KvType, NativePhase, Outcome, Task},
};
use serde::{Deserialize, Serialize};
use std::{env, fs::File, io::Write, time::Instant};

const MIB: u64 = 1 << 20;
const BUDGET: u64 = 24 * 1024;
const CAP: usize = 32;
const CASES: [(&str, &str); 5] = [
    ("seed", "red"),
    ("left", "blue"),
    ("right", "green"),
    ("edit", "white"),
    ("parent", "blue"),
];

#[derive(Deserialize, Serialize)]
struct Capture {
    name: String,
    sha256: String,
    native: String,
    kv: String,
    depth: usize,
    device: String,
    context_mb: u64,
    resident_mb: u64,
    cache_mb: u64,
    #[serde(default)]
    prompts_only: bool,
    total_mb: u64,
    samples: Vec<Sample>,
}

#[derive(Deserialize, Serialize)]
struct Sample {
    path: String,
    text: String,
    prompt: u64,
    completion: u64,
    reuse: String,
    retained: u64,
    submitted: u64,
    tokenizations: u64,
    prefill_calls: u64,
    decoded: u64,
    decode_calls: u64,
    first_us: u64,
    last_us: u64,
    complete_us: u64,
    max_gap_us: u64,
    cache_bytes: u64,
    copy_us: u64,
    saves: u64,
    evictions: u64,
}

impl Capture {
    fn wrong_answers(&self) -> Vec<&str> {
        self.samples
            .iter()
            .zip(CASES)
            .filter_map(|(s, (path, word))| {
                (s.completion != CAP as u64 || s.text != vec![word; CAP].join(" ")).then_some(path)
            })
            .collect()
    }

    fn check(&self) {
        assert!(self.total_mb <= BUDGET);
        assert_eq!(self.total_mb, self.resident_mb + self.cache_mb);
        assert!(self.resident_mb > self.context_mb);
        let depth = self.depth as u64;
        assert_eq!(self.samples.len(), CASES.len());
        for (s, (path, _)) in self.samples.iter().zip(CASES) {
            assert_eq!(s.path, path);
            assert!(s.prompt > depth);
            assert!(s.submitted > 0 && s.submitted + s.retained == s.prompt);
            assert!(s.prompt + s.completion <= depth + 512);
            assert!(s.prefill_calls > 0 && s.prefill_calls <= s.submitted);
            assert_eq!(s.tokenizations, 1);
            assert_eq!(s.decoded, s.completion);
            assert_eq!(s.decode_calls, s.decoded);
            assert!(!s.text.is_empty() && (1..=CAP as u64).contains(&s.completion));
            assert!(s.first_us > 0 && s.first_us <= s.last_us && s.last_us <= s.complete_us);
            assert!(s.max_gap_us <= s.last_us - s.first_us);
            assert!(s.cache_bytes <= self.cache_mb * MIB);
            assert!(s.copy_us <= s.complete_us);
            match path {
                "seed" | "edit" => assert_eq!((s.reuse.as_str(), s.retained), ("cold", 0)),
                "parent" => {
                    assert_eq!(s.reuse, "warm");
                    assert!(s.retained >= depth);
                    assert_eq!(s.text, self.samples[1].text);
                }
                "right" if !self.prompts_only && s.reuse == "cold" => assert_eq!(s.retained, 0),
                _ => assert_eq!((s.reuse.as_str(), s.retained), ("shared", depth)),
            }
            if self.prompts_only {
                assert_eq!(s.saves, u64::from(matches!(path, "seed" | "edit")));
                if path == "parent" {
                    assert_eq!(s.copy_us, 0);
                }
            }
        }
    }
}

fn input(word: &str) -> String {
    format!(
        "Repeat this sequence. Respond with only the sequence.\n{}",
        vec![word; CAP].join(" ")
    )
}

fn history(depth: usize, tag: &str) -> Message {
    Message::user(format!(
        "Archive {tag}. Read this list for the next request.\n{}",
        " apple".repeat(depth)
    ))
}

fn measure(model: &Model, chat: &mut Session, (path, word): (&str, &str)) -> Sample {
    let rt = model.runtime();
    let before = rt.kv_cache_stats();
    let prompt = input(word);
    let start = Instant::now();
    let mut stream = model
        .turn(chat)
        .user(prompt)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(CAP)
        .stream()
        .unwrap();
    let mut first = None;
    let mut last = None;
    let mut max_gap_us = 0;
    let mut text = String::new();
    for event in stream.by_ref() {
        if let Event::TextDelta(piece) = event.unwrap()
            && !piece.is_empty()
        {
            let at = start.elapsed().as_micros() as u64;
            first.get_or_insert(at);
            if let Some(prev) = last.replace(at) {
                max_gap_us = max_gap_us.max(at - prev);
            }
            text.push_str(&piece);
        }
    }
    let reply = stream.finish().unwrap();
    let complete_us = start.elapsed().as_micros() as u64;
    assert_eq!(reply.text(), text);
    let report = reply.execution_report().unwrap();
    assert!(matches!(report.outcome, Outcome::Stop | Outcome::Length));
    assert!(report.first_reasoning_us.is_none());
    let _ = rt.stats();
    let analysis = rt.explain_analyze(report.request_id).unwrap();
    assert!(analysis.controller.slot_released_us.is_some());
    let prefill = analysis.native[&NativePhase::Prefill];
    let decode = analysis.native[&NativePhase::Decode];
    let (reuse, retained) = match report.kv_reuse.unwrap() {
        KvReuse::Cold => ("cold".to_string(), 0),
        KvReuse::SharedPrompt(n) => ("shared".to_string(), n),
        KvReuse::WarmAppend(n) => ("warm".to_string(), n),
        KvReuse::ExactRestore(n) => ("restored".to_string(), n),
        KvReuse::Miss(reason) => (format!("miss-{reason:?}"), 0),
        other => panic!("unhandled {other:?}"),
    };
    assert_eq!(chat.shed(), 0, "{path} shed conversation history");
    let after = rt.kv_cache_stats();
    let sample = Sample {
        path: path.into(),
        text,
        prompt: report.prompt_tokens.unwrap().into(),
        completion: report.completion_tokens.unwrap().into(),
        reuse,
        retained: retained as u64,
        submitted: prefill.submitted_tokens.unwrap(),
        tokenizations: analysis.native[&NativePhase::Tokenization].calls,
        prefill_calls: prefill.calls,
        decoded: decode.submitted_tokens.unwrap(),
        decode_calls: decode.calls,
        first_us: first.unwrap(),
        last_us: last.unwrap(),
        complete_us,
        max_gap_us,
        cache_bytes: after.memory_bytes,
        copy_us: (after.copy_time - before.copy_time).as_micros() as u64,
        saves: after.saves - before.saves,
        evictions: after.evictions - before.evictions,
    };
    eprintln!("{}", serde_json::to_string(&sample).unwrap());
    sample
}

#[test]
#[ignore = "requires pinned Metal GGUF and fresh GEN2_LONG_OUTPUT"]
fn live_long_context() {
    if cfg!(debug_assertions) {
        panic!("use --release");
    }
    let name = env::var("GEN2_FIRST_TEXT_MODEL").unwrap();
    let depth = env::var("GEN2_LONG_DEPTH")
        .unwrap()
        .parse::<usize>()
        .unwrap();
    assert!(matches!(depth, 2048 | 8192 | 32768));
    let kv = env::var("GEN2_LONG_KV").unwrap();
    let (layout, per_2k) = match kv.as_str() {
        "q8" => (KvType::Q8, 119),
        "f16" => (KvType::F16, 224),
        _ => panic!("unknown layout"),
    };
    let mut output = File::create_new(env::var_os("GEN2_LONG_OUTPUT").unwrap()).unwrap();
    let pins: serde_json::Value =
        serde_json::from_str(include_str!("../benches/fixtures/embedded/models.json")).unwrap();
    let sha256 = pins[&name]["sha256"].as_str().unwrap().to_owned();
    let candidate = Candidate::verified_local(
        &name,
        env::var_os("PIO_TEST_MODEL").unwrap(),
        hex::decode(&sha256).unwrap().try_into().unwrap(),
    )
    .unwrap()
    .gpu_layers(29)
    .kv_type(layout);
    let context = depth as u32 + 512;
    let cache_mb = (per_2k * u64::from(context) * 3).div_ceil(2048) + 128;
    let prompts_only = env::var_os("GEN2_LONG_PROMPTS_ONLY").is_some();
    let cache = if prompts_only {
        KvCachePolicy::prompts_only("long-context", cache_mb * MIB)
    } else {
        KvCachePolicy::memory("long-context", cache_mb * MIB).with_shared_prompts()
    };
    let rt = Runtime::builder()
        .catalog([candidate])
        .execution_history(8)
        .max_active_sessions(2)
        .resident_memory_budget_mb(BUDGET)
        .kv_cache(cache)
        .include_meta(false)
        .build()
        .unwrap();
    let request = rt
        .auto()
        .task(Task::Assistant)
        .context(context)
        .kv_type(layout);
    let selected = request.explain().unwrap();
    eprintln!("plan {selected:?}");
    let model = request.load().unwrap();
    let offload = model.info().offload.unwrap();
    assert_eq!(offload.layers, 29);
    assert_eq!(offload.backend.as_deref(), Some("MTL"));
    let plan = model.memory_plan().unwrap();
    assert_eq!(plan.context_tokens, context);
    assert_eq!(plan.concurrent_sessions, 2);
    let ledger = rt.admission_ledger().unwrap();
    assert_eq!(ledger.total_mb, Some(plan.total_mb + cache_mb));
    let mut run = Capture {
        name,
        sha256,
        native: env!("GEN2_LLAMA_REVISION").into(),
        kv,
        depth,
        device: format!("{offload:?}"),
        context_mb: plan.context_mb,
        resident_mb: plan.total_mb,
        cache_mb,
        prompts_only,
        total_mb: ledger.total_mb.unwrap(),
        samples: Vec::new(),
    };
    let mut parent = Session::new();
    let first = parent.push(history(depth, "one"));
    parent.push(Message::assistant_structured("Ready.", None));
    run.samples.push(measure(&model, &mut parent, CASES[0]));
    assert!(run.samples[0].prompt >= depth as u64);
    let original = parent.messages().to_vec();
    for &case in &CASES[1..4] {
        let mut fork = parent.fork();
        if case.0 == "edit" {
            fork.replace_message(first, history(depth, "two")).unwrap();
        }
        run.samples.push(measure(&model, &mut fork, case));
        assert_eq!(parent.messages(), original);
        assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(run.total_mb));
    }
    run.samples.push(measure(&model, &mut parent, CASES[4]));
    drop(parent);
    rt.evict(&model).unwrap();
    rt.clear_kv_cache().unwrap();
    assert_eq!(rt.kv_cache_stats().memory_bytes, 0);
    rt.disable_kv_cache();
    assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(0));
    serde_json::to_writer(&mut output, &run).unwrap();
    output.flush().unwrap();
    run.check();
    assert_eq!(run.wrong_answers(), Vec::<&str>::new(), "incorrect replies");
}

fn archived(model: &str, kv: &str, depth: usize, prompts_only: bool) -> Capture {
    read_run("", model, kv, depth, prompts_only)
}

fn read_run(directory: &str, model: &str, kv: &str, depth: usize, prompts_only: bool) -> Capture {
    let policy = if prompts_only { "prompts" } else { "both" };
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("benches/results/embedded/long-context");
    let path = root
        .join(directory)
        .join(format!("{policy}-{model}-{kv}-{depth}.json"));
    let run: Capture = serde_json::from_reader(File::open(path).unwrap()).unwrap();
    let pins: serde_json::Value =
        serde_json::from_str(include_str!("../benches/fixtures/embedded/models.json")).unwrap();
    let name = if model == "qwen" {
        "qwen3-0.6b"
    } else {
        "llama-3.2-3b-instruct"
    };
    assert_eq!(run.name, name);
    assert_eq!(pins[name]["sha256"], run.sha256);
    assert_eq!(run.native, "8642541b255bfb5dc39cd351a178be09013a55d6");
    assert!(run.device.contains("MTL") && run.device.contains("Apple M4 Pro"));
    assert_eq!(
        (run.kv.as_str(), run.depth, run.prompts_only),
        (kv, depth, prompts_only)
    );
    run.check();
    run
}

fn assert_same_workload(a: &Capture, b: &Capture) {
    assert_eq!(a.total_mb, b.total_mb);
    assert_eq!(a.cache_mb, b.cache_mb);
    assert_eq!(a.context_mb, b.context_mb);
    for (x, y) in a.samples.iter().zip(&b.samples) {
        assert_eq!(
            (&x.text, x.prompt, x.completion),
            (&y.text, y.prompt, y.completion)
        );
    }
}

#[test]
fn replay_long_context() {
    for model in ["qwen", "llama"] {
        for depth in [2048, 8192] {
            let f16 = archived(model, "f16", depth, false);
            let q8 = archived(model, "q8", depth, false);
            assert!(q8.context_mb < f16.context_mb);
            for control in [&f16, &q8] {
                let right = &control.samples[2];
                assert_eq!(right.retained, if depth == 2048 { 2048 } else { 0 });
                if model == "qwen" && depth == 8192 {
                    assert_eq!(control.wrong_answers(), ["edit"]);
                    assert_eq!(control.samples[3].text, ["white"; 22].join(" "));
                    assert_eq!(control.samples[3].completion, 22);
                } else {
                    assert!(control.wrong_answers().is_empty());
                }
                if depth == 2048
                    || matches!(
                        (model, control.kv.as_str()),
                        ("qwen", "f16") | ("llama", "q8")
                    )
                {
                    let prompts = archived(model, &control.kv, depth, true);
                    assert_same_workload(control, &prompts);
                    if depth == 8192 {
                        let repeat = read_run("repeat", model, &control.kv, depth, false);
                        let prefixes = read_run("repeat", model, &control.kv, depth, true);
                        assert_same_workload(control, &repeat);
                        assert_same_workload(&repeat, &prefixes);
                        assert_eq!(repeat.samples[2].retained, 0);
                        assert_eq!(prefixes.samples[2].retained, 8192);
                    }
                    assert!(control.samples[4].copy_us > 0);
                }
            }
        }
    }
}

#[test]
fn retained_input_does_not_qualify_an_invalid_answer() {
    let f16 = archived("llama", "f16", 32768, false);
    let q8 = archived("llama", "q8", 32768, false);
    assert!(q8.context_mb < f16.context_mb);
    for llama in [f16, q8] {
        assert!(llama.wrong_answers().is_empty());
        assert_eq!(llama.samples[2].submitted, 32952);
        assert_eq!(llama.samples[4].submitted, 52);
    }
    for (kv, repeats) in [("q8", [1, 1, 2, 1, 1]), ("f16", [1, 2, 2, 1, 2])] {
        let run = archived("qwen", kv, 32768, false);
        assert_eq!(
            run.wrong_answers(),
            ["seed", "left", "right", "edit", "parent"]
        );
        for (s, count) in run.samples.iter().zip(repeats) {
            assert_eq!(s.text, "</think>\n\n".repeat(count));
            assert_eq!(s.completion, count as u64 * 2);
        }
    }
}

#[test]
fn reject_shortened_history_and_false_reuse() {
    for change in 0..3 {
        let mut run = archived("qwen", "q8", 2048, false);
        match change {
            0 => {
                run.samples[0].prompt = 61;
                run.samples[0].submitted = 61;
            }
            1 => run.samples[1].submitted += 1,
            _ => run.samples[3].retained = 2048,
        }
        assert!(std::panic::catch_unwind(|| run.check()).is_err());
    }
}
