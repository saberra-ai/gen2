use super::{forecast::discard_spare, phase_us, prompt};
use gen2::{
    Event, Model, Runtime,
    advanced::runtime::KvReuse,
    model::ThinkingMode,
    planning::{
        Candidate, ContextPolicy, GenerationContext, NativePhase, Outcome, PrefillPolicy, Task,
    },
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{env, fs::File, time::Instant};

const PAIRS: usize = 34;
const WORDS: [&str; 6] = ["apple", "blue", "green", "red", "white", "black"];

#[derive(Serialize, Deserialize)]
struct Capture {
    model: String,
    sha256: String,
    native: String,
    device: String,
    initial: Sample,
    pairs: Vec<[Sample; 2]>,
}

#[derive(Serialize, Deserialize)]
struct Sample {
    prepare_us: Option<u64>,
    first_us: u64,
    complete_us: u64,
    settled_us: u64,
    create_us: Option<u64>,
    reuse_us: Option<u64>,
    reset_us: u64,
    #[serde(default)]
    prefill_us: Option<u64>,
    #[serde(default)]
    decode_us: Option<u64>,
    #[serde(default)]
    sampling_us: Option<u64>,
    #[serde(default)]
    prefill_wait_us: Option<u64>,
    prompt_tokens: u32,
    output_sha256: String,
}

#[derive(Clone, Copy)]
enum Preparation {
    None,
    Empty,
    Compute,
}

fn measure(model: &Model, word: &str, mode: Preparation) -> Sample {
    let prepare = !matches!(mode, Preparation::None);
    let rt = model.runtime();
    let request = |word| {
        model
            .generate(prompt(word))
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(4)
    };
    let generation = request(word);
    let initial = generation.explain_schedule();
    assert_eq!(initial.context_policy, Some(ContextPolicy::TryReuse));
    assert_eq!(initial.expected_context, Some(GenerationContext::Created));
    let prepare_us = prepare.then(|| {
        let start = Instant::now();
        assert!(match mode {
            Preparation::Empty => generation.prepare_context().unwrap(),
            Preparation::Compute => generation.prepare_inference().unwrap(),
            Preparation::None => unreachable!(),
        });
        start.elapsed().as_micros() as u64
    });
    if matches!(mode, Preparation::Compute) {
        assert!(rt.execution_reports().is_empty());
        assert_eq!(initial.preparation_tokens(), Some(64));
    }
    let preview = generation.explain_schedule();
    let expected = if prepare {
        GenerationContext::Reused
    } else {
        GenerationContext::Created
    };
    assert_eq!(preview.expected_context, Some(expected));
    let start = Instant::now();
    let mut stream = generation.stream().unwrap();
    assert!(
        stream.any(|event| matches!(event.unwrap(), Event::TextDelta(text) if !text.is_empty()))
    );
    let first_us = start.elapsed().as_micros() as u64;
    let response = stream.finish().unwrap();
    let complete_us = start.elapsed().as_micros() as u64;
    let stats = rt.stats();
    let settled_us = start.elapsed().as_micros() as u64;
    assert_eq!(stats.active_sessions, 0);
    assert_eq!(response.text(), [word; 4].join(" "));
    let report = response.execution_report().unwrap();
    assert_eq!(report.kv_reuse, Some(KvReuse::Cold));
    assert_eq!(report.completion_tokens, Some(4));
    assert_eq!(report.outcome, Outcome::Length);
    let a = rt.explain_analyze(report.request_id).unwrap();
    assert_eq!(a.schedule, Some(preview));
    assert_eq!(a.generation_context(), Some(expected));
    assert!(a.controller.slot_released_us.is_some());
    let prompt_tokens = report.prompt_tokens.unwrap();
    assert_eq!(a.prefill.unwrap().batch_tokens(), &[prompt_tokens as usize]);
    assert_eq!(
        a.native[&NativePhase::Prefill].submitted_tokens,
        Some(u64::from(prompt_tokens))
    );
    assert_eq!(a.native[&NativePhase::Sampling].calls, 4);
    assert_eq!(a.native[&NativePhase::Decode].calls, 3);
    Sample {
        prepare_us,
        first_us,
        complete_us,
        settled_us,
        prompt_tokens,
        create_us: phase_us(&a.native, NativePhase::ContextCreate, !prepare),
        reuse_us: phase_us(&a.native, NativePhase::ContextReuse, prepare),
        reset_us: phase_us(&a.native, NativePhase::ContextReset, true).unwrap(),
        prefill_us: Some(a.native[&NativePhase::Prefill].total_us),
        prefill_wait_us: a.native.get(&NativePhase::PrefillWait).map(|t| t.total_us),
        sampling_us: Some(a.native[&NativePhase::Sampling].total_us),
        decode_us: Some(a.native[&NativePhase::Decode].total_us),
        output_sha256: hex::encode(Sha256::digest(response.text().as_bytes())),
    }
}

#[test]
#[ignore = "requires a pinned Metal GGUF and fresh GEN2_PREPARE_OUTPUT"]
fn live_preparation() {
    if cfg!(debug_assertions) {
        panic!("use --release");
    }
    let model = env::var("GEN2_FIRST_TEXT_MODEL").unwrap();
    let pins: serde_json::Value =
        serde_json::from_str(include_str!("../../benches/fixtures/embedded/models.json")).unwrap();
    let sha256 = pins[&model]["sha256"].as_str().unwrap().to_owned();
    let candidate = Candidate::verified_local(
        &model,
        env::var_os("PIO_TEST_MODEL").unwrap(),
        hex::decode(&sha256).unwrap().try_into().unwrap(),
    )
    .unwrap();
    let rt = Runtime::builder()
        .catalog([candidate])
        .execution_history(4)
        .max_active_sessions(1)
        .resident_memory_budget_mb(4096)
        .include_meta(false)
        .prefill_policy(PrefillPolicy::FirstText)
        .reuse_one_shot_contexts(true)
        .build()
        .unwrap();
    let loaded = rt
        .auto()
        .task(Task::Assistant)
        .context(4096)
        .load()
        .unwrap();
    let offload = loaded.info().offload.unwrap();
    assert!(offload.layers > 0 && offload.backend.as_deref() == Some("MTL"));
    let choice = env::var("GEN2_PREPARE_FIRST").unwrap();
    let prepare_first = match choice.as_str() {
        "1" | "empty" => Preparation::Empty,
        "0" => Preparation::None,
        "compute" => Preparation::Compute,
        _ => panic!("set GEN2_PREPARE_FIRST to 0, 1, empty or compute"),
    };
    let initial = measure(&loaded, "apple", prepare_first);
    assert_eq!(rt.execution_reports().len(), 1);
    let mut pairs = Vec::new();
    if choice == "1" {
        for i in 0..PAIRS {
            let pair = [i % 2 == 1, i % 2 == 0].map(|prepare| {
                discard_spare(&rt);
                for _ in 0..2 {
                    assert_eq!(rt.stats().active_sessions, 0);
                }
                measure(
                    &loaded,
                    WORDS[i % WORDS.len()],
                    if prepare {
                        Preparation::Empty
                    } else {
                        Preparation::None
                    },
                )
            });
            pairs.push(pair);
        }
    }
    let run = Capture {
        model,
        sha256,
        native: env!("GEN2_LLAMA_REVISION").into(),
        device: format!("{offload:?}"),
        initial,
        pairs,
    };
    let file = File::create_new(env::var_os("GEN2_PREPARE_OUTPUT").unwrap()).unwrap();
    serde_json::to_writer(file, &run).unwrap();
}

#[test]
#[ignore = "requires PIO_TEST_MODEL"]
fn unused_context_yields_to_veto_and_eviction() {
    use gen2::Error;
    use gen2::advanced::runtime::KvCachePolicy;
    for sharing in [false, true] {
        let cache = if sharing {
            KvCachePolicy::memory("profile", 128 << 20).with_shared_prompts()
        } else {
            KvCachePolicy::disabled()
        };
        let rt = Runtime::builder()
            .execution_history(4)
            .max_active_sessions(1)
            .resident_memory_budget_mb(4096)
            .kv_cache(cache)
            .reuse_one_shot_contexts(true)
            .build()
            .unwrap();
        let model = rt
            .load_with(env::var_os("PIO_TEST_MODEL").unwrap())
            .context(4096)
            .load()
            .unwrap();
        let pending = model
            .generate(prompt("green"))
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(4);
        if sharing {
            assert!(matches!(
                pending.prepare_context(),
                Err(Error::Unsupported(_))
            ));
            assert!(matches!(
                pending.prepare_inference(),
                Err(Error::Unsupported(_))
            ));
            assert!(rt.execution_reports().is_empty());
            continue;
        }
        assert!(pending.prepare_context().unwrap());
        assert!(!pending.prepare_context().unwrap());
        assert!(rt.execution_reports().is_empty());
        assert_eq!(rt.stats().active_sessions, 0);
        discard_spare(&rt);
        assert_eq!(
            pending.explain_schedule().expected_context,
            Some(GenerationContext::Created)
        );
        assert!(pending.prepare_context().unwrap());
        rt.evict(&model).unwrap();
        assert_eq!(rt.stats().resident_models, 0);
        assert!(matches!(
            pending.prepare_context(),
            Err(Error::ModelNotLoaded)
        ));
        assert_eq!(rt.stats().estimated_resident_mb, 0);
        assert!(rt.execution_reports().is_empty());
        rt.preload(&model).unwrap();
        assert!(pending.prepare_context().unwrap());
        let reply = model
            .generate(prompt("blue"))
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(4)
            .run()
            .unwrap();
        assert_eq!(reply.text(), ["blue"; 4].join(" "));
        let id = reply.execution_report().unwrap().request_id;
        assert_eq!(rt.stats().active_sessions, 0);
        assert_eq!(rt.execution_reports().len(), 1);
        let analysis = rt.explain_analyze(id).unwrap();
        assert_eq!(
            analysis.generation_context(),
            Some(GenerationContext::Reused)
        );
        phase_us(&analysis.native, NativePhase::ContextCreate, false);
    }
}

impl Sample {
    fn check(&self, word: &str, prepared: bool) {
        assert_eq!(self.prepare_us.is_some(), prepared);
        assert_eq!(self.create_us.is_some(), !prepared);
        assert_eq!(self.reuse_us.is_some(), prepared);
        assert!(self.prompt_tokens > 0);
        assert!(self.first_us > 0 && self.first_us <= self.complete_us);
        assert!(self.complete_us <= self.settled_us);
        assert_eq!(
            self.output_sha256,
            hex::encode(Sha256::digest([word; 4].join(" ").as_bytes()))
        );
    }

    fn clocks(&self) -> [u64; 5] {
        let worker = self.prepare_us.unwrap_or(0);
        [
            worker,
            self.first_us,
            self.complete_us,
            self.settled_us,
            worker + self.complete_us,
        ]
    }
}

fn summary(name: &str, rows: &[[u64; 5]]) {
    for (idx, clock) in ["worker", "first", "complete", "settled", "serial"]
        .iter()
        .enumerate()
    {
        let mut times: Vec<_> = rows.iter().map(|row| row[idx]).collect();
        times.sort_unstable();
        let n = times.len();
        let median = (times[(n - 1) / 2] + times[n / 2]) as f64 / 2.;
        let p95 = times[(95 * n).div_ceil(100) - 1];
        eprintln!(
            "{name} {clock} p50={median}us p95={p95}us <100ms={}/{}",
            times.partition_point(|&v| v < 100_000),
            n
        );
    }
}

#[test]
fn replay_preparation() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("benches/results/embedded/generation/prepared");
    let pins: serde_json::Value =
        serde_json::from_str(include_str!("../../benches/fixtures/embedded/models.json")).unwrap();
    for (file, model) in [("qwen", "qwen3-0.6b"), ("llama", "llama-3.2-3b-instruct")] {
        let mut arms = [Vec::new(), Vec::new()];
        for launch in 1..=3 {
            for prepared in [false, true] {
                let path = root.join(format!("{file}-{launch}-{}.json", usize::from(prepared)));
                let run: Capture = serde_json::from_reader(File::open(path).unwrap()).unwrap();
                assert_eq!(run.model, model);
                assert_eq!(run.sha256, pins[model]["sha256"]);
                assert_eq!(run.native, "8642541b255bfb5dc39cd351a178be09013a55d6");
                assert!(run.device.contains("MTL") && run.device.contains("Apple M4 Pro"));
                run.initial.check("apple", prepared);
                eprintln!(
                    "{file} {launch} first request prepared={prepared} {:?}",
                    run.initial.clocks()
                );
                assert_eq!(run.pairs.len(), if prepared { PAIRS } else { 0 });
                for (i, pair) in run.pairs.into_iter().enumerate() {
                    assert_eq!(pair[0].prompt_tokens, pair[1].prompt_tokens);
                    for (index, sample) in pair.into_iter().enumerate() {
                        let arm = (i + index) % 2;
                        sample.check(WORDS[i % WORDS.len()], arm == 1);
                        arms[arm].push(sample.clocks());
                    }
                }
            }
        }
        for (idx, clock) in [(1, "first"), (2, "complete"), (3, "settled"), (4, "serial")] {
            let mut differences: Vec<_> = arms[0]
                .iter()
                .zip(&arms[1])
                .map(|(a, b)| i128::from(a[idx]) - i128::from(b[idx]))
                .collect();
            let savings = |rows: &mut [i128]| {
                rows.sort_unstable();
                let n = rows.len();
                (rows[(n - 1) / 2] + rows[n / 2]) as f64 / 2.
            };
            for (i, rows) in differences
                .as_chunks_mut::<PAIRS>()
                .0
                .iter_mut()
                .enumerate()
            {
                let median = savings(rows);
                eprintln!("{file} launch {} {clock} median saved {median}us", i + 1);
                if idx == 1 || idx == 2 {
                    assert!(median >= 10_000., "{file} {clock} missed the 10 ms target");
                }
            }
            let median = savings(&mut differences);
            let n = differences.len();
            let faster = n - differences.partition_point(|&us| us <= 0);
            eprintln!("{file} {clock} median saved {median}us faster={faster}/{n}");
        }
        summary(&format!("{file} on demand"), &arms[0]);
        summary(&format!("{file} prepared"), &arms[1]);
    }
}
