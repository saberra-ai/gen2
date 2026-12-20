#![cfg(feature = "llama-prompt-lookup")]

use gen2::{
    Event, Model, Runtime,
    advanced::runtime::KvReuse,
    model::ThinkingMode,
    planning::{
        Candidate, GenerationContext, NativePhase, Outcome, PrefillPolicy, PromptLookupPolicy, Task,
    },
};
use serde::{Deserialize, Serialize};
use std::{env, fs::File, time::Instant};

const WORDS: [&str; 6] = ["apple", "blue", "green", "red", "white", "black"];
const PASSAGE: &str = "The old bridge crosses the river just north of the market. At noon the last boat leaves for the island.";
const PROMPTS: [&str; 3] = [
    "Copy the passage below exactly. Return only the passage.",
    "Copy the passage below, replacing north with south and noon with sunset. Return only the edited passage.",
    "Write two sentences about a scientist watching the night sky. Avoid mentioning the instrument.",
];

fn repeat(word: &str, n: usize) -> String {
    format!(
        "Repeat this sequence. Respond with only the sequence.\n{}",
        vec![word; n].join(" ")
    )
}

fn input(index: usize) -> (String, usize) {
    if let Some(word) = WORDS.get(index) {
        (repeat(word, 16), 16)
    } else {
        let task = (index - WORDS.len()) % PROMPTS.len();
        let prompt = PROMPTS[task];
        (
            if task == 2 {
                prompt.to_owned()
            } else {
                format!("{prompt}\n{PASSAGE}")
            },
            32,
        )
    }
}

#[derive(Serialize, Deserialize)]
struct Capture {
    model: String,
    sha256: String,
    native: String,
    device: String,
    pairs: Vec<[Sample; 2]>,
}

#[derive(Serialize, Deserialize)]
struct Sample {
    lookup: bool,
    text: String,
    length: bool,
    prompt: u32,
    batches: Vec<usize>,
    tokens: u32,
    first_us: u64,
    complete_us: u64,
    settled_us: u64,
    max_gap_us: u64,
    samples: u64,
    decodes: u64,
    blocks: u64,
    proposed: u64,
    verified: u64,
    accepted: u64,
    proposal_us: u64,
    verification_us: u64,
    max_block_us: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    feedback: Option<Feedback>,
}

#[derive(Serialize, Deserialize)]
struct Feedback {
    overruns: u8,
    proposal_limit: usize,
}

impl From<gen2::planning::LookupFeedback> for Feedback {
    fn from(state: gen2::planning::LookupFeedback) -> Self {
        Self {
            overruns: state.overruns,
            proposal_limit: state.proposal_limit,
        }
    }
}

fn configure(
    request: gen2::model::Generation<'_>,
    lookup: bool,
    budget_us: Option<u64>,
) -> gen2::model::Generation<'_> {
    let request = match (lookup, budget_us) {
        (true, Some(us)) => {
            request.prompt_lookup_with_block_limit(std::time::Duration::from_micros(us))
        }
        (true, None) => request.prompt_lookup(),
        (false, _) => request,
    };
    assert_eq!(
        request.explain_schedule().lookup_block_budget_us,
        budget_us.filter(|_| lookup)
    );
    request
}

fn run(model: &Model, input: &str, cap: usize, lookup: bool) -> Sample {
    run_with_budget(model, input, cap, lookup, None)
}

fn run_with_budget(
    model: &Model,
    input: &str,
    cap: usize,
    lookup: bool,
    budget_us: Option<u64>,
) -> Sample {
    let rt = model.runtime();
    let request = model
        .generate(input.to_owned())
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(cap);
    let request = configure(request, lookup, budget_us);
    let preview = request.explain_schedule();
    assert_eq!(
        preview.prompt_lookup,
        lookup.then_some(PromptLookupPolicy::TryLookup)
    );
    assert_eq!(preview.expected_context, Some(GenerationContext::Reused));
    let start = Instant::now();
    let mut stream = request.stream().unwrap();
    let mut first = None;
    let mut last = None;
    let mut max_gap_us = 0;
    let mut text = String::new();
    for event in stream.by_ref() {
        if let Event::TextDelta(delta) = event.unwrap()
            && !delta.is_empty()
        {
            let t = start.elapsed().as_micros() as u64;
            first.get_or_insert(t);
            if let Some(prev) = last.replace(t) {
                max_gap_us = max_gap_us.max(t - prev);
            }
            text.push_str(&delta);
        }
    }
    let response = stream.finish().unwrap();
    let complete_us = start.elapsed().as_micros() as u64;
    let active = rt.stats().active_sessions;
    let settled_us = start.elapsed().as_micros() as u64;
    assert_eq!(active, 0);
    assert_eq!(text, response.text());
    let report = response.execution_report().unwrap();
    assert!(matches!(report.outcome, Outcome::Length | Outcome::Stop));
    assert_eq!(report.kv_reuse, Some(KvReuse::Cold));
    assert!(report.first_reasoning_us.is_none());
    let analysis = rt.explain_analyze(report.request_id).unwrap();
    assert_eq!(analysis.schedule, Some(preview));
    assert_eq!(
        analysis.generation_context(),
        Some(GenerationContext::Reused)
    );
    assert!(analysis.controller.slot_released_us.is_some());
    let prompt = report.prompt_tokens.unwrap();
    let batches = analysis.prefill.unwrap().batch_tokens().to_vec();
    let stats = analysis.decode.unwrap();
    assert!(stats.first_sample.is_some());
    let d = stats.draft.unwrap_or_default();
    if let Some(feedback) = d.lookup {
        let display = analysis.to_string();
        assert!(display.contains(&format!("Lookup block budget {} µs", budget_us.unwrap())));
        assert!(display.contains(&format!(
            "Lookup overruns {}   Next proposal limit {}",
            feedback.overruns, feedback.proposal_limit
        )));
    }
    let execution = response.stats().execution();
    assert_eq!(d.proposed, u64::from(execution.spec_drafted));
    assert_eq!(d.accepted, u64::from(execution.spec_accepted));
    let calls = |phase| analysis.native.get(&phase).map_or(0, |n| n.calls);
    assert_eq!(calls(NativePhase::ContextReset), 1);
    assert_eq!(
        analysis.native[&NativePhase::Prefill].submitted_tokens,
        Some(u64::from(prompt))
    );
    let decode = analysis.native[&NativePhase::Decode];
    assert_eq!(decode.submitted_tokens, Some(decode.calls + d.verified));
    let row = Sample {
        lookup,
        text,
        length: report.outcome == Outcome::Length,
        prompt,
        batches,
        tokens: report.completion_tokens.unwrap(),
        first_us: first.unwrap(),
        complete_us,
        settled_us,
        max_gap_us,
        samples: calls(NativePhase::Sampling),
        decodes: calls(NativePhase::Decode),
        blocks: d.blocks,
        proposed: d.proposed,
        verified: d.verified,
        accepted: d.accepted,
        proposal_us: d.proposal_us,
        verification_us: d.verification_us,
        max_block_us: d.max_block_us,
        feedback: d.lookup.map(Feedback::from),
    };
    row.validate(cap, lookup);
    row
}

impl Sample {
    fn validate(&self, cap: usize, lookup: bool) {
        assert_eq!(self.lookup, lookup);
        assert_eq!(self.batches.iter().sum::<usize>(), self.prompt as usize);
        assert!(!self.text.is_empty() && self.tokens > 0 && self.tokens as usize <= cap);
        assert!(
            self.first_us > 0
                && self.first_us <= self.complete_us
                && self.complete_us <= self.settled_us
        );
        assert!(self.accepted <= self.verified && self.verified <= self.proposed);
        assert!(self.verified <= 4 * self.blocks && self.blocks <= self.verified);
        assert!(self.decodes <= u64::from(self.tokens));
        assert_eq!(
            self.samples,
            u64::from(self.tokens) + u64::from(!self.length)
        );
        if self.length {
            assert_eq!(self.tokens as usize, cap);
        }
        if !lookup {
            assert_eq!((self.blocks, self.proposed), (0, 0));
            assert_eq!(
                self.decodes,
                u64::from(self.tokens) - u64::from(self.length)
            );
        }
    }
}

const PAIRS: usize = WORDS.len() + 3 * PROMPTS.len();

#[path = "prompt_lookup/interrupt.rs"]
mod interrupt;

fn pinned(slots: usize) -> (Model, Capture) {
    pinned_with_history(slots, 4)
}

fn pinned_with_history(slots: usize, history: usize) -> (Model, Capture) {
    if cfg!(debug_assertions) {
        panic!("use --release");
    }
    let model = env::var("GEN2_FIRST_TEXT_MODEL").unwrap();
    let pins: serde_json::Value =
        serde_json::from_str(include_str!("../benches/fixtures/embedded/models.json")).unwrap();
    let sha256 = pins[&model]["sha256"].as_str().unwrap().to_owned();
    let candidate = Candidate::verified_local(
        &model,
        env::var_os("PIO_TEST_MODEL").unwrap(),
        hex::decode(&sha256).unwrap().try_into().unwrap(),
    )
    .unwrap();
    let rt = Runtime::builder()
        .catalog([candidate])
        .execution_history(history)
        .max_active_sessions(slots)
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
    let capture = Capture {
        model,
        sha256,
        native: env!("GEN2_LLAMA_REVISION").into(),
        device: format!("{offload:?}"),
        pairs: Vec::new(),
    };
    (loaded, capture)
}

#[test]
#[ignore = "requires a pinned Metal GGUF"]
fn lookup_backoff_preserves_edits() {
    let (model, _) = pinned(1);
    let (prompt, cap) = input(WORDS.len() + 1);
    model
        .generate(prompt.clone())
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(cap)
        .prepare_context()
        .unwrap();
    let ordinary = run(&model, &prompt, cap, false);
    assert_eq!(
        ordinary.text,
        PASSAGE.replace("north", "south").replace("noon", "sunset")
    );
    for us in [1, u64::MAX] {
        let row = run_with_budget(&model, &prompt, cap, true, Some(us));
        assert_eq!(row.text, ordinary.text);
        assert_eq!(row.tokens, ordinary.tokens);
        assert_eq!(row.length, ordinary.length);
        let feedback = row.feedback.unwrap();
        if us == 1 {
            assert!(row.blocks <= 2 && row.blocks > 0);
            assert_eq!(u64::from(feedback.overruns), row.blocks);
            assert_eq!(feedback.proposal_limit, 0);
        } else {
            assert!(row.blocks > 2);
            assert_eq!((feedback.overruns, feedback.proposal_limit), (0, 4));
        }
    }
}

#[test]
#[ignore = "requires a pinned Metal GGUF and fresh GEN2_LOOKUP_OUTPUT"]
fn live_prompt_lookup() {
    let (loaded, mut run_data) = pinned(1);
    let rt = loaded.runtime();
    let warm = repeat("yellow", 16);
    loaded
        .generate(warm.clone())
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(16)
        .run()
        .unwrap();
    assert_eq!(rt.stats().active_sessions, 0);
    run(&loaded, &warm, 16, false);
    assert!(run(&loaded, &warm, 16, true).blocks > 0);
    run_data.pairs = (0..PAIRS)
        .map(|i| {
            let (prompt, cap) = input(i);
            let pair = [i % 2 == 1, i % 2 == 0].map(|lookup| run(&loaded, &prompt, cap, lookup));
            assert_eq!(pair[0].batches, pair[1].batches);
            pair
        })
        .collect();
    let file = File::create_new(env::var_os("GEN2_LOOKUP_OUTPUT").unwrap()).unwrap();
    serde_json::to_writer(file, &run_data).unwrap();
}

#[test]
#[ignore = "requires an eligible PIO_TEST_MODEL"]
fn lookup_without_history() {
    use gen2::{output::FinishReason, planning::HostSignals};
    for cpu in [true, false] {
        let rt = Runtime::builder()
            .include_meta(false)
            .execution_history(0)
            .max_active_sessions(1)
            .resident_memory_budget_mb(4096)
            .reuse_one_shot_contexts(!cpu)
            .build()
            .unwrap();
        let load = rt
            .load_with(env::var_os("PIO_TEST_MODEL").unwrap())
            .context(4096);
        let model = if cpu { load.gpu_layers(0) } else { load }.load().unwrap();
        let charge = rt.stats().estimated_resident_mb;
        let request = |cap| {
            model
                .generate(repeat("blue", 16))
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(cap)
                .prompt_lookup()
        };
        let check = |cap, expected| {
            let reply = request(cap).run().unwrap();
            assert!(reply.execution_report().is_none());
            assert_eq!(reply.text(), vec!["blue"; cap].join(" "));
            assert_eq!(reply.finish_reason(), &FinishReason::Length);
            assert_eq!(
                reply.stats().execution().spec_accepted > 0,
                expected,
                "cap {cap}, cpu {cpu}"
            );
            assert_eq!(rt.stats().active_sessions, 0);
            assert_eq!(rt.stats().estimated_resident_mb, charge);
        };
        for cap in [3, 4, 5, 6, 7, 8, 9, 16] {
            check(cap, cap >= 4);
        }
        let limited = request(16)
            .prompt_lookup_with_block_limit(std::time::Duration::from_micros(1))
            .run()
            .unwrap();
        let normal = request(16).run().unwrap();
        assert_eq!(limited.text(), normal.text());
        assert_eq!(limited.finish_reason(), normal.finish_reason());
        let accepted = limited.stats().execution().spec_accepted;
        assert!(accepted > 0 && accepted < normal.stats().execution().spec_accepted);
        for saving in [true, false] {
            let start = Instant::now();
            loop {
                let mut signal = HostSignals::at(Instant::now());
                signal.power_saving = Some(saving);
                if rt.update_host_signals(signal) {
                    break;
                }
                assert!(start.elapsed().as_secs() < 1);
                std::thread::yield_now();
            }
            assert_eq!(
                request(16).explain_schedule().prompt_lookup,
                Some(if saving {
                    PromptLookupPolicy::Host
                } else {
                    PromptLookupPolicy::TryLookup
                })
            );
            check(16, !saving);
        }
        for drain in [true, false] {
            interrupt(&model, drain);
            check(16, true);
        }
        assert!(rt.execution_reports().is_empty());
        rt.evict(&model).unwrap();
        assert_eq!(rt.stats().estimated_resident_mb, 0);
    }
}

fn interrupt(model: &Model, drain: bool) {
    use gen2::output::FinishReason;
    let rt = model.runtime();
    let mut stream = model
        .generate(repeat("apple", 128))
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(128)
        .prompt_lookup()
        .stream()
        .unwrap();
    let mut output = String::new();
    for event in stream.by_ref() {
        if let Event::TextDelta(text) = event.unwrap() {
            output.push_str(&text);
            if output.split_whitespace().count() >= 5 {
                break;
            }
        }
    }
    assert!(output.split_whitespace().count() >= 5);
    let expected = ["apple"; 128].join(" ");
    assert!(expected.starts_with(&output));
    if drain {
        stream.canceller().cancel();
        let partial = stream.finish().unwrap();
        assert_eq!(partial.finish_reason(), &FinishReason::Cancelled);
        assert!(partial.text().starts_with(&output));
        assert!(expected.starts_with(&partial.text()));
    } else {
        drop(stream);
    }
    let start = Instant::now();
    while rt.stats().active_sessions != 0 {
        assert!(start.elapsed().as_secs() < 5);
        std::thread::yield_now();
    }
}

#[test]
#[ignore = "requires an eligible PIO_TEST_MODEL"]
fn lookup_cancellation_records_completed_blocks() {
    let rt = Runtime::builder()
        .include_meta(false)
        .execution_history(4)
        .max_active_sessions(1)
        .resident_memory_budget_mb(4096)
        .reuse_one_shot_contexts(true)
        .build()
        .unwrap();
    let model = rt
        .load_with(env::var_os("PIO_TEST_MODEL").unwrap())
        .context(4096)
        .load()
        .unwrap();
    interrupt(&model, true);
    let id = rt.execution_reports()[0].request_id;
    let analysis = rt.explain_analyze(id).unwrap();
    assert_eq!(rt.execution_reports()[0].outcome, Outcome::Cancelled);
    assert!(analysis.decode.unwrap().draft.unwrap().accepted > 0);
    assert!(analysis.controller.slot_released_us.is_some());
    let unfinished = analysis.unfinished_lookup_proposals().unwrap();
    assert!(unfinished <= 4);
    let native = analysis.native[&NativePhase::Decode];
    assert_eq!(
        native.submitted_tokens,
        Some(native.calls + analysis.decode.unwrap().draft.unwrap().verified + unfinished)
    );
    assert_eq!(
        model
            .generate(repeat("blue", 16))
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(16)
            .prompt_lookup()
            .explain_schedule()
            .expected_context,
        Some(GenerationContext::Created)
    );
}

#[test]
fn replay_prompt_lookup() {
    let pins: serde_json::Value =
        serde_json::from_str(include_str!("../benches/fixtures/embedded/models.json")).unwrap();
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("benches/results/embedded/lookup");
    for (name, model) in [("qwen", "qwen3-0.6b"), ("llama", "llama-3.2-3b-instruct")] {
        for launch in 1..=3 {
            let path = root.join(format!("{name}-{launch}.json"));
            let capture: Capture = serde_json::from_reader(File::open(path).unwrap()).unwrap();
            assert_eq!(capture.model, model);
            assert_eq!(pins[model]["sha256"], capture.sha256);
            assert_eq!(capture.native, "8642541b255bfb5dc39cd351a178be09013a55d6");
            assert!(capture.device.contains("MTL") && capture.device.contains("Apple M4 Pro"));
            assert_eq!(capture.pairs.len(), PAIRS);
            let mut savings = Vec::new();
            for (i, pair) in capture.pairs.iter().enumerate() {
                let (_, cap) = input(i);
                let [plain, lookup] = if i % 2 == 0 {
                    [&pair[0], &pair[1]]
                } else {
                    [&pair[1], &pair[0]]
                };
                plain.validate(cap, false);
                lookup.validate(cap, true);
                assert_eq!(plain.batches, lookup.batches);
                assert_eq!(plain.text, lookup.text);
                assert_eq!(plain.tokens, lookup.tokens);
                assert_eq!(plain.length, lookup.length);
                assert!(lookup.verification_us > 0 && lookup.max_block_us > 0);
                assert!(lookup.max_block_us <= lookup.proposal_us + lookup.verification_us);
                assert_eq!(lookup.verified, lookup.proposed);
                if let Some(word) = WORDS.get(i) {
                    assert_eq!(plain.text, [*word; 16].join(" "));
                    assert_eq!((plain.decodes, lookup.decodes), (15, 5));
                    assert_eq!(lookup.accepted, 11);
                    continue;
                }
                match (i - WORDS.len()) % PROMPTS.len() {
                    0 => {
                        assert_eq!(plain.text, PASSAGE);
                        assert_eq!(
                            (plain.decodes, lookup.decodes, lookup.accepted),
                            (22, 6, 16)
                        );
                        savings.push(1.0 - lookup.complete_us as f64 / plain.complete_us as f64);
                    }
                    1 => {
                        assert_eq!(
                            plain.text,
                            PASSAGE.replace("north", "south").replace("noon", "sunset")
                        );
                        assert_eq!(
                            (plain.decodes, lookup.decodes, lookup.accepted),
                            (22, 10, 12)
                        );
                    }
                    _ => {
                        assert_eq!(lookup.accepted, 1);
                        assert_eq!(lookup.decodes + 1, plain.decodes);
                    }
                }
                assert!(lookup.accepted < lookup.verified);
            }
            savings.sort_by(f64::total_cmp);
            assert_eq!(savings.len(), 3);
            eprintln!(
                "{name} launch {launch} median paired copy saving {:.1}%",
                100.0 * savings[1]
            );
            assert!(savings[1] >= 0.10);
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[path = "calibration_matrix/meter.rs"]
mod meter;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[path = "prompt_lookup/matrix.rs"]
mod matrix;

#[path = "prompt_lookup/turn.rs"]
mod turn;
