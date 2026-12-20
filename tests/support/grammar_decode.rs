use gen2::{
    RequestSchema, Runtime, Session,
    model::ThinkingMode,
    output::FinishReason,
    planning::{Candidate, NativePhase, Outcome, Task, ValidationKind, ValidationOutcome},
};
use serde_json::{Value, json};
use std::{
    env,
    fs::File,
    io::Write,
    time::{Duration, Instant},
};

const LABELS: [&str; 3] = ["green", "blue", "red"];
const IDS: [&str; 3] = [
    "green-2026-0042-18",
    "blue-2026-0051-22",
    "red-2026-0077-31",
];

pub fn run(schedule: impl Iterator<Item = (usize, bool, &'static str)>) {
    measure(schedule, None)
}

pub fn measure(schedule: impl Iterator<Item = (usize, bool, &'static str)>, reuse: Option<bool>) {
    let pins: Value =
        serde_json::from_str(include_str!("../../benches/fixtures/embedded/models.json")).unwrap();
    let name = env::var("GEN2_FIRST_TEXT_MODEL").unwrap();
    let hash = pins[&name]["sha256"].as_str().unwrap();
    let candidate = Candidate::verified_local(
        &name,
        env::var_os("PIO_TEST_MODEL").unwrap(),
        hex::decode(hash).unwrap().try_into().unwrap(),
    )
    .unwrap();
    let mut file = File::create_new(env::var_os("GEN2_GRAMMAR_OUTPUT").unwrap()).unwrap();
    let runtime = Runtime::builder()
        .include_meta(false)
        .reuse_one_shot_contexts(reuse.unwrap_or(false))
        .catalog([candidate])
        .execution_history(8)
        .build()
        .unwrap();
    let model = runtime
        .auto()
        .task(Task::Assistant)
        .context(2048)
        .load()
        .unwrap();
    let device = model.info().offload.unwrap();
    assert_eq!(device.backend.as_deref(), Some("MTL"));
    assert_eq!(device.layers, device.total);
    let labels = RequestSchema::<String>::new()
        .unwrap()
        .string_enum_at("", LABELS)
        .unwrap();
    let ids = RequestSchema::<String>::new()
        .unwrap()
        .string_enum_at("", IDS)
        .unwrap();
    let binary = std::fs::read(env::current_exe().unwrap()).unwrap();
    use sha2::{Digest, Sha256};
    let header = json!({
        "model":name,"sha256":hash,"native":env!("GEN2_LLAMA_REVISION"),
        "executable":hex::encode(Sha256::digest(binary)),
        "offload":device,"debug":cfg!(debug_assertions),"schema_decode":1
    });
    let header = if let Some(reuse) = reuse {
        let mut header = header;
        header["reuse"] = json!(reuse);
        header["lookahead"] = json!(cfg!(feature = "llama-grammar-lookahead"));
        header
    } else {
        header
    };
    writeln!(file, "{header}").unwrap();
    for (trial, long, arm) in schedule {
        let (choices, schema) = if long {
            (&IDS, &ids)
        } else {
            (&LABELS, &labels)
        };
        let index = trial % 3;
        let expected = choices[index];
        let prompt = format!(
            "Return the repeated value as a JSON string. {expected} {expected} {expected} {expected}"
        );
        let mut session = Session::new();
        let start = Instant::now();
        let checked = if reuse.is_some() {
            model
                .generate(prompt)
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(48)
                .validated_request(schema)
                .unwrap()
        } else {
            model
                .turn(&mut session)
                .user(prompt)
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(48)
                .prepare_request(schema)
                .unwrap()
                .run()
                .unwrap()
        };
        let elapsed = start.elapsed().as_micros();
        let (selected, reply) = checked.into_parts();
        let report = reply.execution_report().unwrap();
        let id = report.request_id;
        while runtime
            .controller_timing(id)
            .unwrap()
            .slot_released_us
            .is_none()
        {
            assert!(start.elapsed() < Duration::from_secs(10));
            std::thread::yield_now();
        }
        let released = start.elapsed().as_micros();
        let analysis = runtime.explain_analyze(id).unwrap();
        let validation = analysis.validation.unwrap();
        assert_eq!(validation.kind, ValidationKind::Json);
        assert_eq!(validation.outcome, ValidationOutcome::Accepted);
        assert_eq!(reply.finish_reason, FinishReason::Stop);
        assert!(report.plan.full_context && report.plan.grammar);
        assert_eq!(report.outcome, Outcome::Stop);
        assert_eq!(
            selected,
            serde_json::from_str::<String>(&reply.text()).unwrap()
        );
        assert!(choices.contains(&selected.as_str()));
        let decode = analysis.native[&NativePhase::Decode];
        let record = json!({
            "arm":arm,"trial":trial,"long":long,"answer":reply.text(),"correct":selected==expected,
            "prompt":report.prompt_tokens,"tokens":report.completion_tokens,
            "stop":report.outcome,"validated":validation.outcome,
            "elapsed_us":elapsed,"first_us":report.first_visible_us,
            "decode":analysis.decode.unwrap(),
            "samples":analysis.native[&NativePhase::Sampling].calls,
            "advances":decode.calls,"submitted":decode.submitted_tokens,
        });
        #[cfg(feature = "llama-grammar-lookahead")]
        let record = {
            let mut record = record;
            for phase in [NativePhase::GrammarPreview, NativePhase::ForcedToken] {
                record[phase.as_str()] = json!(analysis.native.get(&phase).map_or(0, |s| s.calls));
            }
            record
        };
        if let Some(reuse) = reuse {
            use gen2::planning::{ContextPolicy, GenerationContext};
            let schedule = analysis.schedule.unwrap();
            assert!(schedule.one_shot);
            let hit = reuse && (trial > 0 || long);
            let expected = if hit {
                GenerationContext::Reused
            } else {
                GenerationContext::Created
            };
            assert_eq!(
                schedule.context_policy,
                Some(if reuse {
                    ContextPolicy::TryReuse
                } else {
                    ContextPolicy::Disabled
                })
            );
            assert_eq!(schedule.expected_context, reuse.then_some(expected));
            assert_eq!(analysis.generation_context(), Some(expected));
            assert_eq!(
                analysis.native[&NativePhase::Prefill].submitted_tokens,
                report.prompt_tokens.map(u64::from)
            );
            assert_eq!(
                analysis
                    .native
                    .get(&NativePhase::ContextReset)
                    .map(|s| s.calls),
                reuse.then_some(1)
            );
            let mut record = record;
            record["released_us"] = json!(released);
            record["native"] = json!(analysis.native);
            writeln!(file, "{record}").unwrap();
        } else {
            writeln!(file, "{record}").unwrap();
        }
    }
}
