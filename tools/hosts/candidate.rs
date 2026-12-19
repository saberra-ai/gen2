//! Runs inside the isolated pio-flock crate alongside its real inference service.
use super::*;
use pio_gen2::{CandidateProfile, Worker, single_generation::*};
use pio_protocol::{
    session::{ContextItem, ContextMessage},
    tools::*,
};
use serde_json::json;
use std::{path::Path, time::Instant};

fn message(role: Role, text: impl Into<String>) -> ContextItem {
    ContextItem::Message(ContextMessage {
        role,
        text: text.into(),
        images: vec![],
    })
}

fn request(worker: &Worker, prompt: &str) -> GenerationRequest {
    GenerationRequest {
        attempt_id: id(),
        step_id: id(),
        model: worker.provenance().clone(),
        items: vec![message(Role::User, prompt)],
        catalog: None,
        tool_choice: ToolChoice::Auto,
        tool_template: ToolTemplatePolicy::NativeOnly,
        system: "Be concise. Answer in one word.".into(),
        max_tokens: 8,
        max_output_bytes: 65536,
    }
}

fn wait(run: &mut GenerationRun) -> Result<GenerationOutput> {
    let start = Instant::now();
    loop {
        if let Some(output) = run.poll() {
            assert!(run.poll().is_none());
            assert!(run.snapshot().terminal.is_some());
            return output;
        }
        assert!(start.elapsed() < Duration::from_secs(180));
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn replay(worker: &Worker, profile: Id) {
    let conversation = id();
    let mut r = request(worker, "Reply OK.");
    let mut retained = 0;
    let mut rebuilt_tokens = 0;
    let mut session_tokens = 0;
    for revision in 1..=20 {
        if revision == 5 {
            let call = id();
            r.items.push(ContextItem::ToolGroup(ToolGroupResult {
                group_id: id(),
                conversation_id: conversation,
                attempt_id: r.attempt_id,
                invocations: vec![Record {
                    id: call,
                    revision: 2,
                    cursor: 10,
                    data: ToolInvocation {
                        conversation_id: conversation,
                        attempt_id: r.attempt_id,
                        call: GatewayCall {
                            invocation_id: call,
                            command_id: id(),
                            artifact_id: id(),
                            attempt_id: r.attempt_id,
                            catalog_digest: hash("receipt"),
                            alias: "read_source".into(),
                            arguments: json!({}),
                        },
                        digest: hash("receipt"),
                        state: InvocationState::Completed,
                        outcome: Some(Ok(json!({"text":"green"}))),
                    },
                }],
            }));
        }
        if revision == 10 {
            r.catalog = Some(FrozenToolCatalog {
                attempt_id: r.attempt_id,
                conversation_id: conversation,
                binding: TaskContext {
                    task_id: id(),
                    revision: 1,
                    owner: Owner {
                        device_id: id(),
                        epoch: 1,
                    },
                    source_ids: vec![],
                    goal: "Test".into(),
                    expected_output: "OK".into(),
                    discussion: vec![],
                },
                sources: vec![],
                descriptors: pio_core::gateway::descriptors(),
                digest: hash("catalog"),
            });
        }
        if revision == 15 {
            r.items[0] = message(Role::User, "Edited first message.");
        }
        if revision > 1 {
            r.items
                .push(message(Role::User, format!("Turn {revision}. Reply OK.")));
        }
        r.step_id = id();
        let mut rebuilt = worker.start_generation(r.clone()).unwrap();
        let reference = wait(&mut rebuilt).unwrap();
        assert!(!rebuilt.snapshot().retained);
        let mut session = worker
            .start_conversation(profile, conversation, revision, r.clone())
            .unwrap();
        let actual = wait(&mut session).unwrap();
        assert!(
            actual.text == reference.text,
            "replay diverged at turn {revision}"
        );
        rebuilt_tokens += reference.usage.as_ref().unwrap().prompt_tokens.0;
        session_tokens += actual.usage.as_ref().unwrap().prompt_tokens.0;
        assert_eq!(actual.finish, reference.finish);
        assert!(actual.calls.is_empty());
        if matches!(revision, 1 | 10 | 15) {
            assert!(!session.snapshot().retained);
        }
        retained += usize::from(session.snapshot().retained);
        r.items.push(message(Role::Assistant, actual.text));
    }
    assert!(retained > 0);
    assert_eq!(session_tokens, rebuilt_tokens);
    assert!(
        matches!(worker.start_conversation(id(), conversation, 21, r.clone()), Err(e) if e.code == ErrorCode::Denied)
    );
    r.items.push(message(Role::User, "Reply OK."));
    let mut proposal = r.clone();
    proposal.items = vec![message(
        Role::User,
        "Propose read_source with source_id blue.",
    )];
    proposal.tool_choice = ToolChoice::Named("read_source".into());
    proposal.tool_template = ToolTemplatePolicy::AllowGen2Fallback;
    proposal.max_tokens = 512;
    let descriptor = &mut proposal.catalog.as_mut().unwrap().descriptors[0];
    descriptor.input_schema["properties"]["source_id"] = json!({"const":"blue"});
    descriptor.schema_digest =
        pio_core::gateway::schema::digest(&descriptor.input_schema, &descriptor.output_schema);
    let mut run = peer(worker, proposal).unwrap();
    let output = wait(&mut run).unwrap();
    assert_eq!(output.finish, Finish::ToolCalls);
    assert!(!output.calls.is_empty());
    for call in output.calls {
        assert_eq!(call.alias, "read_source");
        assert!(
            pio_core::gateway::parse_arguments(call.arguments_json.as_bytes()).unwrap()
                == json!({"source_id":"blue"})
        );
    }
    println!("peer_tool_proposal=validated");
    let mut gap = worker
        .start_conversation(profile, conversation, 30, r)
        .unwrap();
    wait(&mut gap).unwrap();
    assert!(!gap.snapshot().retained);
    println!(
        "matched_rebuilt=20 retained={retained} prompt_tokens_each={session_tokens} revision_gap=reconstructed profile_mismatch=denied"
    );
}

fn peer(worker: &Worker, request: GenerationRequest) -> Result<GenerationRun> {
    let bytes = serde_json::to_vec(&Query::Generate {
        request: Request::from_generation(request),
    })
    .unwrap();
    let Query::Generate { request } = serde_json::from_slice(&bytes).unwrap() else {
        unreachable!()
    };
    request.validate()?;
    worker.start_peer(request.generation())
}

fn partial(run: &mut GenerationRun) {
    let start = Instant::now();
    while run.drain_deltas().is_empty() {
        assert!(
            run.snapshot().terminal.is_none(),
            "ended before first delta"
        );
        assert!(start.elapsed() < Duration::from_secs(180));
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(run.native_started() && run.snapshot().sequence > 0);
}

#[test]
#[ignore = "needs approved GGUF, local Bark, ONNX Runtime and WAV"]
fn candidate_host() {
    use pio_gen2::speech::{Audio, TranscribeOptions};
    let env = |name| std::env::var(name).unwrap();
    let model = env("PIO_MODEL");
    let profile = id();
    let mut settings = CandidateProfile {
        profile,
        model_sha256: "0".repeat(64),
        cache_bytes: 32 * 1024 * 1024,
    };
    assert!(
        matches!(Worker::load_candidate(Path::new(&model), settings.clone()), Err(e) if e.code == ErrorCode::Denied)
    );
    settings.model_sha256 = env("PIO_MODEL_SHA256");
    let worker = Worker::load_candidate(Path::new(&model), settings).unwrap();
    println!(
        "candidate={} flock={}",
        worker.provenance().engine_revision,
        crate::FLOCK_REVISION
    );
    replay(&worker, profile);
    let request_ok = request(&worker, "Reply OK.");
    let output = settle_peer(
        peer(&worker, request_ok.clone()).unwrap(),
        &AtomicBool::new(false),
    )
    .unwrap();
    assert_eq!(output.step_id, request_ok.step_id);
    assert!(!output.text.is_empty() && output.calls.is_empty());
    let response = serde_json::to_vec(&Ok::<_, Error>(Response::Generated(output))).unwrap();
    assert!(
        matches!(serde_json::from_slice::<Result<Response>>(&response).unwrap(), Ok(Response::Generated(reply)) if reply.step_id == request_ok.step_id)
    );
    let mut overflow = request(&worker, &"0 1 ".repeat(15_000));
    overflow.max_tokens = 4096;
    let mut refused = worker.start_generation(overflow).unwrap();
    assert_eq!(
        wait(&mut refused).unwrap_err().code,
        ErrorCode::ContextLimit
    );
    assert_eq!(refused.snapshot().sequence, 0);
    println!("peer=ok overflow=context_limit");
    let speech = worker
        .speech_context()
        .unwrap()
        .load(Path::new(&env("PIO_BARK")), Path::new(&env("PIO_ORT")))
        .unwrap();
    let audio = Audio::from_wav(env("PIO_WAV")).unwrap();
    let mut long = request(
        &worker,
        "Write a long numbered list of all the cities in the world.",
    );
    long.system = "Answer in detail.".into();
    long.max_tokens = 1024;
    let mut active = peer(&worker, long.clone()).unwrap();
    partial(&mut active);
    let dictation = std::thread::spawn(move || {
        let result = speech
            .transcribe(audio, TranscribeOptions::default())
            .unwrap();
        speech.shutdown();
        assert!(!result.fulltext.trim().is_empty());
    });
    assert!(matches!(peer(&worker, long.clone()), Err(e) if e.code == ErrorCode::Busy));
    assert!(matches!(worker.start_generation(request_ok), Err(e) if e.code == ErrorCode::Busy));
    active.cancel();
    let output = wait(&mut active).unwrap();
    assert_eq!(output.finish, Finish::Cancelled);
    assert!(output.calls.is_empty());
    assert!(!active.snapshot().text.is_empty() || !active.snapshot().reasoning.is_empty());
    let mut disconnected = peer(&worker, long.clone()).unwrap();
    partial(&mut disconnected);
    let cancelled = Arc::new(AtomicBool::new(false));
    drop(Cancel(cancelled.clone()));
    assert!(
        matches!(settle_peer(disconnected, &cancelled), Err(e) if e.code == ErrorCode::Interrupted)
    );
    let short = request(&worker, "Say OK.");
    let mut dropped = peer(&worker, long.clone()).unwrap();
    partial(&mut dropped);
    drop(dropped);
    let start = Instant::now();
    let mut local = loop {
        match worker.start_generation(short.clone()) {
            Ok(run) => break run,
            Err(e) if e.code == ErrorCode::Busy && start.elapsed() < Duration::from_secs(30) => {
                std::thread::sleep(Duration::from_millis(5))
            }
            _ => panic!("worker did not settle after receiver drop"),
        }
    };
    assert!(!wait(&mut local).unwrap().text.is_empty());
    dictation.join().unwrap();
    assert!(worker.constrained(true));
    let mut refused = peer(&worker, short.clone()).unwrap();
    assert_eq!(wait(&mut refused).unwrap_err().code, ErrorCode::Busy);
    assert!(!refused.native_started());
    let mut local = worker.start_generation(short).unwrap();
    assert!(!wait(&mut local).unwrap().text.is_empty());
    long.max_output_bytes = 16;
    let mut limited = worker.start_generation(long).unwrap();
    assert_eq!(wait(&mut limited).unwrap_err().code, ErrorCode::Invalid);
    assert!(limited.snapshot().sequence > 0);
    println!(
        "dictation=ok partial_cancel=ok disconnect=interrupted receiver_drop=ok pressure=busy local=ok byte_limit=invalid"
    );
    worker.shutdown().unwrap();
}
