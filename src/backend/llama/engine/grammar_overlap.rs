//! Hold the factory at its final policy check until a strict request claims it.
use super::*;
use crate::{
    Message,
    backend::common::grammar::GrammarSpec,
    generation::{GenSpec, ThinkingMode, TokenEvent},
};
use std::{
    sync::mpsc,
    time::{Duration, Instant},
};

#[test]
#[ignore = "requires a pinned 28-block PIO_TEST_MODEL GGUF on Metal"]
fn grammar_wait_cancels_and_live_request_adopts_one_build() {
    const LIMIT: Duration = Duration::from_secs(10);
    let engine = Engine::new();
    let mut settings = Settings::default();
    settings.system.ctx_size = Some(512);
    settings.prompt.include_meta = Some(false);
    engine.upload_settings(settings).unwrap();
    engine
        .load_model(LoadRequest {
            model_path: std::env::var_os("PIO_TEST_MODEL").unwrap().into(),
            model_params: crate::engine::ModelParamsInput {
                gpu_layers: Some(99),
            },
            ..Default::default()
        })
        .unwrap();
    let request = |strict| GenSpec {
        require_full_context: strict,
        max_tokens: Some(16),
        temperature: Some(0.0),
        speculative: Some(crate::backend::common::speculative::SpeculativeMode::Off),
        grammar: Some(GrammarSpec::Regex("silver".into())),
        ..Default::default()
    };
    let start = |strict: bool| SessionSpec {
        strict_request: strict.then(|| request(true)),
        messages: vec![Message::user("Choose the color.")],
        thinking: ThinkingMode::Off,
        ..Default::default()
    };
    let plain = engine.start_session(start(false)).unwrap();
    let job = engine.grammar_preparation().unwrap();
    let bundle = engine.bundle.load_full().unwrap();
    let tracker = engine.grammar_tracker.clone();
    let cancel = Arc::new(AtomicBool::new(false));
    let signal = cancel.clone();
    let (ready, rx) = mpsc::channel();
    let (done, ack) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        job.run(|| {
            if tracker.snapshot().vocabulary_builds == 0 {
                return true;
            }
            ready.send(()).unwrap();
            let wait = || {
                let deadline = Instant::now() + LIMIT;
                while !bundle.grammar.has_waiters() {
                    assert!(Instant::now() < deadline, "no blocked request");
                    std::thread::yield_now();
                }
            };
            for strict in [false, true].into_iter().cycle().take(16) {
                wait();
                let at = Instant::now();
                signal.store(true, Ordering::Release);
                let returned: Instant = ack.recv_timeout(LIMIT).unwrap();
                println!(
                    "strict={strict} cancelled_us={}",
                    returned.duration_since(at).as_micros()
                );
            }
            wait();
            false
        })
    });
    rx.recv_timeout(LIMIT).unwrap();
    for _ in 0..8 {
        for strict in [false, true] {
            cancel.store(false, Ordering::Release);
            if strict {
                assert!(matches!(
                    engine.start_with_cancel(start(true), &cancel, false, None),
                    Err(ExecError::Cancelled)
                ));
            } else {
                assert!(matches!(
                    plain.pull_cancellable(request(false), cancel.clone()),
                    Err(ExecError::Cancelled)
                ));
            }
            done.send(Instant::now()).unwrap();
            assert_eq!(engine.grammar_tracker.snapshot().active_matchers, 0);
        }
    }
    cancel.store(false, Ordering::Release);
    let live = engine
        .start_with_cancel(start(true), &cancel, false, None)
        .unwrap();
    assert!(matches!(worker.join().unwrap(), Err(crate::Error::Busy)));
    let mut text = String::new();
    for event in live.pull(request(true)).unwrap() {
        if let TokenEvent::Token(token) = event.unwrap() {
            text.push_str(&token.text);
        }
    }
    assert_eq!(text, "silver");
    assert_eq!(engine.grammar_tracker.snapshot().vocabulary_builds, 1);
    for session in [live, plain] {
        engine.end_session(session.id).unwrap();
    }
    engine.unload_model();
    let counts = engine.grammar_tracker.snapshot();
    assert_eq!(
        (
            counts.live_vocabularies,
            counts.active_matchers,
            counts.vocabulary_releases
        ),
        (0, 0, 1)
    );
}

#[cfg(feature = "validation")]
#[test]
#[ignore = "requires a pinned 28-block PIO_TEST_MODEL GGUF on Metal"]
fn grammar_wait_releases_controller_before_preparation_finishes() {
    use crate::{
        RequestSchema, Runtime,
        controller::ControllerCmd,
        event::Canceller,
        planning::{HostSignals, Outcome, ValidationOutcome},
    };
    const LIMIT: Duration = Duration::from_secs(15);
    let rt = Runtime::builder()
        .execution_history(4)
        .max_active_sessions(1)
        .build()
        .unwrap();
    let model = rt
        .load_with(std::env::var_os("PIO_TEST_MODEL").unwrap())
        .context(2048)
        .gpu_layers(29)
        .load()
        .unwrap();
    let schema = RequestSchema::<String>::new()
        .unwrap()
        .string_enum_at("", ["silver"])
        .unwrap();
    let (resp, rx) = mpsc::channel();
    let pin = model.loaded().pin().unwrap();
    model
        .engine()
        .controller()
        .send_checked(ControllerCmd::GetGrammarPreparation { resp })
        .unwrap();
    let job = rx.recv().unwrap().unwrap();
    let bundle = job.0.upgrade().unwrap();
    let (ready, started) = mpsc::channel();
    let (tx, requests) = mpsc::channel::<Option<Canceller>>();
    let background = model.clone();
    let worker = std::thread::spawn(move || {
        let _pin = pin;
        job.run(|| {
            // Pause immediately after constructing the real factory. Only the
            // preparation timing is controlled. The runtime dispatches every turn.
            if background
                .grammar_ownership()
                .unwrap()
                .unwrap()
                .vocabulary_builds
                == 0
            {
                return true;
            }
            ready.send(()).unwrap();
            loop {
                let cancel = requests.recv_timeout(LIMIT).unwrap();
                let deadline = Instant::now() + LIMIT;
                while !bundle.grammar.has_waiters() {
                    assert!(
                        Instant::now() < deadline,
                        "no request reached grammar setup"
                    );
                    std::thread::yield_now();
                }
                let Some(cancel) = cancel else { break };
                cancel.cancel();
            }
            let mut hints = HostSignals::at(Instant::now());
            hints.power_saving = Some(true);
            crate::api::runtime::host::publish_host_sample(&background.runtime(), hints);
            background.runtime().host_state().schedule().prewarm_allowed
        })
    });
    started.recv_timeout(LIMIT).unwrap();
    for _ in 0..12 {
        let mut session = crate::Session::new();
        let turn = model
            .turn(&mut session)
            .user("Choose a color.")
            .max_tokens(16)
            .greedy()
            .reasoning(ThinkingMode::Off);
        let id = turn.request_id().unwrap();
        let pending = turn.prepare_request(&schema).unwrap();
        tx.send(Some(pending.canceller())).unwrap();
        assert!(pending.run().is_err());
        let deadline = Instant::now() + LIMIT;
        let elapsed = loop {
            if let Some(us) = rt
                .controller_timing(id)
                .and_then(|t| t.cancel_to_release_us)
            {
                break us;
            }
            assert!(
                Instant::now() < deadline,
                "missing release for {:?}",
                rt.explain_analyze(id)
            );
            std::thread::yield_now();
        };
        let a = rt.explain_analyze(id).unwrap();
        assert_eq!(a.report.outcome, Outcome::Cancelled);
        assert_ne!(a.validation.unwrap().outcome, ValidationOutcome::Accepted);
        assert_eq!(a.report.first_visible_us, None);
        use crate::planning::NativePhase;
        assert_eq!(a.native[&NativePhase::GrammarSetup].calls, 1);
        assert!(!a.native.contains_key(&NativePhase::Decode));
        assert!(matches!(a.report.completion_tokens, None | Some(0)));
        assert!(!worker.is_finished());
        println!("cancel_to_release_us={elapsed}");
    }
    tx.send(None).unwrap();
    let checked = model
        .turn(&mut crate::Session::new())
        .user("Choose a color.")
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(16)
        .validated_request(&schema)
        .unwrap();
    assert_eq!(checked.value(), "silver");
    assert!(matches!(worker.join().unwrap(), Err(crate::Error::Busy)));
    assert_eq!(
        model
            .grammar_ownership()
            .unwrap()
            .unwrap()
            .vocabulary_builds,
        1
    );
    rt.evict(&model).unwrap();
    let counts = model.grammar_ownership().unwrap().unwrap();
    assert_eq!(
        (
            counts.live_vocabularies,
            counts.active_matchers,
            counts.vocabulary_releases
        ),
        (0, 0, 1)
    );
}
