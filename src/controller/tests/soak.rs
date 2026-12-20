//! Churn, and what has to come back to zero afterwards.
//!
//! Inference runtimes fail from lifecycle bugs more often than from algorithm
//! bugs. A leaked thread, a session that outlives its chat, a receiver dropped
//! at the wrong moment — none of these fail a single-shot test, and all of
//! them take down a process that has been running for a day.
//!
//! The pattern here is one shape: establish a baseline, churn hard, assert the
//! baseline came back. Against [`Script`] the churn is free, so these run with
//! the ordinary suite rather than being nightly-only.
//!
//! Numbers are deliberately modest. A leak shows up at a hundred iterations as
//! readily as at a hundred thousand, and a suite nobody runs catches nothing.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use crate::controller::{ControllerCmd, ControllerConfig, ControllerEvent};
use crate::test_support::harness::{Harness, assert_valid_trace};
use crate::test_support::{Gate, Script, Step};

/// Threads this process is running right now.
///
/// The leak check that matters: the controller owns a thread, and an engine
/// that fails to join it on drop leaks one per engine. Counted through the
/// platform rather than tracked in-process, so a thread the crate forgot about
/// is still counted.
#[cfg(target_os = "macos")]
fn thread_count() -> usize {
    // `ps -M` lists one line per thread of a process, plus a header.
    let out = std::process::Command::new("ps")
        .args(["-M", &std::process::id().to_string()])
        .output()
        .expect("ps should run");
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .count()
        .saturating_sub(1)
}

#[cfg(target_os = "linux")]
fn thread_count() -> usize {
    std::fs::read_dir("/proc/self/task")
        .map(|d| d.count())
        .unwrap_or(0)
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn thread_count() -> usize {
    0
}

/// Wait for a condition, or give up. Threads retire asynchronously, so an
/// assertion made the instant after a drop is asserting against a state the OS
/// has not reached.
fn settles(mut condition: impl FnMut() -> bool) -> bool {
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while std::time::Instant::now() < deadline {
        if condition() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    condition()
}

#[test]
fn a_hundred_controllers_started_and_stopped_leak_no_threads() {
    // The invariant `Engine::drop` exists to hold. Each controller owns a
    // thread holding the backend's native context; one that is stopped but not
    // joined leaves it behind, and a long-lived host accumulates them until it
    // runs out.
    let baseline = thread_count();

    for _ in 0..100 {
        let harness = Harness::loaded(Script::new().say(["hi"]));
        harness.shutdown();
    }

    let settled = settles(|| thread_count() <= baseline + 2);
    assert!(
        settled,
        "started from {baseline} threads and ended at {} after 100 controllers",
        thread_count(),
    );
}

#[test]
fn a_thousand_chats_through_one_controller_leave_nothing_resident() {
    // Session churn on a single controller: the runtime map must not grow
    // without bound, and every backend session must eventually be released.
    let harness = Harness::with_config(
        Script::new().say(["ok"]),
        ControllerConfig {
            max_active_chats: 4,
            ..ControllerConfig::default()
        },
    );
    harness
        .load_model()
        .expect("the scripted backend should load");

    for i in 0..1_000 {
        let events = harness.start_chat(&format!("chat-{i}")).collect_to_end();
        assert_valid_trace(&events);
    }

    assert!(
        harness.resident_chats() <= 4,
        "the runtime map grew past max_active_chats to {}",
        harness.resident_chats(),
    );
    assert!(
        harness.script.live_sessions() <= 4,
        "backend sessions outlived their runtimes: {} still open",
        harness.script.live_sessions(),
    );
}

#[test]
fn shutting_down_after_heavy_churn_still_releases_every_session() {
    let harness = Harness::with_config(
        Script::new().say(["ok"]),
        ControllerConfig {
            max_active_chats: 8,
            ..ControllerConfig::default()
        },
    );
    harness
        .load_model()
        .expect("the scripted backend should load");
    for i in 0..200 {
        let _ = harness.start_chat(&format!("chat-{i}")).collect_to_end();
    }

    let script = harness.script.clone();
    harness.shutdown();

    assert_eq!(
        script.live_sessions(),
        0,
        "shutdown after churn must still terminate every session"
    );
}

#[test]
fn abandoning_every_receiver_does_not_wedge_the_controller() {
    // A caller dropping the receiver mid-generation is ordinary — a cancelled
    // request, a closed tab. Doing it repeatedly must not accumulate runtimes
    // spinning against closed channels.
    let harness = Harness::loaded(Script::new().say(["a", "b", "c", "d"]));

    for i in 0..200 {
        drop(harness.start_chat(&format!("abandoned-{i}")));
    }

    // The controller must still be answering, which it cannot be if the
    // abandoned runs are still holding it.
    let events = harness.start_chat("live").collect();
    assert_valid_trace(&events);
}

#[test]
fn repeated_model_reloads_do_not_accumulate_sessions() {
    // A host swapping models under a live engine: every reload invalidates the
    // sessions bound to the previous weights, and none of them may survive it.
    let harness = Harness::loaded(Script::new().say(["ok"]));

    for i in 0..50 {
        let _ = harness.start_chat(&format!("chat-{i}")).collect_to_end();
        harness.load_model().expect("a reload should be accepted");
    }

    let settled = settles(|| harness.script.live_sessions() == 0);
    assert!(
        settled,
        "sessions survived the model swaps that invalidated them: {} still open",
        harness.script.live_sessions(),
    );
}

#[test]
fn a_storm_of_stops_for_chats_that_do_not_exist_is_absorbed() {
    let harness = Harness::loaded(Script::new().say(["ok"]));

    for i in 0..2_000 {
        harness.send(ControllerCmd::StopChat {
            chat_id: format!("never-existed-{i}"),
        });
    }

    let events = harness.start_chat("live").collect();
    assert_valid_trace(&events);
}

#[test]
fn stopping_a_generation_mid_flight_repeatedly_leaves_the_loop_healthy() {
    // The interesting cancellation race, run enough times that a
    // once-in-a-while ordering problem has a chance to appear.
    for round in 0..40 {
        let gate = Gate::new();
        let harness = Harness::loaded(Script::new().program([
            Step::token("before"),
            Step::Hold(Arc::clone(&gate)),
            Step::token("after"),
            Step::eos(),
        ]));

        let events = harness.start_chat("chat");
        assert_eq!(events.wait_for_first_token(), "before");
        assert!(
            gate.wait_until_reached(),
            "round {round}: the generation should have reached the hold"
        );
        harness.send(ControllerCmd::StopChat {
            chat_id: "chat".into(),
        });
        gate.open();

        let mut all = vec![ControllerEvent::Token("before".into())];
        all.extend(events.collect());
        assert_valid_trace(&all);
    }
}

#[test]
fn a_backend_that_fails_every_generation_does_not_degrade_the_controller() {
    // Failure is not a special case that happens once. A provider that is down
    // fails every call, and the loop has to keep answering rather than
    // accumulating whatever it allocates per failure.
    let failures = Arc::new(AtomicUsize::new(0));
    let harness = Harness::loaded(Script::new().program([Step::Fail("down")]));

    for i in 0..300 {
        let events = harness.start_chat(&format!("chat-{i}")).collect_to_end();
        assert_valid_trace(&events);
        if events
            .iter()
            .any(|e| matches!(e, ControllerEvent::Error { .. }))
        {
            failures.fetch_add(1, Ordering::SeqCst);
        }
    }

    assert_eq!(
        failures.load(Ordering::SeqCst),
        300,
        "every run should have reported its failure"
    );
    assert!(
        harness.resident_chats() <= ControllerConfig::default().max_active_chats,
        "failed runs accumulated runtimes: {} resident",
        harness.resident_chats(),
    );
}

#[test]
fn a_submission_flood_is_bounded_and_does_not_block_stops_or_shutdown() {
    use crate::controller::Scheduling;
    use crate::{Error, Session};
    let gate = Gate::new();
    let script = Script::new().say(["ok"]);
    script.block_next_prefill(gate.clone());
    let engine = crate::api::Engine::scripted_with_scheduling(
        script.clone(),
        ControllerConfig::default(),
        None,
        Scheduling::default().with_queue_limits(2, 8192),
    );
    let mut active = Session::new();
    let running = engine.chat(&mut active).user("active").stream().unwrap();
    assert!(gate.wait_until_reached());
    let mut queued = Session::new();
    let oversized = engine
        .chat(&mut queued)
        .user("x".repeat(8192))
        .stream()
        .unwrap_err();
    assert!(matches!(oversized, Error::Busy));
    assert!(queued.is_empty());
    let first = engine.chat(&mut queued).user("first").stream().unwrap();
    let second = engine
        .chat(&mut Session::new())
        .user("second")
        .stream()
        .unwrap();
    for _ in 0..500 {
        let mut rejected = Session::new();
        let error = engine
            .chat(&mut rejected)
            .user("overflow")
            .stream()
            .unwrap_err();
        assert!(matches!(error, Error::Busy));
        assert_eq!(error.code(), Some("busy"));
        assert!(error.is_retryable());
        assert!(rejected.is_empty());
    }
    engine
        .send(ControllerCmd::StopChat {
            chat_id: active.id().to_string(),
        })
        .unwrap();
    engine.send(ControllerCmd::Shutdown).unwrap();
    gate.open();
    drop((running, first, second, engine));
    assert_eq!(script.live_sessions(), 0);
}

#[test]
fn a_shared_gpu_permit_yields_between_controllers_and_does_not_block_controls() {
    use crate::Session;
    use crate::controller::Scheduling;
    let policy = Scheduling::default().with_shared_gpu_permit(true);
    let model = |script| {
        crate::api::Engine::scripted_with_scheduling(
            script,
            ControllerConfig::default(),
            None,
            policy.clone(),
        )
    };
    let gate = Gate::new();
    let owner = Script::new().on_gpu().say(["a"]);
    owner.block_next_prefill(gate.clone());
    let first = model(owner);
    let peer = Script::new().on_gpu().say(["b"]);
    let second = model(peer.clone());
    let other = model(Script::new().say(["cpu"]));
    let held = first
        .chat(&mut Session::new())
        .user("owner")
        .stream()
        .unwrap();
    assert!(gate.wait_until_reached());
    let mut abandoned = Session::new();
    let waiting = second.chat(&mut abandoned).user("wait").stream().unwrap();
    second
        .send(ControllerCmd::StopChat {
            chat_id: abandoned.id().to_string(),
        })
        .unwrap();
    assert_eq!(waiting.text().unwrap(), "");
    let queued = second
        .chat(&mut Session::new())
        .user("peer")
        .stream()
        .unwrap();
    assert!(
        second
            .controller()
            .get_controller_runtime_snapshot()
            .unwrap()
            .chats
            .is_empty()
    );
    assert_eq!(peer.count("start_session"), 0);
    assert_eq!(
        other.chat(&mut Session::new()).user("cpu").text().unwrap(),
        "cpu"
    );
    gate.open();
    assert_eq!(queued.text().unwrap(), "b");
    assert_eq!(held.text().unwrap(), "a");
    assert_eq!(peer.count("start_session"), 1);
}

#[cfg(feature = "backend-llamacpp")]
#[test]
#[ignore = "requires PIO_TEST_MODEL and PIO_TEST_SECOND_MODEL"]
fn native_two_controller_compute_permit_comparison() {
    use crate::Session;
    use crate::api::Engine;
    use crate::controller::Scheduling;
    let paths = [
        std::env::var("PIO_TEST_MODEL").unwrap(),
        std::env::var("PIO_TEST_SECOND_MODEL").unwrap(),
    ];
    assert_ne!(paths[0], paths[1]);
    let mut baseline = None;
    for enabled in [false, true] {
        let scheduling = Scheduling::default().with_shared_gpu_permit(enabled);
        let models = paths.each_ref().map(|path| {
            let model = Engine::builder()
                .model(path)
                .context(2048)
                .scheduling(scheduling.clone())
                .build()
                .unwrap();
            let snapshot = model
                .controller()
                .get_controller_runtime_snapshot()
                .unwrap();
            assert!(
                snapshot
                    .loaded_model_offload
                    .is_some_and(|gpu| gpu.on_gpu())
            );
            model
                .chat(&mut Session::new())
                .user("Hi")
                .max_tokens(2)
                .greedy()
                .text()
                .unwrap();
            model
        });
        let mut samples = Vec::new();
        for _ in 0..3 {
            let start = std::time::Instant::now();
            let streams = models.each_ref().map(|model| {
                model
                    .chat(&mut Session::new())
                    .user("List the first ten prime numbers.")
                    .max_tokens(24)
                    .greedy()
                    .stream()
                    .unwrap()
            });
            let texts = streams.map(|stream| stream.text().unwrap());
            samples.push(start.elapsed().as_millis());
            assert!(texts.iter().all(|text| !text.is_empty()));
            assert_eq!(&texts, baseline.get_or_insert_with(|| texts.clone()));
        }
        drop(models);
        let stats = scheduling.gpu_permit_stats();
        assert_eq!(stats.is_some(), enabled);
        if let Some(gpu) = stats {
            assert!(!gpu.busy);
            assert_eq!(gpu.waiters, 0);
            assert!(gpu.grants > 0 && gpu.held_us >= gpu.max_held_us && gpu.max_held_us > 0);
            assert!(gpu.contended_grants <= gpu.grants);
        }
        eprintln!("shared_gpu_permit={enabled} two_model_ms={samples:?} stats={stats:?}");
    }
}

#[test]
fn a_slow_public_reader_keeps_every_event_without_stalling_its_peer() {
    use crate::Session;
    let gate = Gate::new();
    let slow_steps = std::iter::once(Step::Hold(gate.clone()))
        .chain(
            "abcdefghijklmnop"
                .chars()
                .map(|c| Step::token(&c.to_string())),
        )
        .chain([Step::eos()])
        .collect();
    let engine = crate::api::Engine::scripted_with_config(
        Script::new().turns([slow_steps, vec![Step::token("peer"), Step::eos()]]),
        ControllerConfig {
            max_active_chats: 2,
            event_channel_capacity: 4,
            ..Default::default()
        },
    );
    let slow = engine
        .chat(&mut Session::new())
        .user("first")
        .stream()
        .unwrap();
    assert!(gate.wait_until_reached());
    let peer = engine
        .chat(&mut Session::new())
        .user("second")
        .stream()
        .unwrap();
    gate.open();
    assert_eq!(peer.text().unwrap(), "peer");
    for _ in 0..20 {
        engine
            .controller()
            .get_controller_runtime_snapshot()
            .unwrap();
    }
    let metrics = engine.controller().get_controller_metrics().unwrap();
    assert_eq!(
        (
            metrics.dropped_token_events,
            metrics.dropped_must_deliver_events
        ),
        (0, 0),
        "lost text and terminal events behind a slow reader"
    );
    assert_eq!(slow.text().unwrap(), "abcdefghijklmnop");
}

#[test]
fn a_full_stream_releases_the_gpu_and_can_be_cancelled_before_reading() {
    use crate::{Runtime, Session, output::FinishReason};
    let rt = Runtime::builder()
        .execution_history(4)
        .shared_gpu_permit(true)
        .max_active_sessions(2)
        .build()
        .unwrap();
    let capacity = ControllerConfig::default().event_channel_capacity;
    let model = rt.scripted_in(
        Script::new().on_gpu().turns([
            vec![Step::token("x"); capacity * 2],
            vec![Step::token("peer"), Step::eos()],
            vec![Step::token("fresh"), Step::eos()],
        ]),
        0,
    );
    let mut session = Session::new();
    let turn = model.turn(&mut session).user("fill");
    let id = turn.request_id().unwrap();
    let slow = turn.stream().unwrap();
    let controller = model.engine().controller();
    let advance = |n| {
        for _ in 0..n {
            controller.get_controller_runtime_snapshot().unwrap();
        }
    };
    advance(capacity + 16);
    let parked = rt.gpu_permit_stats().unwrap();
    assert!(parked.grants >= capacity as u64);
    advance(16);
    assert_eq!(rt.gpu_permit_stats().unwrap(), parked);
    assert!(!parked.busy);
    assert_eq!(model.generate("next").run().unwrap().text(), "peer");
    slow.canceller().cancel();
    advance(4);
    assert!(rt.explain_analyze(id).is_none());
    let response = slow.finish().unwrap();
    assert_eq!(response.finish_reason(), &FinishReason::Cancelled);
    assert_eq!(response.text(), "x".repeat(capacity));
    let waits = rt.explain_analyze(id).unwrap().yields.unwrap();
    assert!(waits.consumer_us > 0);
    assert_eq!(waits.host_us, 0);
    assert_eq!(
        model.turn(&mut session).user("again").run().unwrap().text(),
        "fresh"
    );
    let metrics = controller.get_controller_metrics().unwrap();
    assert_eq!(metrics.dropped_token_events, 0);
    assert_eq!(metrics.dropped_must_deliver_events, 0);
}

#[test]
fn a_one_slot_stream_delivers_media_tools_and_a_backend_error_in_order() {
    use crate::api::TokenEvent as Event;
    use crate::generation::{MediaBoundary, SpeechChunk, TokenEvent};
    let steps = [
        Step::Emit(TokenEvent::MediaBoundary(MediaBoundary::BeginAudio {
            idx: 7,
        })),
        Step::Emit(TokenEvent::Speech(SpeechChunk {
            sample_rate: 8000,
            samples: vec![0.25],
        })),
        Step::Emit(TokenEvent::MediaBoundary(MediaBoundary::EndAudio {
            idx: 7,
        })),
        Step::tool_call("check", "{}"),
        Step::token("done"),
        Step::Fail("decoder failed"),
    ];
    let engine = crate::api::Engine::scripted_with_config(
        Script::new().program(steps),
        ControllerConfig {
            event_channel_capacity: 1,
            ..Default::default()
        },
    );
    let mut stream = engine
        .chat(&mut crate::Session::new())
        .user("go")
        .stream()
        .unwrap();
    for _ in 0..10 {
        engine
            .controller()
            .get_controller_runtime_snapshot()
            .unwrap();
    }
    assert!(matches!(
        stream.next(),
        Some(Ok(Event::MediaBoundary(MediaBoundary::BeginAudio {
            idx: 7
        })))
    ));
    assert!(matches!(stream.next(), Some(Ok(Event::Speech(chunk))) if chunk.samples == [0.25]));
    assert!(matches!(
        stream.next(),
        Some(Ok(Event::MediaBoundary(MediaBoundary::EndAudio { idx: 7 })))
    ));
    assert!(matches!(stream.next(), Some(Ok(Event::ToolCall(call))) if call.name == "check"));
    assert!(matches!(stream.next(), Some(Ok(Event::Token(text))) if text == "done"));
    let error = stream.find(|e| e.is_err()).unwrap().unwrap_err();
    assert!(error.to_string().contains("decoder failed"));
    assert!(stream.next().is_none());
}

#[cfg(feature = "tokio")]
#[tokio::test]
async fn unpolled_async_output_larger_than_both_buffers_remains_lossless() {
    use crate::{Event, Runtime, Session, output::FinishReason};
    use futures::StreamExt;
    let n = ControllerConfig::default().event_channel_capacity * 3;
    let expected = (0..n).map(|i| format!("{i} ")).collect::<Vec<_>>();
    let steps = expected.iter().map(|t| Step::token(t)).chain([Step::eos()]);
    let model = Runtime::scripted(Script::new().program(steps));
    let mut session = Session::new();
    let mut stream = model
        .turn(&mut session)
        .user("count")
        .stream_async()
        .await
        .unwrap();
    for _ in 0..n {
        model
            .engine()
            .controller()
            .get_controller_runtime_snapshot()
            .unwrap();
    }
    tokio::time::timeout(Duration::from_secs(5), async {
        for text in &expected {
            assert_eq!(
                stream.next().await.unwrap().unwrap(),
                Event::TextDelta(text.clone())
            );
        }
        assert_eq!(
            stream.next().await.unwrap().unwrap(),
            Event::Finished(FinishReason::Stop)
        );
        assert!(stream.next().await.is_none());
        assert_eq!(stream.finish().await.unwrap().text(), expected.concat());
    })
    .await
    .unwrap();
}

#[test]
fn expired_background_jobs_cannot_starve_a_foreground_decode() {
    use std::sync::{OnceLock, atomic::AtomicBool, mpsc::sync_channel};
    use std::time::Instant;

    const BURST: usize = 64;
    let receiver = Arc::new(OnceLock::new());
    let active = Arc::downgrade(&receiver);
    for (reason, deadline, cancel, listener) in [
        ("expired", Some(Instant::now()), false, active.clone()),
        ("cancelled", None, true, active),
        ("abandoned", None, false, std::sync::Weak::new()),
    ] {
        let first = Gate::new();
        let second = Gate::new();
        let harness = Harness::loaded(Script::new().program([
            Step::Hold(first.clone()),
            Step::token("first"),
            Step::Hold(second.clone()),
            Step::token("second"),
            Step::eos(),
        ]));
        let live = harness.start_chat("interactive");
        assert!(first.wait_until_reached());
        let (tx, rx) = sync_channel(BURST);
        for i in 0..BURST {
            harness.send(ControllerCmd::RunTurn {
                priority: crate::Priority::Background,
                start_before: deadline,
                clock: None,
                receiver: listener.clone(),
                chat_id: format!("{reason}-{i}"),
                messages: vec![],
                transcript: None,
                gen_spec: Default::default(),
                thinking: Default::default(),
                tools: None,
                tx: tx.clone(),
                cancel: Arc::new(AtomicBool::new(cancel)),
            });
        }
        drop(tx);
        first.open();
        assert!(second.wait_until_reached());
        let mut rejected: Vec<_> = rx.try_iter().collect();
        let before_next_token = rejected.len();
        second.open();
        let events = live.collect();
        assert_valid_trace(&events);
        assert_eq!(crate::test_support::text_of(&events), "firstsecond");
        while rejected.len() < BURST {
            rejected.push(rx.recv_timeout(Duration::from_secs(2)).unwrap());
        }
        assert!(matches!(
            rx.recv_timeout(Duration::from_secs(2)),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected)
        ));
        assert_eq!(rejected.len(), BURST);
        for event in rejected {
            if deadline.is_some() {
                assert!(
                    matches!(event, ControllerEvent::Error { code, .. } if code == "deadline_exceeded")
                );
            } else {
                assert!(matches!(event, ControllerEvent::Stopped));
            }
        }
        eprintln!("{reason} jobs before the next foreground pull = {before_next_token}");
        assert_eq!(harness.script.count("start_session"), 1);
        assert!(
            before_next_token <= 8,
            "{before_next_token} {reason} jobs ran before the next foreground pull"
        );
    }
}

fn wait_for_gpu(condition: impl Fn() -> bool) -> bool {
    use std::time::Instant;
    let deadline = Instant::now() + Duration::from_secs(2);
    while !condition() {
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::yield_now();
    }
    true
}

#[test]
fn shared_gpu_serves_a_ready_primary_before_an_earlier_background_controller() {
    let observed = (0..4).find_map(|_| first_gpu_grant_before_aging());
    assert!(
        observed.expect("every staged waiter aged before the grant"),
        "background prefill ran before ready primary"
    );
}

fn first_gpu_grant_before_aging() -> Option<bool> {
    use crate::{Priority, Runtime, Session, controller::scheduler::BACKGROUND_AGE};
    let rt = Runtime::builder().shared_gpu_permit(true).build().unwrap();
    let model = |reply| {
        let gate = Gate::new();
        let script = Script::new().on_gpu().say([reply]);
        script.block_next_prefill(gate.clone());
        (rt.scripted_in(script, 0), gate)
    };
    let (holder, held) = model("holder");
    let (background, background_started) = model("background");
    let (primary, primary_started) = model("primary");

    let owner = holder.generate("hold").stream().unwrap();
    let acquired = held.wait_until_reached();
    let mut session = Session::new();
    let earlier = background
        .turn(&mut session)
        .user("index")
        .priority(Priority::Background)
        .stream()
        .unwrap();
    let queued_first = wait_for_gpu(|| rt.gpu_permit_stats().unwrap().waiters == 1);
    let later = primary.generate("chat").stream().unwrap();
    let both_queued = wait_for_gpu(|| rt.gpu_permit_stats().unwrap().waiters == 2);

    held.open();
    let started = wait_for_gpu(|| primary_started.is_reached() || background_started.is_reached());
    let primary_first = primary_started.is_reached() && !background_started.is_reached();
    let elapsed = rt.gpu_permit_stats().unwrap().max_wait_us;
    primary_started.open();
    background_started.open();

    assert!(
        acquired && queued_first && both_queued,
        "failed to stage contention"
    );
    assert!(started, "neither waiting controller began prefill");
    assert_eq!(later.finish().unwrap().text(), "primary");
    assert_eq!(earlier.finish().unwrap().text(), "background");
    assert_eq!(owner.finish().unwrap().text(), "holder");
    (Duration::from_micros(elapsed) < BACKGROUND_AGE).then_some(primary_first)
}

#[test]
fn cancelled_background_releases_its_slot_while_another_controller_holds_the_gpu() {
    background_stops_before_next_grant(false);
}

#[test]
fn emergency_stops_active_background_work_before_the_next_gpu_grant() {
    background_stops_before_next_grant(true);
}

fn background_stops_before_next_grant(emergency: bool) {
    use crate::{Priority, Runtime, Session, output::FinishReason};
    let rt = Runtime::builder()
        .execution_history(4)
        .shared_gpu_permit(true)
        .build()
        .unwrap();
    let first_token = Gate::new();
    let held = Gate::new();
    let background = rt.scripted_in(
        Script::new().on_gpu().program([
            Step::Hold(first_token.clone()),
            Step::token("partial"),
            Step::token("unwanted"),
            Step::eos(),
        ]),
        0,
    );
    let foreground = Script::new().on_gpu().say(["primary"]);
    foreground.block_next_prefill(held.clone());
    let primary = rt.scripted_in(foreground, 0);
    let mut session = Session::new();
    let turn = background
        .turn(&mut session)
        .user("index")
        .priority(Priority::Background);
    let id = turn.request_id().unwrap();
    let peer = turn.stream().unwrap();
    let active = first_token.wait_until_reached();
    let request = primary.generate("answer").stream().unwrap();
    let waiting = wait_for_gpu(|| rt.gpu_permit_stats().unwrap().waiters == 1);
    first_token.open();
    let acquired = held.wait_until_reached();
    let queued = wait_for_gpu(|| rt.gpu_permit_stats().unwrap().waiters == 1);
    let stop = peer.canceller();
    let before = rt.gpu_permit_stats().unwrap();
    if emergency {
        let mut sample = crate::planning::HostSignals::at(std::time::Instant::now());
        sample.pressure = Some(crate::planning::Pressure::Emergency);
        crate::api::runtime::host::publish_host_sample(&rt, sample);
    } else {
        stop.cancel();
    }
    let released = wait_for_gpu(|| {
        let stats = rt.gpu_permit_stats().unwrap();
        stats.busy
            && stats.waiters == 0
            && stats.grants == before.grants
            && stats.withdrawals == before.withdrawals + 1
            && stop.controller_timing().unwrap().slot_released_us.is_some()
    });
    held.open();
    assert!(active && waiting && acquired && queued);
    assert!(released, "cancelled peer waited for a compute grant");
    let reply = peer.finish().unwrap();
    assert_eq!(reply.finish_reason(), &FinishReason::Cancelled);
    assert_eq!(reply.text(), "partial");
    let analysis = rt.explain_analyze(id).unwrap();
    assert_eq!(
        analysis.emergency_action,
        emergency.then_some(crate::planning::EmergencyAction::CancelledBackground)
    );
    assert_eq!(
        serde_json::to_value(analysis)
            .unwrap()
            .get("emergency_action")
            .is_some(),
        emergency
    );
    assert_eq!(request.finish().unwrap().text(), "primary");
}

#[test]
fn emergency_distinguishes_active_and_queued_system_work() {
    use crate::{
        controller::SystemTask,
        planning::{HostSignals, Pressure},
    };
    use std::{sync::mpsc, time::Instant};
    let rt = crate::Runtime::new().unwrap();
    let script = Script::new().say(["unexpected"]);
    let gate = Gate::new();
    script.block_next_prefill(gate.clone());
    let model = rt.scripted_in(script.clone(), 0);
    let submit = |id: &str| {
        let (tx, rx) = mpsc::sync_channel(8);
        model
            .engine()
            .send(ControllerCmd::SystemInfer {
                task: SystemTask::Title,
                chat_id: id.into(),
                messages: vec![crate::types::message::Message::user("name this")],
                gen_spec: Default::default(),
                thinking: Default::default(),
                model_id: None,
                model_size_bytes: None,
                required_node: None,
                tx,
            })
            .unwrap();
        rx
    };
    let active = submit("active");
    assert!(gate.wait_until_reached());
    let pending = submit("pending");
    let mut sample = HostSignals::at(Instant::now());
    sample.pressure = Some(Pressure::Emergency);
    crate::api::runtime::host::publish_host_sample(&rt, sample);
    gate.open();
    for (rx, expected) in [(active, "cancelled"), (pending, "busy")] {
        let event = rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(
            matches!(&event,ControllerEvent::Error {code,..} if code==expected),
            "{event:?}"
        );
        assert!(matches!(
            rx.recv_timeout(Duration::from_secs(1)),
            Err(mpsc::RecvTimeoutError::Disconnected)
        ));
    }
    assert_eq!(script.live_sessions(), 0);
    assert_eq!(script.count("pull"), 0);
}

#[test]
fn emergency_keeps_a_preview_promoted_before_the_next_tick() {
    use crate::{
        Priority,
        planning::{HostSignals, Pressure},
    };
    let rt = crate::Runtime::new().unwrap();
    let script = Script::new().say(["keep"]);
    let gate = Gate::new();
    script.block_next_prefill(gate.clone());
    let model = rt.scripted_in(script, 0);
    let preview = model.generate("preview").priority(Priority::Background);
    let handle = preview.priority_handle();
    let stream = preview.stream().unwrap();
    assert!(gate.wait_until_reached());
    handle.set(Priority::Foreground);
    let mut emergency = HostSignals::at(std::time::Instant::now());
    emergency.pressure = Some(Pressure::Emergency);
    crate::api::runtime::host::publish_host_sample(&rt, emergency);
    gate.open();
    assert_eq!(stream.finish().unwrap().text(), "keep");
}
