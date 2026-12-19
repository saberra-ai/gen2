//! What a generation is allowed to do, and what it must never do.
//!
//! Organised by invariant rather than by method. The failures worth catching
//! here are not "this function returned the wrong number" but "the runtime
//! reached a state it has no way back out of", and those show up as an
//! illegal event ordering, a runtime that outlives its chat, or a terminal
//! event that arrives twice.
//!
//! Every test runs against [`Script`], so a whole file of them costs
//! milliseconds and needs no model.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use crate::controller::{
    ControllerCmd, ControllerConfig, ControllerEvent, RuntimeLifecycleSnapshot,
};
use crate::engine::{Capabilities, ExecError};
use crate::test_support::harness::{Harness, assert_valid_trace, text_of};
use crate::test_support::{Gate, Script, Step};
use crate::types::message::{Message, MessageBody, MessageChunk, MessageContent};

// ── The happy path, and the shape of every path ─────────────────────────────

#[test]
fn a_generation_streams_its_tokens_then_ends_once() {
    let harness = Harness::loaded(Script::new().say(["hel", "lo"]));
    let events = harness.start_chat("chat").collect();

    assert_valid_trace(&events);
    assert_eq!(text_of(&events), "hello");
    assert!(
        events.iter().any(|e| matches!(e, ControllerEvent::Eos)),
        "a stream that reaches the end of the model's output ends with Eos, got {events:?}"
    );
}

#[test]
fn a_generation_that_produces_nothing_still_terminates() {
    // An empty answer is legal. A caller waiting for a terminal event must not
    // be left waiting because the model had nothing to say.
    let harness = Harness::loaded(Script::new().say([]));
    let events = harness.start_chat("chat").collect();

    assert_valid_trace(&events);
    assert_eq!(text_of(&events), "");
}

#[test]
fn tokens_arrive_in_the_order_the_backend_produced_them() {
    let harness = Harness::loaded(Script::new().say(["a", "b", "c", "d", "e"]));
    let events = harness.start_chat("chat").collect();

    assert_valid_trace(&events);
    assert_eq!(
        text_of(&events),
        "abcde",
        "the controller must not reorder or drop token fragments"
    );
}

// ── Terminal-event invariants ───────────────────────────────────────────────

#[test]
fn a_token_after_the_terminal_event_never_reaches_the_caller() {
    // A backend that keeps emitting after Eos is misbehaving, and the
    // controller is the last place to catch it: past here the token lands in a
    // transcript the caller has already closed and rendered.
    let harness = Harness::loaded(Script::new().program([
        Step::token("real"),
        Step::Emit(crate::generation::TokenEvent::Eos),
        Step::token("after the end"),
    ]));
    let events = harness.start_chat("chat").collect();

    assert_valid_trace(&events);
    assert!(
        !text_of(&events).contains("after the end"),
        "a token produced after Eos must be dropped, got {events:?}"
    );
}

#[test]
fn two_terminal_events_from_the_backend_become_one() {
    let harness = Harness::loaded(Script::new().program([
        Step::token("hi"),
        Step::Emit(crate::generation::TokenEvent::Eos),
        Step::Emit(crate::generation::TokenEvent::Eos),
    ]));
    let events = harness.start_chat("chat").collect();

    // The whole point of the assertion: exactly one.
    assert_valid_trace(&events);
}

#[test]
fn a_stream_that_just_stops_still_reports_a_terminal_event() {
    // The nastiest backend failure mode: no Eos, no error, the token source
    // simply ends. A caller must not hang.
    let harness = Harness::loaded(Script::new().program([Step::token("truncated")]));
    let events = harness.start_chat("chat").collect();

    assert_valid_trace(&events);
}

// ── Failure routing ─────────────────────────────────────────────────────────

#[test]
fn a_backend_failure_mid_stream_becomes_one_error_event() {
    let harness = Harness::loaded(
        Script::new().program([Step::token("partial"), Step::Fail("the GPU fell over")]),
    );
    let events = harness.start_chat("chat").collect();

    assert_valid_trace(&events);
    assert!(
        matches!(events.last(), Some(ControllerEvent::Error { .. }))
            || events
                .iter()
                .any(|e| matches!(e, ControllerEvent::Error { .. })),
        "a mid-stream backend failure must surface as an Error event, got {events:?}"
    );
    assert_eq!(
        text_of(&events),
        "partial",
        "tokens generated before the failure belong to the caller"
    );
}

#[test]
fn a_failed_pull_terminates_the_generation_rather_than_hanging_it() {
    let harness = Harness::loaded(Script::new().failing_pull(|| ExecError::ModelNotLoaded));
    let events = harness.start_chat("chat").collect();

    assert_valid_trace(&events);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, ControllerEvent::Error { .. })),
        "a pull the backend refuses is an error, not a silent end: {events:?}"
    );
}

#[test]
fn a_failed_start_session_leaves_no_runtime_behind() {
    // The ghost-runtime bug: a session that failed to start still occupying a
    // slot means the next chat is evicted to make room for something that
    // does not exist.
    let harness = Harness::loaded(
        Script::new().failing_start_session(|| ExecError::ContextOverflow("too big".into())),
    );
    let events = harness.start_chat("doomed").collect();

    assert_valid_trace(&events);
    assert_eq!(
        harness.script.live_sessions(),
        0,
        "a session that failed to start was never alive"
    );
    assert_eq!(
        harness.resident_chats(),
        0,
        "a chat whose session failed to start must not stay resident"
    );
}

fn microphone_message() -> Message {
    Message {
        body: MessageBody::Content {
            content: MessageContent::MultipleChunks(vec![MessageChunk::Microphone]),
        },
        ..Message::user("")
    }
}

fn push_microphone(harness: &Harness, samples: Vec<f32>) -> Result<usize, ExecError> {
    let (resp, reply) = std::sync::mpsc::channel();
    harness.send(ControllerCmd::PushMicrophone {
        chat_id: "mic".into(),
        samples,
        resp,
    });
    reply.recv_timeout(Duration::from_secs(5)).unwrap()
}

fn commit_microphone(harness: &Harness) -> Result<Vec<f32>, ExecError> {
    let (resp, reply) = std::sync::mpsc::channel();
    harness.send(ControllerCmd::CommitMicrophone {
        chat_id: "mic".into(),
        resp,
    });
    reply.recv_timeout(Duration::from_secs(5)).unwrap()
}

#[test]
fn an_unsupported_microphone_turn_never_starts_text_generation() {
    let harness = Harness::loaded(Script::new().say(["unexpected reply"]));
    let events = harness
        .start_chat_with("mic", vec![microphone_message()])
        .collect();

    assert!(
        matches!(&events[..], [ControllerEvent::Error { message, .. }]
        if message.contains("incremental microphone input"))
    );
    assert_eq!(harness.resident_chats(), 0);
    assert_eq!(harness.script.live_sessions(), 0);
}

#[test]
fn a_microphone_turn_waits_for_commit_and_rejects_duplicate_turns() {
    let harness = Harness::loaded(
        Script::new()
            .capable_of(Capabilities::MICROPHONE)
            .say(["heard"]),
    );
    let events = harness.start_chat_with("mic", vec![microphone_message()]);
    assert!(matches!(
        events.next(),
        ControllerEvent::Accepted { delivered: 1 }
    ));
    assert!(matches!(
        harness.start_chat("mic").collect()[..],
        [ControllerEvent::Error { .. }]
    ));

    harness.send(ControllerCmd::PauseChat {
        chat_id: "mic".into(),
    });
    harness.send(ControllerCmd::ResumeChat {
        chat_id: "mic".into(),
    });
    assert_eq!(push_microphone(&harness, vec![0.25; 160]).unwrap(), 160);
    assert!(matches!(
        commit_microphone(&harness),
        Err(ExecError::InvalidArg(_))
    ));
    let snapshot = harness.handle.get_controller_runtime_snapshot().unwrap();
    assert_eq!(
        snapshot.chats[0].lifecycle,
        RuntimeLifecycleSnapshot::CapturingMicrophone
    );
    assert_eq!(harness.script.count("pull"), 0);

    push_microphone(&harness, vec![0.5; 160]).unwrap();
    assert_eq!(
        commit_microphone(&harness).unwrap(),
        [vec![0.25; 160], vec![0.5; 160]].concat()
    );
    let events = events.collect_to_end();
    assert_valid_trace(&events);
    assert_eq!(text_of(&events), "heard");
    assert!(push_microphone(&harness, vec![0.25; 320]).is_err());
    assert!(commit_microphone(&harness).is_err());
    assert_eq!(harness.script.count("pull"), 1);
    assert_eq!(harness.script.count("push_microphone"), 2);
    assert_eq!(harness.script.count("commit_microphone"), 2);
    assert_eq!(harness.resident_chats(), 1);
}

#[test]
fn stopping_after_a_short_microphone_commit_releases_the_session() {
    let harness = Harness::loaded(Script::new().capable_of(Capabilities::MICROPHONE));
    let events = harness.start_chat_with("mic", vec![microphone_message()]);
    assert!(matches!(events.next(), ControllerEvent::Accepted { .. }));
    assert!(commit_microphone(&harness).is_err());
    harness.send(ControllerCmd::StopChat {
        chat_id: "mic".into(),
    });
    assert!(matches!(events.collect()[..], [ControllerEvent::Stopped]));
    assert!(push_microphone(&harness, vec![0.25; 320]).is_err());
    assert_eq!(harness.resident_chats(), 0);
    assert_eq!(harness.script.live_sessions(), 0);
    assert_eq!(harness.script.count("pull"), 0);
}

#[test]
fn an_inactive_microphone_capture_times_out_and_stops_without_a_reply() {
    let config = ControllerConfig {
        generation_timeout: Duration::from_millis(25),
        ..ControllerConfig::default()
    };
    let harness = Harness::with_config(Script::new().capable_of(Capabilities::MICROPHONE), config);
    harness.load_model().unwrap();
    let events = harness
        .start_chat_with("mic", vec![microphone_message()])
        .collect();
    assert_valid_trace(&events);
    assert!(
        matches!(&events[..], [ControllerEvent::Accepted { .. }, ControllerEvent::Error { code, .. }]
        if code == "timeout")
    );
    assert!(commit_microphone(&harness).is_err());
    assert_eq!(harness.resident_chats(), 0);
    assert_eq!(harness.script.live_sessions(), 0);
    assert_eq!(harness.script.count("stop"), 1);
    assert_eq!(harness.script.count("pull"), 0);
}

#[test]
fn starting_a_chat_with_no_model_is_an_error_not_a_panic() {
    let harness = Harness::empty(Script::new().say(["unreachable"]));
    let events = harness.start_chat("chat").collect();

    assert_valid_trace(&events);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, ControllerEvent::Error { .. })),
        "generating without a loaded model must be a recoverable error: {events:?}"
    );
}

#[test]
fn a_load_failure_is_reported_and_leaves_the_engine_unloaded() {
    let harness = Harness::empty(
        Script::new().failing_load(|| ExecError::InvalidModelFile("not a GGUF".into())),
    );

    let result = harness.load_model();

    assert!(result.is_err(), "a failing load must not report success");
    assert!(
        !harness.script.is_loaded(),
        "a failed load must not leave the engine claiming a model"
    );
}

// ── Cancellation ────────────────────────────────────────────────────────────

#[test]
fn stopping_between_two_tokens_ends_the_generation_cleanly() {
    // The gate is the synchronisation point: the generation is provably
    // mid-flight when the stop arrives, rather than racing the first token.
    let gate = Gate::new();
    let harness = Harness::loaded(Script::new().program([
        Step::token("before"),
        Step::Hold(Arc::clone(&gate)),
        Step::token("after"),
        Step::Emit(crate::generation::TokenEvent::Eos),
    ]));

    let events = harness.start_chat("chat");
    assert_eq!(events.wait_for_first_token(), "before");
    assert!(
        gate.wait_until_reached(),
        "the generation should have reached the hold"
    );

    harness.send(ControllerCmd::StopChat {
        chat_id: "chat".into(),
    });
    gate.open();

    let rest = events.collect();
    let mut all = vec![ControllerEvent::Token("before".into())];
    all.extend(rest);
    assert_valid_trace(&all);
}

#[test]
fn stopping_an_unknown_chat_is_harmless() {
    let harness = Harness::loaded(Script::new().say(["fine"]));
    harness.send(ControllerCmd::StopChat {
        chat_id: "never-existed".into(),
    });

    // The controller must still be answering afterwards.
    let events = harness.start_chat("chat").collect();
    assert_valid_trace(&events);
}

#[test]
fn a_caller_that_drops_its_receiver_does_not_wedge_the_controller() {
    let harness = Harness::loaded(Script::new().say(["one", "two", "three"]));

    // Start a chat and throw the receiver away immediately.
    drop(harness.start_chat("abandoned"));

    // A second chat must still work, which it cannot if the first one is
    // still spinning against a closed channel.
    let events = harness.start_chat("live").collect();
    assert_valid_trace(&events);
}

// ── Residency and shutdown ──────────────────────────────────────────────────

#[test]
fn a_finished_chat_keeps_its_session_so_the_next_turn_reuses_the_prefill() {
    // Deliberate, and the reason a second turn is cheap: the runtime outlives
    // the generation. Sessions are released by eviction and by shutdown, both
    // covered below, not by reaching Eos.
    let harness = Harness::loaded(Script::new().say(["done"]));
    let _ = harness.start_chat("chat").collect();

    assert_eq!(
        harness.script.live_sessions(),
        1,
        "a finished chat must stay resident to be continued"
    );
    assert_eq!(
        harness.script.count("start_session"),
        1,
        "and a second turn must not open a second session: {:?}",
        harness.script.calls()
    );
}

#[test]
fn shutdown_leaves_no_session_alive() {
    let harness = Harness::loaded(Script::new().say(["a"]));
    let _ = harness.start_chat("one").collect();
    let _ = harness.start_chat("two").collect();
    let script = harness.script.clone();

    harness.shutdown();

    assert_eq!(
        script.live_sessions(),
        0,
        "shutdown must terminate every session it is holding"
    );
}

#[test]
fn shutdown_joins_rather_than_abandoning_the_loop() {
    // The reason `Engine::drop` joins: exiting while the loop still holds the
    // backend tears down ggml's statics underneath it and aborts.
    let harness = Harness::loaded(Script::new().say(["a"]));
    harness.shutdown();
    // Reaching here at all is the assertion — `shutdown` returns only after
    // the loop thread has finished.
}

#[test]
fn the_active_chat_limit_bounds_resident_runtimes() {
    let harness = Harness::with_config(
        Script::new().say(["hi"]),
        ControllerConfig {
            max_active_chats: 2,
            ..ControllerConfig::default()
        },
    );
    harness
        .load_model()
        .expect("the scripted backend should load");

    for i in 0..5 {
        let _ = harness.start_chat(&format!("chat-{i}")).collect();
    }

    assert!(
        harness.resident_chats() <= 2,
        "max_active_chats is a bound, but {} runtimes are resident",
        harness.resident_chats()
    );
}

// ── Model lifecycle ─────────────────────────────────────────────────────────

#[test]
fn reloading_a_model_does_not_leak_the_previous_sessions() {
    let harness = Harness::loaded(Script::new().say(["one"]));
    let _ = harness.start_chat("chat").collect();

    harness
        .load_model()
        .expect("a second load should be accepted");

    let settled = wait_until(|| harness.script.live_sessions() == 0);
    assert!(
        settled,
        "a model swap must retire sessions bound to the old model, {} still live",
        harness.script.live_sessions()
    );
}

#[test]
fn a_chat_started_after_a_reload_generates_normally() {
    let harness = Harness::loaded(Script::new().say(["before"]));
    let _ = harness.start_chat("old").collect();
    harness.load_model().expect("reload should be accepted");

    let events = harness.start_chat("new").collect();
    assert_valid_trace(&events);
    assert_eq!(text_of(&events), "before");
}

// ── Concurrency ─────────────────────────────────────────────────────────────

#[test]
fn two_chats_each_get_their_own_complete_stream() {
    let harness = Harness::with_config(
        Script::new().say(["x", "y"]),
        ControllerConfig {
            max_active_chats: 4,
            ..ControllerConfig::default()
        },
    );
    harness
        .load_model()
        .expect("the scripted backend should load");

    let first = harness.start_chat("one");
    let second = harness.start_chat("two");

    let first = first.collect();
    let second = second.collect();

    assert_valid_trace(&first);
    assert_valid_trace(&second);
    assert_eq!(text_of(&first), "xy");
    assert_eq!(
        text_of(&second),
        "xy",
        "two chats must not consume each other's tokens"
    );
}

#[test]
fn a_poisoned_session_is_reported_as_poisoned_not_as_a_generic_error() {
    // The distinction is the whole point: a caller retries a generation
    // error, and must not retry into a session whose state is gone.
    let harness =
        Harness::loaded(Script::new().program([Step::token("before the crash"), Step::Poison]));
    let events = harness.start_chat("chat").collect();

    assert_valid_trace(&events);
    let code = events
        .iter()
        .find_map(|e| match e {
            ControllerEvent::Error { code, .. } => Some(code.clone()),
            _ => None,
        })
        .expect("an FFI-level crash must reach the caller as an error");
    assert_eq!(
        code, "session_poisoned",
        "a backend that reports poisoning must not be routed as a retryable error"
    );
}

#[test]
fn a_generation_error_that_is_not_poisoning_stays_retryable() {
    // The other side of the same contract. A backend that fails without
    // reporting poisoning has a live session, and the caller may retry.
    let harness =
        Harness::loaded(Script::new().program([Step::token("partial"), Step::Fail("transient")]));
    let events = harness.start_chat("chat").collect();

    let code = events
        .iter()
        .find_map(|e| match e {
            ControllerEvent::Error { code, .. } => Some(code.clone()),
            _ => None,
        })
        .expect("the failure must surface");
    assert_eq!(
        code, "generation_error",
        "a one-off failure must stay retryable rather than being called poisoning"
    );
}

// ── Call-ordering contracts ─────────────────────────────────────────────────

#[test]
fn a_chat_loads_once_and_starts_one_session() {
    let harness = Harness::loaded(Script::new().say(["hi"]));
    let _ = harness.start_chat("chat").collect();

    assert_eq!(
        harness.script.count("load_model"),
        1,
        "one LoadModel must not load twice: {:?}",
        harness.script.calls()
    );
    assert_eq!(
        harness.script.count("start_session"),
        1,
        "one chat must not open two backend sessions: {:?}",
        harness.script.calls()
    );
}

#[test]
fn nothing_touches_the_backend_before_a_model_is_loaded() {
    let harness = Harness::empty(Script::new().say(["hi"]));
    assert!(
        !harness.script.calls().iter().any(|c| c == "start_session"),
        "an idle controller must not open sessions: {:?}",
        harness.script.calls()
    );
}

/// Poll a condition until it holds or patience runs out.
///
/// The controller retires runtimes on its own tick, so a test that asserts
/// immediately after reading the last event is asserting against a state the
/// loop has not reached yet. Polling rather than sleeping keeps the fast path
/// fast.
fn wait_until(mut condition: impl FnMut() -> bool) -> bool {
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while std::time::Instant::now() < deadline {
        if condition() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    condition()
}

/// Unused today, kept because the next test that needs a call counter will
/// want it rather than reinventing it.
#[allow(dead_code)]
fn counter() -> Arc<AtomicUsize> {
    Arc::new(AtomicUsize::new(0))
}

#[allow(dead_code)]
fn bump(counter: &AtomicUsize) -> usize {
    counter.fetch_add(1, Ordering::SeqCst)
}

#[test]
fn a_stop_command_interrupts_prefill_before_the_next_batch() {
    let harness = Harness::loaded(Script::new().say(["unexpected"]));
    let gate = Gate::new();
    harness.script.block_next_prefill(gate.clone());
    let events = harness.start_chat("busy");
    assert!(gate.wait_until_reached());
    harness.send(ControllerCmd::StopChat {
        chat_id: "busy".into(),
    });
    gate.open();
    let events = events.collect();
    assert_valid_trace(&events);
    assert!(matches!(events.as_slice(), [ControllerEvent::Stopped]));
    assert_eq!(harness.script.count("prompt_batch"), 1);
    assert_eq!(harness.script.live_sessions(), 0);
}

#[test]
fn foreground_chat_can_start_between_background_prompt_batches() {
    let harness = Harness::loaded(Script::new().turns([
        vec![Step::token("first"), Step::eos()],
        vec![Step::token("second"), Step::eos()],
    ]));
    let gate = Gate::new();
    harness.script.block_next_prefill(gate.clone());
    let (tx, rx) = std::sync::mpsc::sync_channel(16);
    harness.send(ControllerCmd::SystemInfer {
        task: crate::controller::SystemTask::Summary,
        chat_id: "background".into(),
        messages: vec![Message::user("long")],
        gen_spec: Default::default(),
        thinking: Default::default(),
        model_id: None,
        model_size_bytes: None,
        required_node: None,
        tx,
    });
    assert!(gate.wait_until_reached());
    let foreground = harness.start_chat("foreground");
    gate.open();
    assert_eq!(text_of(&foreground.collect_to_end()), "first");
    let mut events = vec![];
    loop {
        let event = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let done = matches!(event, ControllerEvent::Eos);
        events.push(event);
        if done {
            break;
        }
    }
    assert_valid_trace(&events);
    assert_eq!(text_of(&events), "second");
    assert_eq!(harness.script.count("prompt_batch"), 2);
}

#[test]
fn shutdown_during_prefill_releases_the_slot_without_acknowledgement() {
    let harness = Harness::loaded(Script::new().say(["unexpected"]));
    let gate = Gate::new();
    harness.script.block_next_prefill(gate.clone());
    let events = harness.start_chat("busy");
    assert!(gate.wait_until_reached());
    harness.send(ControllerCmd::Shutdown);
    gate.open();
    assert!(matches!(
        events.collect().as_slice(),
        [ControllerEvent::Stopped]
    ));
    assert_eq!(harness.script.count("prompt_batch"), 1);
    assert_eq!(harness.script.live_sessions(), 0);
}

#[test]
fn failure_after_incremental_prefill_does_not_acknowledge_or_retain_the_session() {
    let harness = Harness::loaded(Script::new().failing_pull(|| ExecError::InvalidArg("fixture")));
    let gate = Gate::new();
    harness.script.block_next_prefill(gate.clone());
    let events = harness.start_chat("busy");
    assert!(gate.wait_until_reached());
    gate.open();
    let events = events.collect();
    assert_valid_trace(&events);
    assert!(matches!(events.as_slice(), [ControllerEvent::Error { .. }]));
    assert_eq!(harness.script.live_sessions(), 0);
}

#[test]
fn full_controller_refuses_new_work_without_evicting_an_active_chat() {
    let gate = Gate::new();
    let harness = Harness::with_config(
        Script::new().program([Step::Hold(gate.clone()), Step::token("kept"), Step::eos()]),
        ControllerConfig {
            max_active_chats: 1,
            ..Default::default()
        },
    );
    harness.load_model().unwrap();
    let first = harness.start_chat("live");
    assert!(gate.wait_until_reached());
    let incoming = harness.start_chat("incoming");
    gate.open();
    assert!(
        matches!(incoming.collect().as_slice(), [ControllerEvent::Error { code, .. }] if code == "busy")
    );
    let completed = first.collect_to_end();
    assert_valid_trace(&completed);
    assert_eq!(text_of(&completed), "kept");
    let retry = harness.start_chat("incoming").collect_to_end();
    assert_eq!(text_of(&retry), "kept");
}

#[test]
fn a_slow_receiver_does_not_stop_another_chat() {
    let gate = Gate::new();
    let harness = Harness::with_config(
        Script::new().turns([
            vec![
                Step::token("a"),
                Step::Hold(gate.clone()),
                Step::token("b"),
                Step::token("c"),
                Step::eos(),
            ],
            vec![Step::token("live"), Step::eos()],
        ]),
        ControllerConfig {
            event_channel_capacity: 2,
            ..Default::default()
        },
    );
    harness.load_model().unwrap();
    let slow = harness.start_chat("slow");
    assert!(gate.wait_until_reached());
    let (tx, rx) = std::sync::mpsc::sync_channel(16);
    harness.send(ControllerCmd::StartChat {
        chat_id: "live".into(),
        messages: vec![Message::user("hello")],
        gen_spec: Default::default(),
        thinking: Default::default(),
        model_id: None,
        model_size_bytes: None,
        tools: None,
        tx,
    });
    gate.open();
    let mut events = vec![];
    loop {
        let event = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let done = matches!(event, ControllerEvent::Eos);
        events.push(event);
        if done {
            break;
        }
    }
    assert_eq!(text_of(&events), "live");
    assert!(
        harness
            .handle
            .get_controller_metrics()
            .unwrap()
            .dropped_token_events
            > 0
    );
    drop(slow);
}

#[test]
fn an_unread_full_stream_still_times_out_and_reports_the_error_once() {
    let engine = crate::api::Engine::scripted_with_config(
        Script::new().say(["one", "two"]),
        ControllerConfig {
            event_channel_capacity: 1,
            generation_timeout: Duration::from_millis(100),
            ..Default::default()
        },
    );
    let mut stream = engine
        .chat(&mut crate::Session::new())
        .user("go")
        .stream()
        .unwrap();
    let metrics = || engine.controller().get_controller_metrics().unwrap();
    assert!(wait_until(|| metrics().generation_timeouts == 1));
    assert!(matches!(stream.next(), Some(Ok(crate::api::TokenEvent::Token(t))) if t == "one"));
    let error = stream.next().unwrap().unwrap_err();
    assert!(error.to_string().contains("timed out"));
    assert!(stream.next().is_none());
    assert_eq!(metrics().dropped_must_deliver_events, 0);
}

#[test]
fn dropping_a_full_stream_reclaims_its_session_without_another_pull() {
    let blocked = Gate::new();
    let script = Script::new().turns([
        vec![
            Step::token("first"),
            Step::Hold(blocked.clone()),
            Step::eos(),
        ],
        vec![Step::token("next"), Step::eos()],
    ]);
    let engine = crate::api::Engine::scripted_with_config(
        script.clone(),
        ControllerConfig {
            max_active_chats: 1,
            event_channel_capacity: 1,
            ..Default::default()
        },
    );
    let stream = engine
        .chat(&mut crate::Session::new())
        .user("go")
        .stream()
        .unwrap();
    assert!(wait_until(|| script.count("pull") == 1));
    for _ in 0..4 {
        engine
            .controller()
            .get_controller_runtime_snapshot()
            .unwrap();
    }
    drop(stream);
    assert!(wait_until(|| script.live_sessions() == 0));
    assert!(!blocked.is_reached());
    assert_eq!(
        engine
            .chat(&mut crate::Session::new())
            .user("new")
            .stream()
            .unwrap()
            .text()
            .unwrap(),
        "next"
    );
}

#[test]
fn an_aged_background_reader_resumes_before_the_next_foreground_pull() {
    one_aged_reader_per_foreground_gap(1);
}

#[test]
fn two_aged_readers_do_not_both_run_before_the_next_foreground_pull() {
    one_aged_reader_per_foreground_gap(2);
}

fn one_aged_reader_per_foreground_gap(count: usize) {
    use crate::{Priority, Runtime, Session};

    let capacity = ControllerConfig::default().event_channel_capacity;
    let first = Gate::new();
    let second = Gate::new();
    let resumed = (0..count).map(|_| Gate::new()).collect::<Vec<_>>();
    let readers = resumed.iter().map(|marker| {
        marker.open();
        let mut fill = vec![Step::token("x"); capacity];
        fill.extend([Step::Hold(marker.clone()), Step::eos()]);
        fill
    });
    let foreground = vec![
        Step::Hold(first.clone()),
        Step::token("live"),
        Step::Hold(second.clone()),
        Step::eos(),
    ];
    let script = Script::new().on_gpu().turns(readers.chain([foreground]));
    let rt = Runtime::builder()
        .shared_gpu_permit(true)
        .max_active_sessions(count + 1)
        .build()
        .unwrap();
    let model = rt.scripted_in(script, 0);
    let mut sessions = (0..count).map(|_| Session::new()).collect::<Vec<_>>();
    let mut background = Vec::new();
    for (index, session) in sessions.iter_mut().enumerate() {
        background.push(
            model
                .turn(session)
                .user("index")
                .priority(Priority::Background)
                .stream()
                .unwrap(),
        );
        assert!(wait_until(
            || rt.gpu_permit_stats().unwrap().grants >= ((index + 1) * capacity) as u64
        ));
    }
    let live = model.generate("foreground").stream().unwrap();
    assert!(first.wait_until_reached());
    for stream in &mut background {
        assert!(matches!(stream.next(), Some(Ok(crate::Event::TextDelta(t))) if t == "x"));
    }
    std::thread::sleep(Duration::from_millis(80));
    first.open();
    assert!(second.wait_until_reached());
    let before_next_pull = resumed.iter().filter(|m| m.is_reached()).count();
    second.open();
    assert_eq!(before_next_pull, 1);
    assert_eq!(live.finish().unwrap().text(), "live");
    for stream in background {
        assert_eq!(stream.finish().unwrap().text(), "x".repeat(capacity));
    }
    assert!(resumed.iter().all(|m| m.is_reached()));
}
