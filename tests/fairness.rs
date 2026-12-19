#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Event, Model, Priority, Response, Runtime, Session,
    event::Canceller,
    model::ThinkingMode,
    planning::{Candidate, Outcome, Task},
};
use serde_json::{Value, json};
use std::{
    env,
    fs::File,
    io::Write,
    thread,
    time::{Duration, Instant},
};

const FOREGROUND: usize = 512;
const BACKGROUND: usize = 1300;
const DEVICE_BACKGROUND: usize = 7000;

fn poll(start: Instant) {
    assert!(
        start.elapsed() < Duration::from_secs(30),
        "controller stalled"
    );
    thread::sleep(Duration::from_micros(100));
}

fn steps(handle: &Canceller) -> u64 {
    let clock = handle.controller_timing().unwrap();
    assert!(clock.slot_released_us.is_none());
    clock.cooperative_steps
}

fn released(rt: &Runtime, response: &Response) -> Value {
    let report = response.execution_report().unwrap();
    let id = report.request_id;
    let start = Instant::now();
    let controller = loop {
        let snapshot = rt.controller_timing(id).unwrap();
        if snapshot.slot_released_us.is_some() {
            break snapshot;
        }
        poll(start);
    };
    let yields = rt.yield_stats(id).unwrap();
    let prefill = rt.prefill_stats(id).unwrap();
    assert_eq!(prefill.steps, controller.cooperative_steps);
    if report.outcome == Outcome::Cancelled {
        assert!(controller.cancel_to_release_us.is_some());
        assert!(yields.other_turn_us > 0 || yields.gpu_permit_us > 0);
    }
    json!({
        "id":id, "outcome":report.outcome, "queue_us":report.queue_delay_us, "kv_reuse":report.kv_reuse,
        "prompt_tokens":report.prompt_tokens, "completion_tokens":report.completion_tokens,
        "first_visible_us":report.first_visible_us, "elapsed_us":report.elapsed_us,
        "controller":controller, "yields":yields, "prefill":prefill
    })
}

fn measure(model: &Model, peer_model: &Model, count: usize, words: usize) -> (String, Value) {
    let rt = model.runtime();
    let mut sessions = [Session::new(), Session::new()];
    let peers: Vec<_> = sessions
        .iter_mut()
        .take(count)
        .map(|s| {
            peer_model
                .turn(s)
                .user(" orange".repeat(words))
                .priority(Priority::Background)
                .reasoning(ThinkingMode::Off)
                .greedy()
                .max_tokens(128)
                .stream()
                .unwrap()
        })
        .collect();
    let handles: Vec<_> = peers.iter().map(|s| s.canceller()).collect();
    let admission = Instant::now();
    while handles.iter().any(|h| steps(h) == 0) {
        poll(admission);
    }

    let mut session = Session::new();
    let input =
        "Identify the repeated fruit in one word.".to_owned() + &" apple".repeat(FOREGROUND);
    let admitted: Vec<_> = handles.iter().map(steps).collect();
    let start = Instant::now();
    let mut stream = model
        .turn(&mut session)
        .user(input)
        .priority(Priority::Foreground)
        .reasoning(ThinkingMode::Off)
        .greedy()
        .max_tokens(4)
        .stream()
        .unwrap();
    let fg = stream.canceller();
    while steps(&fg) == 0 {
        poll(start);
    }
    let baseline: Vec<_> = handles.iter().map(steps).collect();
    let baseline_us = start.elapsed().as_micros();
    let mut witnesses = vec![None; count];
    while witnesses.contains(&None) {
        for (i, peer) in handles.iter().enumerate() {
            let n = steps(peer);
            if witnesses[i].is_none() && n > baseline[i] {
                witnesses[i] = Some((n, start.elapsed().as_micros(), steps(&fg)));
            }
        }
        if witnesses.contains(&None) {
            poll(start);
        }
    }
    assert!(stream.any(|e| matches!(e.unwrap(), Event::TextDelta(t) if !t.is_empty())));
    let visible = start.elapsed().as_micros();
    let response = stream.finish().unwrap();
    let terminal = start.elapsed().as_micros();
    let at_terminal: Vec<_> = handles.iter().map(steps).collect();
    let cancel = Instant::now();
    for peer in &handles {
        peer.cancel();
    }
    let cancel_call_us = cancel.elapsed().as_micros();
    let report = response.execution_report().unwrap();
    assert!(matches!(report.outcome, Outcome::Length | Outcome::Stop));
    assert!(report.first_reasoning_us.is_none());
    assert!(response.usage().prompt_tokens >= FOREGROUND as u32);
    let foreground = released(&rt, &response);
    let final_steps = foreground["prefill"]["adaptive_steps"].as_u64().unwrap();
    let mut background = Vec::new();
    for (i, peer) in peers.into_iter().enumerate() {
        let reply = peer.finish().unwrap();
        assert_eq!(
            reply.execution_report().unwrap().outcome,
            Outcome::Cancelled
        );
        let (observed, us, fg_steps) = witnesses[i].unwrap();
        assert!(final_steps > fg_steps, "no subsequent foreground batch");
        assert!(observed <= at_terminal[i]);
        let result = released(&rt, &reply);
        assert!(observed <= result["prefill"]["adaptive_steps"].as_u64().unwrap());
        background.push(json!({
            "submission_index":i, "prior_steps":admitted[i], "after_first_fg_steps":baseline[i],
            "baseline_us":baseline_us,"observed_steps":observed, "observed_us":us, "fg_steps_at_observation":fg_steps,
            "steps_at_fg_terminal":at_terminal[i], "final":result
        }));
    }
    (
        response.text(),
        json!({
            "caller_visible_us":visible, "caller_terminal_us":terminal,
            "foreground":foreground, "peers":background, "cancel_call_us":cancel_call_us
        }),
    )
}

#[test]
#[ignore = "requires pinned PIO_TEST_MODEL and fresh GEN2_FAIRNESS_OUTPUT"]
fn foreground_and_peer_progress() {
    let trials: usize = env::var("PIO_SCHEDULER_TRIALS").map_or(20, |s| s.parse().unwrap());
    assert!((1..=100).contains(&trials));
    let mut output = File::create_new(env::var_os("GEN2_FAIRNESS_OUTPUT").unwrap()).unwrap();
    let path = env::var_os("PIO_TEST_MODEL").unwrap();
    let name = env::var("GEN2_FAIRNESS_MODEL").unwrap();
    let pins: Value =
        serde_json::from_str(include_str!("../benches/fixtures/embedded/models.json")).unwrap();
    let hash = pins[&name]["sha256"]
        .as_str()
        .expect("model missing from embedded pins");
    let digest = hex::decode(hash).unwrap().try_into().unwrap();
    let other = env::var("GEN2_FAIRNESS_PEER").ok();
    let rt = Runtime::builder()
        .shared_gpu_permit(other.is_some())
        .execution_history(8)
        .max_active_sessions(3)
        .catalog([Candidate::verified_local(&name, path, digest).unwrap()])
        .build()
        .unwrap();
    let model = rt
        .auto()
        .task(Task::Assistant)
        .context(2048)
        .load()
        .unwrap();
    let peer = other.as_ref().map(|peer_name| {
        let peer_path = env::var_os("PIO_TEST_SECOND_MODEL").unwrap();
        let peer_hash = pins[peer_name]["sha256"].as_str().unwrap();
        assert_ne!(peer_hash, hash);
        let peer_digest = hex::decode(peer_hash).unwrap().try_into().unwrap();
        let loaded = rt
            .auto()
            .candidates([Candidate::verified_local(peer_name, peer_path, peer_digest).unwrap()])
            .task(Task::Assistant)
            .context(8192)
            .load()
            .unwrap();
        for handle in [&model, &loaded] {
            assert!(handle.info().offload.is_some_and(|gpu| gpu.layers > 0));
        }
        assert_ne!(model.id(), loaded.id());
        loaded
    });
    let (count, words) = if peer.is_some() {
        (1, DEVICE_BACKGROUND)
    } else {
        (2, BACKGROUND)
    };
    for trial in 0..=trials {
        let loaded_first = trial % 2 == 0;
        let order = if loaded_first { [count, 0] } else { [0, count] };
        let [(a, first), (b, second)] =
            order.map(|n| measure(&model, peer.as_ref().unwrap_or(&model), n, words));
        assert!(a == b && !a.trim().is_empty(), "foreground output changed");
        let (idle, loaded) = if loaded_first {
            (second, first)
        } else {
            (first, second)
        };
        assert_eq!(
            idle["foreground"]["prompt_tokens"],
            loaded["foreground"]["prompt_tokens"]
        );
        let mut sample = json!({
            "trial":trial, "warmup":trial==0, "loaded_first":loaded_first,
            "model":name,"sha256":hash,"native":env!("GEN2_LLAMA_REVISION"),
            "offload":format!("{:?}", model.info().offload), "debug":cfg!(debug_assertions),
            "context":2048, "slots":3, "foreground_words":FOREGROUND,
            "background_words":words, "output_match":a==b, "idle":idle, "loaded":loaded
        });
        if let (Some(peer_name), Some(peer)) = (&other, &peer) {
            let stats = rt.gpu_permit_stats().unwrap();
            assert!(stats.contended_grants > 0);
            sample["peer_model"] = json!({
                "context":8192, "model":peer_name, "sha256":pins[peer_name]["sha256"],
                "offload":format!("{:?}",peer.info().offload)
            });
            sample["permit"] = json!(stats);
        }
        writeln!(output, "{sample}").unwrap();
    }
}
