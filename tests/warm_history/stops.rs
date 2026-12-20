use super::*;
use gen2::planning::{Calibration, CalibrationScope, PrefillPolicy::*};

pub(super) fn recovery(model: &Model, chat: &mut Session) -> Value {
    let mut fresh = Session::from_messages(chat.messages().iter().cloned());
    let next = |session: &mut Session| {
        let reply = model
            .turn(session)
            .user("Reply with just OK.")
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(4)
            .prefill_policy(FirstText)
            .run()
            .unwrap();
        let report = reply.execution_report().unwrap();
        assert_eq!(report.kv_reuse, Some(KvReuse::Cold));
        assert!(!reply.text().is_empty());
        json!({"text":reply.text(),"reuse":report.kv_reuse, "prompt":report.prompt_tokens,
            "tokens":report.completion_tokens,"outcome":report.outcome})
    };
    let after = next(chat);
    let control = next(&mut fresh);
    assert_eq!(after, control);
    json!({"after":after,"control":control})
}

#[test]
#[ignore = "requires a pinned Metal GGUF and fresh GEN2_LATENCY_OUTPUT"]
fn retained_cancellation() {
    let mut output = File::create_new(env::var_os("GEN2_LATENCY_OUTPUT").unwrap()).unwrap();
    let trials: usize = env::var("PIO_SCHEDULER_TRIALS").map_or(30, |n| n.parse().unwrap());
    let (model, profile, repeats) = warm_model(1);
    let profile = profile.unwrap();
    let table = Calibration::new(1);
    let base = model
        .runtime()
        .auto()
        .task(Task::Assistant)
        .context(4096)
        .expected_output_tokens(4)
        .calibration_key(
            CalibrationScope {
                device: "M4 Pro Metal",
                workload: "cancel retained apple",
            },
            profile["model"].as_str().unwrap(),
        )
        .unwrap();
    assert!((1..=1000).contains(&trials));
    let (max_delay, retained) = match profile["model"].as_str().unwrap() {
        "llama-3.2-3b-instruct" => (64_000, 2048),
        "qwen3-0.6b" => (16_000, 2043),
        _ => panic!("unknown pin"),
    };
    let seed = env::var("GEN2_STOP_SEED").map_or(7462_u32, |s| s.parse().unwrap());
    let mut rng = seed;
    let alternative = if env::var_os("GEN2_GRAPH_CHECKPOINTS").is_some() {
        assert_eq!(option_env!("GEN2_METAL_CHECKPOINTS"), Some("1"));
        GraphCheckpoints
    } else {
        Interruptible
    };
    let mut reference = None;
    for trial in 0..=trials {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        let mut arms = [Responsive, alternative];
        if trial % 2 != seed as usize % 2 {
            arms.reverse();
        }
        for stop in [false, true] {
            for policy in arms {
                let (mut chat, tokens) = seed_history(&model, repeats, FirstText);
                assert_eq!(tokens, HISTORY);
                let input = " apple".repeat(ADDITION);
                let before = chat.messages().to_vec();
                let start = Instant::now();
                let turn = model
                    .turn(&mut chat)
                    .user(input.clone())
                    .greedy()
                    .max_tokens(4)
                    .reasoning(ThinkingMode::Off)
                    .prefill_policy(policy);
                let (mut stream, watch) = turn.stream_with_retained_forecast(&table, base).unwrap();
                let watch = watch.unwrap();
                let handle = stream.canceller();
                let mut signal = None;
                let mut visible = None;
                if stop {
                    while watch.boundary().is_none() {
                        assert!(start.elapsed() < Duration::from_secs(10));
                        std::thread::yield_now();
                    }
                    let wait = Instant::now();
                    let delay = rng % max_delay;
                    std::thread::sleep(Duration::from_micros(delay.into()));
                    let sent = Instant::now();
                    handle.cancel();
                    signal = Some((
                        delay,
                        (sent - wait).as_micros(),
                        sent,
                        sent.elapsed().as_micros(),
                        handle.controller_timing().unwrap().cooperative_steps,
                    ));
                } else {
                    assert!(
                        stream.any(|e| matches!(e.unwrap(), Event::TextDelta(t) if !t.is_empty()))
                    );
                    visible = Some(start.elapsed().as_micros());
                }
                let response = stream.finish().unwrap();
                let end = Instant::now();
                while handle
                    .controller_timing()
                    .unwrap()
                    .slot_released_us
                    .is_none()
                {
                    assert!(end.elapsed() < Duration::from_secs(10));
                    std::thread::yield_now();
                }
                let report = response.execution_report().unwrap();
                let a = model.runtime().explain_analyze(report.request_id).unwrap();
                let boundary = watch.boundary().unwrap();
                assert_eq!(a.retained_boundary, Some(boundary));
                assert_eq!(boundary.input.prefill_policy, policy);
                assert_eq!(boundary.input.prompt_tokens, 2090);
                let plan = a.schedule.unwrap();
                assert_eq!(plan.prefill_policy, policy);
                if policy == GraphCheckpoints && report.outcome != Outcome::Cancelled {
                    assert_eq!(a.prefill.as_ref().unwrap().fallback, None);
                }
                assert_eq!(boundary.input.retained_tokens, retained);
                if report.outcome != Outcome::Cancelled || report.kv_reuse.is_some() {
                    assert_eq!(
                        report.kv_reuse,
                        Some(KvReuse::WarmAppend(retained as usize))
                    );
                }
                assert_eq!(&chat.messages()[..before.len()], &before);
                let text = response.text();
                let mut follow = None;
                if stop && report.outcome == Outcome::Cancelled {
                    assert!(a.controller.cancel_to_release_us.is_some());
                    assert!(text.is_empty());
                    assert_eq!(chat.latest_text(), Some(input));
                    assert_eq!(chat.messages().len(), before.len() + 1);
                    if trial % 10 == 0 {
                        follow = Some(recovery(&model, &mut chat));
                    }
                } else {
                    assert_eq!(report.outcome, Outcome::Stop);
                    assert_eq!(text.trim().to_lowercase(), "apple");
                    assert_eq!(reference.get_or_insert(text.clone()), &text);
                }
                let stop_data = signal.map(|(delay, wait, sent, call, steps)| {
                    json!({
                        "delay_us":delay,"wait_us":wait,"sent_us":(sent-start).as_micros(),"call_us":call,"steps_after_call":steps,
                        "terminal_us":(end-sent).as_micros()
                    })
                });
                let row = json!({"trial":trial,"profile":profile,"stop":stop_data, "policy":policy,
                    "seed":seed,"recovery":follow,"limit":plan.adaptive_prefill_limit,
                    "visible_us":report.first_visible_us, "request":report.request_id,
                    "caller_visible_us":visible,"caller_complete_us":(end-start).as_micros(),
                    "text":text,"boundary":boundary,"controller":a.controller,"native":a.native,
                    "prefill":a.prefill,"outcome":report.outcome,"reuse":report.kv_reuse});
                writeln!(output, "{row}").unwrap();
            }
        }
    }
}
