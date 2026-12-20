use super::*;
use gen2::{
    Session, Turn,
    planning::{LookupFallback, LookupLimits},
};

fn seeded(model: &Model) -> Session {
    let mut chat = Session::new();
    let reply = model
        .turn(&mut chat)
        .user("Reply with just OK.")
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(8)
        .run()
        .unwrap();
    assert!(!reply.text().is_empty());
    chat
}

fn request<'a>(model: &'a Model, chat: &'a mut Session, text: String) -> Turn<'a> {
    model
        .turn(chat)
        .user(text)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(CAP)
}

fn sample(
    model: &Model,
    meter: &Meter,
    arm: usize,
    stop: Option<(usize, u64)>,
) -> (RequestId, u64, Value) {
    let (input, expected) = task("copy");
    let mut chat = seeded(model);
    let turn = request(model, &mut chat, input);
    let turn = if let Some(width) = WIDTHS[arm] {
        turn.prompt_lookup_trial(width)
    } else {
        turn
    };
    let plan = turn.explain_schedule();
    assert_eq!(plan.lookup_trial, WIDTHS[arm]);
    let window = meter.start();
    let mut stream = turn.stream().unwrap();
    let handle = stream.canceller();
    let mut pieces = 0;
    for item in stream.by_ref() {
        if let Event::TextDelta(delta) = item.unwrap()
            && !delta.is_empty()
        {
            pieces += 1;
            if let Some((after, offset)) = stop
                && pieces == after
            {
                std::thread::sleep(Duration::from_micros(offset));
                handle.cancel();
                break;
            }
        }
    }
    let reply = stream.finish().unwrap();
    let start = Instant::now();
    while handle
        .controller_timing()
        .unwrap()
        .slot_released_us
        .is_none()
    {
        assert!(start.elapsed() < Duration::from_secs(10));
        std::thread::yield_now();
    }
    let reading = window.finish();
    let report = reply.execution_report().unwrap();
    let id = report.request_id;
    let analysis = model.runtime().explain_analyze(id).unwrap();
    assert_eq!(analysis.schedule, Some(plan));
    assert!(
        matches!(report.kv_reuse, Some(KvReuse::WarmAppend(1..))),
        "{analysis:?}"
    );
    let draft = analysis.decode.unwrap().draft.unwrap_or_default();
    assert_eq!(draft.blocks > 0, arm != 0);
    let cancelled = report.outcome == Outcome::Cancelled;
    if cancelled {
        assert_eq!(stop.map(|(after, _)| after), Some(pieces));
        assert!(!reply.text().is_empty() && expected.starts_with(&reply.text()));
    } else {
        assert_eq!(reply.text(), expected);
        assert_eq!(report.outcome, Outcome::Length);
        assert_eq!(report.completion_tokens, Some(CAP as u32));
    }
    let decodes = analysis.native[&NativePhase::Decode].calls;
    if !cancelled {
        assert_eq!(decodes + draft.accepted, CAP as u64);
    }
    let managed = model.runtime().stats().estimated_resident_mb;
    assert!(managed <= 4096);
    (
        id,
        reading.microjoules().unwrap(),
        json!({
            "id":id, "arm":arm, "reuse":report.kv_reuse,"prompt":report.prompt_tokens,
            "batches":analysis.prefill.unwrap().batch_tokens(),"tokens":report.completion_tokens,
            "first_us":report.first_visible_us,"completion_us":report.elapsed_us,
            "longest_gap_us":report.longest_text_gap_us,"managed_mb":managed,"reading":reading,
            "cancelled":cancelled,"release_us":analysis.controller.cancel_to_release_us,
            "draft": draft, "text":reply.text(),"decodes":decodes,"events":report.text_events
        }),
    )
}

#[test]
#[ignore = "requires a pinned local Metal GGUF and a fresh GEN2_LOOKUP_OUTPUT"]
fn retained_delivery() {
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    let seed = 9217;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut file = File::create_new(env::var_os("GEN2_LOOKUP_OUTPUT").unwrap()).unwrap();
    let meter = Meter::open();
    let (model, capture) = pinned_with_history(1, 6);
    let metadata = json!({
        "model": capture.model, "sha256": capture.sha256, "native": capture.native,
        "device": capture.device, "cap": CAP, "seed": seed, "offset": 0, "retained": true
    });
    writeln!(file, "{metadata}").unwrap();
    let mut trials = LookupCalibration::for_turns(&model, CAP as u32).unwrap();
    let mut independent = LookupCalibration::new(&model, CAP as u32).unwrap();
    for arm in 0..3 {
        sample(&model, &meter, arm, None);
    }
    for group in 0..60 {
        let trigger = (rng.random_range(4..=6), rng.random_range(0..=2500));
        for stop in [None, Some(trigger)] {
            let order = ORDERS[(group + usize::from(stop.is_some())) % ORDERS.len()];
            for attempt in 0..4 {
                let mut entries = order.map(|arm| sample(&model, &meter, arm, stop));
                let record = json!({
                    "group":group,"stop":stop,"attempt":attempt,
                    "rows":entries.each_ref().map(|e| &e.2)
                });
                writeln!(file, "{record}").unwrap();
                entries.sort_by_key(|e| e.2["arm"].as_u64().unwrap());
                let ids = entries.each_ref().map(|e| e.0);
                if stop.is_some() {
                    if entries.iter().any(|e| e.2["cancelled"] != true) {
                        assert!(attempt < 3);
                        continue;
                    }
                    trials.record_cancellations(ids, true).unwrap();
                } else {
                    let energy = entries.each_ref().map(|e| e.1);
                    assert!(independent.record_trials(ids, true, Some(energy)).is_err());
                    trials.record_trials(ids, true, Some(energy)).unwrap();
                }
                break;
            }
        }
    }
    for ms in [20, 100] {
        let budget = Duration::from_millis(ms);
        let first = Duration::from_millis(100);
        let limits = LookupLimits {
            first_visible: first,
            block: budget,
            gap: budget,
            cancellation: budget,
        };
        let review = trials.stream_review(first, budget, budget, budget);
        let checks = check_held_out(&model, &trials, limits, review.preferred);
        writeln!(file, "{}", json!({"ms":ms,"review":review,"checks":checks})).unwrap();
        println!("{ms} ms limits selected {:?}", review.preferred);
    }
}

fn check_held_out(
    model: &Model,
    trials: &LookupCalibration,
    limits: LookupLimits,
    preferred: Option<LookupWidth>,
) -> [Value; 4] {
    let (source, answer) = task("copy");
    let answer = answer.replace("market", "castle");
    let input = source.replace("market", "castle");
    let other = trial(model, input.clone(), 0).calibrated_prompt_lookup(trials, limits);
    assert_eq!(
        other.explain_schedule().lookup_selection.unwrap().fallback,
        Some(LookupFallback::Context)
    );
    let mut control = seeded(model);
    let baseline = request(model, &mut control, input.clone()).run().unwrap();
    assert_eq!(baseline.text(), answer);
    drop(control);
    let check = |case: &str| {
        let mut chat = if case == "cold" {
            Session::new()
        } else {
            seeded(model)
        };
        let hint = model.resident_prompt_hint().reasoning(ThinkingMode::Off);
        if case == "prepared" {
            assert_eq!(
                hint.prepare_user_prefix(&chat, &input).status,
                gen2::planning::PromptStatus::Prepared
            );
        }
        let text = if case == "edited" {
            input.replace("Copy the passage", "Please copy the passage")
        } else {
            input.clone()
        };
        let turn = request(model, &mut chat, text).calibrated_prompt_lookup(trials, limits);
        let plan = turn.explain_schedule();
        let choice = plan.lookup_selection.unwrap();
        assert_eq!(choice.width, preferred);
        assert_eq!(choice.groups, 60);
        assert_eq!(choice.cancellation_groups, 60);
        assert_eq!(
            choice.fallback,
            preferred
                .is_none()
                .then_some(LookupFallback::NoQualifiedWidth)
        );
        let reply = turn.run().unwrap();
        assert_eq!(reply.text(), answer);
        let a = model
            .runtime()
            .explain_analyze(reply.execution_report().unwrap().request_id)
            .unwrap();
        assert_eq!(a.schedule, Some(plan));
        let stats = a.prefill.unwrap();
        let retained = choice.expected_retained_tokens.unwrap();
        match case {
            "cold" => assert_eq!(a.report.kv_reuse, Some(KvReuse::Cold)),
            "prepared" => {
                assert!(matches!(a.report.kv_reuse, Some(KvReuse::WarmAppend(n)) if n > retained))
            }
            _ => assert_eq!(a.report.kv_reuse, Some(KvReuse::WarmAppend(retained))),
        }
        let expected = preferred.and(match case {
            "matched" => None,
            "edited" => Some(LookupFallback::Prefill),
            _ => Some(LookupFallback::Context),
        });
        assert_eq!(stats.lookup_fallback, expected, "{case} {stats:?}");
        let draft = a.decode.unwrap().draft.unwrap_or_default();
        assert_eq!(draft.accepted > 0, preferred.is_some() && case == "matched");
        if let Some(width) = preferred {
            assert!(draft.verified <= draft.blocks * width.proposals() as u64);
        }
        json!({"case":case,"selection":choice,"fallback":stats.lookup_fallback,"reuse":a.report.kv_reuse,
               "batches":stats.batch_tokens(),"accepted":draft.accepted,"text":reply.text()})
    };
    ["matched", "prepared", "cold", "edited"].map(check)
}
