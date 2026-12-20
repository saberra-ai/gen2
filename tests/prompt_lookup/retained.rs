use super::*;
use gen2::{
    Session, Turn,
    planning::{LookupFallback, LookupLimits},
};

const SEED: u64 = 9217;

#[derive(Clone, Copy, PartialEq)]
enum Preparation {
    Ordinary,
    Prefix,
    Message,
}

impl Preparation {
    fn prepare(
        self,
        model: &Model,
        chat: &Session,
        input: &str,
    ) -> Option<gen2::planning::PromptHint> {
        let hint = model.resident_prompt_hint().reasoning(ThinkingMode::Off);
        let result = match self {
            Self::Ordinary => return None,
            Self::Prefix => hint.prepare_user_prefix(chat, input),
            Self::Message => hint.prepare_user_message(chat, input),
        };
        assert_eq!(result.status, gen2::planning::PromptStatus::Prepared);
        Some(hint)
    }
}

fn measure(
    model: &Model,
    meter: &Meter,
    file: &mut File,
    prepared: Preparation,
) -> LookupCalibration {
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut trials = LookupCalibration::for_turns(model, CAP as u32).unwrap();
    let mut independent = LookupCalibration::new(model, CAP as u32).unwrap();
    for arm in 0..3 {
        sample(model, meter, arm, None, prepared);
    }
    for group in 0..60 {
        let trigger = (rng.random_range(4..=6), rng.random_range(0..=2500));
        for stop in [None, Some(trigger)] {
            let order = ORDERS[(group + usize::from(stop.is_some())) % ORDERS.len()];
            for attempt in 0..4 {
                let mut entries = order.map(|arm| sample(model, meter, arm, stop, prepared));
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
    trials
}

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
    prepared: Preparation,
) -> (RequestId, u64, Value) {
    let (input, expected) = task("copy");
    let mut chat = seeded(model);
    let start = Instant::now();
    let _hint = prepared.prepare(model, &chat, &input);
    let preparation_us = start.elapsed().as_micros();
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
    if prepared == Preparation::Message {
        assert!(matches!(
            report.kv_reuse,
            Some(KvReuse::PreparedMessage(1..))
        ));
        assert_eq!(analysis.native[&NativePhase::LogitsCheck].calls, 1);
        assert!(!analysis.native.contains_key(&NativePhase::Prefill));
    } else {
        assert!(
            matches!(report.kv_reuse, Some(KvReuse::WarmAppend(1..))),
            "{analysis:?}"
        );
    }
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
    let unfinished = analysis.unfinished_lookup_proposals();
    if let Some(width) = WIDTHS[arm] {
        let count = unfinished.unwrap();
        assert!(count == 0 || cancelled && count == width.proposals() as u64);
        assert_eq!(
            analysis.native[&NativePhase::Decode].submitted_tokens,
            Some(decodes + draft.verified + count)
        );
        assert_eq!(
            analysis
                .to_string()
                .contains("Lookup proposals in unfinished block"),
            count > 0
        );
    } else {
        assert_eq!(unfinished, None);
    }
    if !cancelled {
        assert_eq!(decodes + draft.accepted, CAP as u64);
    }
    let managed = model.runtime().stats().estimated_resident_mb;
    assert!(managed <= 4096);
    let mut row = json!({
        "id":id, "arm":arm, "reuse":report.kv_reuse,"prompt":report.prompt_tokens,
        "batches":analysis.prefill.unwrap_or_default().batch_tokens(),"tokens":report.completion_tokens,
        "first_us":report.first_visible_us,"completion_us":report.elapsed_us,
        "longest_gap_us":report.longest_text_gap_us,"managed_mb":managed,"reading":reading,
        "cancelled":cancelled,"release_us":analysis.controller.cancel_to_release_us,
        "draft": draft, "text":reply.text(),"decodes":decodes,"events":report.text_events
    });
    if prepared == Preparation::Message {
        row["preparation_us"] = json!(preparation_us as u64);
        row["native"] = json!(analysis.native);
    }
    (id, reading.microjoules().unwrap(), row)
}

#[test]
#[ignore = "requires a pinned local Metal GGUF"]
fn message_group() {
    let meter = Meter::open();
    let (model, _) = pinned_with_history(1, 6);
    let mut profile = LookupCalibration::for_turns(&model, CAP as u32).unwrap();
    for mode in [
        Preparation::Message,
        Preparation::Prefix,
        Preparation::Ordinary,
    ] {
        let rows = [0, 1, 2].map(|arm| sample(&model, &meter, arm, None, mode));
        let ids = rows.each_ref().map(|e| e.0);
        let result = profile.record_trials(ids, true, None);
        if mode == Preparation::Message {
            result.unwrap();
            let stops = [0, 1, 2].map(|arm| sample(&model, &meter, arm, Some((5, 0)), mode));
            let cancelled = stops.each_ref().map(|e| e.0);
            profile.record_cancellations(cancelled, true).unwrap();
        } else {
            assert!(result.is_err());
        }
    }
}

#[test]
#[ignore = "requires a pinned local Metal GGUF and a fresh GEN2_LOOKUP_OUTPUT"]
fn retained_delivery() {
    let seed = SEED;
    let mut file = File::create_new(env::var_os("GEN2_LOOKUP_OUTPUT").unwrap()).unwrap();
    let meter = Meter::open();
    let (model, capture) = pinned_with_history(1, 6);
    let metadata = json!({
        "model": capture.model, "sha256": capture.sha256, "native": capture.native,
        "device": capture.device, "cap": CAP, "seed": seed, "offset": 0, "retained": true,
        "width_decisions": true, "live_block_budget":true
    });
    writeln!(file, "{metadata}").unwrap();
    let trials = measure(&model, &meter, &mut file, Preparation::Ordinary);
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
        check_budget(&a, Some(limits.block));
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
        json!({"lookup_block_budget_us":plan.lookup_block_budget_us, "draft":draft,
               "completion_us":a.report.elapsed_us, "decodes":a.native[&NativePhase::Decode].calls,
               "case":case,"selection":choice,"fallback":stats.lookup_fallback,"reuse":a.report.kv_reuse,
               "batches":stats.batch_tokens(),"accepted":draft.accepted,"text":reply.text()})
    };
    ["matched", "prepared", "cold", "edited"].map(check)
}

#[test]
#[ignore = "requires a pinned local Metal GGUF and a fresh GEN2_LOOKUP_OUTPUT"]
fn prefix_delivery() {
    prefix_trials(Preparation::Prefix, false);
}

#[test]
#[ignore = "requires a pinned local Metal GGUF and a fresh GEN2_LOOKUP_OUTPUT"]
fn prefix_cancellation() {
    prefix_trials(Preparation::Prefix, true);
}

#[test]
#[ignore = "requires a pinned local Metal GGUF and a fresh GEN2_LOOKUP_OUTPUT"]
fn message_cancellation() {
    prefix_trials(Preparation::Message, true);
}

#[derive(Clone, Copy)]
struct Stop {
    after: usize,
    delay_us: u64,
    recover: bool,
}

fn check_recovery(model: &Model, chat: &mut Session) -> Value {
    let mut fresh = Session::from_messages(chat.messages().iter().cloned());
    let query = "Reply with just OK.";
    let after = crate::turn::plain(model, chat, query);
    let control = crate::turn::plain(model, &mut fresh, query);
    assert_eq!(after["reuse"], "Cold");
    assert_eq!(after, control);
    json!({"after":after, "control":control})
}

fn prefix_trials(preparation: Preparation, interrupt: bool) {
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    let mut file = File::create_new(env::var_os("GEN2_LOOKUP_OUTPUT").unwrap()).unwrap();
    let meter = Meter::open();
    let (model, capture) = pinned_with_history(1, 6);
    let metadata = json!({
        "model":capture.model, "sha256":capture.sha256, "native":capture.native,
        "device":capture.device, "cap":CAP, "seed":SEED, "offset":0, "prefixes":true,
        "timed_preview":true, "width_decisions":true, "live_block_budget":true, "interrupt":interrupt,
        "verify_commit":interrupt, "paired_completion":interrupt,
        "complete_message":preparation == Preparation::Message
    });
    writeln!(file, "{metadata}").unwrap();
    let ordinary = measure(&model, &meter, &mut file, Preparation::Ordinary);
    writeln!(file, "{}", json!({"prepared":true})).unwrap();
    let prepared = measure(&model, &meter, &mut file, preparation);
    for ms in [20, 100] {
        let budget = Duration::from_millis(ms);
        let first = Duration::from_millis(100);
        let limits = LookupLimits {
            first_visible: first,
            block: budget,
            gap: budget,
            cancellation: budget,
        };
        let reviews =
            [&ordinary, &prepared].map(|p| p.stream_review(first, budget, budget, budget));
        let (source, answer) = task("copy");
        let answer = answer.replace("market", "castle");
        let input = source.replace("market", "castle");
        let run = |case: &str, measured: bool, stop: Option<Stop>| {
            let mut chat = if case == "cold" {
                Session::new()
            } else {
                seeded(&model)
            };
            let start = Instant::now();
            let hint = match case {
                "withdrawn" | "prepared" => preparation.prepare(&model, &chat, &input),
                "partial" => Preparation::Prefix.prepare(
                    &model,
                    &chat,
                    input.split_once("castle").unwrap().0,
                ),
                _ => None,
            };
            let preparation_us = hint.as_ref().map(|_| start.elapsed().as_micros() as u64);
            let text = if case == "edited" {
                input.replace("Copy the passage", "Please copy the passage")
            } else {
                input.clone()
            };
            let turn = request(&model, &mut chat, text);
            let preview = Instant::now();
            let turn = if measured {
                turn.calibrated_prompt_lookup_with_preparation(&ordinary, &prepared, limits)
                    .unwrap()
            } else {
                turn
            };
            let plan = turn.explain_schedule();
            let preview_ns = preview.elapsed().as_nanos() as u64;
            if case == "withdrawn" {
                hint.as_ref().unwrap().revoke();
            }
            let window = meter.start();
            let mut stream = turn.stream().unwrap();
            let handle = stream.canceller();
            let mut seen = String::new();
            let signal = stop.map(|stop| {
                let mut events = 0;
                for item in stream.by_ref() {
                    if let Event::TextDelta(t) = item.unwrap()
                        && !t.is_empty()
                    {
                        seen.push_str(&t);
                        events += 1;
                        if events == stop.after {
                            break;
                        }
                    }
                }
                assert_eq!(events, stop.after);
                let boundary = Instant::now();
                std::thread::sleep(Duration::from_micros(stop.delay_us));
                let start = Instant::now();
                handle.cancel();
                (
                    start,
                    start.duration_since(boundary).as_micros(),
                    start.elapsed().as_micros(),
                )
            });
            let reply = stream.finish().unwrap();
            let terminal = Instant::now();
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
            let r = reply.execution_report().unwrap();
            let cancelled = r.outcome == Outcome::Cancelled;
            if cancelled {
                assert!(stop.is_some() && !seen.is_empty());
                assert!(reply.text().starts_with(&seen) && answer.starts_with(&reply.text()));
            } else {
                assert_eq!(r.outcome, Outcome::Length);
                assert_eq!(r.completion_tokens, Some(CAP as u32));
                assert_eq!(reply.text(), answer);
            }
            let a = model.runtime().explain_analyze(r.request_id).unwrap();
            assert_eq!(a.schedule, Some(plan));
            if measured {
                let description = a.to_string();
                for (selection, review) in [plan.lookup_selection, plan.lookup_prepared]
                    .into_iter()
                    .zip(reviews)
                {
                    let selection = selection.unwrap();
                    let decisions = review.comparisons.map(|c| c.decision);
                    assert_eq!(
                        [selection.two_proposals, selection.four_proposals],
                        decisions
                    );
                    assert!(description.contains(&format!(
                        "2 proposals {:?}   4 proposals {:?}",
                        decisions[0], decisions[1]
                    )));
                }
            }
            check_budget(&a, measured.then_some(limits.block));
            let p = a.prefill.unwrap_or_default();
            let draft = a.decode.unwrap().draft.unwrap_or_default();
            let width = match case {
                "prepared" if measured => reviews[1].preferred,
                "ordinary" | "withdrawn" if measured => reviews[0].preferred,
                _ => None,
            };
            assert_eq!(p.lookup_width, width, "{case} {a:?}");
            assert_eq!(draft.accepted > 0, width.is_some());
            if let Some(width) = width {
                assert!(
                    a.to_string()
                        .contains(&format!("Matched width {} proposals", width.proposals()))
                );
            }
            let managed = model.runtime().stats().estimated_resident_mb;
            assert!(managed <= 4096);
            let mut row = json!({"id":r.request_id,"case":case,"measured":measured,
                "preview_ns":preview_ns,"lookup_block_budget_us":plan.lookup_block_budget_us,
                "selection":[plan.lookup_selection, plan.lookup_prepared],
                "fallback":p.lookup_fallback, "width":p.lookup_width,"reuse":r.kv_reuse,
                "arm":width.map_or(0, |w| w.proposals()/2), "prompt":r.prompt_tokens,
                "batches":p.batch_tokens(),"tokens":r.completion_tokens,
                "first_us":r.first_visible_us,"completion_us":r.elapsed_us,
                "longest_gap_us":r.longest_text_gap_us,"managed_mb":managed,"reading":reading,
                "draft":draft, "text":reply.text(),"decodes":a.native[&NativePhase::Decode].calls,
                "events":r.text_events});
            if preparation == Preparation::Message {
                assert_eq!(
                    matches!(r.kv_reuse, Some(KvReuse::PreparedMessage(_))),
                    case == "prepared"
                );
                row["native"] = json!(a.native);
                row["preparation_us"] = json!(preparation_us);
            }
            if let (Some(stop), Some((start, pause, call))) = (stop, signal) {
                assert_eq!(model.runtime().stats().active_sessions, 0);
                if cancelled {
                    assert!(a.controller.cancel_to_release_us.is_some());
                }
                assert_eq!(chat.messages().len(), 4);
                assert_eq!(chat.messages()[2].text(), input);
                assert_eq!(chat.messages()[3].text(), reply.text());
                row["stop"] = json!({
                    "committed":chat.messages()[3].text(),
                    "after":stop.after,"delay_us":stop.delay_us,"pause_us":pause,"call_us":call,
                    "terminal_us":terminal.duration_since(start).as_micros(),
                    "release_us":a.controller.cancel_to_release_us,"cancelled":cancelled,"seen":seen,
                    "native_max_us":a.native.values().map(|n| n.max_us).max().unwrap(),
                    "decode_max_us":a.native[&NativePhase::Decode].max_us,
                });
                if stop.recover && cancelled {
                    row["recovery"] = check_recovery(&model, &mut chat);
                }
            }
            row
        };
        let probes = ["partial", "cold", "edited"].map(|case| run(case, true, None));
        let mut pairs = Vec::new();
        let mut completions = Vec::new();
        let mut rng = StdRng::seed_from_u64(80261);
        for i in 0..30 {
            let stop = interrupt.then(|| Stop {
                after: rng.random_range(4..=6),
                delay_us: rng.random_range(0..=2500),
                recover: i == 0,
            });
            for case in ["ordinary", "prepared", "withdrawn"] {
                if interrupt {
                    completions
                        .push([i % 2 == 1, i % 2 == 0].map(|measured| run(case, measured, None)));
                }
                for attempt in 0..4 {
                    let pair = [i % 2 == 0, i % 2 == 1].map(|measured| run(case, measured, stop));
                    let matched = !interrupt || pair.iter().all(|r| r["stop"]["cancelled"] == true);
                    pairs.push(pair);
                    if matched {
                        break;
                    }
                    assert!(attempt < 3, "too many completion races");
                }
            }
        }
        let record = json!({"ms":ms,"reviews":reviews,"probes":probes,"pairs":pairs,
                            "completions":completions});
        writeln!(file, "{record}").unwrap();
        println!("{ms} ms selected {:?}", reviews.map(|r| r.preferred));
    }
}

#[test]
#[ignore = "requires a pinned Metal GGUF"]
fn natural_stops_on_retained_turns_must_match_within_each_group() {
    let (model, _) = pinned_with_history(1, 8);
    let mut live = LookupCalibration::for_turn_replies(&model, REPLY_CAP as u32).unwrap();
    let mut fixed = LookupCalibration::for_turns(&model, REPLY_CAP as u32).unwrap();
    let mut independent = LookupCalibration::for_replies(&model, REPLY_CAP as u32).unwrap();
    let count = |profile: &LookupCalibration| profile.review(Duration::MAX, Duration::MAX).groups;
    for (index, cases) in [[0, 0, 0], [1, 1, 1], [1, 0, 1], [0, 0, 0]]
        .into_iter()
        .enumerate()
    {
        let ids = [0, 1, 2].map(|arm| {
            let case = CopyTask::passage(cases[arm], false);
            let mut chat = seeded(&model);
            let turn = request(&model, &mut chat, case.input).max_tokens(case.cap);
            let turn = if let Some(width) = WIDTHS[arm] {
                turn.prompt_lookup_trial(width)
            } else {
                turn
            };
            let reply = turn.run().unwrap();
            model.runtime().stats();
            let report = reply.execution_report().unwrap();
            assert_eq!(reply.text(), case.expected);
            assert_eq!(report.outcome, Outcome::Stop);
            assert_eq!(report.completion_tokens, Some(case.tokens as u32));
            assert!(matches!(report.kv_reuse,Some(KvReuse::WarmAppend(n)) if n>0));
            report.request_id
        });
        assert!(fixed.record_trials(ids, true, None).is_err());
        assert!(independent.record_trials(ids, true, None).is_err());
        if index == 2 {
            assert!(live.record_trials(ids, true, None).is_err());
            assert_eq!(count(&live), 0);
            assert!(live.record_trials(ids, true, None).is_err());
        } else {
            live.record_trials(ids, true, None).unwrap();
            assert_eq!(count(&live), [1, 2, 0, 1][index]);
        }
    }
}
