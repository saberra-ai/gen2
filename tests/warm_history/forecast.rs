use super::*;
use gen2::output::OutputMode;
use gen2::planning::{
    Calibration, CalibrationScope, Measurement, MemoryPeaks, NativePhase, PrefillPolicy,
    ReplyForecast, TrialOutcome,
};
use sha2::{Digest, Sha256};

const TRAIN: usize = 30;
const HOLDOUT: usize = 15;
const CAP: usize = 16;

fn forecast(f: ReplyForecast, expected: usize) -> [u64; 2] {
    assert_eq!((f.successes, f.failures, f.cancellations), (expected, 0, 0));
    [f.first_visible_p50, f.completion_p50].map(|d| d.as_micros() as u64)
}

#[test]
#[ignore = "requires a pinned Metal GGUF and fresh GEN2_LATENCY_OUTPUT"]
fn writing() {
    compare(Mode::Prefix);
}

#[test]
#[ignore = "requires a pinned Metal GGUF and fresh GEN2_LATENCY_OUTPUT"]
fn live_writing() {
    compare(Mode::LivePrefix);
}

#[test]
#[ignore = "requires a pinned Metal GGUF and fresh GEN2_LATENCY_OUTPUT"]
fn live_message() {
    compare(Mode::LiveMessage);
}

#[derive(PartialEq, Eq)]
enum Mode {
    Prefix,
    LivePrefix,
    LiveMessage,
}

fn measured_seed(model: &Model, policy: PrefillPolicy) -> (Session, Value) {
    let (session, reply) = seed_reply(model, 32, policy);
    let id = reply.execution_report().unwrap().request_id;
    let start = Instant::now();
    let stats = loop {
        if let Some(stats) = model.runtime().prefill_stats(id) {
            break stats;
        }
        assert!(start.elapsed() < Duration::from_secs(5));
        std::thread::yield_now();
    };
    let mut row = json!({"policy": policy, "batches": stats.batch_tokens(), "text": reply.text()});
    if policy == PrefillPolicy::Responsive {
        let analysis = model.runtime().explain_analyze(id).unwrap();
        let native = &analysis.native[&NativePhase::Prefill];
        assert_eq!(native.calls, stats.steps);
        assert_eq!(
            native.submitted_tokens,
            Some(reply.usage().prompt_tokens.into())
        );
        assert_eq!(stats.steps.min(8) as usize, stats.batch_tokens().len());
        row["steps"] = json!(stats.steps);
        row["submitted"] = json!(native.submitted_tokens);
        row["max_batch"] = json!(stats.max_adaptive_tokens);
    } else {
        assert_eq!(stats.steps as usize, stats.batch_tokens().len());
    }
    (session, row)
}

fn compare(mode: Mode) {
    let live = mode != Mode::Prefix;
    let complete = mode == Mode::LiveMessage;
    if cfg!(debug_assertions) {
        panic!("run this test with --release");
    }
    let mut output = File::create_new(env::var_os("GEN2_LATENCY_OUTPUT").unwrap()).unwrap();
    let (model, profile, _) = if complete {
        warm_model_with_policy(1, PrefillPolicy::Interruptible)
    } else {
        warm_model(1)
    };
    let mut profile = profile.unwrap();
    let meta = profile.as_object_mut().unwrap();
    meta.remove("history");
    meta.remove("addition");
    let runtime = model.runtime();
    let request = || {
        runtime
            .auto()
            .task(Task::Assistant)
            .context(4096)
            .expected_output_tokens(CAP as u32)
    };
    let scope = CalibrationScope {
        device: "M4 Pro Metal, retained writing v1",
        workload: if complete {
            "ship story, 32 seed FirstText, greedy, thinking off, cap 16, interruptible"
        } else {
            "ship story, 32 seed, greedy, thinking off, cap 16, responsive"
        },
    };
    let base = request()
        .calibration_key(scope, profile["model"].as_str().unwrap())
        .unwrap();
    assert!(base.warm);
    let (early, later) = growing::story();
    let mut table = Calibration::new(2);
    let mut foreign = Calibration::new(1);
    let mut pooled = Calibration::new(1);
    let mut holdout = Calibration::new(2);
    let mut inputs = [None; 2];
    let mut keys = [None; 2];
    for pair in 0..TRAIN + HOLDOUT {
        if pair == TRAIN {
            table = Calibration::import(&table.export().unwrap(), 2).unwrap();
        }
        let role = if pair < TRAIN {
            ["the captain", "a diver", "a journalist"][pair % 3]
        } else {
            [
                "the cook",
                "a biologist",
                "the pilot",
                "a sailor",
                "the medic",
            ][pair % 5]
        };
        let color = if complete && pair >= TRAIN {
            ["red", "green", "white"][(pair - TRAIN) / 5]
        } else {
            "blue"
        };
        let text = format!("{later} {role}.").replacen("blue", color, 1);
        let mut control = None;
        for prepared in [pair % 2 == 0, pair % 2 == 1] {
            let revoke = !prepared && pair >= TRAIN && (pair - TRAIN).is_multiple_of(3);
            let (mut chat, seed) = if complete {
                measured_seed(&model, PrefillPolicy::FirstText)
            } else {
                (history(&model, 32).0, Value::Null)
            };
            let hint = (prepared || revoke).then(|| {
                let parent = model.resident_prompt_hint().reasoning(ThinkingMode::Off);
                if complete {
                    assert_eq!(
                        parent.prepare_user_message(&chat, &text).status,
                        PromptStatus::Prepared
                    );
                    return parent;
                }
                let ready = parent.prepare_user_prefix(&chat, early);
                assert_eq!(ready.status, PromptStatus::Prepared);
                let child = parent.extend();
                let updated = child.prepare_user_prefix(&chat, &later);
                assert_eq!(updated.status, PromptStatus::Prepared);
                assert_eq!(child.restored_tokens(), ready.tokens);
                child
            });
            let mut trial = request().calibration_trial(scope).unwrap();
            assert_eq!(trial.key(), base);
            if pair == TRAIN {
                let observed = inputs[usize::from(prepared)].unwrap();
                let probe = |session: &mut Session, cap, mode, key| {
                    model
                        .turn(session)
                        .user(text.clone())
                        .greedy()
                        .reasoning(ThinkingMode::Off)
                        .max_tokens(cap)
                        .output_mode(mode)
                        .retained_forecast(&table, key, observed)
                };
                assert!(probe(&mut chat, CAP, OutputMode::Text, base).is_some());
                assert!(probe(&mut chat.fork(), CAP, OutputMode::Text, base).is_none());
                assert!(probe(&mut chat, CAP + 1, OutputMode::Text, base).is_none());
                for mode in [OutputMode::Speech, OutputMode::TextAndSpeech] {
                    assert!(probe(&mut chat, CAP, mode, base).is_none());
                }
                let mut cold = base;
                cold.warm = false;
                assert!(probe(&mut chat, CAP, OutputMode::Text, cold).is_none());
            }
            let turn = trial
                .retained_turn(&mut chat)
                .unwrap()
                .user(text.clone())
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(CAP);
            let measured = inputs[usize::from(hint.is_some())]
                .and_then(|input| turn.retained_forecast(&table, base, input));
            let mut preview_us = None;
            let preview = if complete && let Some(ready) = &hint {
                let start = Instant::now();
                let preview = turn.prepared_message_forecast(&table, base, ready);
                preview_us = Some(start.elapsed().as_micros());
                assert_eq!(preview, measured);
                preview
            } else {
                measured
            };
            let prediction = if pair < TRAIN {
                assert!(preview.is_none());
                None
            } else {
                let selected = forecast(preview.expect("expected a qualified live append"), TRAIN);
                let mixed = forecast(pooled.turn_forecast(base).unwrap(), 2 * TRAIN);
                Some(json!({"selected":selected,"pooled":mixed}))
            };
            if revoke {
                let withdrawn = hint.as_ref().unwrap();
                withdrawn.revoke();
                assert!(
                    turn.prepared_message_forecast(&table, base, withdrawn)
                        .is_none()
                );
            }
            let mut tracked = None;
            let response = if live {
                let started = Instant::now();
                let (stream, watch) = turn.stream_with_retained_forecast(&table, base).unwrap();
                let watch = watch.expect("eligible live text");
                let (response, observation) = std::thread::scope(|scope| {
                    let observer = scope.spawn(|| {
                        let boundary = loop {
                            if let Some(boundary) = watch.boundary() {
                                break boundary;
                            }
                            if started.elapsed() > Duration::from_secs(5) {
                                return None;
                            }
                            std::thread::sleep(Duration::from_micros(100));
                        };
                        let estimate = watch.get();
                        let read_us = started.elapsed().as_micros() as u64;
                        Some((boundary, estimate, read_us))
                    });
                    let response = stream.finish().unwrap();
                    (response, observer.join().unwrap())
                });
                let (boundary, estimate, read_us) = observation.expect("no retained boundary");
                assert_eq!(watch.get(), estimate);
                assert_eq!(estimate.is_some(), pair >= TRAIN);
                tracked = Some((boundary, estimate.map(|f| forecast(f, TRAIN)), read_us));
                response
            } else {
                turn.run().unwrap()
            };
            let report = response.execution_report().unwrap();
            assert_eq!(report.outcome, Outcome::Length);
            assert_eq!(report.completion_tokens, Some(CAP as u32));
            let text = response.text();
            assert!(!text.trim().is_empty());
            let digest = hex::encode(Sha256::digest(text.as_bytes()));
            let expected = control.get_or_insert_with(|| digest.clone());
            let start = Instant::now();
            let analysis = loop {
                let analysis = runtime.explain_analyze(report.request_id).unwrap();
                if analysis.controller.slot_released_us.is_some() {
                    break analysis;
                }
                assert!(start.elapsed() < Duration::from_secs(10));
                std::thread::yield_now();
            };
            let input = analysis
                .retained_input()
                .unwrap_or_else(|| panic!("missing input {analysis:?}"));
            let idx = usize::from(prepared);
            assert_eq!(inputs[idx].get_or_insert(input), &input);
            let destination = if pair < TRAIN {
                &mut table
            } else {
                &mut holdout
            };
            let outcome = trial
                .record(destination, true, None, MemoryPeaks::default())
                .unwrap();
            let TrialOutcome::Recorded(Measurement::Success(cost)) = outcome else {
                panic!("pair {pair} prepared {prepared} {outcome:?}");
            };
            let key = trial.recorded_key().unwrap();
            assert_ne!(key, base);
            assert_eq!(keys[idx].get_or_insert(key), &key);
            if pair < TRAIN {
                pooled.record(base, Measurement::Success(cost)).unwrap();
                if complete && prepared {
                    let mut other = key;
                    other.variant[0] ^= 1;
                    foreign.record(other, Measurement::Success(cost)).unwrap();
                }
            }
            let mut row = json!({"pair":pair,"role":role,"prepared":prepared,"revoked":revoke,"input":input,
                "profile":profile,"cost":cost,"prediction":prediction,"request_id":report.request_id,
                "submitted":analysis.native.get(&NativePhase::Prefill).and_then(|p| p.submitted_tokens),
                "reused":report.kv_reuse,"workload":hex::encode(key.workload),"digest":digest});
            if complete {
                row["color"] = json!(color);
                row["seed"] = seed;
                row["preview_us"] = json!(preview_us);
                row["foreground"] = json!(runtime.prefill_stats(report.request_id));
                row["worker"] = json!(hint.as_ref().and_then(|h| h.prefill_stats()));
                row["checks"] = json!(
                    analysis
                        .native
                        .get(&NativePhase::LogitsCheck)
                        .map_or(0, |c| c.calls)
                );
                row["prefill_calls"] = json!(
                    analysis
                        .native
                        .get(&NativePhase::Prefill)
                        .map_or(0, |p| p.calls)
                );
                row["prepared_us"] = json!(hint.as_ref().and_then(|h| h.timing().slot_released_us));
                if let Some(ready) = &hint {
                    let repeated = model
                        .turn(&mut chat)
                        .user(text.clone())
                        .greedy()
                        .reasoning(ThinkingMode::Off)
                        .max_tokens(CAP);
                    assert!(
                        repeated
                            .prepared_message_forecast(&table, base, ready)
                            .is_none()
                    );
                }
            }
            if let Some((boundary, estimate, read_us)) = tracked {
                assert_eq!(analysis.retained_boundary, Some(boundary));
                assert_eq!(boundary.input, input);
                assert!(boundary.observed_us < report.first_visible_us.unwrap());
                assert!(analysis.to_string().contains("Live prefix"));
                row["live"] = json!({"boundary":boundary,"prediction":estimate,"read_us":read_us});
            } else {
                assert!(analysis.retained_boundary.is_none());
            }
            writeln!(output, "{row}").unwrap();
            assert_eq!(expected, &digest, "pair {pair}, color {color}, role {role}");
        }
        assert_ne!(keys[0], keys[1]);
    }
    assert!(table.reply_forecast(base).is_none());
    if live {
        let mut chat = history(&model, 32).0;
        let hint = model.resident_prompt_hint().reasoning(ThinkingMode::Off);
        let prepared = if complete {
            hint.prepare_user_message(&chat, &format!("{later} the cook."))
        } else {
            hint.prepare_user_prefix(&chat, &later)
        };
        assert_eq!(prepared.status, PromptStatus::Prepared);
        if complete {
            let original = format!("{later} the cook.");
            let mut other_key = keys[1].unwrap();
            other_key.variant[0] ^= 1;
            assert_eq!(foreign.turn_forecast(other_key).unwrap().successes, TRAIN);
            let mut other_base = base;
            other_base.variant[0] ^= 1;
            let trial = model
                .turn(&mut chat)
                .user(original.clone())
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(CAP);
            assert_eq!(
                trial
                    .prepared_message_forecast(&table, base, &hint)
                    .unwrap()
                    .successes,
                TRAIN
            );
            assert!(
                trial
                    .prepared_message_forecast(&foreign, other_base, &hint)
                    .is_none()
            );
            assert!(
                trial
                    .retained_forecast(&foreign, other_base, inputs[1].unwrap())
                    .is_none()
            );
            assert!(
                trial
                    .user("extra")
                    .prepared_message_forecast(&table, base, &hint)
                    .is_none()
            );
            let mut named = gen2::Message::user(original.clone());
            named.name = Some("alternate".into());
            assert!(
                model
                    .turn(&mut chat)
                    .message(named)
                    .greedy()
                    .reasoning(ThinkingMode::Off)
                    .max_tokens(CAP)
                    .prepared_message_forecast(&table, base, &hint)
                    .is_none()
            );
            let changed = original.replacen("blue", "pink", 1);
            assert_eq!(original.len(), changed.len());
            assert_ne!(original, changed);
            assert!(
                model
                    .turn(&mut chat)
                    .user(changed)
                    .greedy()
                    .reasoning(ThinkingMode::Off)
                    .max_tokens(CAP)
                    .prepared_message_forecast(&table, base, &hint)
                    .is_none()
            );
        }
        let edited = later.replacen("a blue light", "a red light", 1);
        assert_ne!(edited, later);
        let turn = model
            .turn(&mut chat)
            .user(format!("{edited} the cook."))
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(CAP);
        assert!(
            turn.prepared_message_forecast(&table, base, &hint)
                .is_none()
        );
        for known in inputs.into_iter().flatten() {
            assert!(turn.retained_forecast(&table, base, known).is_some());
        }
        let (stream, watch) = turn.stream_with_retained_forecast(&table, base).unwrap();
        let reply = stream.finish().unwrap();
        assert!(!reply.text().is_empty());
        let handle = watch.unwrap();
        let input = handle.boundary().unwrap().input;
        let kept = input.retained_tokens as usize;
        assert_eq!(input.prompt_tokens, inputs[0].unwrap().prompt_tokens);
        assert!(hint.restored_tokens() < kept && kept < prepared.tokens);
        assert_eq!(
            reply.execution_report().unwrap().kv_reuse,
            Some(KvReuse::WarmAppend(kept))
        );
        assert!(handle.get().is_none());
        println!("edited input {input:?} with no qualified profile");

        let mut chat = history(&model, 32).0;
        let turn = model
            .turn(&mut chat)
            .user(format!("{later} the cook."))
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(CAP);
        turn.canceller().cancel();
        let (stream, watch) = turn.stream_with_retained_forecast(&table, base).unwrap();
        let reply = stream.finish().unwrap();
        assert_eq!(
            reply.execution_report().unwrap().outcome,
            Outcome::Cancelled
        );
        let watch = watch.unwrap();
        assert!(watch.boundary().is_none());
        assert!(watch.get().is_none());
    }
}

#[test]
#[ignore = "requires a pinned Metal GGUF and fresh GEN2_LATENCY_OUTPUT"]
fn batch_parity() {
    use gen2::planning::{HostSignals, PrefillPolicy::*};
    let mut output = File::create_new(env::var_os("GEN2_LATENCY_OUTPUT").unwrap()).unwrap();
    let (model, profile, _) = warm_model(1);
    let mut profile = profile.unwrap();
    let meta = profile.as_object_mut().unwrap();
    meta.remove("history");
    meta.remove("addition");
    let runtime = model.runtime();
    let (_, later) = growing::story();
    let text = format!("{} a sailor.", later.replacen("blue", "green", 1));
    for seed in [Responsive, FirstText] {
        for trial in 0..3 {
            for case in ["warm", "message", "capped", "interruptible", "first"] {
                let (mut chat, seed_run) = measured_seed(&model, seed);
                let hint = model.resident_prompt_hint().reasoning(ThinkingMode::Off);
                if case == "message" {
                    assert_eq!(
                        hint.prepare_user_message(&chat, &text).status,
                        PromptStatus::Prepared
                    );
                }
                if case == "capped" {
                    let mut signals = HostSignals::at(Instant::now());
                    signals.power_saving = Some(true);
                    assert!(runtime.update_host_signals(signals));
                }
                let policy = match case {
                    "first" => FirstText,
                    "interruptible" => Interruptible,
                    _ => Responsive,
                };
                let reply = model
                    .turn(&mut chat)
                    .user(text.clone())
                    .greedy()
                    .reasoning(ThinkingMode::Off)
                    .max_tokens(CAP)
                    .prefill_policy(policy)
                    .run()
                    .unwrap();
                let report = reply.execution_report().unwrap();
                let analysed = runtime.explain_analyze(report.request_id).unwrap();
                let stats = if case == "message" {
                    hint.prefill_stats()
                } else {
                    runtime.prefill_stats(report.request_id)
                }
                .unwrap();
                let row = json!({
                    "profile":profile,"case":case, "trial":trial,"seed":seed_run, "text":reply.text(),
                    "hash":hex::encode(Sha256::digest(reply.text().as_bytes())), "reuse":report.kv_reuse,
                    "input":report.prompt_tokens,"output":report.completion_tokens, "prefill":stats,
                    "native":analysed.native
                });
                writeln!(output, "{row}").unwrap();
                if case == "capped" {
                    assert!(runtime.update_host_signals(HostSignals::at(Instant::now())));
                }
            }
        }
    }
}
