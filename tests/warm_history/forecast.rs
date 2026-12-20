use super::*;
use gen2::output::OutputMode;
use gen2::planning::{
    Calibration, CalibrationScope, Measurement, MemoryPeaks, NativePhase, ReplyForecast,
    TrialOutcome,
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
    compare(false);
}

#[test]
#[ignore = "requires a pinned Metal GGUF and fresh GEN2_LATENCY_OUTPUT"]
fn live_writing() {
    compare(true);
}

fn compare(live: bool) {
    if cfg!(debug_assertions) {
        panic!("run this test with --release");
    }
    let mut output = File::create_new(env::var_os("GEN2_LATENCY_OUTPUT").unwrap()).unwrap();
    let (model, profile, _) = warm_model(1);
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
        workload: "ship story, 32 seed, greedy, thinking off, cap 16, responsive",
    };
    let base = request()
        .calibration_key(scope, profile["model"].as_str().unwrap())
        .unwrap();
    assert!(base.warm);
    let (early, later) = growing::story();
    let mut table = Calibration::new(2);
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
        let mut control = None;
        for prepared in [pair % 2 == 0, pair % 2 == 1] {
            let revoke = !prepared && pair >= TRAIN && (pair - TRAIN).is_multiple_of(3);
            let mut chat = history(&model, 32).0;
            let hint = (prepared || revoke).then(|| {
                let parent = model.resident_prompt_hint().reasoning(ThinkingMode::Off);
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
                        .user(format!("{later} {role}."))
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
                .user(format!("{later} {role}."))
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(CAP);
            let preview = inputs[usize::from(hint.is_some())]
                .and_then(|input| turn.retained_forecast(&table, base, input));
            let prediction = if pair < TRAIN {
                assert!(preview.is_none());
                None
            } else {
                let selected = forecast(preview.expect("expected a qualified live append"), TRAIN);
                let mixed = forecast(pooled.turn_forecast(base).unwrap(), 2 * TRAIN);
                Some(json!({"selected":selected,"pooled":mixed}))
            };
            if revoke {
                hint.as_ref().unwrap().revoke();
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
            assert_eq!(control.get_or_insert_with(|| digest.clone()), &digest);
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
            }
            let mut row = json!({"pair":pair,"role":role,"prepared":prepared,"revoked":revoke,"input":input,
                "profile":profile,"cost":cost,"prediction":prediction,"request_id":report.request_id,
                "submitted":analysis.native[&NativePhase::Prefill].submitted_tokens,
                "reused":report.kv_reuse,"workload":hex::encode(key.workload),"digest":digest});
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
        }
        assert_ne!(keys[0], keys[1]);
    }
    assert!(table.reply_forecast(base).is_none());
    if live {
        let mut chat = history(&model, 32).0;
        let hint = model.resident_prompt_hint().reasoning(ThinkingMode::Off);
        let prepared = hint.prepare_user_prefix(&chat, &later);
        assert_eq!(prepared.status, PromptStatus::Prepared);
        let edited = later.replacen("a blue light", "a red light", 1);
        assert_ne!(edited, later);
        let turn = model
            .turn(&mut chat)
            .user(format!("{edited} the cook."))
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(CAP);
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
