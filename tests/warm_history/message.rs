use super::*;
use gen2::planning::{Calibration, CalibrationScope, PrefillPolicy::*};

fn setup() -> (File, usize, Model, Value) {
    let output = File::create_new(env::var_os("GEN2_LATENCY_OUTPUT").unwrap()).unwrap();
    let trials: usize = env::var("PIO_SCHEDULER_TRIALS").map_or(30, |n| n.parse().unwrap());
    assert!((1..=1000).contains(&trials));
    let (model, profile, _) = warm_model(1);
    let mut profile = profile.unwrap();
    let meta = profile.as_object_mut().unwrap();
    meta.remove("history");
    meta.remove("addition");
    (output, trials, model, profile)
}

fn await_release(handle: &gen2::event::Canceller, start: Instant) {
    while handle
        .controller_timing()
        .unwrap()
        .slot_released_us
        .is_none()
    {
        assert!(start.elapsed() < Duration::from_secs(10));
        std::thread::yield_now();
    }
}

#[test]
#[ignore = "requires a pinned Metal GGUF and fresh GEN2_LATENCY_OUTPUT"]
fn writing() {
    let (mut output, trials, model, profile) = setup();
    let table = Calibration::new(1);
    let base = model
        .runtime()
        .auto()
        .task(Task::Assistant)
        .context(4096)
        .expected_output_tokens(16)
        .calibration_key(
            CalibrationScope {
                device: "M4 Pro Metal",
                workload: "prepared ship story",
            },
            profile["model"].as_str().unwrap(),
        )
        .unwrap();
    let (_, later) = growing::story();
    let roles = [
        "the captain",
        "a diver",
        "a journalist",
        "the cook",
        "a biologist",
        "the pilot",
    ];
    for trial in 0..=trials {
        let role = roles[trial % roles.len()];
        let input = format!("{later} {role}.");
        let mut cases = ["warm", "prefix", "message"];
        cases.rotate_left((trial / 2) % 3);
        if trial % 2 == 1 {
            cases.reverse();
        }
        for case in cases {
            let (mut chat, seed) = seed_history(&model, 32, FirstText);
            let before = serde_json::to_vec(&chat).unwrap();
            let hint = model.resident_prompt_hint().reasoning(ThinkingMode::Off);
            let work = Instant::now();
            let prepared = match case {
                "prefix" => Some(hint.prepare_user_prefix(&chat, &input)),
                "message" => Some(hint.prepare_user_message(&chat, &input)),
                _ => None,
            };
            let worker = prepared.map(|p| {
                let elapsed = work.elapsed().as_micros();
                assert_eq!(p.status, PromptStatus::Prepared);
                assert_eq!(before, serde_json::to_vec(&chat).unwrap());
                json!({
                    "elapsed_us": elapsed, "timing": hint.timing(),
                    "tokens": p.tokens, "restored": hint.restored_tokens()
                })
            });
            let start = Instant::now();
            let (mut stream, watch) = model
                .turn(&mut chat)
                .user(input.clone())
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(16)
                .prefill_policy(Interruptible)
                .stream_with_retained_forecast(&table, base)
                .unwrap();
            let handle = stream.canceller();
            assert!(stream.any(|e| matches!(e.unwrap(), Event::TextDelta(t) if !t.is_empty())));
            let visible = start.elapsed().as_micros();
            let response = stream.finish().unwrap();
            let complete = start.elapsed().as_micros();
            await_release(&handle, start);
            let report = response.execution_report().unwrap();
            let a = model.runtime().explain_analyze(report.request_id).unwrap();
            let boundary = watch.unwrap().boundary().unwrap();
            let observed = boundary.input;
            assert_eq!(observed.prefill_policy, Interruptible);
            assert_eq!(observed.prompt_tokens, response.usage().prompt_tokens);
            assert_eq!(
                a.retained_input(),
                Some(observed),
                "{report:?} {:?}",
                a.native
            );
            let n = observed.retained_tokens as usize;
            if let Some(worker) = &worker {
                assert_eq!(worker["tokens"], n);
            }
            assert_eq!(
                report.kv_reuse,
                Some(if case == "message" {
                    KvReuse::PreparedMessage(n)
                } else {
                    KvReuse::WarmAppend(n)
                })
            );
            assert!(matches!(report.outcome, Outcome::Length | Outcome::Stop));
            let row = json!({"trial": trial, "case": case, "role": role, "profile": profile, "seed_tokens": seed,
                "worker": worker, "caller_visible_us": visible, "caller_complete_us": complete,
                "boundary": boundary, "reuse": report.kv_reuse, "native": a.native, "controller": a.controller,
                "decode": a.decode, "outcome": report.outcome, "tokens": response.usage().completion_tokens, "text": response.text()});
            writeln!(output, "{row}").unwrap();
        }
    }
}

#[test]
#[ignore = "requires a pinned local Metal GGUF"]
fn lifecycle() {
    use gen2::planning::{HostSignals, PromptStatus::*};
    let (model, _, repeats) = warm_model(1);
    let fresh = || seed_history(&model, 96, FirstText).0;
    let hint = || model.resident_prompt_hint().reasoning(ThinkingMode::Off);
    let input = " apple".repeat(ADDITION);
    let control = foreground(&model, &mut fresh(), 0, "warm");
    let edited = "Say pear and nothing else.";
    let changed = measure_response(&model, &mut fresh(), 0, "control", edited.to_owned(), 4);
    assert_ne!(changed.text, control.text);
    let mut deep = seed_history(&model, repeats, FirstText).0;
    let prepared = hint();
    let ready = prepared.prepare_user_message(&deep, &input);
    assert_eq!(ready.status, Prepared);
    let result = foreground(&model, &mut deep, 0, "deep");
    assert_eq!(result.reuse, Some(KvReuse::PreparedMessage(2090)));
    assert_eq!(result.prompt, 2090);
    assert_eq!(result.text.trim().to_lowercase(), "apple");
    drop(deep);
    for case in [
        "exact", "finalize", "longer", "edit", "revoke", "clear", "expired", "cancel", "pressure",
    ] {
        let mut chat = fresh();
        let before = serde_json::to_vec(&chat).unwrap();
        let base = hint();
        assert_eq!(base.explain_user_message(&chat, " "), Ineligible);
        assert_eq!(base.explain_user_message(&chat.fork(), &input), Ineligible);
        assert_eq!(
            model
                .prompt_hint()
                .reasoning(ThinkingMode::Off)
                .explain_user_message(&chat, &input),
            Ineligible
        );
        assert_eq!(base.explain_user_message(&chat, &input), Eligible);
        let work = if matches!(case, "finalize" | "longer" | "expired" | "cancel") {
            let draft = if case == "longer" {
                &input[..60]
            } else {
                &input
            };
            let prefix = base.prepare_user_prefix(&chat, draft);
            assert_eq!(prefix.status, Prepared);
            let child = base.extend();
            assert_eq!(child.explain_user_message(&chat, "short"), Ineligible);
            if case == "expired" {
                let timed = child.ready_by(Instant::now());
                assert_eq!(
                    timed.prepare_user_message(&chat, &input).status,
                    DeadlineExceeded
                );
                timed
            } else if case == "cancel" {
                let pending = child.start_user_message(&chat, &" apple".repeat(1024));
                let limit = Instant::now() + Duration::from_secs(10);
                while child.timing().cooperative_steps == 0 {
                    assert!(Instant::now() < limit);
                    std::thread::yield_now();
                }
                child.revoke();
                assert_eq!(pending.wait().status, Revoked);
                child
            } else {
                assert_eq!(child.prepare_user_message(&chat, &input).status, Prepared);
                assert_eq!(child.restored_tokens(), prefix.tokens);
                child
            }
        } else {
            let work = hint();
            assert_eq!(
                work.start_user_message(&chat, &input).wait().status,
                Prepared
            );
            assert_eq!(
                work.extend()
                    .explain_user_message(&chat, &format!("{input} x")),
                Ineligible
            );
            match case {
                "revoke" => work.revoke(),
                "clear" => model.runtime().clear_kv_cache().unwrap(),
                "pressure" => {
                    let mut power = HostSignals::at(Instant::now());
                    power.power_saving = Some(true);
                    assert!(model.runtime().update_host_signals(power));
                }
                _ => (),
            }
            work
        };
        assert_eq!(before, serde_json::to_vec(&chat).unwrap());
        let (result, expected) = if case == "edit" {
            (
                measure_response(&model, &mut chat, 0, case, edited.to_owned(), 4),
                &changed,
            )
        } else {
            (foreground(&model, &mut chat, 0, case), &control)
        };
        assert_eq!(result.text, expected.text, "{case}");
        assert_eq!(result.prompt, expected.prompt);
        match case {
            "exact" | "finalize" | "longer" => {
                assert_eq!(
                    result.reuse,
                    Some(KvReuse::PreparedMessage(result.prompt as usize))
                );
                let mut shadow = Session::from_messages(chat.messages().iter().cloned());
                let next =
                    |s: &mut Session| measure_response(&model, s, 0, case, edited.to_owned(), 4);
                let continued = next(&mut chat);
                assert!(matches!(continued.reuse, Some(KvReuse::WarmAppend(_))));
                let rebuilt = next(&mut shadow);
                assert_eq!(
                    (continued.text, continued.prompt),
                    (rebuilt.text, rebuilt.prompt)
                );
            }
            "cancel" | "expired" => assert!(
                matches!(result.reuse, Some(KvReuse::WarmAppend(n)) if n > base.restored_tokens() && n < result.prompt as usize)
            ),
            "edit" => assert!(
                matches!(result.reuse, Some(KvReuse::WarmAppend(n)) if n < result.prompt as usize)
            ),
            _ => assert_eq!(
                result.reuse,
                Some(KvReuse::WarmAppend(work.restored_tokens())),
                "{case}"
            ),
        }
    }
}

#[test]
#[ignore = "requires a pinned Metal GGUF and fresh GEN2_LATENCY_OUTPUT"]
fn stop_after_text() {
    let (mut output, trials, model, profile) = setup();
    let (_, later) = growing::story();
    let input = format!("{later} the captain.");
    for trial in 0..=trials {
        let (mut chat, _) = seed_history(&model, 32, FirstText);
        let work = model.resident_prompt_hint().reasoning(ThinkingMode::Off);
        let ready = work.prepare_user_message(&chat, &input);
        assert_eq!(ready.status, PromptStatus::Prepared);
        let mut stream = model
            .turn(&mut chat)
            .user(input.clone())
            .greedy()
            .max_tokens(16)
            .reasoning(ThinkingMode::Off)
            .prefill_policy(Interruptible)
            .stream()
            .unwrap();
        let handle = stream.canceller();
        assert!(stream.any(|e| matches!(e.unwrap(), Event::TextDelta(t) if !t.is_empty())));
        let start = Instant::now();
        handle.cancel();
        let response = stream.finish().unwrap();
        let terminal = start.elapsed().as_micros();
        await_release(&handle, start);
        let report = response.execution_report().unwrap();
        let a = model.runtime().explain_analyze(report.request_id).unwrap();
        assert_eq!(report.outcome, Outcome::Cancelled);
        assert_eq!(chat.latest_text(), Some(response.text()));
        assert!(!response.text().is_empty());
        assert_eq!(a.native[&gen2::planning::NativePhase::LogitsCheck].calls, 1);
        assert!(!a.native.contains_key(&gen2::planning::NativePhase::Prefill));
        assert!(a.controller.cancel_to_release_us.is_some());
        let recovery = trial
            .is_multiple_of(10)
            .then(|| stops::recovery(&model, &mut chat));
        let row = json!({"trial": trial, "profile": profile, "outcome": report.outcome,
            "text": response.text(), "native": a.native, "controller": a.controller, "terminal_us": terminal,
            "recovery": recovery});
        writeln!(output, "{row}").unwrap();
    }
}

#[test]
#[ignore = "requires a pinned local Metal GGUF"]
fn forecasts_require_a_verified_match() {
    use gen2::planning::{Measurement, MemoryPeaks, TrialOutcome};
    let (model, profile, _) = warm_model(1);
    let profile = profile.unwrap();
    let runtime = model.runtime();
    let request = || {
        runtime
            .auto()
            .task(Task::Assistant)
            .context(4096)
            .expected_output_tokens(16)
    };
    let scope = CalibrationScope {
        device: "M4 Pro Metal",
        workload: "complete message, ship story",
    };
    let base = request()
        .calibration_key(scope, profile["model"].as_str().unwrap())
        .unwrap();
    let mut table = Calibration::new(1);
    let (_, later) = growing::story();
    let input = format!("{later} the captain.");
    for i in 0..32 {
        if i == 30 {
            table = Calibration::import(&table.export().unwrap(), 1).unwrap();
        }
        let (mut chat, _) = seed_history(&model, 32, FirstText);
        let hint = model.resident_prompt_hint().reasoning(ThinkingMode::Off);
        let ready = hint.prepare_user_message(&chat, &input);
        assert_eq!(ready.status, PromptStatus::Prepared);
        let mut trial = request().calibration_trial(scope).unwrap();
        assert_eq!(base, trial.key());
        let turn = trial
            .retained_turn(&mut chat)
            .unwrap()
            .user(input.clone())
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(16)
            .prefill_policy(Interruptible);
        if i == 31 {
            hint.revoke();
        }
        let (stream, watch) = turn.stream_with_retained_forecast(&table, base).unwrap();
        let handle = stream.canceller();
        let reply = stream.finish().unwrap();
        let end = Instant::now();
        await_release(&handle, end);
        let watch = watch.unwrap();
        let observed = watch.boundary().unwrap().input;
        assert_eq!(observed.prompt_tokens as usize, ready.tokens);
        assert_eq!(observed.retained_tokens == observed.prompt_tokens, i != 31);
        assert!(!reply.text().is_empty());
        if i < 30 {
            let recorded = trial
                .record(&mut table, true, None, MemoryPeaks::default())
                .unwrap();
            assert!(
                matches!(recorded, TrialOutcome::Recorded(Measurement::Success(_))),
                "{recorded:?}"
            );
        } else {
            assert_eq!(watch.get().map(|p| p.successes), (i == 30).then_some(30));
            assert!(table.reply_forecast(base).is_none());
        }
    }
}

#[test]
#[ignore = "requires a pinned Metal GGUF and fresh GEN2_LATENCY_OUTPUT"]
fn prepared_writing_during_background_prefill() {
    let mut file = File::create_new(env::var_os("GEN2_LATENCY_OUTPUT").unwrap()).unwrap();
    let (model, profile, _) = warm_model(2);
    let mut profile = profile.unwrap();
    profile.as_object_mut().unwrap().remove("history");
    profile.as_object_mut().unwrap().remove("addition");
    let (_, story) = growing::story();
    let rt = model.runtime();
    let lead = Duration::from_millis(16);
    let hold = Duration::from_millis(500);
    let repeated = match env::var("GEN2_WRITING_PERIODIC").as_deref() {
        Err(env::VarError::NotPresent) | Ok("0") => false,
        Ok("1") => true,
        _ => panic!("expected 0 or 1"),
    };
    let wait_until = |tick: Instant| {
        while let Some(left) = tick.checked_duration_since(Instant::now()) {
            std::thread::sleep(left.min(Duration::from_micros(400)));
        }
    };
    for trial in 0..=20 {
        let periods = if repeated { 12 + trial / 2 % 4 } else { 0 };
        let role = ["the captain", "a diver", "the cook", "the pilot"][trial % 4];
        let input = format!("{story} {role}.");
        let mut runs = Vec::new();
        let mut answers = Vec::new();
        for advance in [trial % 2 == 1, trial % 2 == 0] {
            let (mut chat, _) = seed_history(&model, 32, FirstText);
            let hint = model.resident_prompt_hint().reasoning(ThinkingMode::Off);
            let work = Instant::now();
            let ready = hint.prepare_user_message(&chat, &input);
            let worker_us = work.elapsed().as_micros();
            assert_eq!(ready.status, PromptStatus::Prepared);

            let mut peer = Session::new();
            let job = model
                .turn(&mut peer)
                .priority(Priority::Background)
                .user(" apple".repeat(2048))
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(8);
            let id = job.request_id().unwrap();
            let stop = job.canceller();
            let background = job.stream().unwrap();
            let waiting = Instant::now();
            let timing = || stop.controller_timing().unwrap();
            while timing().cooperative_steps < 2 {
                assert!(waiting.elapsed() < Duration::from_secs(10));
                std::thread::sleep(Duration::from_micros(200));
            }
            let mut tick = Instant::now() + lead;
            let mut retries = 0;
            let mut notice = Vec::new();
            for _ in 0..periods {
                while !rt.defer_background_between(tick, tick + lead / 2) {
                    assert!(Instant::now() < tick);
                    retries += 1;
                    std::thread::yield_now();
                }
                notice.push(tick.saturating_duration_since(Instant::now()).as_micros());
                wait_until(tick);
                tick += lead;
            }
            let end = tick + hold;
            if advance {
                assert!(rt.defer_background_between(tick, end));
                notice.push(tick.saturating_duration_since(Instant::now()).as_micros());
            }
            wait_until(tick);
            if !advance {
                assert!(rt.defer_background_until(end));
            }
            let lag_us = tick.elapsed().as_micros();
            let start = Instant::now();
            let mut stream = model
                .turn(&mut chat)
                .user(&input)
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(16)
                .stream()
                .unwrap();
            let handle = stream.canceller();
            assert!(stream.any(|e| matches!(e.unwrap(), Event::TextDelta(t) if !t.is_empty())));
            let visible_us = start.elapsed().as_micros();
            let reply = stream.finish().unwrap();
            let complete_us = start.elapsed().as_micros();
            stop.cancel();
            let cancelled = background.finish().unwrap();
            await_release(&handle, start);
            await_release(&stop, start);
            assert_eq!(
                cancelled.execution_report().unwrap().outcome,
                Outcome::Cancelled
            );
            let report = reply.execution_report().unwrap();
            assert!(
                rt.schedule_plan(report.request_id)
                    .unwrap()
                    .background_deferred
            );
            assert!(matches!(report.kv_reuse, Some(KvReuse::PreparedMessage(n)) if n > 0));
            let stats = rt.prefill_stats(id).unwrap();
            let mut run = json!({
                "advance":advance, "lag_us":lag_us,"worker_us":worker_us,
                "visible_us":visible_us, "complete_us":complete_us,
                "tokens": report.completion_tokens, "outcome":report.outcome,
                "reuse":report.kv_reuse, "steps":stats.steps,"limited":stats.limited_steps,
                "overlap_us":stats.deferral_overlap_us,"wait_us":rt.yield_stats(id).unwrap().host_us
            });
            if repeated {
                run["prior_periods"] = json!(periods);
                run["notice_us"] = json!(notice);
                run["retries"] = json!(retries);
                run["spaced"] = json!(stats.spaced_steps);
            }
            runs.push(run);
            answers.push(reply.text());
            std::thread::sleep(end.saturating_duration_since(Instant::now()));
        }
        let matched = answers[0] == answers[1];
        let record = json!({"trial":trial,"writing_peer":profile,"matched":matched,
            "lead_us":lead.as_micros(),"hold_us":hold.as_micros(),"runs":runs});
        writeln!(file, "{record}").unwrap();
        assert!(matched);
    }
}

#[test]
#[ignore = "requires a pinned Metal GGUF and fresh GEN2_LATENCY_OUTPUT"]
fn short_writing() {
    use sha2::{Digest, Sha256};

    let (mut output, trials, model, profile) = setup();
    let topics = ["rain", "snow", "music", "fire", "light", "birds"];
    for trial in 0..=trials {
        let mut session = Session::new();
        let opening = model
            .turn(&mut session)
            .user("You are a novelist. Say ready.")
            .reasoning(ThinkingMode::Off)
            .max_tokens(1)
            .greedy()
            .run()
            .unwrap();
        assert!(!opening.text().is_empty());
        let topic = topics[trial % topics.len()];
        let input = format!(
            "Write a story about {topic} in a small town by the sea. Start with a vivid description of the harbor at sunrise."
        );
        let reply = measure_response(&model, &mut session, trial, "story", input, 16);
        let Some(KvReuse::WarmAppend(retained)) = reply.reuse else {
            panic!("expected a retained conversation");
        };
        let added = reply.prompt as usize - retained;
        assert!((33..=48).contains(&added), "new tokens {added}");
        let row = json!({
            "profile":profile, "trial":trial, "topic":topic,
            "short_prefill":option_env!("GEN2_SHORT_PREFILL_KERNEL") == Some("1"),
            "retained":retained, "added":added, "tokens":reply.completion,
            "first_us":reply.visible, "complete_us":reply.sample["caller_complete_us"],
            "release_us":reply.sample["caller_release_us"], "prefill":reply.sample["prefill"],
            "sha256":hex::encode(Sha256::digest(reply.text.as_bytes())),
        });
        writeln!(output, "{row}").unwrap();
    }
}
