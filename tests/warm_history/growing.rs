use super::*;
use PromptStatus::*;

pub(super) fn story() -> (&'static str, String) {
    let early = "A research ship has been drifting in dense fog for three days. The crew are mapping an underwater mountain. At sunset they discover an abandoned lighthouse on a tiny island that does not appear on any of their charts. There is no wind, the radio is silent, and the sea is perfectly still.";
    let later = format!(
        "{early} Suddenly a blue light flashes twice from the tower. Write the next two sentences of this story from the perspective of"
    );
    (early, later)
}

#[test]
#[ignore = "requires a pinned local Metal GGUF"]
fn takeover() {
    let (model, _, _) = warm_model(1);
    let draft = " apple".repeat(12);
    let longer = " apple".repeat(24);
    let control = foreground(&model, &mut history(&model, 96).0, 0, "control");
    for action in [
        "edit", "expired", "late", "cancel", "submit", "drop", "chain", "clear", "revoke",
    ] {
        let mut chat = history(&model, 96).0;
        let before = serde_json::to_vec(&chat).unwrap();
        let parent = model.resident_prompt_hint().reasoning(ThinkingMode::Off);
        let ready = parent.prepare_user_prefix(&chat, &draft);
        assert_eq!(ready.status, Prepared);
        let base = parent.restored_tokens();
        let child = parent.extend();
        let mut pending = None;
        let mut third = None;
        let mut retained = ready.tokens;
        match action {
            "edit" => {
                let edit = format!("pear{longer}");
                assert_eq!(child.prepare_user_prefix(&chat, &edit).status, Ineligible);
            }
            "expired" => {
                assert_eq!(
                    child
                        .ready_by(Instant::now())
                        .prepare_user_prefix(&chat, &longer)
                        .status,
                    DeadlineExceeded
                );
            }
            "late" => {
                let input = " apple".repeat(3072);
                let child = child.ready_by(Instant::now() + Duration::from_millis(250));
                let result = child.prepare_user_prefix(&chat, &input);
                assert_eq!(result.status, DeadlineExceeded);
                assert_eq!(child.restored_tokens(), ready.tokens);
                let timing = child.timing();
                assert!(timing.cooperative_steps > 0 && timing.slot_released_us.is_some());
                assert!(child.measured_work_us().is_none());
                println!("late extension {timing:?}");
            }
            "cancel" | "drop" | "submit" => {
                let task = child.start_user_prefix(&chat, &" apple".repeat(1024));
                let start = Instant::now();
                while child.timing().cooperative_steps == 0 {
                    assert!(start.elapsed() < Duration::from_secs(15));
                    std::thread::yield_now();
                }
                assert!(child.timing().slot_released_us.is_none());
                match action {
                    "cancel" => {
                        child.revoke();
                        assert_eq!(task.wait().status, Revoked);
                    }
                    "drop" => drop(task),
                    _ => pending = Some(task),
                }
            }
            _ => {
                let prepared = child.prepare_user_prefix(&chat, &longer);
                assert_eq!(prepared.status, Prepared);
                assert_eq!(child.restored_tokens(), ready.tokens);
                assert_eq!(
                    parent.extend().prepare_user_prefix(&chat, &longer).status,
                    Revoked
                );
                drop(parent);
                if action == "chain" {
                    let next = child.extend();
                    let report = next.prepare_user_prefix(&chat, &" apple".repeat(30));
                    assert_eq!(report.status, Prepared);
                    assert_eq!(next.restored_tokens(), prepared.tokens);
                    retained = report.tokens;
                    third = Some(next);
                } else {
                    if action == "clear" {
                        model.runtime().clear_kv_cache().unwrap();
                    } else {
                        child.revoke();
                    }
                    retained = base;
                }
            }
        }
        assert_eq!(serde_json::to_vec(&chat).unwrap(), before);
        let result = foreground(&model, &mut chat, 0, action);
        if let Some(task) = pending {
            assert_eq!(task.wait().status, Busy);
        }
        assert_eq!(
            result.reuse,
            Some(KvReuse::WarmAppend(retained)),
            "{action}"
        );
        assert_eq!(result.text, control.text);
        drop(third);
    }
}

#[test]
#[ignore = "requires a pinned local Metal GGUF and a new GEN2_LATENCY_OUTPUT file"]
fn writing() {
    let (model, profile, _) = warm_model(1);
    let mut profile = profile.unwrap();
    let meta = profile.as_object_mut().unwrap();
    meta.remove("history");
    meta.remove("addition");
    let mut output = File::create_new(env::var_os("GEN2_LATENCY_OUTPUT").unwrap()).unwrap();
    let (early, later) = story();
    let roles = [
        "the captain",
        "a diver",
        "a journalist",
        "the cook",
        "the lighthouse keeper",
        "a gull",
        "a biologist",
        "the pilot",
        "a sailor",
        "the mechanic",
        "the medic",
        "a stowaway",
    ];
    let mut order = ["ordinary", "rebuild", "extend"];
    for (trial, role) in roles.into_iter().enumerate() {
        let mut samples = Vec::new();
        for case in order {
            let mut chat = history(&model, 32).0;
            let before = serde_json::to_vec(&chat).unwrap();
            let hint = || model.resident_prompt_hint().reasoning(ThinkingMode::Off);
            let mut prep = Value::Null;
            let mut live = None;
            if case != "ordinary" {
                let start = Instant::now();
                let parent = hint();
                let ready = parent.prepare_user_prefix(&chat, early);
                let first_us = start.elapsed().as_micros();
                assert_eq!(ready.status, Prepared);
                let base = parent.restored_tokens();
                let start = Instant::now();
                let next = if case == "extend" {
                    parent.extend()
                } else {
                    parent.revoke();
                    hint()
                }
                .ready_by(start + Duration::from_secs(10));
                let updated = next.prepare_user_prefix(&chat, &later);
                let update_us = start.elapsed().as_micros();
                assert_eq!(updated.status, Prepared);
                let plan = next.plan().unwrap();
                let restored = if case == "extend" { ready.tokens } else { base };
                assert_eq!(next.restored_tokens(), restored);
                assert_eq!(plan.parent_tokens, restored);
                assert_eq!(plan.rewind_tokens, Some(ready.tokens - restored));
                assert_eq!(plan.prefix_tokens, updated.tokens);
                assert_eq!(updated.bytes, 0);
                prep = json!({"base":base, "first":ready.tokens, "first_us":first_us,
                    "update_us":update_us,"plan":plan,"stats":next.prefill_stats()});
                live = Some(next);
            }
            assert_eq!(serde_json::to_vec(&chat).unwrap(), before);
            let input = format!("{later} {role}.");
            let mut result = measure_response(&model, &mut chat, trial, case, input, 16);
            if let Some(hint) = live {
                assert_eq!(
                    result.reuse,
                    Some(KvReuse::WarmAppend(hint.plan().unwrap().prefix_tokens))
                );
            }
            assert_eq!(model.runtime().kv_cache_stats().memory_bytes, 0);
            result.sample["preparation"] = prep;
            result.sample["profile"] = profile.clone();
            samples.push(result);
        }
        let reference = samples
            .iter()
            .find(|s| s.sample["case"] == "ordinary")
            .unwrap();
        for s in &samples {
            let mut record = s.sample.clone();
            record["matches_ordinary"] = json!(
                s.text == reference.text
                    && s.prompt == reference.prompt
                    && s.completion == reference.completion
                    && s.sample["report"]["outcome"] == reference.sample["report"]["outcome"]
            );
            writeln!(output, "{record}").unwrap();
        }
        order.rotate_left(1);
    }
}
