use super::*;
use gen2::planning::PrefillPolicy;

#[test]
#[ignore = "requires a pinned Metal GGUF and a new GEN2_LATENCY_OUTPUT file"]
fn unknown_input() {
    let mut file = File::create_new(env::var_os("GEN2_LATENCY_OUTPUT").unwrap()).unwrap();
    let trials: usize = env::var("PIO_SCHEDULER_TRIALS").map_or(20, |s| s.parse().unwrap());
    let (model, profile, repeats) = warm_model(1);
    let mut cases = ["ordinary", "opening"];
    for trial in 0..=trials {
        let mut reference = None;
        for case in cases {
            let (mut chat, tokens) = seed_history(&model, repeats, PrefillPolicy::FirstText);
            assert_eq!(tokens, HISTORY);
            let before = serde_json::to_vec(&chat).unwrap();
            let mut worker = Value::Null;
            let hint = (case == "opening").then(|| {
                let start = Instant::now();
                let hint = model.resident_prompt_hint().reasoning(ThinkingMode::Off);
                let report = hint.start_user_opening(&chat).wait();
                worker = json!({
                    "elapsed_us": start.elapsed().as_micros(),
                    "restored": hint.restored_tokens(), "report": report,
                    "timing": hint.timing(), "prefill": hint.prefill_stats(),
                });
                assert_eq!(report.status, PromptStatus::Prepared);
                assert_eq!(report.bytes, 0);
                assert!(report.tokens > hint.restored_tokens());
                hint
            });
            assert_eq!(before, serde_json::to_vec(&chat).unwrap());
            let mut result = foreground(&model, &mut chat, trial, case);
            drop(hint);
            let Some(KvReuse::WarmAppend(kept)) = result.reuse else {
                panic!("unexpected reuse {:?}", result.reuse);
            };
            if case == "opening" {
                assert_eq!(worker["report"]["tokens"], kept);
            }
            result.sample["worker"] = worker;
            result.sample["profile"] = json!(profile);
            writeln!(file, "{}", result.sample).unwrap();
            assert_eq!(result.sample["correct"], true);
            let reply = (result.text, result.prompt, result.completion);
            if let Some(last) = &reference {
                assert_eq!(last, &reply);
            }
            reference = Some(reply);
        }
        cases.reverse();
    }
}

#[test]
#[ignore = "requires a pinned Metal GGUF"]
fn opening_lifecycle() {
    use gen2::planning::{HostSignals, PromptStatus::*};
    let (model, _, _) = warm_model(1);
    let hint = || model.resident_prompt_hint().reasoning(ThinkingMode::Off);
    let fresh = || seed_history(&model, 96, PrefillPolicy::FirstText).0;
    let text = " apple".repeat(ADDITION);
    let mut seed = fresh();
    assert_eq!(model.prompt_hint().explain_user_opening(&seed), Ineligible);
    assert_eq!(hint().explain_user_opening(&seed.fork()), Ineligible);
    assert_eq!(hint().explain_user_opening(&Session::new()), Ineligible);
    assert_eq!(hint().explain_user_prefix(&seed, ""), Ineligible);
    assert_eq!(hint().explain_user_message(&seed, " "), Ineligible);
    assert_eq!(
        hint()
            .ready_by(Instant::now())
            .start_user_opening(&seed)
            .wait()
            .status,
        DeadlineExceeded
    );
    let reference = foreground(&model, &mut seed, 0, "ordinary");
    let Some(KvReuse::WarmAppend(baseline)) = reference.reuse else {
        panic!("no baseline")
    };
    drop(seed);
    {
        let mut chat = fresh();
        let parent = hint();
        let task = parent.start_user_opening(&chat);
        let result = foreground(&model, &mut chat, 0, "immediate");
        let report = task.wait();
        assert!(matches!(report.status, Busy | Prepared), "{report:?}");
        assert_eq!(reference.text, result.text);
        assert_eq!(reference.prompt, result.prompt);
        assert!(
            matches!(result.reuse, Some(KvReuse::WarmAppend(n)) if n == baseline || (report.status == Prepared && n == report.tokens))
        );
    }
    for case in ["revoke", "drop", "prefix", "message", "power"] {
        let mut chat = fresh();
        let before = serde_json::to_vec(&chat).unwrap();
        let parent = hint();
        assert_eq!(parent.explain_user_opening(&chat), Eligible);
        let mut child = None;
        let mut expected = Some(KvReuse::WarmAppend(baseline));
        let report = parent.start_user_opening(&chat).wait();
        assert_eq!(report.status, Prepared);
        assert_eq!(parent.restored_tokens(), baseline);
        assert_eq!(parent.extend().explain_user_opening(&chat), Ineligible);
        match case {
            "revoke" => parent.revoke(),
            "drop" => drop(parent),
            "prefix" | "message" => {
                let next = parent.extend();
                let receipt = if case == "message" {
                    next.prepare_user_message(&chat, &text)
                } else {
                    next.prepare_user_prefix(&chat, &" apple".repeat(10))
                };
                assert_eq!(receipt.status, Prepared);
                assert_eq!(next.restored_tokens(), report.tokens);
                expected = Some(if case == "message" {
                    KvReuse::PreparedMessage(receipt.tokens)
                } else {
                    KvReuse::WarmAppend(receipt.tokens)
                });
                child = Some(next);
            }
            "power" => {
                let mut power = HostSignals::at(Instant::now());
                power.power_saving = Some(true);
                assert!(model.runtime().update_host_signals(power));
                assert_eq!(hint().explain_user_opening(&chat), HostBusy);
            }
            _ => unreachable!(),
        }
        assert_eq!(before, serde_json::to_vec(&chat).unwrap());
        let result = foreground(&model, &mut chat, 0, case);
        assert_eq!(reference.text, result.text, "{case}");
        assert_eq!(reference.prompt, result.prompt, "{case}");
        assert_eq!(result.reuse, expected, "{case}");
        drop(child);
    }
}
