use super::*;
use gen2::planning::{PrefillCalibration, PrefillPolicy, PrefillRecommendation, RequestId};

#[path = "../calibration_matrix/meter.rs"]
mod meter;
use meter::Meter;

#[test]
#[ignore = "requires a pinned local Metal GGUF and a new GEN2_LATENCY_OUTPUT file"]
fn warm_append() {
    let mut output = File::create_new(env::var_os("GEN2_LATENCY_OUTPUT").unwrap()).unwrap();
    let trials: usize = env::var("PIO_SCHEDULER_TRIALS").map_or(60, |s| s.parse().unwrap());
    assert!((1..=1000).contains(&trials));
    let meter = Meter::open();
    let (model, profile, repeats) = warm_model(1);
    let profile = profile.unwrap();
    let mut calibration = PrefillCalibration::new(&model).unwrap();
    let mut reference = None;
    let mut measure = |case: &str, costs: &PrefillCalibration| -> (RequestId, u64, Value) {
        let (mut chat, seed) = seed_reply(&model, repeats, PrefillPolicy::FirstText);
        assert_eq!(seed.usage().total_tokens() as usize, HISTORY);
        let input = " apple".repeat(ADDITION);
        let window = meter.start();
        let start = Instant::now();
        let turn = model
            .turn(&mut chat)
            .user(input)
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(4);
        let turn = match case {
            "control" => turn.prefill_trial(PrefillPolicy::Responsive),
            "split" => turn.prefill_trial(PrefillPolicy::FirstText),
            "planned" => turn.calibrated_prefill(costs, Duration::from_millis(20)),
            "ordinary" => turn,
            _ => unreachable!(),
        };
        let mut stream = turn.stream().unwrap();
        assert!(stream.any(|e| matches!(e.unwrap(), Event::TextDelta(t) if !t.is_empty())));
        let first = start.elapsed().as_micros();
        let response = stream.finish().unwrap();
        let done = start.elapsed().as_micros();
        let report = response.execution_report().unwrap();
        let runtime = model.runtime();
        let id = report.request_id;
        while runtime
            .controller_timing(id)
            .unwrap()
            .slot_released_us
            .is_none()
        {
            assert!(start.elapsed() < Duration::from_secs(10));
            std::thread::yield_now();
        }
        let reading = window.finish();
        let analysis = runtime.explain_analyze(id).unwrap();
        let schedule = analysis.schedule.unwrap();
        let stats = analysis.prefill.unwrap();
        let Some(KvReuse::WarmAppend(kept)) = report.kv_reuse else {
            panic!("expected warm append")
        };
        let prompt = report.prompt_tokens.unwrap();
        let remaining = prompt as usize - kept;
        assert!((33..=48).contains(&remaining));
        let optimized = match case {
            "planned" => {
                let review = costs.review();
                assert_eq!(schedule.prefill_review, Some(review));
                review.recommendation == PrefillRecommendation::Candidate
                    && review.max_step_us <= 20_000
            }
            "split" => true,
            _ => false,
        };
        if optimized {
            assert_eq!(stats.batch_tokens(), [32, remaining - 32]);
        } else {
            assert_eq!(stats.batch_tokens(), [remaining]);
        }
        let text = response.text();
        assert!(
            text.trim()
                .trim_end_matches('.')
                .eq_ignore_ascii_case("apple")
        );
        assert_eq!(report.outcome, Outcome::Stop);
        assert_eq!(report.completion_tokens, Some(1));
        let observed = (seed.text(), text, prompt, kept);
        assert_eq!(reference.get_or_insert_with(|| observed.clone()), &observed);
        (
            id,
            reading.microjoules().unwrap(),
            json!({
                "case":case,"request":id,"prompt":prompt,"retained":kept,
                "correct":true,"first_us":first,"complete_us":done,"reading":reading,
                "visible_us":report.first_visible_us,"elapsed_us":report.elapsed_us,
                "policy":schedule.prefill_policy,"declined":schedule.prefill_fallback,
                "trial":schedule.prefill_trial,"stats":stats,"controller":analysis.controller,
                "sample":analysis.decode.unwrap().first_sample
            }),
        )
    };
    for trial in 0..=trials {
        let mut turns = if trial % 2 == 0 {
            ["control", "split"]
        } else {
            ["split", "control"]
        }
        .map(|case| measure(case, &calibration));
        if trial % 2 == 1 {
            turns.reverse();
        }
        let [(a, ea, control), (b, eb, split)] = turns;
        if trial > 0 {
            calibration.record_pair(a, b, true, Some([ea, eb])).unwrap();
        }
        writeln!(output,"{}",json!({"trial":trial,"profile":profile,"control":control,"split":split,"review":calibration.review()})).unwrap();
    }
    let ordinary = measure("ordinary", &calibration).2;
    let planned = measure("planned", &calibration).2;
    writeln!(
        output,
        "{}",
        json!({"ordinary":ordinary,"planned":planned,"evidence":calibration.evidence().ok()})
    )
    .unwrap();
}
