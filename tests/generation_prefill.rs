#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Error, Runtime,
    model::ThinkingMode,
    planning::{
        GenerationContext::{Created, Reused},
        PrefillCalibration, PrefillFallback,
        PrefillPolicy::{FirstText, Responsive},
        PrefillRecommendation,
    },
};
use std::{env, time::Duration};

#[test]
#[ignore = "requires a local chat GGUF in PIO_TEST_MODEL"]
fn generation_prefill_pairs_require_matching_contexts() {
    let path = env::var_os("PIO_TEST_MODEL").unwrap();
    let input = format!(
        "Repeat this sequence. Respond with only the sequence.\n{}",
        ["apple"; 40].join(" ")
    );
    for (reuse, expected) in [(false, Created), (true, Reused)] {
        let runtime = Runtime::builder()
            .execution_history(8)
            .reuse_one_shot_contexts(reuse)
            .include_meta(false)
            .build()
            .unwrap();
        let model = runtime
            .load_with(&path)
            .context(2048)
            .gpu_layers(0)
            .load()
            .unwrap();
        let generate = || {
            model
                .generate(input.clone())
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(1)
        };
        let trial = |policy, context| {
            let response = generate().prefill_trial(policy).run().unwrap();
            let id = response.execution_report().unwrap().request_id;
            assert_eq!(runtime.stats().active_sessions, 0);
            let analysis = runtime.explain_analyze(id).unwrap();
            assert_eq!(analysis.generation_context(), Some(context));
            assert_eq!(analysis.schedule.unwrap().prefill_policy, policy);
            let text = response.text();
            assert!(!text.is_empty());
            (id, text)
        };

        let mut profile = PrefillCalibration::new(&model).unwrap();
        if reuse {
            let (a, left) = trial(Responsive, Created);
            let (b, right) = trial(FirstText, Reused);
            assert_eq!(left, right);
            assert!(matches!(
                profile.record_pair(a, b, true, None),
                Err(Error::InvalidRequest(_))
            ));
            assert_eq!(profile.review().pairs, 0);
        }
        let (a, left) = trial(Responsive, expected);
        let (b, right) = trial(FirstText, expected);
        assert_eq!(left, right);
        profile.record_pair(a, b, true, None).unwrap();
        let review = profile.review();
        assert_eq!(review.pairs, 1);
        assert_eq!(review.generation_context, Some(expected));
        assert!(review.measured_on_cpu);
        assert_eq!(review.delivery, Some(gen2::planning::Delivery::Complete));
        assert_eq!(
            generate()
                .calibrated_prefill(&profile, Duration::from_millis(20))
                .explain_schedule()
                .prefill_fallback,
            Some(PrefillFallback::Incompatible)
        );
        assert_eq!(
            review.recommendation,
            PrefillRecommendation::InsufficientEvidence
        );

        let response = generate()
            .calibrated_prefill(&profile, Duration::from_millis(20))
            .run()
            .unwrap();
        assert_eq!(response.text(), left);
        let id = response.execution_report().unwrap().request_id;
        let plan = runtime.schedule_plan(id).unwrap();
        assert_eq!(plan.prefill_review, Some(review));
        assert!(
            runtime
                .explain_analyze(id)
                .unwrap()
                .to_string()
                .contains(&format!("Prefill measured with {expected:?} context"))
        );
        let mut conversation = gen2::Session::new();
        let turn = model
            .turn(&mut conversation)
            .user(input.clone())
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(1)
            .calibrated_prefill(&profile, Duration::from_millis(20));
        assert_eq!(
            turn.explain_schedule().prefill_fallback,
            Some(PrefillFallback::Incompatible)
        );
        assert_eq!(plan.prefill_budget_us, Some(20_000));
        assert_eq!(plan.prefill_fallback, Some(PrefillFallback::Unqualified));
        assert_eq!(plan.prefill_policy, Responsive);
    }
}
