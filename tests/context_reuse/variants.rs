use super::*;
use gen2::planning::{
    Calibration, CalibrationKey, CalibrationScope, CalibrationTrial, CostSample, GenerationContext,
    KvType, Measurement, MemoryPeaks, PromptHint, PromptStatus, Request, RetainedInput,
    TrialOutcome,
};

const SCOPE: CalibrationScope<'static> = CalibrationScope {
    device: "M4 Pro Metal, variant isolation v1",
    workload: "repeat fruit, greedy, thinking off, one token",
};
const TRAIN: usize = 30;

fn request(rt: &Runtime) -> Request {
    rt.auto()
        .task(Task::Assistant)
        .context(2048)
        .expected_output_tokens(1)
}

struct Variant {
    model: Model,
    key: CalibrationKey,
    details: Value,
}

fn load(id: &str, file: &str, digest: &str, kv: KvType) -> Variant {
    let path = env::var_os(file).unwrap();
    let candidate =
        Candidate::verified_local(id, path, hex::decode(digest).unwrap().try_into().unwrap())
            .unwrap()
            .gpu_layers(29)
            .kv_type(kv);
    let rt = Runtime::builder()
        .execution_history(8)
        .max_active_sessions(1)
        .include_meta(false)
        .reuse_one_shot_contexts(true)
        .catalog([candidate])
        .build()
        .unwrap();
    let plan = request(&rt).plan().unwrap();
    let memory = plan.explanation().candidates[0]
        .admission
        .as_ref()
        .unwrap()
        .snapshot
        .memory
        .clone();
    let model = plan.load().unwrap();
    let offload = model.info().offload.unwrap();
    assert_eq!(offload.layers, 29);
    assert_eq!(offload.backend.as_deref(), Some("MTL"));
    let key = request(&rt).calibration_key(SCOPE, id).unwrap();
    assert!(key.warm);
    let details = json!({"id":id, "sha256":digest, "kv":kv, "memory":memory,
        "native":env!("GEN2_LLAMA_REVISION"), "offload":offload, "variant":hex::encode(key.variant)});
    Variant {
        model,
        key,
        details,
    }
}

fn record(trial: &mut CalibrationTrial, table: &mut Calibration) -> CostSample {
    let start = Instant::now();
    loop {
        match trial
            .record(table, true, None, MemoryPeaks::default())
            .unwrap()
        {
            TrialOutcome::Recorded(Measurement::Success(cost)) => return cost,
            TrialOutcome::Pending if start.elapsed().as_secs() < 1 => std::thread::yield_now(),
            other => panic!("{other:?}"),
        }
    }
}

fn train_generation(
    variant: &Variant,
    table: &mut Calibration,
    context: GenerationContext,
) -> Value {
    let rt = variant.model.runtime();
    let mut samples = Vec::new();
    for i in 0..TRAIN {
        if context == GenerationContext::Created {
            forecast::discard_spare(&rt);
        }
        let mut trial = request(&rt).calibration_trial(SCOPE).unwrap();
        assert_eq!(trial.key(), variant.key);
        let turn = trial
            .generate(prompt("apple"))
            .unwrap()
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(1);
        let plan = turn.explain_blocking_schedule();
        assert_eq!(plan.expected_context, Some(context));
        assert!(plan.generation_forecast(table, variant.key).is_none());
        let reply = turn.run().unwrap();
        assert_eq!(reply.text(), "apple");
        let report = reply.execution_report().unwrap();
        let a = rt.explain_analyze(report.request_id).unwrap();
        assert_eq!(a.generation_context(), Some(context));
        assert_eq!(a.schedule, Some(plan));
        assert_eq!(rt.stats().active_sessions, 0);
        let cost = record(&mut trial, table);
        assert_eq!(
            trial.recorded_key(),
            Some(
                variant
                    .key
                    .for_generation_delivery(context, gen2::planning::Delivery::Complete)
            )
        );
        samples.push(
            json!({"i":i, "request":report.request_id, "input":report.prompt_tokens,
            "text":reply.text(),"native":a.native,"cost":cost}),
        );
    }
    json!(samples)
}

fn prepare(model: &Model) -> (Session, PromptHint) {
    let mut chat = Session::new();
    retained(model, &mut chat, true);
    let hint = model.resident_prompt_hint().reasoning(ThinkingMode::Off);
    let ready = hint.prepare_user_message(&chat, &prompt("apple"));
    assert_eq!(ready.status, PromptStatus::Prepared);
    (chat, hint)
}

fn train_prepared(
    variant: &Variant,
    table: &mut Calibration,
    output: &mut File,
) -> (RetainedInput, CalibrationKey) {
    let rt = variant.model.runtime();
    let mut samples = Vec::new();
    let mut observed = None;
    for i in 0..TRAIN {
        let (mut chat, hint) = prepare(&variant.model);
        let mut trial = request(&rt).calibration_trial(SCOPE).unwrap();
        assert_eq!(trial.key(), variant.key);
        let turn = trial
            .retained_turn(&mut chat)
            .unwrap()
            .user(prompt("apple"))
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(1);
        assert!(
            turn.prepared_message_forecast(table, variant.key, &hint)
                .is_none()
        );
        let reply = turn.run().unwrap();
        assert_eq!(reply.text(), "apple");
        let report = reply.execution_report().unwrap();
        let cost = record(&mut trial, table);
        let a = rt.explain_analyze(report.request_id).unwrap();
        let input = a.retained_input().unwrap();
        assert_eq!(
            report.kv_reuse,
            Some(KvReuse::PreparedMessage(input.prompt_tokens as usize))
        );
        let pair = (input, trial.recorded_key().unwrap());
        assert_eq!(*observed.get_or_insert(pair), pair);
        samples.push(json!({"i":i, "request":report.request_id, "input":input,
            "text":reply.text(),"native":a.native,"cost":cost}));
    }
    writeln!(
        output,
        "{}",
        json!({"model":variant.details, "context":"Prepared","samples":samples})
    )
    .unwrap();
    observed.unwrap()
}

fn check_prepared(
    actual: &Variant,
    source: &Variant,
    profile: (RetainedInput, CalibrationKey),
    table: &Calibration,
    output: &mut File,
) {
    let (input, key) = profile;
    let qualified = table.turn_forecast(key).unwrap();
    assert_eq!(qualified.successes, TRAIN);
    let expected = (actual.key == source.key).then_some(qualified);
    let (mut chat, hint) = prepare(&actual.model);
    let turn = actual
        .model
        .turn(&mut chat)
        .user(prompt("apple"))
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(1);
    let preview = turn.prepared_message_forecast(table, source.key, &hint);
    let retained = turn.retained_forecast(table, source.key, input);
    let (stream, watch) = turn
        .stream_with_retained_forecast(table, source.key)
        .unwrap();
    let reply = stream.finish().unwrap();
    let report = reply.execution_report().unwrap();
    let a = actual
        .model
        .runtime()
        .explain_analyze(report.request_id)
        .unwrap();
    assert_eq!(reply.text(), "apple");
    assert_eq!(a.retained_input(), Some(input));
    let observed = watch.as_ref().and_then(|w| w.get());
    let row = json!({"actual":actual.details["id"],"source":source.details["id"],"context":"Prepared",
        "returned":preview.is_some(),"retained":retained.is_some(),"watch":watch.is_some(),
        "observed":observed.is_some(),"qualified":qualified.successes});
    writeln!(output, "{row}").unwrap();
    assert_eq!(preview, expected, "{row}");
    assert_eq!(retained, expected, "{row}");
    assert_eq!(watch.is_some(), expected.is_some(), "{row}");
    assert_eq!(observed, expected, "{row}");
}

#[test]
#[ignore = "requires pinned Qwen and its Q8_0 test re-encoding on Metal"]
fn verified_forecast_matrix() {
    use GenerationContext::*;
    let mut output = File::create_new(env::var_os("GEN2_LATENCY_OUTPUT").unwrap()).unwrap();
    let pins: Value =
        serde_json::from_str(include_str!("../../benches/fixtures/embedded/models.json")).unwrap();
    let q4 = pins["qwen3-0.6b"]["sha256"].as_str().unwrap();
    let q8 = "93144122b012cc924d8c5e19828b6ab90ba93d4dcf172f841f4e015a5c80ffac";
    let variants = [
        load("q4-f16", "PIO_TEST_MODEL", q4, KvType::F16),
        load("q4-q8", "PIO_TEST_MODEL", q4, KvType::Q8),
        load("q8-f16", "GEN2_VARIANT_MODEL", q8, KvType::F16),
    ];
    for (i, v) in variants.iter().enumerate() {
        assert_eq!(
            CalibrationKey {
                variant: v.key.variant,
                ..variants[0].key
            },
            v.key
        );
        assert!(
            variants[..i]
                .iter()
                .all(|other| other.key.variant != v.key.variant)
        );
    }
    let mut table = Calibration::new(9);
    for context in [Created, Reused] {
        for variant in &variants {
            let samples = train_generation(variant, &mut table, context);
            writeln!(
                output,
                "{}",
                json!({"model":variant.details, "context":context,"samples":samples})
            )
            .unwrap();
        }
    }
    let prepared = variants
        .each_ref()
        .map(|v| train_prepared(v, &mut table, &mut output));
    let table = Calibration::import(&table.export().unwrap(), 9).unwrap();
    for context in [Created, Reused] {
        for actual in &variants {
            let rt = actual.model.runtime();
            if context == Created {
                forecast::discard_spare(&rt);
            }
            let turn = actual
                .model
                .generate(prompt("green"))
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(1);
            let plan = turn.explain_blocking_schedule();
            assert_eq!(plan.expected_context, Some(context));
            for source in &variants {
                let qualified = table
                    .reply_forecast(
                        source
                            .key
                            .for_generation_delivery(context, gen2::planning::Delivery::Complete),
                    )
                    .unwrap();
                assert_eq!(qualified.successes, TRAIN);
                let predicted = plan.generation_forecast(&table, source.key);
                let expected = (actual.key == source.key).then_some(qualified);
                let row = json!({"actual":actual.details["id"],"source":source.details["id"],"context":context,
                    "returned":predicted.is_some(),"qualified":qualified.successes});
                writeln!(output, "{row}").unwrap();
                assert_eq!(predicted, expected, "{row}");
            }
            let reply = turn.run().unwrap();
            assert_eq!(reply.text(), "green");
            let analysis = rt
                .explain_analyze(reply.execution_report().unwrap().request_id)
                .unwrap();
            assert_eq!(analysis.generation_context(), Some(context));
            assert_eq!(analysis.schedule, Some(plan));
        }
    }
    for actual in &variants {
        for (source, profile) in variants.iter().zip(prepared) {
            check_prepared(actual, source, profile, &table, &mut output);
        }
    }
}
