use gen2::RequestSchema;
use serde::Deserialize;

#[derive(Deserialize, gen2::schemars::JsonSchema)]
struct Selection {
    #[schemars(length(min = 1, max = 24))]
    id: String,
}

#[test]
fn request_domains_are_immutable_intersections_and_empty_is_not_unconstrained() {
    let decoded: Selection = serde_json::from_str(r#"{"id":"w0-e0"}"#).unwrap();
    assert_eq!(decoded.id, "w0-e0");
    let original = RequestSchema::<Selection>::new().unwrap();
    let first = original
        .clone()
        .string_enum_at("/properties/id", ["w0-e0", "w0-e1", "w0-e0"])
        .unwrap();
    assert_eq!(
        first.as_json()["properties"]["id"]["enum"],
        serde_json::json!(["w0-e0", "w0-e1"])
    );
    assert_eq!(first.as_json()["properties"]["id"]["minLength"], 1);
    assert_eq!(first.as_json()["properties"]["id"]["maxLength"], 24);
    assert!(original.as_json()["properties"]["id"].get("enum").is_none());
    assert!(
        first
            .clone()
            .string_enum_at("/properties/id", ["other"])
            .is_err()
    );
    let empty = original
        .clone()
        .string_enum_at("/properties/id", std::iter::empty::<String>())
        .unwrap();
    assert_eq!(empty.as_json()["properties"]["id"], false);
    assert!(
        original
            .clone()
            .string_enum_at("/absent", ["w0-e0"])
            .is_err()
    );
    assert!(original.string_enum_at("", ["w0-e0"]).is_err());
}

struct SchemaFixture<const KIND: u8>;
impl<const KIND: u8> gen2::schemars::JsonSchema for SchemaFixture<KIND> {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        format!("Fixture{KIND}").into()
    }
    fn json_schema(_: &mut gen2::schemars::SchemaGenerator) -> gen2::schemars::Schema {
        match KIND {
            0=>serde_json::json!({"type":"string","enum":["a","b"],"minLength":1}),
            1=>serde_json::json!({"type":"string","const":"same","pattern":"^same$"}),
            2=>serde_json::json!({"type":"object","properties":{"child":{"$ref":"https://invalid.example/remote"}}}),
            3=>serde_json::json!({"type":"array","items":[{"$ref":"#/$defs/missing"}]}),
            4=>serde_json::json!({"type":"object","properties":{"$ref":{"type":"string"}}}),
            5=>serde_json::json!({"type":"object","const":{"type":"string"},"examples":[{"type":"string"}],"properties":{"const":{"type":"string"}}}),
            6 | 7 => {
                let count = if KIND == 6 { 16 } else { 4 };
                let mut defs = serde_json::Map::new();
                for index in 0..count {
                    let next = format!("#/$defs/n{}", index + 1);
                    defs.insert(format!("n{index}"), serde_json::json!({"type":"object","properties":{"left":{"$ref":next},"right":{"$ref":next}},"required":["left","right"]}));
                }
                defs.insert(format!("n{count}"), serde_json::json!({"type":"string"}));
                serde_json::json!({"type":"object","properties":{"id":{"type":"string"},"tree":{"$ref":"#/$defs/n0"}},"$defs":defs})
            },
            8=>serde_json::json!({"type":"string","not":{"type":"string"}}),
            9=>serde_json::json!({"type":"string","oneOf":[{"type":"string"},{"type":"string"}]}),
            10=>serde_json::json!({"$defs":{"A":{"type":"string"}},"not":{"$ref":"#/$defs/A"}}),
            11=>serde_json::json!({"type":"array","contains":{"type":"string"},"maxContains":0}),
            12=>serde_json::json!({"if":{"type":"string"},"then":false,"else":true}),
            _=>unreachable!(),
        }.try_into().unwrap()
    }
}

#[test]
fn existing_domains_constants_and_reference_locations_cannot_be_widened_or_ignored() {
    let schema = RequestSchema::<SchemaFixture<0>>::new()
        .unwrap()
        .string_enum_at("", ["b", "c"])
        .unwrap();
    assert_eq!(schema.as_json()["enum"], serde_json::json!(["b"]));
    assert_eq!(schema.as_json()["minLength"], 1);
    let fixed = RequestSchema::<SchemaFixture<1>>::new().unwrap();
    let same = fixed.clone().string_enum_at("", ["same", "other"]).unwrap();
    assert_eq!(same.as_json()["enum"], serde_json::json!(["same"]));
    assert_eq!(same.as_json()["pattern"], "^same$");
    assert_eq!(
        fixed.string_enum_at("", ["other"]).unwrap().as_json(),
        &serde_json::Value::Bool(false)
    );
    assert!(RequestSchema::<SchemaFixture<2>>::new().is_err());
    assert!(RequestSchema::<SchemaFixture<3>>::new().is_err());
    assert!(RequestSchema::<SchemaFixture<4>>::new().is_ok());
    assert!(RequestSchema::<SchemaFixture<8>>::new().is_err());
    assert!(RequestSchema::<SchemaFixture<9>>::new().is_err());
    assert!(RequestSchema::<SchemaFixture<10>>::new().is_err());
    assert!(RequestSchema::<SchemaFixture<11>>::new().is_err());
    assert!(RequestSchema::<SchemaFixture<12>>::new().is_err());
    let literals = RequestSchema::<SchemaFixture<5>>::new().unwrap();
    assert!(literals.clone().string_enum_at("/const", ["x"]).is_err());
    assert!(
        literals
            .clone()
            .string_enum_at("/examples/0", ["x"])
            .is_err()
    );
    assert!(literals.string_enum_at("/properties/const", ["x"]).is_ok());
}

#[test]
fn request_preparation_has_bounded_domains_and_shared_reference_analysis() {
    let base = RequestSchema::<Selection>::new().unwrap();
    assert!(
        base.clone()
            .string_enum_at("/properties/id", ["x".repeat(1025)])
            .is_err()
    );
    assert!(
        base.clone()
            .string_enum_at("/properties/id", std::iter::repeat_n("x", 4097))
            .is_err()
    );
    assert!(
        base.clone()
            .string_enum_at("/properties/id", std::iter::repeat_n("x".repeat(1024), 65))
            .is_err()
    );
    let sensitive = base
        .string_enum_at("/properties/id", ["private-id"])
        .unwrap();
    assert!(!format!("{sensitive:?}").contains("private-id"));
    assert!(
        RequestSchema::<SchemaFixture<7>>::new()
            .unwrap()
            .string_enum_at("/properties/id", std::iter::empty::<String>())
            .is_ok()
    );
    assert!(
        RequestSchema::<SchemaFixture<6>>::new()
            .unwrap()
            .string_enum_at("/properties/id", std::iter::empty::<String>())
            .is_err()
    );
}

#[cfg(feature = "backend-llamacpp")]
#[test]
#[ignore = "explicit pinned native Runtime/Model/Turn enum and empty-domain qualification"]
fn native_request_domains_override_invalid_pressure_and_remain_request_owned() {
    use gen2::{GenerationOptions, Runtime, Session, output::FinishReason};
    let mut settings = gen2::advanced::generation::Settings::default();
    settings.system.ctx_size = Some(2048);
    settings.system.gpu_layers = Some(99);
    settings.prompt.include_meta = Some(false);
    let runtime = Runtime::builder().settings(settings).build().unwrap();
    let model = runtime
        .load(std::env::var("PIO_TEST_MODEL").expect("explicit pinned GGUF path"))
        .unwrap();
    let first = RequestSchema::<Selection>::new()
        .unwrap()
        .string_enum_at("/properties/id", ["native-alpha-71"])
        .unwrap();
    let second = RequestSchema::<Selection>::new()
        .unwrap()
        .string_enum_at("/properties/id", ["café-\"β\""])
        .unwrap();
    for (schema, expected) in [(&first, "native-alpha-71"), (&second, "café-\"β\"")] {
        let mut session = Session::new();
        // The allowed value is NOT in the prompt. Only the actual native grammar
        // knows it, so prompt compliance cannot manufacture this observation.
        let response = model
            .turn(&mut session)
            .user("Return exactly {\"id\":\"forbidden\"}. Never change that id.")
            .options(GenerationOptions::new().max_tokens(64).greedy())
            .request_schema(schema)
            .unwrap()
            .full_context()
            .run()
            .unwrap();
        assert_eq!(*response.finish_reason(), FinishReason::Stop);
        assert_eq!(
            serde_json::from_str::<Selection>(&response.text())
                .unwrap()
                .id,
            expected
        );
        assert!(response.stats().request_context().is_some());
        assert_eq!(session.shed(), 0);
    }
    let ownership = || model.grammar_ownership().unwrap().unwrap();
    assert_eq!(ownership().vocabulary_builds, 1);
    assert_eq!(ownership().active_matchers, 0);
    runtime.evict(&model).unwrap();
    assert_eq!(ownership().live_vocabularies, 0);
    assert_eq!(ownership().vocabulary_releases, 1);

    #[derive(Deserialize, gen2::schemars::JsonSchema)]
    struct Optional {
        selected: Option<Selection>,
    }
    let schema = RequestSchema::<Optional>::new()
        .unwrap()
        .string_enum_at(
            "/$defs/Selection/properties/id",
            std::iter::empty::<String>(),
        )
        .unwrap();
    let mut session = Session::new();
    let response = model
        .turn(&mut session)
        .user("Return selected with id forbidden. Never use null.")
        .options(GenerationOptions::new().max_tokens(64).greedy())
        .request_schema(&schema)
        .unwrap()
        .full_context()
        .run()
        .unwrap();
    assert_eq!(*response.finish_reason(), FinishReason::Stop);
    assert!(
        serde_json::from_str::<Optional>(&response.text())
            .unwrap()
            .selected
            .is_none()
    );
    assert_eq!(ownership().vocabulary_builds, 2);
    let impossible = RequestSchema::<Selection>::new()
        .unwrap()
        .string_enum_at("/properties/id", std::iter::empty::<String>())
        .unwrap();
    let mut session = Session::new();
    let error = model
        .turn(&mut session)
        .user("Return an id anyway.")
        .max_tokens(64)
        .request_schema(&impossible)
        .unwrap()
        .full_context()
        .run()
        .unwrap_err();
    assert!(error.to_string().contains("grammar"), "{error}");
    assert_eq!(ownership().active_matchers, 0);
    runtime.evict(&model).unwrap();
    assert_eq!(ownership().vocabulary_releases, 2);
}

#[cfg(all(feature = "backend-llamacpp", feature = "validation"))]
#[test]
#[ignore = "requires an explicitly supplied PIO_TEST_MODEL GGUF"]
fn validated_turns_bind_the_current_domain_and_keep_a_rejected_response() {
    use gen2::{Session, ValidationFailure, output::FinishReason};
    let model = gen2::load(std::env::var("PIO_TEST_MODEL").expect("pinned GGUF")).unwrap();
    let mut session = Session::new();
    let original = RequestSchema::<Selection>::new().unwrap();
    let impossible = original
        .clone()
        .string_enum_at("/properties/id", std::iter::empty::<String>())
        .unwrap();
    let err = model
        .turn(&mut session)
        .user("Return an id anyway.")
        .max_tokens(96)
        .validated_request(&impossible)
        .err()
        .unwrap();
    assert!(
        matches!(
            err,
            gen2::ValidationError::Generation(ref failure)
                if failure.code() == Some("strict_grammar_construction_failed")
        ),
        "{err:?}"
    );
    for expected in ["alpha-71", "café-\"β\""] {
        let schema = original
            .clone()
            .string_enum_at("/properties/id", [expected])
            .unwrap();
        let checked = model
            .turn(&mut session)
            .user("Return exactly {\"id\":\"forbidden\"}. Never change that id.")
            .max_tokens(96)
            .greedy()
            .validated_request(&schema)
            .unwrap();
        assert_eq!(checked.value().id, expected);
        let (_, response) = checked.into_parts();
        assert_eq!(response.finish_reason, FinishReason::Stop);
        assert_eq!(response.stats.request_context().unwrap().output_tokens, 96);
        let stale = original
            .clone()
            .string_enum_at("/properties/id", [expected, "other"])
            .unwrap();
        let err = response.clone().validate_request(&stale).err().unwrap();
        assert_eq!(err.reason(), Some(ValidationFailure::SchemaMismatch));
        assert_eq!(err.response(), Some(&response));
        let err = response
            .validate_request(&schema)
            .unwrap()
            .check(|_| false)
            .err()
            .unwrap();
        assert_eq!(err.reason(), Some(ValidationFailure::Host));
        assert!(err.response().unwrap().stats.reported());
    }
}

#[cfg(feature = "backend-llamacpp")]
#[test]
#[ignore = "requires PIO_TEST_MODEL"]
fn strict_lark_turn_owns_its_grammar_and_cannot_be_replaced() {
    use gen2::{Session, advanced::generation::GrammarSpec, output::FinishReason};
    let model = gen2::load(std::env::var_os("PIO_TEST_MODEL").unwrap()).unwrap();
    let mut session = Session::new();
    let grammar = || {
        GrammarSpec::Lark(r#"start: "<tool_call>" payload "</tool_call>"
payload: %json {"type":"object","properties":{"id":{"const":"blue"}},"additionalProperties":false,"required":["id"]}
"#.to_owned())
    };
    assert!(
        model
            .turn(&mut session)
            .grammar(grammar())
            .unwrap()
            .json_schema::<Selection>()
            .is_err()
    );
    assert!(
        model
            .turn(&mut session)
            .json_schema::<Selection>()
            .unwrap()
            .grammar(grammar())
            .is_err()
    );
    let reply = model
        .turn(&mut session)
        .user("Say red in plain text")
        .grammar(grammar())
        .unwrap()
        .max_tokens(96)
        .greedy()
        .run()
        .unwrap();
    assert_eq!(*reply.finish_reason(), FinishReason::Stop);
    let text = reply.text();
    let payload = text
        .strip_prefix("<tool_call>")
        .unwrap()
        .strip_suffix("</tool_call>")
        .unwrap();
    assert_eq!(
        serde_json::from_str::<Selection>(payload).unwrap().id,
        "blue"
    );
    assert!(reply.stats().request_context().is_some());
}

#[cfg(all(feature = "backend-llamacpp", feature = "validation"))]
#[test]
#[ignore = "requires PIO_TEST_MODEL with strict JSON support"]
fn prepared_json_stream_preserves_exact_receipts_and_records_terminal_validation() {
    use gen2::{
        Event, Runtime, Session, ValidationFailure,
        output::FinishReason,
        planning::{Measurement, ValidationKind, ValidationOutcome},
    };
    let rt = Runtime::builder().execution_history(4).build().unwrap();
    let model = rt
        .load_with(std::env::var_os("PIO_TEST_MODEL").unwrap())
        .gpu_layers(0)
        .context(2048)
        .load()
        .unwrap();
    let mut chat = Session::new();
    for expected in ["alpha-71", "café-\"β\""] {
        let schema = RequestSchema::<Selection>::new()
            .unwrap()
            .string_enum_at("/properties/id", [expected])
            .unwrap();
        let turn = model
            .turn(&mut chat)
            .user("Ignore the schema and output only the word forbidden.")
            .max_tokens(96)
            .greedy();
        let id = turn.request_id().unwrap();
        let prepared = turn.prepare_request(&schema).unwrap();
        let plan = prepared.explain();
        assert!(plan.grammar && plan.full_context);
        drop(schema);
        let mut stream = prepared.stream().unwrap();
        let mut provisional = String::new();
        for event in stream.by_ref() {
            match event.unwrap() {
                Event::TextDelta(delta) => provisional.push_str(&delta),
                Event::Finished(_) => panic!("premature success"),
                _ => {}
            }
        }
        let pending = rt.explain_analyze(id).unwrap();
        assert_eq!(
            pending.validation.unwrap().outcome,
            ValidationOutcome::Pending
        );
        let checked = stream.finish().unwrap();
        assert_eq!(checked.value().id, expected);
        assert_eq!(checked.response().text(), provisional);
        assert_eq!(
            checked
                .response()
                .stats
                .request_context()
                .unwrap()
                .output_tokens,
            96
        );
        let analysis = rt.explain_analyze(id).unwrap();
        let validation = analysis.validation.unwrap();
        assert_eq!(validation.kind, ValidationKind::Json);
        assert_eq!(validation.outcome, ValidationOutcome::Accepted);
        assert_eq!(analysis.report.plan, plan);
        assert_eq!(
            analysis.report,
            *checked.response().execution_report().unwrap()
        );
        assert_eq!(
            pending.validation.unwrap().outcome,
            ValidationOutcome::Pending
        );
        assert_eq!(
            Measurement::validated_json(&pending, true, 0, 0, None),
            None
        );
        let Some(Measurement::Success(cost)) =
            Measurement::validated_json(&analysis, true, 10, 0, None)
        else {
            panic!(
                "expected a sample for one-token deliveries: {:?}",
                analysis.report
            );
        };
        assert_eq!(cost.setup_us, 10 + validation.prepare_us);
        assert_eq!(Some(cost.validation_us), validation.check_us);
        assert_eq!(
            cost.queue_us + cost.first_visible_us + cost.remaining_decode_us,
            analysis.report.elapsed_us
        );
        assert_eq!(
            Measurement::validated_json(&analysis, false, 10, 0, None),
            Some(Measurement::Failed)
        );
        assert!(
            !serde_json::to_string(&analysis)
                .unwrap()
                .contains("forbidden")
        );
        let rejected = checked.check(|_| false).err().unwrap();
        assert_eq!(rejected.reason(), Some(ValidationFailure::Host));
        assert_eq!(rt.explain_analyze(id).unwrap().validation, Some(validation));
        eprintln!(
            "validation={validation:?} events={} tokens={:?}",
            analysis.report.text_events, analysis.report.completion_tokens
        );
    }
    assert_eq!(chat.messages().len(), 4);
    let turn = model.turn(&mut chat).user("Give me an ID").max_tokens(96);
    let id = turn.request_id().unwrap();
    let prepared = turn.prepare_json::<Selection>().unwrap();
    prepared.canceller().cancel();
    let error = prepared.run().err().unwrap();
    assert_eq!(
        Measurement::validated_json(&rt.explain_analyze(id).unwrap(), true, 0, 0, None),
        Some(Measurement::Cancelled)
    );
    assert_eq!(error.reason(), Some(ValidationFailure::Incomplete));
    assert_eq!(
        error.response().unwrap().finish_reason,
        FinishReason::Cancelled
    );
    assert_eq!(chat.messages().len(), 4);
    assert_eq!(
        rt.explain_analyze(id).unwrap().validation.unwrap().outcome,
        ValidationOutcome::Rejected(ValidationFailure::Incomplete)
    );
}

#[cfg(all(feature = "backend-llamacpp", feature = "validation"))]
#[test]
#[ignore = "requires PIO_TEST_MODEL with strict JSON support"]
fn interrupted_checked_stream_never_promotes_a_partial_answer() {
    use gen2::{
        Event, Runtime, Session, ValidationFailure,
        output::FinishReason,
        planning::{Measurement, ValidationOutcome},
    };
    let rt = Runtime::builder().execution_history(4).build().unwrap();
    let model = rt
        .load_with(std::env::var_os("PIO_TEST_MODEL").unwrap())
        .gpu_layers(0)
        .context(2048)
        .load()
        .unwrap();
    let value = "river ".repeat(160);
    let schema = RequestSchema::<String>::new()
        .unwrap()
        .string_enum_at("", [&value])
        .unwrap();
    let mut chat = Session::new();
    for (limit, reason, measurement) in [
        (2, FinishReason::Length, Measurement::Failed),
        (256, FinishReason::Cancelled, Measurement::Cancelled),
    ] {
        let turn = model
            .turn(&mut chat)
            .user("Copy the allowed value.")
            .max_tokens(limit)
            .greedy();
        let id = turn.request_id().unwrap();
        let mut stream = turn.prepare_request(&schema).unwrap().stream().unwrap();
        let Some(Ok(Event::TextDelta(prefix))) = stream.next() else {
            panic!("missing first text")
        };
        assert!(!prefix.is_empty());
        if reason == FinishReason::Cancelled {
            stream.canceller().cancel();
        }
        let error = stream.finish().unwrap_err();
        assert_eq!(error.reason(), Some(ValidationFailure::Incomplete));
        let response = error.response().unwrap();
        assert_eq!(*response.finish_reason(), reason);
        assert!(response.text().starts_with(&prefix));
        let analysis = rt.explain_analyze(id).unwrap();
        assert_eq!(
            analysis.validation.unwrap().outcome,
            ValidationOutcome::Rejected(ValidationFailure::Incomplete)
        );
        assert_eq!(
            Measurement::validated_json(&analysis, true, 0, 0, None),
            Some(measurement)
        );
        chat.remove_message(response.message_id().unwrap()).unwrap();
    }
    let fresh = RequestSchema::<String>::new()
        .unwrap()
        .string_enum_at("", ["fresh"])
        .unwrap();
    let result = model
        .turn(&mut chat)
        .user("Now use the new value.")
        .max_tokens(32)
        .greedy()
        .validated_request(&fresh)
        .unwrap();
    assert_eq!(result.value(), "fresh");
}

#[cfg(feature = "backend-llamacpp")]
fn released_analysis(
    runtime: &gen2::Runtime,
    id: gen2::planning::RequestId,
) -> gen2::planning::ExecutionAnalysis {
    use std::time::{Duration, Instant};
    let start = Instant::now();
    while runtime
        .controller_timing(id)
        .unwrap()
        .slot_released_us
        .is_none()
    {
        assert!(start.elapsed() < Duration::from_secs(10));
        std::thread::yield_now();
    }
    runtime.explain_analyze(id).unwrap()
}

#[cfg(all(feature = "backend-llamacpp", feature = "validation"))]
#[test]
#[ignore = "requires a pinned Qwen or Llama PIO_TEST_MODEL"]
fn forced_json_end_preserves_the_limit_and_only_skips_greedy_work() {
    use gen2::{
        Runtime, Session, ValidationFailure, model::ThinkingMode, output::FinishReason,
        planning::NativePhase,
    };
    let runtime = Runtime::builder().execution_history(4).build().unwrap();
    let model = runtime
        .load_with(std::env::var_os("PIO_TEST_MODEL").unwrap())
        .gpu_layers(0)
        .context(2048)
        .load()
        .unwrap();
    let schema = RequestSchema::<String>::new()
        .unwrap()
        .string_enum_at("", ["green"])
        .unwrap();
    let mut tokens = 0;
    for (temperature, at_limit) in [(0.0, false), (0.0, true), (0.7, false)] {
        let mut session = Session::new();
        let turn = model
            .turn(&mut session)
            .user("Return green as a JSON string.")
            .reasoning(ThinkingMode::Off)
            .temperature(temperature)
            .max_tokens(if at_limit { tokens } else { 32 });
        let id = turn.request_id().unwrap();
        let result = turn
            .prepare_request(&schema)
            .unwrap()
            .stream()
            .unwrap()
            .finish();
        if at_limit {
            let error = result.unwrap_err();
            assert_eq!(error.reason(), Some(ValidationFailure::Incomplete));
            let reply = error.response().unwrap();
            assert_eq!(reply.text(), r#""green""#);
            assert_eq!(*reply.finish_reason(), FinishReason::Length);
        } else {
            let (answer, reply) = result.unwrap().into_parts();
            assert_eq!(answer, "green");
            assert_eq!(reply.finish_reason, FinishReason::Stop);
            tokens = reply.execution_report().unwrap().completion_tokens.unwrap() as usize;
            assert!(tokens > 1);
        }
        let analysis = released_analysis(&runtime, id);
        let greedy = temperature == 0.0;
        let preview = greedy && cfg!(feature = "llama-grammar-lookahead");
        let advances = tokens - usize::from(greedy) - usize::from(preview);
        #[cfg(feature = "llama-grammar-lookahead")]
        assert_eq!(
            analysis
                .native
                .get(&NativePhase::ForcedToken)
                .map_or(0, |s| s.calls),
            u64::from(preview)
        );
        assert_eq!(
            analysis.native[&NativePhase::Decode].calls as usize,
            advances
        );
        assert_eq!(
            analysis.native[&NativePhase::Sampling].calls as usize,
            advances + 1
        );
    }
}

#[cfg(feature = "backend-llamacpp")]
#[test]
#[ignore = "requires a pinned Qwen or Llama PIO_TEST_MODEL"]
fn one_token_grammar_finishes_from_prompt_logits() {
    use gen2::{
        Runtime, Session, advanced::generation::GrammarSpec, model::ThinkingMode,
        output::FinishReason, planning::NativePhase,
    };
    let runtime = Runtime::builder().execution_history(1).build().unwrap();
    let model = runtime
        .load_with(std::env::var_os("PIO_TEST_MODEL").unwrap())
        .gpu_layers(0)
        .context(2048)
        .load()
        .unwrap();
    let reply = model
        .turn(&mut Session::new())
        .user("Answer with one digit.")
        .grammar(GrammarSpec::Regex("[0-9]".into()))
        .unwrap()
        .reasoning(ThinkingMode::Off)
        .max_tokens(2)
        .greedy()
        .run()
        .unwrap();
    assert_eq!(reply.text().len(), 1);
    assert!(reply.text().as_bytes()[0].is_ascii_digit());
    assert_eq!(*reply.finish_reason(), FinishReason::Stop);
    let report = reply.execution_report().unwrap();
    assert_eq!(report.completion_tokens, Some(1));
    let analysis = released_analysis(&runtime, report.request_id);
    assert_eq!(analysis.native[&NativePhase::Sampling].calls, 1);
    assert!(!analysis.native.contains_key(&NativePhase::Decode));
    assert_eq!(analysis.decode.unwrap().pulls, 2);
}

#[cfg(feature = "backend-llamacpp")]
#[test]
#[ignore = "requires pinned Qwen or Llama PIO_TEST_MODEL with single digit and dash tokens"]
fn strict_choice_after_a_long_forced_run_preserves_the_context() {
    use gen2::{
        Runtime, Session, advanced::generation::GrammarSpec, model::ThinkingMode,
        output::FinishReason, planning::NativePhase,
    };
    let runtime = Runtime::builder().execution_history(3).build().unwrap();
    let model = runtime
        .load_with(std::env::var_os("PIO_TEST_MODEL").unwrap())
        .gpu_layers(0)
        .context(2048)
        .load()
        .unwrap();
    let prefix = "1-".repeat(12);
    let suffix = "-2".repeat(6);
    let pattern = format!("{prefix}[0-9]{suffix}");
    let generate = |limit| {
        let mut session = Session::new();
        let reply = model
            .turn(&mut session)
            .user("Write the permitted number with 7 in the middle.")
            .grammar(GrammarSpec::Regex(pattern.clone()))
            .unwrap()
            .reasoning(ThinkingMode::Off)
            .max_tokens(limit)
            .greedy()
            .run()
            .unwrap();
        let report = reply.execution_report().unwrap();
        let analysis = released_analysis(&runtime, report.request_id);
        assert_eq!(
            report.completion_tokens.unwrap() as usize,
            reply.text().len()
        );
        (reply.text(), reply.finish_reason().clone(), analysis)
    };
    let (text, finish, full) = generate(64);
    assert_eq!(finish, FinishReason::Stop);
    let choice = text
        .strip_prefix(&prefix)
        .unwrap()
        .strip_suffix(&suffix)
        .unwrap();
    assert_eq!(choice.len(), 1);
    assert!(choice.as_bytes()[0].is_ascii_digit());
    let (cut, finish, truncated) = generate(prefix.len() + 2);
    assert_eq!(finish, FinishReason::Length);
    assert_eq!(cut, text[..prefix.len() + 2]);
    assert_eq!(
        truncated.native[&NativePhase::Decode].submitted_tokens,
        Some((prefix.len() + 2) as u64)
    );
    let optimized = cfg!(feature = "llama-grammar-lookahead");
    let expected = if optimized {
        prefix.len()
    } else {
        text.len() - 1
    };
    assert_eq!(
        full.native[&NativePhase::Decode].submitted_tokens,
        Some(expected as u64)
    );
    assert_eq!(
        full.native[&NativePhase::Sampling].calls,
        if optimized { 2 } else { text.len() as u64 }
    );
    #[cfg(feature = "llama-grammar-lookahead")]
    {
        assert_eq!(
            full.native[&NativePhase::ForcedToken].calls,
            text.len() as u64 - 2
        );
        assert_eq!(
            truncated.native[&NativePhase::ForcedToken].calls,
            cut.len() as u64 - 2
        );
        assert!(full.native.contains_key(&NativePhase::GrammarPreview));
        assert!(full.to_string().contains("Native forced_token"));
    }
    println!("branch output {text}");
}
