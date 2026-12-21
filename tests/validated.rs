#![cfg(all(feature = "backend-external-api", feature = "validation"))]

use gen2::{
    Runtime, Session, ToolChoice, ToolDefinition, ToolSet, ValidationError, ValidationFailure,
    output::FinishReason,
};
use serde_json::json;

fn provider(content: &str) -> (mockito::ServerGuard, gen2::Model) {
    let mut server = mockito::Server::new();
    server
        .mock("GET", "/v1/models")
        .with_body(r#"{"data":[]}"#)
        .expect_at_least(0)
        .create();
    let event = json!({"choices":[{"index":0,"delta":{"content":content},"finish_reason":"stop"}]});
    server
        .mock("POST", "/v1/chat/completions")
        .with_header("content-type", "text/event-stream")
        .with_body(format!("data: {event}\n\ndata: [DONE]\n\n"))
        .expect_at_least(0)
        .create();
    let model = Runtime::builder()
        .execution_history(4)
        .build()
        .unwrap()
        .openai()
        .base_url(format!("{}/v1", server.url()))
        .model("m")
        .connect()
        .unwrap();
    (server, model)
}

#[test]
fn required_plain_text_is_rejected_without_losing_the_terminal_response() {
    let (_server, model) = provider("just text");
    let mut session = Session::new();
    session.set_tools(ToolSet::new().with(ToolDefinition::new("read")));
    let err = model
        .turn(&mut session)
        .user("read")
        .tool_choice(ToolChoice::Required)
        .validated_tools()
        .unwrap_err();
    assert_eq!(err.failure_kind(), gen2::FailureKind::ValidationRejected);
    assert_eq!(err.reason(), Some(ValidationFailure::MissingCall));
    assert_eq!(err.response().unwrap().finish_reason, FinishReason::Stop);
    assert_eq!(err.response().unwrap().text(), "just text");
}

#[test]
fn remote_references_are_rejected_before_staging() {
    let (_server, model) = provider("ignored");
    let mut session = Session::new();
    let tools = ToolSet::new()
        .with(ToolDefinition::new("read").schema(json!({"$ref":"https://invalid.example/schema"})));
    let err = model
        .turn(&mut session)
        .user("read")
        .tools_override(tools)
        .validated_tools()
        .unwrap_err();
    assert_eq!(err.failure_kind(), gen2::FailureKind::InvalidRequest);
    assert!(matches!(err, ValidationError::UnsupportedSchema));
    assert!(session.messages().is_empty());
}

#[test]
fn strict_request_on_unqualified_model_does_not_fall_back_to_a_prompt() {
    let (_server, model) = provider(r#""valid""#);
    let mut session = Session::new();
    let err = model
        .turn(&mut session)
        .user("read")
        .max_tokens(8)
        .validated_json::<String>()
        .unwrap_err();
    assert_eq!(err.failure_kind(), gen2::FailureKind::Unsupported);
    assert!(matches!(
        err,
        ValidationError::Generation(gen2::Error::Unsupported(_))
    ));
    assert!(session.messages().is_empty());
    let response = model.turn(&mut session).user("read").run().unwrap();
    let schema = gen2::RequestSchema::<String>::new().unwrap();
    let err = response.validate_request(&schema).unwrap_err();
    assert_eq!(err.reason(), Some(ValidationFailure::Context));
    assert_eq!(err.response().unwrap().text(), r#""valid""#);
}

#[test]
fn prepared_tools_withhold_terminal_success_and_keep_the_effective_contract() {
    use gen2::planning::{ValidationKind, ValidationOutcome};
    let (_server, model) = provider("provisional data");
    let mut session = Session::new();
    let turn = model
        .turn(&mut session)
        .user("private request")
        .tools_override(ToolSet::new().with(ToolDefinition::new("private_tool")))
        .tool_choice(ToolChoice::named("private_tool"));
    let id = turn.request_id().unwrap();
    let prepared = turn.prepare_tools().unwrap();
    let mut stream = prepared.stream().unwrap();
    let mut text = String::new();
    for event in stream.by_ref() {
        match event.unwrap() {
            gen2::Event::TextDelta(delta) => text.push_str(&delta),
            gen2::Event::Finished(_) => panic!("unchecked terminal event"),
            _ => {}
        }
    }
    assert_eq!(text, "provisional data");
    let runtime = model.runtime();
    assert_eq!(
        runtime
            .explain_analyze(id)
            .unwrap()
            .validation
            .unwrap()
            .outcome,
        ValidationOutcome::Pending
    );
    let error = stream.finish().unwrap_err();
    assert_eq!(error.reason(), Some(ValidationFailure::MissingCall));
    assert_eq!(error.response().unwrap().text(), text);
    assert_eq!(session.messages().len(), 2);
    let analysis = runtime.explain_analyze(id).unwrap();
    let report = analysis.validation.unwrap();
    assert_eq!(report.kind, ValidationKind::Tools);
    assert_eq!(
        report.outcome,
        ValidationOutcome::Rejected(ValidationFailure::MissingCall)
    );
    assert!(report.check_us.is_some());
    assert_eq!(analysis.report.outcome, gen2::planning::Outcome::Stop);
    let data = serde_json::to_string(&analysis).unwrap();
    assert!(!data.contains("private") && !data.contains(&text));
    assert!(analysis.to_string().contains("MissingCall"));
}

#[test]
fn draining_provisional_events_without_finish_does_not_count_as_validation() {
    use gen2::planning::ValidationOutcome;
    let (_server, model) = provider("partial");
    let mut session = Session::new();
    let turn = model.turn(&mut session).user("hi");
    let id = turn.request_id().unwrap();
    let mut stream = turn.prepare_tools().unwrap().stream().unwrap();
    for event in stream.by_ref() {
        event.unwrap();
    }
    drop(stream);
    let checked = model
        .runtime()
        .explain_analyze(id)
        .unwrap()
        .validation
        .unwrap();
    assert_eq!(checked.outcome, ValidationOutcome::Skipped);
    assert_eq!(checked.check_us, None);
}

#[cfg(feature = "tokio")]
#[tokio::test]
async fn async_prepared_stream_drains_and_validates_once() {
    use futures::StreamExt;
    let (_server, model) = tokio::task::spawn_blocking(|| provider("ordinary"))
        .await
        .unwrap();
    let mut session = Session::new();
    let turn = model.turn(&mut session).user("hi");
    let id = turn.request_id().unwrap();
    let mut stream = turn.prepare_tools().unwrap().stream_async().await.unwrap();
    assert!(matches!(
        stream.next().await.unwrap().unwrap(),
        gen2::Event::TextDelta(_)
    ));
    let result = stream.finish().await.unwrap();
    assert!(result.value().is_empty());
    assert_eq!(result.response().text(), "ordinary");
    assert_eq!(session.messages().len(), 2);
    assert_eq!(
        model
            .runtime()
            .explain_analyze(id)
            .unwrap()
            .validation
            .unwrap()
            .outcome,
        gen2::planning::ValidationOutcome::Accepted
    );
}

#[cfg(feature = "tokio")]
#[tokio::test]
async fn prepared_async_cancellation_rejects_the_partial_and_leaves_fresh_input_unstaged() {
    use gen2::planning::{Measurement, ValidationOutcome};
    let (_server, model) = tokio::task::spawn_blocking(|| provider("ordinary"))
        .await
        .unwrap();
    let mut session = Session::new();
    let turn = model.turn(&mut session).user("not dispatched");
    let id = turn.request_id().unwrap();
    let prepared = turn.prepare_tools().unwrap();
    prepared.canceller().cancel();
    let error = prepared.run_async().await.unwrap_err();
    assert_eq!(
        error.response().unwrap().finish_reason,
        FinishReason::Cancelled
    );
    assert_eq!(error.reason(), Some(ValidationFailure::Incomplete));
    assert!(session.messages().is_empty());
    let analysis = model.runtime().explain_analyze(id).unwrap();
    assert_eq!(
        analysis.validation.unwrap().outcome,
        ValidationOutcome::Rejected(ValidationFailure::Incomplete)
    );
    assert_eq!(
        Measurement::validated_json(&analysis, true, 0, 0, None),
        None
    );
}
