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
    let model = Runtime::new()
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
