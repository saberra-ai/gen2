#![cfg(feature = "backend-llamacpp")]

use gen2::{
    Error, Runtime, Session, ToolChoice, ToolDefinition, ToolSet,
    model::{CapabilityError, RequestCapabilities as Caps, RequestSupport},
};

#[test]
#[ignore = "requires a text-only PIO_TEST_MODEL GGUF"]
fn strict_preflight_uses_loaded_features_and_never_stages_or_restores() {
    let runtime = Runtime::new().unwrap();
    let model = runtime
        .load(std::env::var("PIO_TEST_MODEL").unwrap())
        .unwrap();
    let mut session = Session::new();
    let strict = Caps::EXACT_CONTEXT | Caps::GRAMMAR | Caps::REQUEST_SCHEMA;
    assert_eq!(
        model.check_request(strict).unwrap(),
        RequestSupport::Supported
    );
    for feature in [
        Caps::IMAGES,
        Caps::AUDIO,
        Caps::VIDEO,
        Caps::MICROPHONE,
        Caps::SPEECH,
        Caps::SPECULATION,
        Caps::REQUIRED_TOOL,
        Caps::NAMED_TOOL,
    ] {
        assert!(
            matches!(
                model.check_request(feature).unwrap(),
                RequestSupport::Unsupported(CapabilityError::Missing(_))
            ),
            "{feature:?}"
        );
    }
    let turn = model
        .turn(&mut session)
        .user("private")
        .image("unused")
        .max_tokens(32)
        .full_context();
    assert!(matches!(
        turn.check_request().unwrap(),
        RequestSupport::Unsupported(CapabilityError::Incompatible(_))
    ));
    assert!(matches!(
        turn.run(),
        Err(Error::Capability(CapabilityError::Incompatible(_)))
    ));
    assert!(session.messages().is_empty());
    let schema = gen2::RequestSchema::<String>::new().unwrap();
    session.set_tools(ToolSet::new().with(ToolDefinition::new("read")));
    let turn = model
        .turn(&mut session)
        .user("select")
        .max_tokens(32)
        .request_schema(&schema)
        .unwrap()
        .full_context();
    assert!(matches!(
        turn.check_request().unwrap(),
        RequestSupport::Unsupported(CapabilityError::Incompatible(_))
    ));
    assert_eq!(
        turn.tool_choice(ToolChoice::None).check_request().unwrap(),
        RequestSupport::Supported
    );
    assert!(session.messages().is_empty());
    runtime.evict(&model).unwrap();
    assert_eq!(
        model.check_request(strict).unwrap(),
        RequestSupport::RequiresLoad
    );
    assert_eq!(runtime.stats().resident_models, 0);
}
