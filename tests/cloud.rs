#![cfg(feature = "backend-external-api")]
use gen2::{
    Event, Runtime, Session, ToolChoice, ToolDefinition, ToolSet,
    cloud::{Effort, Options, Pricing},
    output::FinishReason,
};
use mockito::{Matcher, Server};
use serde_json::{Value, json};

fn stream(data: &[Value]) -> String {
    data.iter().map(|v| format!("data: {v}\n\n")).collect()
}
fn tools() -> ToolSet {
    ToolSet::new().with(
        ToolDefinition::new("lookup")
            .schema(json!({"type":"object","properties":{"key":{"type":"integer"}}})),
    )
}
fn chunk(d: Value, finish: &str) -> Value {
    json!({"choices":[{"delta":d,"finish_reason":if finish.is_empty(){None}else{Some(finish)}}]})
}
#[test]
fn parallel_chat_calls_and_usage_trailer() {
    let mut server = Server::new();
    let req=server.mock("POST","/v1/chat/completions")
        .match_body(Matcher::PartialJson(json!({"tool_choice":"required","max_completion_tokens":32,"stream_options":{"include_usage":true},"tools":[{"function":{"name":"lookup","parameters":{"type":"object"}}}]})))
        .with_body(stream(&[
            chunk(json!({"tool_calls":[{"index":0,"id":"a","function":{"name":"lookup","arguments":"{\"key\":"}},{"index":1,"id":"b","function":{"name":"lookup","arguments":"{\"key\":2}"}}]}),""),
            chunk(json!({"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]}),"tool_calls"),
            json!({"choices":[],"usage":{"prompt_tokens":8,"completion_tokens":4}}),
        ])+"data: [DONE]\n\n").create();
    let runtime = Runtime::new().unwrap();
    let model = runtime
        .openai()
        .base_url(format!("{}/v1", server.url()))
        .model("test")
        .options(Options {
            include_usage: true,
            completion_tokens: true,
            ..Default::default()
        })
        .connect()
        .unwrap();
    assert!(model.capabilities().tools);
    let mut session = Session::new().with_tools(tools());
    let mut events = model
        .turn(&mut session)
        .user("lookup")
        .max_tokens(32)
        .tool_choice(ToolChoice::Required)
        .stream()
        .unwrap();
    let parts = events.by_ref().map(Result::unwrap).collect::<Vec<_>>();
    let result = events.finish().unwrap();
    assert_eq!(
        parts
            .iter()
            .filter(|x| matches!(x, Event::ToolCallArgumentsDelta { .. }))
            .count(),
        3
    );
    assert_eq!(result.finish_reason(), &FinishReason::ToolCall);
    assert_eq!(result.tool_calls()[0].arguments(), &json!({"key":1}));
    assert_eq!(result.tool_calls()[1].id().as_str(), "b");
    assert_eq!(result.usage().total_tokens(), 12);
    assert_eq!(
        result.estimated_cost_usd(Pricing {
            input: 1.,
            output: 2.
        }),
        Some(0.000016)
    );
    req.assert();
}
#[test]
fn messages_round_trip_and_cached_tokens() {
    let mut server = Server::new();
    let a=server.mock("POST","/messages").match_header("x-api-key","secret")
        .match_body(Matcher::PartialJson(json!({"tool_choice":{"type":"tool","name":"lookup"},"tools":[{"name":"lookup","input_schema":{"type":"object"}}]})))
        .with_body(stream(&[
            json!({"type":"message_start","message":{"usage":{"input_tokens":8,"cache_read_input_tokens":9}}}),
            json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","name":"lookup","id":"abc","input":{}}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"key\":3}"}}),
            json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":5}}),
            json!({"type":"message_stop"})
        ])).create();
    let model = Runtime::new()
        .unwrap()
        .anthropic()
        .base_url(server.url())
        .model("test")
        .api_key("secret")
        .connect()
        .unwrap();
    let mut session = Session::new().with_tools(tools());
    let r = model
        .turn(&mut session)
        .user("go")
        .tool_choice(ToolChoice::named("lookup"))
        .run()
        .unwrap();
    assert_eq!(r.usage().total_tokens(), 22);
    a.assert();
    session.push_tool_result(r.tool_calls()[0].id(), "blue");
    let b=server.mock("POST","/messages").match_body(Matcher::PartialJson(json!({"messages":[
        {"role":"user","content":"go"},{"role":"assistant","content":[{"type":"tool_use","id":"abc","input":{"key":3}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"abc","content":"blue"}]}]})))
        .with_body(stream(&[json!({"type":"content_block_delta","delta":{"text":"ok"}}),json!({"type":"message_stop"})])).create();
    assert_eq!(
        model
            .turn(&mut session)
            .tool_choice(ToolChoice::None)
            .run()
            .unwrap()
            .text(),
        "ok"
    );
    b.assert();
}
#[test]
fn responses_schema_and_retry() {
    #[derive(serde::Deserialize, gen2::schemars::JsonSchema)]
    struct Reply {
        value: usize,
    }
    let mut server = Server::new();
    let first = server
        .mock("POST", "/responses")
        .with_status(429)
        .with_header("retry-after", "0")
        .expect(1)
        .create();
    let next=server.mock("POST","/responses").match_body(Matcher::PartialJson(json!({
        "store":false,"text":{"format":{"type":"json_schema","strict":true,"schema":{"required":["value"],"additionalProperties":false}}},
        "reasoning":{"effort":"low"},"input":[{"role":"user","content":"get"}]})))
        .with_body(stream(&[json!({"type":"response.output_text.delta","delta":"{\"value\":9}"}),json!({"type":"response.completed","response":{"usage":{"input_tokens":10,"output_tokens":5}}})])).expect(1).create();
    let model = Runtime::new()
        .unwrap()
        .responses()
        .base_url(server.url())
        .model("test")
        .options(Options {
            effort: Some(Effort::Low),
            retries: 1,
            ..Default::default()
        })
        .connect()
        .unwrap();
    assert_eq!(
        model.generate("get").structured::<Reply>().unwrap().value,
        9
    );
    first.assert();
    next.assert();
}
#[test]
fn gemini_schema_and_usage() {
    let mut server = Server::new();
    let req=server.mock("POST","/models/g:streamGenerateContent?alt=sse").match_header("x-goog-api-key","test")
        .match_body(Matcher::PartialJson(json!({"generationConfig":{"responseJsonSchema":{"type":"object"},"responseMimeType":"application/json"},"systemInstruction":{"parts":[{"text":"describe"}]}})))
        .with_body(stream(&[json!({"candidates":[{"content":{"parts":[{"text":"{}"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":12,"candidatesTokenCount":7,"thoughtsTokenCount":3}})])).create();
    let model = Runtime::new()
        .unwrap()
        .gemini()
        .base_url(server.url())
        .model("g")
        .api_key("test")
        .connect()
        .unwrap();
    let mut s = Session::new().with_system("describe");
    let r = model
        .turn(&mut s)
        .user("go")
        .provider_schema(json!({"type":"object"}))
        .unwrap()
        .run()
        .unwrap();
    assert_eq!(r.usage().total_tokens(), 22);
    assert_eq!(r.text(), "{}");
    req.assert();
}
#[test]
fn interrupted_calls_never_execute_or_retry() {
    for args in ["{", "{}"] {
        let mut server = Server::new();
        let req=server.mock("POST","/chat/completions").with_body(stream(&[chunk(json!({"tool_calls":[{"index":0,"id":"c","function":{"name":"lookup","arguments":args}}]}),"")])).expect(1).create();
        let model = Runtime::new()
            .unwrap()
            .openai()
            .base_url(server.url())
            .model("t")
            .options(Options {
                retries: 2,
                ..Default::default()
            })
            .connect()
            .unwrap();
        let mut session = Session::new().with_tools(tools());
        assert!(model.turn(&mut session).user("go").run().is_err());
        req.assert();
    }
}

#[test]
fn signed_gemini_call_replays_only_to_the_original_session_and_model() {
    let mut server = Server::new();
    let path = "/models/g:streamGenerateContent?alt=sse";
    let first = server
        .mock("POST", path)
        .match_body(Matcher::PartialJson(json!({
            "toolConfig":{"functionCallingConfig":{"mode":"ANY"}},
            "tools":[{"functionDeclarations":[{"name":"lookup"}]}]
        })))
        .with_body(stream(&[json!({"candidates":[{"content":{"parts":[
        {"functionCall":{"name":"lookup","args":{"key":1}},"thoughtSignature":"private-signature"}
    ]},"finishReason":"STOP"}]})]))
        .create();
    let model = Runtime::new()
        .unwrap()
        .gemini()
        .base_url(server.url())
        .model("g")
        .connect()
        .unwrap();
    let mut s = Session::new().with_tools(tools());
    let r = model
        .turn(&mut s)
        .user("go")
        .tool_choice(ToolChoice::Required)
        .run()
        .unwrap();
    first.assert();
    let id = r.tool_calls()[0].id();
    s.push_tool_result(id, "answer");
    assert!(
        !serde_json::to_string(&s)
            .unwrap()
            .contains("private-signature")
    );
    assert!(!format!("{s:?}").contains("private-signature"));
    let second=server.mock("POST",path).match_body(Matcher::PartialJson(json!({"contents":[
        {"role":"user"},{"role":"model","parts":[{"thoughtSignature":"private-signature"}]},
        {"role":"user","parts":[{"functionResponse":{"name":"lookup","response":{"result":"answer"}}}]}
    ]}))).with_body(stream(&[json!({"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]})])).create();
    assert_eq!(model.turn(&mut s).run().unwrap().text(), "ok");
    second.assert();
    let other = Runtime::new()
        .unwrap()
        .gemini()
        .base_url(server.url())
        .model("g")
        .connect()
        .unwrap();
    let third = server
        .mock("POST", path)
        .match_body(Matcher::AllOf(vec![
            Matcher::Regex("check".into()),
            Matcher::Regex("functionCall".into()),
        ]))
        .match_request(|req| !req.utf8_lossy_body().unwrap().contains("private-signature"))
        .with_body(stream(&[
            json!({"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}),
        ]))
        .create();
    assert_eq!(other.turn(&mut s).user("check").run().unwrap().text(), "ok");
    third.assert();
}

#[test]
fn no_replay_of_nontransient_failures_or_unknown_billing() {
    let mut server = Server::new();
    let failure = server
        .mock("POST", "/messages")
        .with_status(401)
        .expect(1)
        .create();
    let model = Runtime::new()
        .unwrap()
        .anthropic()
        .base_url(server.url())
        .model("test")
        .options(Options {
            retries: 2,
            ..Default::default()
        })
        .connect()
        .unwrap();
    assert!(model.generate("get").run().is_err());
    failure.assert();
    let ok = server
        .mock("POST", "/messages")
        .with_body(stream(&[json!({"type":"message_stop"})]))
        .create();
    let r = model.generate("go").run().unwrap();
    assert_eq!(
        r.estimated_cost_usd(Pricing {
            input: 1.,
            output: 2.
        }),
        None
    );
    ok.assert();
}

#[test]
fn chat_schema_and_provider_length_beat_chunk_counts() {
    let mut server = Server::new();
    let req=server.mock("POST","/chat/completions").match_body(Matcher::PartialJson(json!({
        "response_format":{"type":"json_schema","json_schema":{"strict":true,"schema":{"type":"object"}}}
    }))).with_body(stream(&[chunk(json!({"content":"{"}),""),chunk(json!({}),"length")])).create();
    let model = Runtime::new()
        .unwrap()
        .openai()
        .base_url(server.url())
        .model("x")
        .options(Options {
            native_schema: true,
            ..Default::default()
        })
        .connect()
        .unwrap();
    let mut s = Session::new();
    let r = model
        .turn(&mut s)
        .user("go")
        .provider_schema(json!({"type":"object"}))
        .unwrap()
        .max_tokens(128)
        .run()
        .unwrap();
    assert_eq!(r.finish_reason(), &FinishReason::Length);
    req.assert();
}

#[test]
fn malformed_or_unoffered_calls_are_never_published() {
    for (name, args) in [
        ("lookup", "{"),
        ("unknown", "{}"),
        ("lookup", "{\"key\":1,\"key\":2}"),
    ] {
        let mut server = Server::new();
        let req=server.mock("POST","/chat/completions").with_body(stream(&[chunk(json!({"tool_calls":[{"index":0,"id":"c","function":{"name":name,"arguments":args}}]}),"tool_calls")])).create();
        let model = Runtime::new()
            .unwrap()
            .openai()
            .base_url(server.url())
            .model("t")
            .connect()
            .unwrap();
        let mut s = Session::new().with_tools(tools());
        assert!(model.turn(&mut s).user("go").run().is_err());
        req.assert();
    }
}

#[cfg(feature = "agent")]
#[test]
fn agent_uses_the_same_tool_protocol() {
    use gen2::agent::{Agent, FunctionTool, ToolOutput};
    #[derive(serde::Deserialize, gen2::schemars::JsonSchema)]
    struct Args {
        key: u32,
    }
    let mut server = Server::new();
    let a=server.mock("POST","/chat/completions").match_body(Matcher::PartialJson(json!({"tools":[{"function":{"name":"lookup"}}]})))
        .with_body(stream(&[chunk(json!({"tool_calls":[{"index":0,"id":"a","function":{"name":"lookup","arguments":"{\"key\":3}"}}]}),"tool_calls")])).expect(1).create();
    let b=server.mock("POST","/chat/completions").match_body(Matcher::PartialJson(json!({"messages":[{"role":"user"},{"role":"assistant","tool_calls":[{"id":"a"}]},{"role":"tool","tool_call_id":"a","content":"3"}]})))
        .with_body(stream(&[chunk(json!({"content":"found"}),"stop")])).expect(1).create();
    let model = Runtime::new()
        .unwrap()
        .openai()
        .base_url(server.url())
        .model("test")
        .connect()
        .unwrap();
    let tool = FunctionTool::new("lookup", "read", |_ctx, a: Args| async move {
        Ok(ToolOutput::from(a.key.to_string()))
    });
    let mut s = Session::new();
    let r = Agent::on(&model, &mut s)
        .add_tool(tool)
        .max_steps(3)
        .goal("go")
        .unwrap();
    assert_eq!(r.text, "found");
    a.assert();
    b.assert();
}

/// Explicitly run with a trusted endpoint, key and supported model. May incur charges.
#[test]
#[ignore = "requires a live provider and explicit authorization to send a test prompt"]
fn live_provider_schema() {
    use std::env::var;
    let rt = Runtime::new().unwrap();
    let builder = match var("GEN2_CLOUD_PROVIDER").unwrap().as_str() {
        "openai" => rt.openai(),
        "responses" => rt.responses(),
        "gemini" => rt.gemini(),
        "anthropic" => rt.anthropic(),
        _ => panic!("unknown GEN2_CLOUD_PROVIDER"),
    };
    let model = builder
        .base_url(var("GEN2_CLOUD_ROOT").unwrap())
        .model(var("GEN2_CLOUD_MODEL").unwrap())
        .api_key(var("GEN2_CLOUD_KEY").unwrap())
        .options(Options {
            native_schema: true,
            ..Default::default()
        })
        .connect()
        .unwrap();
    let mut session = Session::new();
    let reply = model
        .turn(&mut session)
        .user("Return the integer sum of 2 and 3 as the field sum.")
        .provider_schema(
            json!({"type":"object","properties":{"sum":{"type":"integer"}},
            "required":["sum"],"additionalProperties":false}),
        )
        .unwrap()
        .max_tokens(1024)
        .run()
        .unwrap();
    assert_eq!(reply.finish_reason(), &FinishReason::Stop);
    assert_eq!(
        serde_json::from_str::<Value>(&reply.text()).unwrap(),
        json!({"sum":5})
    );
}
