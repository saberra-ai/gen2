use crate::{
    Message, Model, Runtime, Session, ToolDefinition, ToolSet, ValidationError,
    generation::ThinkingMode, output::FinishReason,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs::File, io::Write, path::PathBuf};

#[derive(Deserialize)]
struct Input {
    id: String,
    task: String,
    split: String,
    expected: Value,
    system: Option<String>,
    #[serde(default)]
    history: Vec<(String, String)>,
    input: String,
}

#[derive(Deserialize, Serialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct Evidence {
    seats: Option<u32>,
    source: Option<String>,
}

fn rejected(error: ValidationError) -> Value {
    let status = match error.response() {
        Some(r) if *r.finish_reason() == FinishReason::Cancelled => "cancelled",
        Some(_) => "invalid",
        None if matches!(error, ValidationError::Generation(_)) => "failed",
        None => "refused",
    };
    json!({"status":status})
}

fn answer(model: &Model, case: Input) -> Value {
    let mut session = Session::new();
    if let Some(system) = case.system {
        session.set_system(system);
    }
    for (user, reply) in case.history {
        session.push_user(user);
        session.push(Message::assistant_structured(reply, None));
    }
    let turn = model
        .turn(&mut session)
        .user(case.input)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(128)
        .full_context();
    let value = match case.task.as_str() {
        "Assistant" => match turn.run() {
            Ok(r) if *r.finish_reason() == FinishReason::Stop => json!(r.text().trim()),
            Ok(r) if *r.finish_reason() == FinishReason::Cancelled => {
                return json!({"status":"cancelled"});
            }
            Ok(_) => return json!({"status":"invalid"}),
            Err(_) => return json!({"status":"failed"}),
        },
        "Extraction" => match turn.validated_json::<Evidence>() {
            Ok(result) => crate::types::unique_json(&result.response().text()).unwrap(),
            Err(error) => return rejected(error),
        },
        "Tools" => {
            let tools = ToolSet::new().with(ToolDefinition::new("lookup").schema(json!({
                "type":"object", "properties":{"id":{"type":"integer","minimum":1}},
                "required":["id"],"additionalProperties":false
            })));
            let result = match turn.tools_override(tools).validated_tools() {
                Ok(result) => result,
                Err(error) => return rejected(error),
            };
            match result.value().as_slice() {
                [] if !result.response().text().trim().is_empty() => Value::Null,
                [call] => json!({"name":call.name(), "arguments":call.arguments()}),
                _ => return json!({"status":"invalid"}),
            }
        }
        _ => panic!("unrecognized fixture task"),
    };
    json!({"status":"completed","value":value})
}

#[test]
#[ignore = "requires PIO_TEST_MODEL and a new GEN2_QUALITY_RUN path"]
fn local_quality_fixture() {
    let path = PathBuf::from(std::env::var_os("PIO_TEST_MODEL").unwrap());
    let output = PathBuf::from(std::env::var_os("GEN2_QUALITY_RUN").unwrap());
    let digest = super::artifact_digest(&path).unwrap();
    let runtime = Runtime::builder().max_active_sessions(1).build().unwrap();
    let request = runtime.load_with(&path).context(2048);
    let (run, _) = measure(&path, digest, &request);
    let mut file = File::create_new(output).unwrap();
    file.write_all(&serde_json::to_vec(&run).unwrap()).unwrap();
}

const CASES: &str = include_str!("../../benches/fixtures/quality/v1.jsonl");

fn measure(
    path: &std::path::Path,
    digest: [u8; 32],
    request: &super::Request,
) -> (Value, crate::Result<Model>) {
    let meta = crate::bundle::gguf::parse_gguf_metadata(path).unwrap();
    let template = meta.chat_template.expect("expected embedded template");
    let preview = request.explain().unwrap();
    let mut run = json!({"variant":{
        "sha256":hex::encode(digest),
        "template_sha256":hex::encode(Sha256::digest(template.as_bytes())),
        "quantization":preview.candidates[0].quantization,
        "reasoning":"off","backend":"llama.cpp","context":2048,"sampling":"greedy","max_tokens":128,
        "native_revision":option_env!("GEN2_LLAMA_REVISION"),
    }, "answers":{}});
    let model = request.load();
    for line in CASES.lines() {
        let case: Input = serde_json::from_str(line).unwrap();
        let key = case.id.clone();
        assert!(
            run["answers"].get(&key).is_none(),
            "duplicate fixture ID {key}"
        );
        run["answers"][key] = match &model {
            Ok(model) => answer(model, case),
            Err(_) => json!({"status":"refused"}),
        };
    }
    (run, model)
}

mod reviewed;
