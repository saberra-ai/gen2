//! Translate the canonical transcript into provider-native content and tools.
use crate::backend::common::grammar::GrammarSpec;
use crate::{ToolChoice, cloud::CloudTurn, engine::ExecError, generation::GenSpec};
use serde_json::{Value as V, json};

fn schema(mut v: V, strict: bool) -> V {
    fn normalize(v: &mut V, strict: bool) {
        let Some(o) = v.as_object_mut() else { return };
        o.remove("$schema");
        if o.get("type").and_then(V::as_str) == Some("object") || o.contains_key("properties") {
            o.entry("additionalProperties").or_insert(json!(false));
            if strict && let Some(props) = o.get("properties").and_then(V::as_object) {
                let keys = props.keys().collect::<Vec<_>>();
                o.insert("required".into(), json!(keys));
            }
        }
        for key in ["properties", "$defs", "definitions"] {
            if let Some(children) = o.get_mut(key).and_then(V::as_object_mut) {
                for child in children.values_mut() {
                    normalize(child, strict);
                }
            }
        }
        for key in ["items", "additionalProperties"] {
            if let Some(c) = o.get_mut(key) {
                normalize(c, strict);
            }
        }
        for key in ["oneOf", "anyOf", "allOf", "prefixItems"] {
            if let Some(a) = o.get_mut(key).and_then(V::as_array_mut) {
                for c in a {
                    normalize(c, strict);
                }
            }
        }
    }
    normalize(&mut v, strict);
    v
}

fn transcript(format: &str, messages: &[V], turn: &CloudTurn) -> Result<Vec<V>, ExecError> {
    let mut out = vec![];
    let mut names = std::collections::HashMap::new();
    let mut results = false;
    for m in messages {
        let role = m["role"].as_str().unwrap_or("");
        let text = &m["content"];
        if let Some(calls) = m["tool_calls"].as_array() {
            let mut blocks = vec![];
            for c in calls {
                let id = &c["id"];
                let f = &c["function"];
                let name = &f["name"];
                names.insert(id.as_str().unwrap_or(""), name);
                let args = serde_json::from_str::<V>(f["arguments"].as_str().unwrap_or(""))
                    .map_err(|_| ExecError::InvalidArg("invalid tool history"))?;
                let mut replay = turn.replay.get(id.as_str().unwrap_or(""));
                match format {
                    "responses" => {
                        out.append(&mut replay);
                        out.push(json!({
                            "type":"function_call", "call_id":id,
                            "name":name, "arguments":f["arguments"]
                        }));
                    }
                    "anthropic" => {
                        blocks.append(&mut replay);
                        blocks.push(json!({
                            "type":"tool_use","id":id,"name":name,"input":args
                        }));
                    }
                    _ => {
                        let mut block = json!({"functionCall":{"name":name,"args":args,"id":id}});
                        if let Some(sig) = replay.pop() {
                            block["thoughtSignature"] = sig;
                        }
                        blocks.push(block);
                    }
                }
            }
            match format {
                "anthropic" => out.push(json!({"role":"assistant","content":blocks})),
                "gemini" => out.push(json!({"role":"model","parts":blocks})),
                _ => {}
            }
        } else if role == "tool" {
            let id = &m["tool_call_id"];
            let name = names
                .get(id.as_str().unwrap_or(""))
                .ok_or(ExecError::InvalidArg("orphan tool result"))?;
            if format == "responses" {
                out.push(json!({"type":"function_call_output","call_id":id,"output":text}));
                continue;
            }
            let (key, block) = if format == "anthropic" {
                (
                    "content",
                    json!({"type":"tool_result","tool_use_id":id,"content":text}),
                )
            } else {
                (
                    "parts",
                    json!({"functionResponse":{"id":id,"name":name,"response":{"result":text}}}),
                )
            };
            if results {
                out.last_mut().unwrap()[key]
                    .as_array_mut()
                    .unwrap()
                    .push(block);
            } else {
                out.push(json!({"role":"user", (key):[block]}));
            }
        } else if format == "responses" {
            out.push(m.clone());
        } else if role != "system" {
            if format == "anthropic" {
                out.push(m.clone());
            } else {
                let role = if role == "assistant" { "model" } else { "user" };
                out.push(json!({"role":role,"parts":[{"text":text}]}));
            }
        }
        results = role == "tool";
    }
    Ok(out)
}

pub(super) fn build(
    format: &str,
    root: &str,
    mut body: V,
    spec: &GenSpec,
    turn: &CloudTurn,
) -> Result<(String, V), ExecError> {
    let opts = &turn.options;
    let mut tools = Vec::new();
    for def in &turn.tools {
        let mut f = json!({"name":def.name,"description":def.description});
        let mut params = def.input_schema.clone();
        if let Some(o) = params.as_object_mut() {
            o.remove("$schema");
        }
        match format {
            "anthropic" => f["input_schema"] = params,
            "gemini" => f["parametersJsonSchema"] = params,
            "responses" => {
                f["type"] = json!("function");
                f["parameters"] = params;
                f["strict"] = json!(false);
            }
            _ => {
                f["parameters"] = params;
                f = json!({"type":"function","function":f});
            }
        }
        tools.push(f);
    }
    let choice = match &turn.choice {
        ToolChoice::Tool(n) => match format {
            "anthropic" => json!({"type":"tool","name":n}),
            "responses" => json!({"type":"function","name":n}),
            "gemini" => json!({"mode":"ANY","allowedFunctionNames":[n]}),
            _ => json!({"type":"function","function":{"name":n}}),
        },
        ToolChoice::Required => match format {
            "anthropic" => json!({"type":"any"}),
            "gemini" => json!({"mode":"ANY"}),
            _ => json!("required"),
        },
        _ => V::Null,
    };
    let schema = match &spec.grammar {
        None => None,
        Some(GrammarSpec::JsonSchema(s)) if opts.native_schema => Some(if format == "gemini" {
            s.clone()
        } else {
            schema(s.clone(), format != "anthropic")
        }),
        _ => return Err(ExecError::InvalidArg("unsupported remote constraint")),
    };
    if let Some(p) = spec.top_p {
        body["top_p"] = json!(p);
    }
    let messages = body["messages"].take();
    let list = messages
        .as_array()
        .ok_or(ExecError::InvalidArg("expected messages"))?;
    let system = list
        .iter()
        .filter(|m| m["role"] == "system")
        .filter_map(|m| m["content"].as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let max = body.as_object_mut().unwrap().remove("max_tokens");
    let url = match format {
        "responses" => {
            body.as_object_mut().unwrap().remove("messages");
            body["input"] = V::Array(transcript(format, list, turn)?);
            body["store"] = json!(false);
            if !tools.is_empty() {
                body["include"] = json!(["reasoning.encrypted_content"]);
            }
            if let Some(n) = max {
                body["max_output_tokens"] = n;
            }
            if let Some(s) = schema {
                body["text"] = json!({"format":{"type":"json_schema","name":"output","strict":true,"schema":s}});
            }
            if let Some(e) = opts.effort {
                body["reasoning"] = json!({"effort":e});
            }
            if !body["stop"].is_null() || !body["seed"].is_null() {
                return Err(ExecError::InvalidArg(
                    "Responses does not support stop or seed",
                ));
            }
            format!("{root}/responses")
        }
        "anthropic" => {
            body["messages"] = V::Array(transcript(format, list, turn)?);
            body["max_tokens"] = max.unwrap_or(json!(4096));
            if !system.is_empty() {
                body["system"] = json!(system);
            }
            if let Some(stop) = body.as_object_mut().unwrap().remove("stop") {
                body["stop_sequences"] = stop;
            }
            body.as_object_mut().unwrap().remove("seed");
            if let Some(s) = schema {
                body["output_config"]["format"] = json!({"type":"json_schema","schema":s});
            }
            if let Some(e) = opts.effort {
                body["thinking"] = json!({"type":"adaptive"});
                body["output_config"]["effort"] = json!(e);
            }
            format!("{root}/messages")
        }
        "gemini" => {
            let model = body["model"].as_str().unwrap();
            let url = format!("{root}/models/{model}:streamGenerateContent?alt=sse");
            let mut cfg = json!({});
            for (k, n) in [
                ("temperature", "temperature"),
                ("top_p", "topP"),
                ("stop", "stopSequences"),
                ("seed", "seed"),
            ] {
                if !body[k].is_null() {
                    cfg[n] = body[k].take();
                }
            }
            if let Some(n) = max {
                cfg["maxOutputTokens"] = n;
            }
            if let Some(n) = spec.top_k {
                cfg["topK"] = json!(n);
            }
            if let Some(s) = schema {
                cfg["responseMimeType"] = json!("application/json");
                cfg["responseJsonSchema"] = s;
            }
            if let Some(e) = opts.effort {
                cfg["thinkingConfig"] = json!({"thinkingLevel":format!("{e:?}").to_uppercase()});
            }
            body = json!({"contents":transcript(format,list,turn)?,"generationConfig":cfg});
            if !system.is_empty() {
                body["systemInstruction"] = json!({"parts":[{"text":system}]});
            }
            url
        }
        _ => {
            body["messages"] = messages;
            if let Some(n) = max {
                body[if opts.completion_tokens || opts.effort.is_some() {
                    "max_completion_tokens"
                } else {
                    "max_tokens"
                }] = n;
            }
            if let Some(e) = opts.effort {
                body["reasoning_effort"] = json!(e);
            }
            if opts.include_usage {
                body["stream_options"] = json!({"include_usage":true});
            }
            if let Some(s) = schema {
                body["response_format"] = json!({"type":"json_schema","json_schema":{"name":"output","strict":true,"schema":s}});
            }
            format!("{root}/chat/completions")
        }
    };
    if !tools.is_empty() {
        if format == "gemini" {
            body["tools"] = json!([{"functionDeclarations":tools}]);
            if !choice.is_null() {
                body["toolConfig"]["functionCallingConfig"] = choice;
            }
        } else {
            body["tools"] = V::Array(tools);
            if !choice.is_null() {
                body["tool_choice"] = choice;
            }
        }
    }
    Ok((url, body))
}
