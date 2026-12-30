//! Cloud-specific v1 requests. Network access is available only through explicit calls.
use super::*;
use gen2::{
    ToolChoice, ToolSet,
    cloud::{Options, Pricing},
};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Endpoint {
    provider: String,
    base_url: String,
    model: String,
    #[serde(default)]
    api_key: String,
    #[serde(default)]
    options: Options,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Answer {
    id: String,
    result: String,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Request {
    prompt: Option<String>,
    allow_prompt_on_capacity: Option<Endpoint>,
    system: Option<String>,
    tools: ToolSet,
    tool_choice: Option<String>,
    results: Vec<Answer>,
    schema: Option<serde_json::Value>,
    pub(super) pricing: Option<Pricing>,
}

impl Request {
    pub(super) fn apply<'a>(self, mut turn: gen2::Turn<'a>) -> Result<gen2::Turn<'a>> {
        if let Some(s) = self.system {
            turn = turn.system_override(s);
        }
        for answer in self.results {
            turn = turn.message(gen2::Message::tool_result_for(answer.id, answer.result));
        }
        if let Some(p) = self.prompt {
            turn = turn.user(p);
        }
        let choice = match self.tool_choice.as_deref() {
            None | Some("auto") => ToolChoice::Auto,
            Some("none") => ToolChoice::None,
            Some("required") => ToolChoice::Required,
            Some(name) => ToolChoice::named(name),
        };
        turn = turn.tools_override(self.tools).tool_choice(choice);
        if let Some(schema) = self.schema {
            turn = turn.provider_schema(schema)?;
        }
        Ok(turn)
    }
}

/// # Safety
/// config must point to a NUL-terminated, readable UTF-8 JSON object.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gen2_v1_connect(config: *const c_char) -> Reply {
    boundary(|| {
        if !cfg!(feature = "external-api") {
            return Err(invalid("cloud backend disabled"));
        }
        let ep: Endpoint = serde_json::from_str(&unsafe { text(config) }?)
            .map_err(|_| invalid("invalid endpoint config"))?;
        register(None, Some(ep.connect()?), None)
    })
}

impl Endpoint {
    pub(super) fn connect(self) -> gen2::Result<Model> {
        let ep = self;
        let runtime = Runtime::builder()
            .execution_history(1)
            .include_meta(false)
            .build()?;
        let builder = match ep.provider.as_str() {
            "openai" => runtime.openai(),
            "responses" => runtime.responses(),
            "anthropic" => runtime.anthropic(),
            "gemini" => runtime.gemini(),
            _ => return Err(gen2::Error::InvalidRequest("unknown provider".into())),
        };
        builder
            .base_url(ep.base_url)
            .model(ep.model)
            .api_key(ep.api_key)
            .options(ep.options)
            .connect()
    }
}

/// # Safety
/// request must point to a NUL-terminated, readable UTF-8 JSON object.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gen2_v1_start_cloud(
    id: u64,
    request: *const c_char,
    tokens: u32,
) -> Reply {
    boundary(|| {
        if !cfg!(feature = "external-api") {
            return Err(invalid("cloud backend disabled"));
        }
        let mut req: Request = serde_json::from_str(&unsafe { text(request) }?)
            .map_err(|_| invalid("invalid cloud request"))?;
        if req.prompt.is_none() && req.results.is_empty() {
            return Err(invalid("expected a prompt or tool results"));
        }
        if req.pricing.is_some_and(|p| p.input < 0. || p.output < 0.) {
            return Err(invalid("negative pricing"));
        }
        let decoding = if let Some(endpoint) = req.allow_prompt_on_capacity.take() {
            if !req.results.is_empty()
                || req.system.is_some()
                || !req.tools.is_empty()
                || req.tool_choice.is_some()
                || req.schema.is_some()
            {
                return Err(invalid("fallback accepts a standalone prompt only"));
            }
            Decoding::Fallback {
                endpoint: Box::new(endpoint),
                prompt: req
                    .prompt
                    .ok_or_else(|| invalid("missing standalone prompt"))?,
                pricing: req.pricing,
            }
        } else {
            Decoding::Cloud(Box::new(req))
        };
        start_inner(id, tokens, decoding, || Ok(gen2::Input::new()))
    })
}
