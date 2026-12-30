//! External API session — holds message history and constructs
//! OpenAI-compatible or Anthropic chat completion requests.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use parking_lot::RwLock;

use super::anthropic_puller::AnthropicPuller;
use super::puller::TokenPuller;
use crate::engine::{ExecError, HookBus, Settings};
use crate::generation::{GenSpec, TokenEvent};
use crate::types::message::{Message, MessageBody, MessageContent};

/// Wrapper enum for remote API token pullers (OpenAI vs Anthropic format).
pub enum RemotePuller {
    Cloud(Box<dyn Iterator<Item = Result<TokenEvent, ExecError>> + Send>),
    OpenAi(TokenPuller),
    Anthropic(AnthropicPuller),
}

impl Iterator for RemotePuller {
    type Item = Result<TokenEvent, ExecError>;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Cloud(p) => p.next(),
            Self::OpenAi(p) => p.next(),
            Self::Anthropic(p) => p.next(),
        }
    }
}

pub type SessionId = u64;

pub struct Session {
    pub id: SessionId,
    server_url: String,
    model_id: String,
    api_key: Option<String>,
    pub(super) api_format: String,
    client: reqwest::blocking::Client,
    pub(super) hooks: Arc<HookBus>,
    settings: Settings,
    pub(super) paused: Arc<AtomicBool>,
    pub(super) stopped: Arc<AtomicBool>,
    messages: RwLock<Vec<Message>>,
}

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("id", &self.id)
            .field("format", &self.api_format)
            .finish_non_exhaustive()
    }
}

impl Session {
    // The session identity is intrinsically many independent fields (id, url,
    // model, keys, timeouts); bundling them would obscure, not clarify.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        id: SessionId,
        server_url: String,
        model_id: String,
        api_key: Option<String>,
        api_format: String,
        client: reqwest::blocking::Client,
        hooks: Arc<HookBus>,
        settings: Settings,
        messages: Vec<Message>,
    ) -> Self {
        Self {
            id,
            server_url,
            model_id,
            api_key,
            api_format,
            client,
            hooks,
            settings,
            paused: Arc::new(AtomicBool::new(false)),
            stopped: Arc::new(AtomicBool::new(false)),
            messages: RwLock::new(messages),
        }
    }

    pub fn pause(&self) {
        self.paused.store(true, Ordering::SeqCst);
    }
    pub fn resume(&self) {
        self.paused.store(false, Ordering::SeqCst);
    }
    pub fn stop(&self) {
        self.stopped.store(true, Ordering::SeqCst);
    }

    pub fn pull(&self, mut gen_spec: GenSpec) -> Result<RemotePuller, ExecError> {
        if gen_spec.max_tokens.is_none() {
            gen_spec.max_tokens = self.settings.stopping.max_tokens;
        }
        let messages = self.messages.read().clone();
        let model = if self.model_id.is_empty() {
            "default".to_string()
        } else {
            self.model_id.clone()
        };

        let (url, body) = if let Some(turn) = gen_spec.cloud.as_ref() {
            let (_, base) = self.build_openai_request(&messages, &model, &gen_spec);
            super::request::build(&self.api_format, &self.server_url, base, &gen_spec, turn)?
        } else if self.api_format == "anthropic" {
            self.build_anthropic_request(&messages, &model, &gen_spec)
        } else {
            self.build_openai_request(&messages, &model, &gen_spec)
        };
        let start = std::time::Instant::now();
        let options = gen_spec.cloud.as_ref().map(|t| &t.options);
        let mut attempt = 0;
        let cancelled = || {
            self.stopped.load(Ordering::Acquire)
                || gen_spec
                    .cloud
                    .as_ref()
                    .is_some_and(|t| t.cancel.0.load(Ordering::Acquire))
        };
        let response = loop {
            if cancelled() {
                return Ok(RemotePuller::Cloud(Box::new(std::iter::once(Ok(
                    TokenEvent::Stopped,
                )))));
            }
            let mut req = self.client.post(&url).header("Accept", "text/event-stream");
            if let Some(opt) = options {
                req = req.timeout(std::time::Duration::from_millis(opt.timeout_ms));
            }
            if let Some(key) = &self.api_key {
                req = match self.api_format.as_str() {
                    "anthropic" => req
                        .header("x-api-key", key)
                        .header("anthropic-version", "2023-06-01"),
                    "gemini" => req.header("x-goog-api-key", key),
                    _ => req.bearer_auth(key),
                };
            }
            let response = req.json(&body).send().map_err(|e| {
                ExecError::Other(anyhow::anyhow!(
                    "failed to connect to external server: {}",
                    e
                ))
            })?;
            let status = response.status();
            if status.is_success() {
                break response;
            }
            // Never replay an accepted stream or a transport error with unknown outcome.
            if matches!(status.as_u16(), 429 | 500 | 502 | 503 | 504)
                && options.is_some_and(|o| attempt < o.retries)
            {
                let delay = match response.headers().get("retry-after") {
                    Some(header) => header
                        .to_str()
                        .ok()
                        .and_then(|v| v.parse::<u64>().ok())
                        .filter(|s| *s <= 30)
                        .map(std::time::Duration::from_secs),
                    None => Some(std::time::Duration::from_millis(250 << attempt)),
                };
                if let Some(delay) = delay {
                    drop(response);
                    let until = std::time::Instant::now() + delay;
                    while let Some(left) = until.checked_duration_since(std::time::Instant::now()) {
                        if cancelled() {
                            break;
                        }
                        std::thread::sleep(left.min(std::time::Duration::from_millis(50)));
                    }
                    attempt += 1;
                    continue;
                }
            }
            use std::io::Read;
            let mut error = String::new();
            let _ = response.take(8192).read_to_string(&mut error);
            return Err(ExecError::Other(anyhow::anyhow!(
                "external server returned {}: {}",
                status,
                error
            )));
        };
        if let Some(turn) = gen_spec.cloud.take() {
            return Ok(RemotePuller::Cloud(Box::new(
                super::cloud_stream::CloudStream::new(response, self, *turn, start),
            )));
        }
        if self.api_format == "anthropic" {
            Ok(RemotePuller::Anthropic(AnthropicPuller::new(
                self.id,
                self.hooks.clone(),
                response,
                gen_spec,
                self.paused.clone(),
                self.stopped.clone(),
            )))
        } else {
            Ok(RemotePuller::OpenAi(TokenPuller::new(
                self.id,
                self.hooks.clone(),
                response,
                gen_spec,
                self.paused.clone(),
                self.stopped.clone(),
            )))
        }
    }

    fn build_openai_request(
        &self,
        messages: &[Message],
        model: &str,
        gen_spec: &GenSpec,
    ) -> (String, serde_json::Value) {
        let api_messages = Self::build_api_messages(messages, &self.settings);
        let mut body =
            serde_json::json!({"model": model, "messages": api_messages, "stream": true});
        if let Some(mt) = gen_spec.max_tokens {
            body["max_tokens"] = serde_json::json!(mt);
        }
        if let Some(t) = gen_spec.temperature.or(self.settings.sampling.temperature) {
            body["temperature"] = serde_json::json!(t);
        }
        if let Some(tp) = self.settings.sampling.top_p {
            body["top_p"] = serde_json::json!(tp);
        }
        if let Some(s) = gen_spec
            .seed
            .or(self.settings.sampling.seed.map(|s| s as u64))
        {
            body["seed"] = serde_json::json!(s);
        }
        if !self.settings.stopping.stopwords.is_empty() {
            body["stop"] = serde_json::json!(self.settings.stopping.stopwords);
        }
        (format!("{}/chat/completions", self.server_url), body)
    }

    fn build_anthropic_request(
        &self,
        messages: &[Message],
        model: &str,
        gen_spec: &GenSpec,
    ) -> (String, serde_json::Value) {
        let mut system_text = String::new();
        let mut api_msgs = Vec::with_capacity(messages.len());
        if let Some(ref prompt) = self.settings.prompt.system_prompt
            && !prompt.is_empty()
        {
            system_text = prompt.clone();
        }
        for msg in messages {
            let content = match &msg.body {
                // Anthropic carries tool use as typed content blocks rather
                // than an OpenAI-style `tool_calls` array, so the mapping is
                // genuinely different and is not attempted here. Skipping is
                // what this path has always done; see the OpenAI builder below
                // for the shape that is now handled.
                MessageBody::Tool { .. } => continue,
                MessageBody::Content { content } => match content {
                    MessageContent::SingleText(text) => text.clone(),
                    MessageContent::MultipleChunks(chunks) => chunks
                        .iter()
                        .filter_map(|c| {
                            if let crate::types::message::MessageChunk::Text { text } = c {
                                Some(text.as_str())
                            } else {
                                None
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(""),
                    // Only the visible `content` flows to the API (matches the
                    // chat template's strip-thinking on prior turns; see the
                    // variant docs on `MessageContent::StructuredAssistant`).
                    MessageContent::StructuredAssistant { content, .. } => content.clone(),
                },
            };
            if msg.role == "system" {
                if system_text.is_empty() {
                    system_text = content;
                }
                continue;
            }
            api_msgs.push(serde_json::json!({"role": msg.role, "content": content}));
        }
        let max_tokens = gen_spec.max_tokens.unwrap_or(4096);
        let mut body = serde_json::json!({"model": model, "max_tokens": max_tokens, "messages": api_msgs, "stream": true});
        if !system_text.is_empty() {
            body["system"] = serde_json::json!(system_text);
        }
        if let Some(t) = gen_spec.temperature.or(self.settings.sampling.temperature) {
            body["temperature"] = serde_json::json!(t);
        }
        if let Some(tp) = self.settings.sampling.top_p {
            body["top_p"] = serde_json::json!(tp);
        }
        if !self.settings.stopping.stopwords.is_empty() {
            body["stop_sequences"] = serde_json::json!(self.settings.stopping.stopwords);
        }
        (format!("{}/messages", self.server_url), body)
    }

    pub fn append_messages(&self, new_messages: Vec<Message>) -> Result<usize, ExecError> {
        if new_messages.is_empty() {
            return Ok(0);
        }
        let mut msgs = self.messages.write();
        msgs.extend(new_messages);
        Ok(0)
    }

    fn build_api_messages(messages: &[Message], settings: &Settings) -> Vec<serde_json::Value> {
        let mut api_msgs = Vec::with_capacity(messages.len() + 1);
        let has_system = messages.iter().any(|m| m.role == "system");
        if !has_system
            && let Some(ref prompt) = settings.prompt.system_prompt
            && !prompt.is_empty()
        {
            api_msgs.push(serde_json::json!({"role": "system", "content": prompt}));
        }
        for msg in messages {
            let content = match &msg.body {
                // An assistant turn that asked for tools carries the calls,
                // not prose. Skipping it left the transcript telling the model
                // a tool result arrived with nothing having asked for it — and
                // OpenAI rejects a `tool` message whose call is not in the
                // conversation.
                MessageBody::Tool { tool_calls } => {
                    api_msgs.push(serde_json::json!({
                        "role": "assistant",
                        "tool_calls": tool_calls
                            .iter()
                            .map(|c| serde_json::json!({
                                "id": c.id,
                                "type": "function",
                                "function": {
                                    "name": c.function.name,
                                    "arguments": c.function.arguments.to_string(),
                                },
                            }))
                            .collect::<Vec<_>>(),
                    }));
                    continue;
                }
                MessageBody::Content { content } => match content {
                    MessageContent::SingleText(text) => text.clone(),
                    MessageContent::MultipleChunks(chunks) => chunks
                        .iter()
                        .filter_map(|c| {
                            if let crate::types::message::MessageChunk::Text { text } = c {
                                Some(text.as_str())
                            } else {
                                None
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(""),
                    // Only the visible `content` flows to the API (matches the
                    // chat template's strip-thinking on prior turns; see the
                    // variant docs on `MessageContent::StructuredAssistant`).
                    MessageContent::StructuredAssistant { content, .. } => content.clone(),
                },
            };
            let mut api_msg = serde_json::json!({"role": msg.role, "content": content});
            // `tool_call_id` is required on a `tool` message; without it the
            // request is rejected outright.
            if msg.role == "tool"
                && let Some(id) = &msg.tool_call_id
            {
                api_msg["tool_call_id"] = serde_json::json!(id);
            }
            api_msgs.push(api_msg);
        }
        api_msgs
    }
}

// ─── Trait impls (Phase 2) ─────────────────────────────────────────────────

impl crate::backend::traits::BackendSession for Session {
    fn id(&self) -> SessionId {
        self.id
    }
    fn pause(&self) {
        Session::pause(self)
    }
    fn resume(&self) {
        Session::resume(self)
    }
    fn stop(&self) {
        Session::stop(self)
    }
    fn pull(
        &self,
        spec: GenSpec,
    ) -> Result<Box<dyn crate::backend::traits::TokenPullerDyn>, ExecError> {
        let p = Session::pull(self, spec)?;
        Ok(Box::new(p) as Box<dyn crate::backend::traits::TokenPullerDyn>)
    }
    fn append_messages(&self, new_messages: Vec<Message>) -> Result<usize, ExecError> {
        Session::append_messages(self, new_messages)
    }
}

impl crate::backend::traits::TokenPullerDyn for RemotePuller {
    fn next_event(&mut self) -> Option<Result<TokenEvent, ExecError>> {
        <Self as Iterator>::next(self)
    }
}
