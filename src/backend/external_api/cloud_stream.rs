//! Stateful SSE decoder for the Runtime API. A partial function call is never
//! executable. Only publish complete calls after a successful end marker.
use crate::{
    ToolSet,
    engine::{ExecError, ExecutionStats, HookBus, HookEvent},
    generation::{Token, TokenEvent, ToolCall},
};
use serde_json::{Value as V, json};
use std::{
    collections::{BTreeMap, VecDeque},
    io::{BufRead, BufReader, Read},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

#[derive(Default)]
struct PartialCall {
    id: String,
    name: String,
    args: String,
    started: bool,
    signature: Option<String>,
}

type Result<T> = std::result::Result<T, ExecError>;
fn invalid(message: &str) -> ExecError {
    ExecError::Other(anyhow::anyhow!("provider stream: {message}"))
}

pub(super) struct CloudStream {
    reader: BufReader<reqwest::blocking::Response>,
    hooks: Arc<HookBus>,
    session: u64,
    stopped: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    tools: ToolSet,
    replay: crate::cloud::Replay,
    pending: Vec<V>,
    thinking: String,
    signature: String,
    bytes: usize,
    exhausted: bool,
    format: String,
    calls: BTreeMap<u64, PartialCall>,
    ready: VecDeque<TokenEvent>,
    start: Instant,
    first: Option<u64>,
    input: Option<u32>,
    output: Option<u32>,
    length: bool,
    finished: bool,
    terminal: bool,
}
fn count(n: &V) -> Option<u32> {
    n.as_u64()?.try_into().ok()
}

impl CloudStream {
    pub(super) fn new(
        response: reqwest::blocking::Response,
        session: &super::Session,
        turn: crate::cloud::CloudTurn,
        start: Instant,
    ) -> Self {
        Self {
            reader: BufReader::new(response),
            hooks: session.hooks.clone(),
            session: session.id,
            stopped: session.stopped.clone(),
            paused: session.paused.clone(),
            format: session.api_format.clone(),
            tools: turn.tools,
            replay: turn.replay,
            pending: vec![],
            thinking: String::new(),
            signature: String::new(),
            bytes: 0,
            exhausted: false,
            calls: Default::default(),
            ready: Default::default(),
            start,
            first: None,
            input: None,
            output: None,
            length: false,
            finished: false,
            terminal: false,
        }
    }
    fn text(&mut self, v: &V) {
        if let Some(s) = v.as_str().filter(|s| !s.is_empty()) {
            self.first
                .get_or_insert(self.start.elapsed().as_micros() as u64);
            self.hooks.emit(HookEvent::DecodeStep {
                session_id: self.session,
                token_id: 0,
                text_len: s.len(),
            });
            self.ready.push_back(TokenEvent::Token(Token {
                id: 0,
                text: s.to_owned(),
                logprob: None,
            }));
        }
    }
    fn fragment(
        &mut self,
        index: u64,
        id: Option<&str>,
        name: Option<&str>,
        delta: &str,
    ) -> Result<()> {
        if index >= 1024 {
            return Err(invalid("invalid tool index"));
        }
        self.first
            .get_or_insert(self.start.elapsed().as_micros() as u64);
        let c = self.calls.entry(index).or_default();
        if let Some(id) = id {
            if !c.id.is_empty() && c.id != id {
                return Err(invalid("changed call id"));
            }
            c.id = id.into();
        }
        if let Some(name) = name {
            if !c.name.is_empty() && c.name != name {
                return Err(invalid("changed tool name"));
            }
            c.name = name.into();
        }
        if c.args.len() + delta.len() > 4 * 1024 * 1024 {
            return Err(invalid("oversized arguments"));
        }
        c.args.push_str(delta);
        if !c.id.is_empty() && !c.name.is_empty() {
            if self.tools.get(&c.name).is_none() {
                return Err(invalid("unoffered tool"));
            }
            let delta = if c.started {
                delta.into()
            } else {
                c.args.clone()
            };
            c.started = true;
            self.ready.push_back(TokenEvent::ToolDelta {
                id: c.id.clone(),
                name: c.name.clone(),
                delta,
            });
        }
        Ok(())
    }
    fn end(&mut self) -> Result<()> {
        if !self.length {
            let mut ids = std::collections::HashSet::new();
            for c in self.calls.values() {
                if !c.started
                    || !ids.insert(&c.id)
                    || !crate::types::unique_json(&c.args).is_ok_and(|v| v.is_object())
                {
                    return Err(invalid("incomplete, duplicate or malformed tool call"));
                }
            }
            for (_, c) in std::mem::take(&mut self.calls) {
                let blocks = if self.format == "gemini" {
                    c.signature.into_iter().map(V::String).collect::<Vec<_>>()
                } else {
                    std::mem::take(&mut self.pending)
                };
                self.replay.save(&c.id, &blocks);
                self.ready.push_back(TokenEvent::ToolCall(ToolCall {
                    id: Some(c.id),
                    name: c.name,
                    arguments: c.args,
                }));
            }
        }
        self.terminal = true;
        Ok(())
    }
    fn decode(&mut self, v: V) -> Result<()> {
        let kind = v["type"].as_str().unwrap_or("");
        if !v["error"].is_null()
            || matches!(kind, "error" | "response.failed" | "response.cancelled")
        {
            return Err(invalid(
                v["error"]["message"]
                    .as_str()
                    .unwrap_or("generation failed"),
            ));
        }
        let index = v["index"].as_u64().unwrap_or(0);
        match self.format.as_str() {
            "anthropic" => {
                let d = &v["delta"];
                match kind {
                    "message_start" => {
                        let u = &v["message"]["usage"];
                        self.input = count(&u["input_tokens"]).map(|n| {
                            n.saturating_add(count(&u["cache_read_input_tokens"]).unwrap_or(0))
                                .saturating_add(
                                    count(&u["cache_creation_input_tokens"]).unwrap_or(0),
                                )
                        });
                    }
                    "content_block_start" if v["content_block"]["type"] == "tool_use" => {
                        let b = &v["content_block"];
                        self.fragment(index, b["id"].as_str(), b["name"].as_str(), "")?;
                    }
                    "content_block_start" if v["content_block"]["type"] == "redacted_thinking" => {
                        self.pending.push(v["content_block"].clone());
                    }
                    "content_block_delta" => {
                        if let Some(s) = d["thinking"].as_str() {
                            self.thinking.push_str(s);
                        }
                        if let Some(s) = d["signature"].as_str() {
                            self.signature.push_str(s);
                        }
                        if let Some(s) = d["partial_json"].as_str() {
                            self.fragment(index, None, None, s)?;
                        } else {
                            self.text(&d["text"]);
                        }
                    }
                    "content_block_stop" if !self.signature.is_empty() => {
                        self.pending.push(json!({"type":"thinking","thinking":self.thinking,"signature":self.signature}));
                        self.thinking.clear();
                        self.signature.clear();
                    }
                    "content_block_stop"
                        if self.calls.get(&index).is_some_and(|c| c.args.is_empty()) =>
                    {
                        self.fragment(index, None, None, "{}")?
                    }
                    "message_delta" => {
                        self.output = count(&v["usage"]["output_tokens"]).or(self.output);
                        if let Some(reason) = d["stop_reason"].as_str() {
                            if reason == "refusal" {
                                return Err(invalid("request refused"));
                            }
                            self.length =
                                matches!(reason, "max_tokens" | "model_context_window_exceeded");
                            self.finished = true;
                        }
                    }
                    "message_stop" => self.end()?,
                    _ => {}
                }
            }
            "responses" => {
                let i = v["output_index"].as_u64().unwrap_or(0);
                let item = &v["item"];
                match kind {
                    "response.output_text.delta" => self.text(&v["delta"]),
                    "response.refusal.delta" => return Err(invalid("request refused")),
                    "response.output_item.added" if item["type"] == "function_call" => self
                        .fragment(
                            i,
                            item["call_id"].as_str(),
                            item["name"].as_str(),
                            item["arguments"].as_str().unwrap_or(""),
                        )?,
                    "response.function_call_arguments.delta" => {
                        self.fragment(i, None, None, v["delta"].as_str().unwrap_or(""))?
                    }
                    "response.output_item.done"
                        if item["type"] == "reasoning" && item["encrypted_content"].is_string() =>
                    {
                        self.pending.push(item.clone());
                    }
                    "response.output_item.done" if item["type"] == "function_call" => {
                        let args = item["arguments"].as_str().unwrap_or("");
                        if let Some(c) = self.calls.get(&i)
                            && !c.args.is_empty()
                        {
                            if c.args != args {
                                return Err(invalid("inconsistent function arguments"));
                            }
                        } else {
                            self.fragment(
                                i,
                                item["call_id"].as_str(),
                                item["name"].as_str(),
                                args,
                            )?;
                        }
                    }
                    "response.completed" | "response.incomplete" => {
                        let r = &v["response"];
                        self.input = count(&r["usage"]["input_tokens"]);
                        self.output = count(&r["usage"]["output_tokens"]);
                        self.length = kind == "response.incomplete";
                        if self.length && r["incomplete_details"]["reason"] != "max_output_tokens" {
                            return Err(invalid("incomplete response"));
                        }
                        self.end()?;
                    }
                    _ => {}
                }
            }
            "gemini" => {
                let u = &v["usageMetadata"];
                self.input = count(&u["promptTokenCount"]).or(self.input);
                self.output = count(&u["candidatesTokenCount"])
                    .map(|n| n.saturating_add(count(&u["thoughtsTokenCount"]).unwrap_or(0)))
                    .or(self.output);
                let c = &v["candidates"][0];
                if let Some(parts) = c["content"]["parts"].as_array() {
                    for p in parts {
                        if p["thought"] != true {
                            self.text(&p["text"]);
                        }
                        if let Some(f) = p.get("functionCall") {
                            let id = f["id"]
                                .as_str()
                                .map(String::from)
                                .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
                            let args = f
                                .get("args")
                                .map(V::to_string)
                                .unwrap_or_else(|| "{}".into());
                            let index = self.calls.len() as u64;
                            self.fragment(index, Some(&id), f["name"].as_str(), &args)?;
                            self.calls.entry(index).or_default().signature =
                                p["thoughtSignature"].as_str().map(String::from);
                        }
                    }
                }
                if let Some(reason) = c["finishReason"].as_str() {
                    if !matches!(reason, "STOP" | "MAX_TOKENS") {
                        return Err(invalid("Gemini generation blocked or failed"));
                    }
                    self.length = reason == "MAX_TOKENS";
                    self.finished = true;
                }
            }
            _ => {
                self.input = count(&v["usage"]["prompt_tokens"]).or(self.input);
                self.output = count(&v["usage"]["completion_tokens"]).or(self.output);
                let c = &v["choices"][0];
                let d = &c["delta"];
                if !d["refusal"].is_null() {
                    return Err(invalid("request refused"));
                }
                self.text(&d["content"]);
                if let Some(calls) = d["tool_calls"].as_array() {
                    for call in calls {
                        let f = &call["function"];
                        self.fragment(
                            call["index"].as_u64().unwrap_or(0),
                            call["id"].as_str(),
                            f["name"].as_str(),
                            f["arguments"].as_str().unwrap_or(""),
                        )?;
                    }
                }
                if let Some(reason) = c["finish_reason"].as_str() {
                    if !matches!(reason, "stop" | "length" | "tool_calls") {
                        return Err(invalid("unsupported completion reason"));
                    }
                    self.length = reason == "length";
                    self.finished = true;
                }
            }
        }
        Ok(())
    }
    fn read(&mut self) -> Result<()> {
        let mut line = String::new();
        let n = self
            .reader
            .by_ref()
            .take(8 * 1024 * 1024)
            .read_line(&mut line)
            .map_err(|_| invalid("read failed"))?;
        if n == 0 {
            if !self.finished {
                return Err(invalid("unexpected end of stream"));
            }
            return self.end();
        }
        self.bytes += n;
        if self.bytes > 64 * 1024 * 1024 {
            return Err(invalid("oversized response"));
        }
        if n >= 8 * 1024 * 1024 {
            return Err(invalid("oversized event"));
        }
        let Some(data) = line.strip_prefix("data:").map(str::trim) else {
            return Ok(());
        };
        if data == "[DONE]" && self.format == "openai" {
            return self.end();
        }
        self.decode(serde_json::from_str(data).map_err(|_| invalid("invalid SSE JSON"))?)
    }
    fn report(&self) {
        let elapsed = self.start.elapsed().as_secs_f32();
        let stats = ExecutionStats {
            prompt_tokens: self.input.unwrap_or(0),
            decode_tokens: self.output.unwrap_or(0),
            provider_usage: self.input.is_some() && self.output.is_some(),
            provider_length: self.length,
            first_token_us: self.first.unwrap_or(0),
            avg_tps: self.output.unwrap_or(0) as f32 / elapsed.max(f32::EPSILON),
            ..Default::default()
        };
        self.hooks.emit(HookEvent::FinalStats {
            session_id: self.session,
            stats,
        });
    }
}

impl Iterator for CloudStream {
    type Item = Result<TokenEvent>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.exhausted {
            return None;
        }
        loop {
            if self.stopped.load(Ordering::Acquire) {
                return Some(Ok(TokenEvent::Stopped));
            }
            if self.paused.load(Ordering::Acquire) {
                return Some(Ok(TokenEvent::Paused));
            }
            if let Some(event) = self.ready.pop_front() {
                return Some(Ok(event));
            }
            if self.terminal {
                self.exhausted = true;
                self.report();
                return Some(Ok(TokenEvent::Eos));
            }
            if let Err(e) = self.read() {
                self.exhausted = true;
                return Some(Err(e));
            }
        }
    }
}
