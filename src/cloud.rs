//! Explicit hosted inference and privacy-preserving, one-shot fallback.
use crate::{Error, EventStream, FailureKind, Model, Response, Result, ToolChoice, ToolSet};
use serde::{Deserialize, Serialize};

/// Provider-specific effort controls are sent only when explicitly selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    Low,
    Medium,
    High,
}

/// Settings for a remote model. A retry can incur an additional charge.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Options {
    /// Request native JSON schemas on compatible Chat Completions endpoints.
    pub native_schema: bool,
    /// Request the usage trailer on compatible Chat Completions endpoints.
    pub include_usage: bool,
    /// Use max_completion_tokens instead of the legacy max_tokens field.
    pub completion_tokens: bool,
    /// Provider reasoning effort. Check support on the selected model.
    pub effort: Option<Effort>,
    /// Attempts after the initial request, only on transient HTTP failures (0..=5).
    pub retries: u8,
    /// Timeout per HTTP generation attempt (1..=600000).
    pub timeout_ms: u64,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            native_schema: false,
            include_usage: false,
            completion_tokens: false,
            effort: None,
            retries: 0,
            timeout_ms: 300_000,
        }
    }
}

// Signed/opaque provider blocks are process-local and never part of session
// JSON, text output, or Debug. A changed model cannot inherit another key's data.
#[derive(Clone)]
pub(crate) struct Replay {
    owner: (u64, u64),
    records: std::sync::Arc<parking_lot::Mutex<std::collections::VecDeque<(String, String)>>>,
}

impl std::fmt::Debug for Replay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Replay(..)")
    }
}
impl PartialEq for Replay {
    fn eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.records, &other.records)
    }
}
impl Replay {
    pub(crate) fn for_model(slot: &mut Option<Self>, owner: (u64, u64)) -> Self {
        if slot.as_ref().is_some_and(|r| r.owner != owner) {
            *slot = None;
        }
        slot.get_or_insert_with(|| Self {
            owner,
            records: Default::default(),
        })
        .clone()
    }
    #[cfg(feature = "backend-external-api")]
    pub(crate) fn save(&self, id: &str, blocks: &[serde_json::Value]) {
        let mut records = self.records.lock();
        records.retain(|(key, _)| key != id);
        if blocks.is_empty() {
            return;
        }
        let data = serde_json::Value::Array(blocks.to_vec()).to_string();
        records.push_back((id.to_owned(), data));
        let mut size = records
            .iter()
            .map(|(k, v)| k.len() + v.len())
            .sum::<usize>();
        while size > 8 * 1024 * 1024 || records.len() > 128 {
            if let Some((k, v)) = records.pop_front() {
                size -= k.len() + v.len();
            }
        }
    }
    #[cfg(feature = "backend-external-api")]
    pub(crate) fn get(&self, id: &str) -> Vec<serde_json::Value> {
        self.records
            .lock()
            .iter()
            .find(|(k, _)| k == id)
            .and_then(|(_, s)| serde_json::from_str(s).ok())
            .unwrap_or_default()
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Cancellation(pub(crate) std::sync::Arc<std::sync::atomic::AtomicBool>);
impl PartialEq for Cancellation {
    fn eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Internal snapshot carried with one generation, never with a persisted session.
#[derive(Clone, Debug, PartialEq)]
#[doc(hidden)]
pub struct CloudTurn {
    pub(crate) replay: Replay,
    pub(crate) cancel: Cancellation,
    pub(crate) options: Options,
    pub(crate) tools: ToolSet,
    pub(crate) choice: ToolChoice,
}

/// Explicit consent scope for one prompt. No existing transcript or tools are forwarded.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum Privacy {
    #[default]
    LocalOnly,
    AllowPromptOnCapacity,
}

/// Selected before generation. A stream error after selection is never retried on another route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    Local,
    Cloud(FailureKind),
}

/// Which route produced the response.
#[derive(Debug)]
pub enum Routed {
    Local(Response),
    Cloud {
        cause: FailureKind,
        response: Response,
    },
}

impl Model {
    /// Try this local model first. Only local capacity, pressure or load failures can
    /// trigger the lazy connection. Never replays a tool, session or partial stream.
    pub fn local_first(
        &self,
        prompt: &str,
        max_tokens: usize,
        privacy: Privacy,
        fallback: impl FnOnce() -> Result<Model>,
    ) -> Result<Routed> {
        let (route, stream) = self.local_first_stream(prompt, max_tokens, privacy, fallback)?;
        let response = stream.finish()?;
        Ok(match route {
            Route::Local => Routed::Local(response),
            Route::Cloud(cause) => Routed::Cloud { cause, response },
        })
    }

    /// Stream a standalone prompt. The fallback closure runs only after consent
    /// and an eligible pre-dispatch failure. It can reuse an existing remote handle.
    pub fn local_first_stream(
        &self,
        prompt: &str,
        max_tokens: usize,
        privacy: Privacy,
        fallback: impl FnOnce() -> Result<Model>,
    ) -> Result<(Route, EventStream<'static>)> {
        if !self.loaded().source.is_local() || max_tokens == 0 {
            return Err(Error::InvalidRequest(
                "local_first requires a local model and positive output budget".into(),
            ));
        }
        match self.generate(prompt).max_tokens(max_tokens).stream() {
            Ok(r) => Ok((Route::Local, r)),
            Err(e)
                if privacy == Privacy::AllowPromptOnCapacity
                    && matches!(
                        e.failure_kind(),
                        FailureKind::Busy
                            | FailureKind::BackendCapacity
                            | FailureKind::ResourceLimit
                            | FailureKind::LoadFailed
                    ) =>
            {
                let model = fallback()?;
                if model.loaded().source.is_local() {
                    return Err(Error::InvalidRequest("expected a remote fallback".into()));
                }
                Ok((
                    Route::Cloud(e.failure_kind()),
                    model.generate(prompt).max_tokens(max_tokens).stream()?,
                ))
            }
            Err(e) => Err(e),
        }
    }
}

/// Flat USD rates per million tokens, supplied by the application.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Pricing {
    pub input: f64,
    pub output: f64,
}
impl Response {
    /// Estimate at flat rates only when the provider supplied both counters.
    /// Tiered, cache-specific and non-token charges are excluded.
    pub fn estimated_cost_usd(&self, rates: Pricing) -> Option<f64> {
        if !self.stats.provider_usage() || rates.input < 0. || rates.output < 0. {
            return None;
        }
        let cost = (rates.input * f64::from(self.usage.prompt_tokens)
            + rates.output * f64::from(self.usage.completion_tokens))
            / 1_000_000.;
        cost.is_finite().then_some(cost)
    }
}

#[cfg(all(test, feature = "backend-external-api"))]
mod tests {
    use super::*;
    use crate::{
        Runtime,
        planning::{HostSignals, Pressure},
        test_support::Script,
    };
    #[test]
    fn no_probe_without_opt_in_and_capacity_failure() {
        let mut server = mockito::Server::new();
        let probe = server.mock("GET", "/models").expect(1).create();
        let post = server
            .mock("POST", "/chat/completions")
            .expect(1)
            .match_body(mockito::Matcher::PartialJson(
                serde_json::json!({"messages":[{"role":"user","content":"share"}]}),
            ))
            .with_body(
                "data: {\"choices\":[{\"delta\":{\"content\":\"hosted\"}}]}\n\ndata: [DONE]\n\n",
            )
            .create();
        let rt = Runtime::new().unwrap();
        let local = rt.scripted_in(Script::new().say(["local"]), 0);
        let fallback = || rt.openai().base_url(server.url()).model("m").connect();
        assert!(matches!(
            local
                .local_first("private", 32, Privacy::AllowPromptOnCapacity, fallback)
                .unwrap(),
            Routed::Local(_)
        ));
        let mut sample = HostSignals::at(std::time::Instant::now());
        sample.pressure = Some(Pressure::Emergency);
        assert!(rt.update_host_signals(sample));
        assert!(matches!(
            local.local_first("private", 32, Privacy::LocalOnly, fallback),
            Err(Error::Busy)
        ));
        assert!(!probe.matched());
        let result = local
            .local_first("share", 32, Privacy::AllowPromptOnCapacity, fallback)
            .unwrap();
        assert!(matches!(result,
            Routed::Cloud { cause: FailureKind::Busy, response } if response.text() == "hosted"
        ));
        probe.assert();
        post.assert();
    }
}
