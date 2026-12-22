//! LLM-facing message types.
//!
//! These are the wire types used by inference backends (gen2, legacy generation)
//! and the Sabra search engine for prompt construction. They are intentionally
//! separate from the storage `Message` in `crate::types` (which carries id,
//! chat_id, timestamps, etc.).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(untagged)]
pub enum TokenizerConfigToken {
    String(String),
    Object { content: String },
}

impl TokenizerConfigToken {
    pub fn as_str(&self) -> &str {
        match self {
            TokenizerConfigToken::String(s) => s,
            TokenizerConfigToken::Object { content } => content,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, Default, PartialEq)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
pub struct FunctionDefinition {
    #[serde(default)]
    pub description: Option<String>,
    pub name: String,
    #[serde(
        alias = "parameters",
        serialize_with = "serialize_as_string",
        deserialize_with = "deserialize_from_string"
    )]
    pub arguments: serde_json::Value,
}

/// The inverse of [`serialize_as_string`]: a string holding a JSON object is
/// read back as that object, so what was written is what is read. Anything
/// else — an object already, or a string that is not JSON — is kept as it
/// came.
fn deserialize_from_string<'de, D>(deserializer: D) -> Result<serde_json::Value, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = serde_json::Value::deserialize(deserializer)?;
    Ok(match value {
        serde_json::Value::String(s) => match serde_json::from_str::<serde_json::Value>(&s) {
            Ok(parsed @ serde_json::Value::Object(_)) => parsed,
            _ => serde_json::Value::String(s),
        },
        other => other,
    })
}

/// Arguments go on the wire as a JSON *string* (the OpenAI shape). A value
/// that is already a string — which is what reading that wire form back
/// produces — is written as-is rather than quoted again, so a message
/// survives any number of save/load cycles instead of gaining a layer of
/// escaping on each.
fn serialize_as_string<S>(value: &serde_json::Value, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    match value {
        serde_json::Value::String(s) => serializer.serialize_str(s),
        other => serializer.serialize_str(&other.to_string()),
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[cfg_attr(test, derive(PartialEq))]
pub struct ToolSpec {
    // The type of the tool. Currently, only 'function' is supported.
    pub r#type: String,
    // Grab the tool as generic JSON for debugging purposes.
    pub function: FunctionDefinition,
}

#[derive(Clone, Deserialize, Serialize, Default, Debug, PartialEq)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
pub struct ToolCall {
    pub id: String,
    pub r#type: String,
    pub function: FunctionDefinition,
}

#[derive(Clone, Deserialize, Serialize, PartialEq)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
pub struct Url {
    pub url: String,
}

pub(crate) fn is_data_url(source: &str) -> bool {
    source
        .trim_start()
        .get(..5)
        .is_some_and(|s| s.eq_ignore_ascii_case("data:"))
}

impl std::fmt::Debug for Url {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let url = if is_data_url(&self.url) {
            "[image]"
        } else {
            &self.url
        };
        f.debug_struct("Url").field("url", &url).finish()
    }
}

#[derive(Clone, Deserialize, Serialize, Debug, PartialEq)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
pub enum MessageChunk {
    Text {
        text: String,
    },
    ImageUrl {
        image_url: Url,
    },
    AudioPcm {
        samples: Vec<f32>,
    },
    Video {
        video: crate::api::input::Video,
    },
    /// Controller-only marker for a live microphone capture.
    #[serde(skip)]
    #[cfg_attr(feature = "specta", specta(skip))]
    #[non_exhaustive]
    Microphone,
}

#[derive(Clone, Deserialize, Serialize, Debug, PartialEq)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
pub struct Message {
    pub role: String,
    #[serde(flatten)]
    pub body: MessageBody,
    #[serde(default)]
    pub name: Option<String>,
    /// For a `tool` turn, the id of the call this result answers.
    ///
    /// A model may ask for several tools in one turn, and the results come
    /// back as separate messages. Without the id, nothing in the transcript
    /// says which result belongs to which call — so a backend replaying the
    /// conversation has to guess, and every backend guessed the same wrong
    /// way: it took the *last* call of the nearest preceding assistant turn,
    /// which attributes every parallel result to the same call.
    ///
    /// `None` on every other role, and on tool results built before the caller
    /// had an id to give. Backends fall back to the old guess in that case,
    /// which is right whenever there was only one call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

#[derive(Clone, Deserialize, Serialize, Debug, PartialEq)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(untagged)]
pub enum MessageBody {
    // When a regular text message is provided.
    Content {
        #[serde(rename = "content")]
        content: MessageContent,
    },
    // When tool calls are provided.
    Tool {
        #[serde(rename = "tool_calls")]
        tool_calls: Vec<ToolCall>,
    },
}

#[derive(Clone, Deserialize, Serialize, Debug, PartialEq)]
#[cfg_attr(feature = "specta", derive(specta::Type))]
#[serde(untagged)]
pub enum MessageContent {
    SingleText(String),
    MultipleChunks(Vec<MessageChunk>),
    /// Structured assistant reply with the reasoning channel split out
    /// from the visible content. Produced by Phase 2a's state machine
    /// (see `gen2::generation::ReplyStateMachine`) and by
    /// OAI-compat clients that POST back a prior turn with separate
    /// `content` and `reasoning_content` fields.
    ///
    /// When rendered via `TextMessage` for the chat template, only
    /// `content` flows through — matching the template's `strip_thinking`
    /// behaviour on prior turns. `reasoning` is preserved for UI display,
    /// Phase-0 telemetry, and the Phase-1 template contract test suite.
    ///
    /// The variant sits at the tail of the `untagged` enum so serde
    /// prefers the simpler `SingleText` / `MultipleChunks` shapes for
    /// legacy JSON; only bodies with an explicit `content`+`reasoning`
    /// object land here.
    StructuredAssistant {
        content: String,
        #[serde(default)]
        reasoning: Option<String>,
    },
}

impl Message {
    /// The message's visible text, with reasoning and tool payloads left out.
    ///
    /// What a transcript renders. Every other way to reach this went through
    /// `MessageBody`, so the most ordinary thing a consumer does — walk
    /// `session.messages()` and print them — had no accessor for it.
    pub fn text(&self) -> String {
        match &self.body {
            MessageBody::Content { content } => content.as_visible_text(),
            MessageBody::Tool { .. } => String::new(),
        }
    }

    /// Convenience constructor for a single-text user message.
    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            body: MessageBody::Content {
                content: MessageContent::SingleText(text.into()),
            },
            name: None,
            tool_call_id: None,
        }
    }

    /// Convenience constructor for a multimodal user message: the prompt text
    /// followed by one `ImageUrl` chunk per attached image. `image_urls` are
    /// already-resolved URLs. Local llama.cpp accepts file URLs and inline
    /// base64 PNG/JPEG data URLs up to 8 MiB and 4096 pixels per side.
    /// Inline images are part of the serialized message, but redacted from
    /// visible text and debug output.
    /// With no images this is identical to [`Message::user`] (a single-text
    /// message) so callers can pass an empty slice unconditionally.
    pub fn user_with_images(
        text: impl Into<String>,
        image_urls: impl IntoIterator<Item = String>,
    ) -> Self {
        let text = text.into();
        let mut chunks: Vec<MessageChunk> = image_urls
            .into_iter()
            .map(|url| MessageChunk::ImageUrl {
                image_url: Url { url },
            })
            .collect();
        if chunks.is_empty() {
            return Self::user(text);
        }
        // Text chunk first, then the images — matches the chunk order the
        // src-tauri chat path builds (`api/message.rs`).
        chunks.insert(0, MessageChunk::Text { text });
        Self {
            role: "user".to_string(),
            body: MessageBody::Content {
                content: MessageContent::MultipleChunks(chunks),
            },
            name: None,
            tool_call_id: None,
        }
    }

    /// Convenience constructor for a single-text system message.
    pub fn system(text: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            body: MessageBody::Content {
                content: MessageContent::SingleText(text.into()),
            },
            name: None,
            tool_call_id: None,
        }
    }

    /// A tool's result, fed back so the model can use it.
    ///
    /// Rendered by the chat template as a `<tool_response>` block on the user
    /// side of the conversation.
    ///
    /// Prefer [`Message::tool_result_for`] wherever the call's id is known: a
    /// result with no id can only be matched to a call by guessing, and the
    /// guess is wrong as soon as the model asks for two tools at once.
    pub fn tool_result(content: impl Into<String>) -> Self {
        Self {
            role: "tool".to_string(),
            body: MessageBody::Content {
                content: MessageContent::SingleText(content.into()),
            },
            name: None,
            tool_call_id: None,
        }
    }

    /// A tool's result, tied to the call it answers.
    ///
    /// The id comes straight from the [`ToolCall`] the model made, so parallel
    /// calls stay distinguishable all the way back to the model.
    pub fn tool_result_for(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            tool_call_id: Some(tool_call_id.into()),
            ..Self::tool_result(content)
        }
    }

    /// The assistant turn that asked for tools.
    ///
    /// Appended before the results so the transcript records what was
    /// requested, not just what came back.
    pub fn assistant_tool_calls(tool_calls: Vec<ToolCall>) -> Self {
        Self {
            role: "assistant".to_string(),
            body: MessageBody::Tool { tool_calls },
            name: None,
            tool_call_id: None,
        }
    }

    /// Structured assistant reply preserving the thinking/visible split
    /// produced by `ReplyStateMachine`.
    ///
    /// When the message flows back through the chat template (next
    /// turn's replay), only `content` is rendered. `reasoning` is
    /// preserved for storage, telemetry, and UI display.
    pub fn assistant_structured(content: impl Into<String>, reasoning: Option<String>) -> Self {
        Self {
            role: "assistant".to_string(),
            body: MessageBody::Content {
                content: MessageContent::StructuredAssistant {
                    content: content.into(),
                    reasoning,
                },
            },
            name: None,
            tool_call_id: None,
        }
    }
}

/// Normalize an attached image/document reference into a URL the inference
/// backends can resolve: an already-formed `http(s)://`, `file://` or `data:` URL
/// passes through unchanged; a local path becomes a `file://` URL.
///
/// The single source of truth for the chat image paths — the desktop chat
/// (`src-tauri/api/message.rs`), the prompt builder, and the Birds chat all
/// route attachments through here so they agree on the URL shape the session
/// expects.
pub fn to_file_url(uri: &str) -> String {
    if is_data_url(uri)
        || uri.starts_with("http://")
        || uri.starts_with("https://")
        || uri.starts_with("file://")
    {
        uri.to_string()
    } else {
        url::Url::from_file_path(uri)
            .map(|u| u.to_string())
            .unwrap_or_else(|_| format!("file://{uri}"))
    }
}

// The `From<pio_core::types::Message>` conversions that used to sit here moved
// to the host: they translate a stored *chat* record into this wire type, and
// the chat record is the host's, not the engine's. The orphan rule allows them
// there (the host owns the source type).

// Pushing a chunk to a single text message will convert it to a multiple chunks message
impl MessageContent {
    pub fn push(&mut self, chunk: MessageChunk) {
        match self {
            MessageContent::SingleText(text) => {
                *self = MessageContent::MultipleChunks(vec![
                    MessageChunk::Text { text: text.clone() },
                    chunk,
                ]);
            }
            MessageContent::MultipleChunks(chunks) => {
                chunks.push(chunk);
            }
            MessageContent::StructuredAssistant { content, reasoning } => {
                // Mixed-modality structured assistant messages are rare
                // (models don't emit images); collapse to chunks with the
                // visible content only. Reasoning is preserved by any
                // upstream persistence (stored separately); dropping it
                // here is consistent with the template's replay contract.
                let _ = reasoning;
                *self = MessageContent::MultipleChunks(vec![
                    MessageChunk::Text {
                        text: content.clone(),
                    },
                    chunk,
                ]);
            }
        }
    }

    /// Visible text the chat template renders for this content. For
    /// `StructuredAssistant`, returns only `content` — the reasoning
    /// channel is intentionally dropped on replay (Gemma-4's
    /// `strip_thinking`; Qwen3's equivalent). Callers that need the
    /// reasoning text must match on the variant directly.
    pub fn as_visible_text(&self) -> String {
        match self {
            MessageContent::SingleText(text) => text.clone(),
            MessageContent::MultipleChunks(chunks) => chunks
                .iter()
                .map(|chunk| match chunk {
                    MessageChunk::Text { text } => text.clone(),
                    MessageChunk::ImageUrl { image_url } if is_data_url(&image_url.url) => {
                        "[image]".into()
                    }
                    MessageChunk::ImageUrl { image_url } => format!("![]({})", image_url.url),
                    MessageChunk::AudioPcm { .. } => "[audio]".into(),
                    MessageChunk::Video { .. } => "[video]".into(),
                    MessageChunk::Microphone => "[audio]".into(),
                })
                .collect::<Vec<_>>()
                .join(""),
            MessageContent::StructuredAssistant { content, .. } => content.clone(),
        }
    }
}

#[derive(Clone, Deserialize, Serialize, Debug, PartialEq, Default)]

pub struct TextMessage {
    pub role: String,
    pub content: String,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<serde_json::Value>,
}

impl From<Message> for TextMessage {
    fn from(value: Message) -> Self {
        let (content, tool_calls) = match value.body {
            MessageBody::Content { content } => (content, vec![]),
            MessageBody::Tool { tool_calls } => {
                let calls = tool_calls.into_iter().map(|call| serde_json::json!({
                    "id": call.id, "type": call.r#type,
                    "function": {"name": call.function.name, "arguments": call.function.arguments}
                })).collect();
                (MessageContent::SingleText(String::new()), calls)
            }
        };
        TextMessage {
            role: value.role,
            content: content.as_visible_text(),
            tool_call_id: value.tool_call_id,
            name: value.name,
            tool_calls,
        }
    }
}

#[derive(Clone, Serialize, Deserialize, Default)]

pub struct ChatTemplateInputs<'a> {
    pub messages: Vec<TextMessage>,
    pub(crate) bos_token: Option<&'a str>,
    pub(crate) eos_token: Option<&'a str>,
    pub(crate) add_generation_prompt: bool,
    pub(crate) enable_thinking: Option<bool>,
    pub(crate) tools: Option<Vec<serde_json::Value>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structured_assistant_flattens_to_content_only_for_template() {
        // The load-bearing invariant behind Phase 2b: replaying a
        // structured assistant message through the chat template must
        // emit ONLY the visible `content`. Reasoning stays in storage
        // for UI/telemetry — feeding it back into the model risks the
        // template-lossy regression the whole plan was built to avoid.
        let m = Message::assistant_structured("the answer is 42", Some("let me think".into()));
        let tm: TextMessage = m.into();
        assert_eq!(tm.content, "the answer is 42");
        assert!(!tm.content.contains("let me think"));
    }

    #[test]
    fn tool_call_arguments_do_not_gain_escaping_per_round_trip() {
        // Arguments serialize as a string. Reading that back yields a string
        // value, and serializing *that* used to quote it again — so every
        // save/load of a session with a tool call added a layer of escaping.
        let call = ToolCall {
            id: "c1".into(),
            r#type: "function".into(),
            function: FunctionDefinition {
                description: None,
                name: "t".into(),
                arguments: serde_json::json!({"city": "Paris"}),
            },
        };
        let once = serde_json::to_string(&call).unwrap();
        let back: ToolCall = serde_json::from_str(&once).unwrap();
        let twice = serde_json::to_string(&back).unwrap();
        assert_eq!(once, twice, "the wire form must be a fixed point");
        assert_eq!(back, call, "and reading it back is the identity");
        assert!(
            once.contains(r#""arguments":"{\"city\":\"Paris\"}""#),
            "{once}"
        );
    }

    #[test]
    fn user_with_images_builds_text_then_image_chunks() {
        let m = Message::user_with_images(
            "what's in this image?",
            [
                "file:///tmp/a.png".to_string(),
                "file:///tmp/b.png".to_string(),
            ],
        );
        assert_eq!(m.role, "user");
        let MessageBody::Content {
            content: MessageContent::MultipleChunks(chunks),
        } = m.body
        else {
            panic!("expected multi-chunk content");
        };
        // text first, then one ImageUrl per attached image.
        assert_eq!(chunks.len(), 3);
        assert!(
            matches!(&chunks[0], MessageChunk::Text { text } if text == "what's in this image?")
        );
        assert!(
            matches!(&chunks[1], MessageChunk::ImageUrl { image_url } if image_url.url == "file:///tmp/a.png")
        );
        assert!(
            matches!(&chunks[2], MessageChunk::ImageUrl { image_url } if image_url.url == "file:///tmp/b.png")
        );
    }

    #[test]
    fn inline_images_are_only_present_in_the_wire_message() {
        let inline = "data:image/png;base64,cHJpdmF0ZQ==";
        let message = Message::user_with_images(
            "look",
            [
                to_file_url(inline),
                to_file_url("https://example.org/photo.jpg"),
                to_file_url("file:///tmp/photo.png"),
            ],
        );
        assert_eq!(
            message.text(),
            "look[image]![](https://example.org/photo.jpg)![](file:///tmp/photo.png)"
        );
        assert!(!format!("{message:?}").contains("cHJpdmF0ZQ"));
        assert_eq!(
            serde_json::to_value(&message).unwrap()["content"][1]["image_url"]["url"],
            inline
        );
    }

    #[test]
    fn user_with_images_falls_back_to_single_text_when_empty() {
        let m = Message::user_with_images("hello", Vec::<String>::new());
        assert!(matches!(
            m.body,
            MessageBody::Content {
                content: MessageContent::SingleText(t)
            } if t == "hello"
        ));
    }

    #[test]
    fn structured_assistant_with_no_reasoning_still_works() {
        let m = Message::assistant_structured("hi", None);
        let tm: TextMessage = m.into();
        assert_eq!(tm.content, "hi");
    }

    #[test]
    fn as_visible_text_strips_reasoning() {
        let c = MessageContent::StructuredAssistant {
            content: "visible".into(),
            reasoning: Some("hidden reasoning".into()),
        };
        assert_eq!(c.as_visible_text(), "visible");
    }

    #[test]
    fn structured_assistant_serde_untagged_roundtrip() {
        // The `untagged` shape means `{ "content": "...", "reasoning": "..." }`
        // deserialises as StructuredAssistant. A plain string still picks
        // SingleText (legacy).
        let js = r#"{"content":"answer","reasoning":"thoughts"}"#;
        let parsed: MessageContent = serde_json::from_str(js).unwrap();
        match parsed {
            MessageContent::StructuredAssistant { content, reasoning } => {
                assert_eq!(content, "answer");
                assert_eq!(reasoning.as_deref(), Some("thoughts"));
            }
            other => panic!("expected StructuredAssistant, got {other:?}"),
        }

        let legacy: MessageContent = serde_json::from_str("\"just a string\"").unwrap();
        assert!(matches!(legacy, MessageContent::SingleText(ref s) if s == "just a string"));
    }

    #[test]
    fn structured_assistant_without_reasoning_field_parses() {
        // `reasoning` is `#[serde(default)]` so clients that omit it
        // still land in the StructuredAssistant arm when they post an
        // object body with just `content`.
        //
        // Note: due to `untagged` enum resolution, we have to
        // explicitly construct — a bare `{"content": "x"}` could also
        // match other variants. This test locks the serialization
        // side.
        let m = MessageContent::StructuredAssistant {
            content: "hi".into(),
            reasoning: None,
        };
        let js = serde_json::to_string(&m).unwrap();
        // `reasoning` serializes as `null` (serde default), which is
        // what the OAI wire receives.
        assert!(js.contains("\"content\":\"hi\""));
    }
}
