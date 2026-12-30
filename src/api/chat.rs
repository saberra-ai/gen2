//! [`Chat`] — one turn against a [`Session`].

use std::sync::Arc;

#[derive(Default)]
pub(crate) struct Schedule {
    pub(crate) priority: crate::Priority,
    pub(crate) start_before: Option<std::time::Instant>,
    pub(crate) clock: Option<Arc<crate::planning::ControllerClock>>,
}

use std::sync::atomic::AtomicBool;

use crate::backend::common::grammar::GrammarSpec;
use crate::controller::ControllerCmd;
use crate::generation::ToolCall;
use crate::generation::{GenSpec, ThinkingMode};
use crate::types::message::{FunctionDefinition, Message, ToolCall as MessageToolCall, ToolSpec};

use super::engine::Engine;
use super::error::{Error, Result};
use super::session::Session;
use super::stream::{Completion, Finish, TokenStream, Tokens};

/// A turn being built against a conversation.
///
/// Add messages, set sampling, then run it. Whatever the model replies is
/// appended to the session, so the conversation stays whole without you
/// managing it.
///
/// ```no_run
/// # use gen2::{legacy::Engine, Session};
/// # let engine = Engine::load("m.gguf")?;
/// let mut session = Session::new();
/// engine.chat(&mut session)
///     .user("Explain entropy in one sentence.")
///     .max_tokens(256)
///     .send()?;
/// println!("{}", session.latest_text().unwrap_or_default());
/// # Ok::<(), gen2::Error>(())
/// ```
#[must_use = "a Chat does nothing until .send(), .text(), .stream(), or .tokens() is called"]
// Named through its deprecated alias in `crate::legacy`; the lint cannot see
// through a type alias.
#[allow(unnameable_types)]
pub struct Chat<'a> {
    engine: &'a Engine,
    session: &'a mut Session,
    /// How long the transcript was before this turn added anything, so a turn
    /// refused before it runs can leave the conversation as it found it.
    mark: InputMark,
    spec: GenSpec,
    thinking: ThinkingMode,
    tools: Option<(Vec<ToolSpec>, String)>,
    /// Offer no tools this turn, whatever the session holds
    /// ([`ToolChoice::None`](super::turn::ToolChoice::None)).
    suppress_tools: bool,
    remote_choice: crate::ToolChoice,
    /// A system prompt for this turn only (api_spec.md §11.4). `Some(None)`
    /// means "none this turn". The session's own prompt is not touched; the
    /// conversation is reopened around the turn instead.
    system_override: Option<Option<String>>,
    handler: Option<ToolHandler<'a>>,
    tool_depth: usize,
}

enum InputMark {
    Legacy(usize),
    Staged(usize),
}

impl InputMark {
    fn withdraw(self, session: &mut Session) {
        match self {
            Self::Legacy(mark) => session.rollback_to(mark),
            Self::Staged(mark) => session.discard_staged(mark),
        }
    }
}

/// Dispatches one tool call and returns its output as text.
type ToolHandler<'a> = Box<dyn FnMut(&ToolCall) -> String + 'a>;

/// Rounds of tool calls a turn may run before giving up.
///
/// Deep enough for a genuine multi-step task, shallow enough that a model stuck
/// in a call/re-call loop stops costing tokens.
pub const DEFAULT_TOOL_DEPTH: usize = 7;

impl<'a> Chat<'a> {
    pub(crate) fn new(engine: &'a Engine, session: &'a mut Session) -> Self {
        Self {
            // Starts from the engine's configured defaults, so anything set at
            // build time applies unless this turn overrides it.
            spec: engine.default_gen_spec(),
            mark: InputMark::Legacy(session.len()),
            engine,
            session,
            thinking: ThinkingMode::default(),
            tools: None,
            suppress_tools: false,
            remote_choice: Default::default(),
            system_override: None,
            handler: None,
            tool_depth: DEFAULT_TOOL_DEPTH,
        }
    }

    pub(crate) fn remote_choice(mut self, choice: crate::ToolChoice) -> Self {
        self.remote_choice = choice;
        self
    }

    pub(crate) fn mark_before_staging(mut self, mark: usize) -> Self {
        self.mark = InputMark::Staged(mark);
        self
    }

    // ── Messages ────────────────────────────────────────────────────────────

    /// Append a user message to the conversation.
    pub fn user(self, text: impl Into<String>) -> Self {
        self.message(Message::user(text))
    }

    /// Append a user message carrying images.
    ///
    /// Paths become `file://` URLs; existing URLs pass through. Needs a
    /// multimodal model loaded with a projector — see
    /// [`EngineBuilder::mmproj`](super::EngineBuilder::mmproj).
    ///
    /// ```no_run
    /// # use gen2::{legacy::Engine, Session};
    /// # let engine = Engine::load("m.gguf")?;
    /// # let mut session = Session::new();
    /// engine.chat(&mut session)
    ///     .user_with_images("What is in this picture?", ["/tmp/photo.png"])
    ///     .send()?;
    /// # Ok::<(), gen2::Error>(())
    /// ```
    pub fn user_with_images<I, P>(self, text: impl Into<String>, images: I) -> Self
    where
        I: IntoIterator<Item = P>,
        P: AsRef<str>,
    {
        self.session.push_user_with_images(text, images);
        self
    }

    /// Set the conversation's system prompt.
    ///
    /// The system prompt is session state, not a message — see
    /// [`Session::set_system`]. Setting it here replaces whatever the session
    /// had.
    pub fn system(self, text: impl Into<String>) -> Self {
        self.session.set_system(text);
        self
    }

    /// Append an already-built message.
    pub fn message(self, message: Message) -> Self {
        self.session.push(message);
        self
    }

    /// Append several messages.
    pub fn messages(self, messages: impl IntoIterator<Item = Message>) -> Self {
        for m in messages {
            self.session.push(m);
        }
        self
    }

    // ── Sampling ────────────────────────────────────────────────────────────

    /// Cap how many tokens this turn may generate.
    pub fn max_tokens(mut self, n: usize) -> Self {
        self.spec.max_tokens = Some(n);
        self
    }

    /// Sampling temperature. `0.0` is greedy — but prefer [`Chat::greedy`],
    /// which also pins the seed.
    pub fn temperature(mut self, t: f32) -> Self {
        self.spec.temperature = Some(t);
        self
    }

    /// Set the sampler seed. Backend computations can still vary.
    ///
    /// Pairs with [`Chat::greedy`] in either order: `greedy()` only supplies a
    /// seed when you haven't set one.
    pub fn seed(mut self, seed: u64) -> Self {
        self.spec.seed = Some(seed);
        self
    }

    /// Use temperature zero and a fixed seed. The answer may still vary.
    ///
    /// To apply these defaults to every turn, use
    /// [`EngineBuilder::greedy`](super::EngineBuilder::greedy).
    pub fn greedy(mut self) -> Self {
        self.spec.temperature = Some(0.0);
        self.spec.seed = Some(self.spec.seed.unwrap_or(0));
        self
    }

    /// Nucleus sampling threshold.
    pub fn top_p(mut self, p: f32) -> Self {
        self.spec.top_p = Some(p);
        self
    }

    /// Top-k truncation.
    pub fn top_k(mut self, k: i32) -> Self {
        self.spec.top_k = Some(k);
        self
    }

    /// Min-p threshold.
    pub fn min_p(mut self, p: f32) -> Self {
        self.spec.min_p = Some(p);
        self
    }

    /// Constrain this turn's output to a grammar — JSON schema, regex, Lark,
    /// or GBNF.
    ///
    /// Enforced during decoding, so the model cannot produce output that
    /// violates it. Overrides
    /// [`EngineBuilder::grammar`](super::EngineBuilder::grammar) for this turn;
    /// [`Chat::unconstrained`] drops an engine-level default.
    pub fn grammar(mut self, grammar: GrammarSpec) -> Self {
        self.spec.grammar = Some(grammar);
        self
    }

    /// Drop any engine-level grammar for this turn.
    pub fn unconstrained(mut self) -> Self {
        self.spec.grammar = None;
        self
    }

    /// Use a fully-built [`GenSpec`], overriding everything above.
    pub fn gen_spec(mut self, spec: GenSpec) -> Self {
        self.spec = spec;
        self
    }

    // ── Tools and reasoning ─────────────────────────────────────────────────

    /// Offer tools to the model for this turn. `prompt` introduces them in the
    /// template.
    ///
    /// Overrides the session's own [`Session::tools`] for this turn. A turn
    /// that names none offers the session's set.
    pub fn tools(mut self, tools: Vec<ToolSpec>, prompt: impl Into<String>) -> Self {
        self.tools = Some((tools, prompt.into()));
        self
    }

    /// Force the reasoning channel on or off for models that expose one.
    pub fn thinking(mut self, mode: ThinkingMode) -> Self {
        self.thinking = mode;
        self
    }

    /// Offer no tools this turn, even if the session holds some.
    pub(crate) fn without_tools(mut self) -> Self {
        self.suppress_tools = true;
        self
    }

    /// Use `system` as the system prompt for this turn only.
    ///
    /// The session keeps its own. The conversation is reopened for the turn
    /// and closed again after it, so the engine never continues a prefix
    /// rendered under one prompt with a turn meant for another.
    pub(crate) fn system_override(mut self, system: Option<String>) -> Self {
        self.system_override = Some(system);
        self
    }

    /// Run tools automatically, feeding results back until the model answers.
    ///
    /// Without this a tool call is just an [`Event`](super::Event) for you to
    /// handle; with it the turn becomes a loop — generate, dispatch each call
    /// through `f`, append the results, generate again — ending when the model
    /// stops asking or [`Chat::tool_depth`] is reached.
    ///
    /// Both halves land in the session: the assistant turn that asked, and the
    /// results that came back. `f` returns the tool's output as text.
    ///
    /// ```no_run
    /// # use gen2::{legacy::Engine, Session};
    /// # let engine = Engine::load("m.gguf")?;
    /// # let mut session = Session::new();
    /// # let (tools, prompt) = (vec![], String::new());
    /// let done = engine.chat(&mut session)
    ///     .user("What is the weather in Paris?")
    ///     .tools(tools, prompt)
    ///     .on_tool(|call| match call.name.as_str() {
    ///         "get_weather" => "18C, clear".to_string(),
    ///         other => format!("no such tool: {other}"),
    ///     })
    ///     .send()?;
    /// println!("answered after {} tool rounds", done.tool_rounds);
    /// # Ok::<(), gen2::Error>(())
    /// ```
    pub fn on_tool(mut self, f: impl FnMut(&ToolCall) -> String + 'a) -> Self {
        self.handler = Some(Box::new(f));
        self
    }

    /// Cap how many rounds of tool calls a turn may run.
    ///
    /// Defaults to [`DEFAULT_TOOL_DEPTH`]. Reaching it ends the turn with
    /// [`Finish::ToolDepthReached`], which is how a model looping on the same
    /// call stops rather than running forever.
    ///
    /// Only meaningful alongside [`Chat::on_tool`].
    pub fn tool_depth(mut self, depth: usize) -> Self {
        self.tool_depth = depth;
        self
    }

    // ── Running ─────────────────────────────────────────────────────────────

    /// Run the turn, appending the reply to the session.
    ///
    /// Read it with [`Session::latest`], or use the returned [`Completion`] for
    /// stats and the finish reason.
    pub fn send(self) -> Result<Completion> {
        self.send_streaming(|_| {})
    }

    /// [`Chat::send`], with `on_token` called per fragment as it arrives.
    ///
    /// This is the one a UI wants on a blocking thread: tokens land as they
    /// decode, and the session ends up holding the finished reply.
    pub fn send_streaming(mut self, mut on_token: impl FnMut(&str)) -> Result<Completion> {
        let Some(mut handler) = self.handler.take() else {
            return self.send_once(Schedule::default(), on_token);
        };

        let engine = self.engine;
        let depth_limit = self.tool_depth;
        let spec = self.spec.clone();
        let thinking = self.thinking;
        let tools = self.tools.take();
        let session: &mut Session = self.session;
        let mut rounds = 0_usize;

        loop {
            let turn = Chat {
                mark: InputMark::Legacy(session.len()),
                engine,
                session,
                spec: spec.clone(),
                thinking,
                // The tool list is re-offered every round: the model needs to
                // see what it may call on the follow-up too, not just the first.
                tools: tools.clone(),
                suppress_tools: false,
                remote_choice: Default::default(),
                system_override: None,
                handler: None,
                tool_depth: depth_limit,
            };

            let (mut stream, session_back) = turn.begin()?;
            let mut done = stream.drain_streaming(&mut on_token)?;
            settle(engine, session_back, &stream);
            done.tool_rounds = rounds;
            session_back.note_shed(done.dropped + done.compacted);

            if done.tool_calls.is_empty() {
                session_back.push(Message::assistant_structured(done.text.clone(), None));
                return Ok(done);
            }

            // Record what was asked before what came back, so the transcript
            // reads in the order it happened.
            session_back.push(Message::assistant_tool_calls(
                done.tool_calls.iter().map(as_message_call).collect(),
            ));

            if rounds >= depth_limit {
                // Still asking, but out of budget. Report it rather than
                // looping or pretending the reply is final.
                done.finish = Finish::ToolDepthReached;
                return Ok(done);
            }

            for call in &done.tool_calls {
                let result = handler(call);
                // Tied to the call by the same id the transcript recorded for
                // it, so the pair stays a pair — for a backend replaying it,
                // and for the session's own round invariant.
                session_back.push(Message::tool_result_for(as_message_call(call).id, result));
            }
            rounds += 1;
        }
    }

    /// Run the turn and return just the reply text. Also appended to the
    /// session.
    pub fn text(self) -> Result<String> {
        Ok(self.send()?.text)
    }

    /// Run the turn and return the raw event stream.
    ///
    /// The reply is **not** appended to the session — you are draining the
    /// events, so only you know what the final text was. Push it yourself with
    /// [`Session::push`], or use [`Chat::send_streaming`], which does.
    pub fn stream(self) -> Result<TokenStream> {
        // The caller takes the stream, so nothing here can observe the
        // engine's acknowledgement. The conversation therefore stays closed
        // and the next turn rebuilds from the transcript: one extra prefill,
        // and no chance of sending a suffix of a conversation the backend does
        // not have.
        Ok(self.begin()?.0)
    }

    /// Run the turn and iterate the text fragments.
    ///
    /// As with [`Chat::stream`], the reply is not appended to the session.
    pub fn tokens(self) -> Result<Tokens> {
        Ok(self.stream()?.tokens())
    }

    pub(super) fn send_once(
        self,
        schedule: Schedule,
        on_token: impl FnMut(&str),
    ) -> Result<Completion> {
        let engine = self.engine;
        let (mut stream, session) = self.begin_turn(Vec::new(), Arc::default(), schedule)?;
        let done = stream.drain_streaming(on_token)?;
        settle(engine, session, &stream);
        session.note_shed(done.dropped + done.compacted);
        session.push(Message::assistant_structured(done.text.clone(), None));
        Ok(done)
    }

    /// Dispatch the turn, handing back the stream and the session to append to.
    pub(crate) fn begin(self) -> Result<(TokenStream, &'a mut Session)> {
        self.begin_turn(Vec::new(), Arc::default(), Schedule::default())
    }

    pub(crate) fn begin_microphone(
        self,
        staged: &[Message],
        cancel: Arc<AtomicBool>,
        schedule: Schedule,
    ) -> Result<(TokenStream, &'a mut Session)> {
        use crate::types::message::{MessageBody, MessageChunk, MessageContent};
        let mut wire_tail = staged.to_vec();
        wire_tail.push(Message {
            role: "user".into(),
            body: MessageBody::Content {
                content: MessageContent::MultipleChunks(vec![MessageChunk::Microphone]),
            },
            name: None,
            tool_call_id: None,
        });
        self.begin_turn(wire_tail, cancel, schedule)
    }

    pub(crate) fn begin_turn(
        self,
        wire_tail: Vec<Message>,
        cancel: Arc<AtomicBool>,
        schedule: Schedule,
    ) -> Result<(TokenStream, &'a mut Session)> {
        let engine = self.engine;
        let session = self.session;
        // Which engine's runtime state this turn is about (api_spec.md §17):
        // a session run on two models holds a binding per engine, and this
        // brings the right one forward. Switching is a normal turn.
        session.note_engine(engine.id());
        // A cached prefill belongs to the model that produced it. If the model
        // has been swapped since this conversation was opened, the engine's
        // cache is for weights that are gone, so the conversation reopens.
        session.note_model(engine.model_generation());
        // The backends pin the reasoning policy when a conversation opens.
        session.note_thinking(self.thinking);
        // A per-turn prompt or tool set is a different prefix from the one
        // the engine holds: build afresh, and again next turn.
        if self.system_override.is_some() || wire_tail.iter().any(|m| m.role == "assistant") {
            session.opened = false;
        }

        if let Some(media) =
            crate::session_rt::media_util::unsupported_media(session.messages(), || {
                engine.capabilities()
            })
        {
            self.mark.withdraw(session);
            return Err(Error::Unsupported(media.into()));
        }

        // Tools: this turn's, else the session's (api_spec.md §7.4).
        let tools = if self.suppress_tools {
            None
        } else {
            self.tools.or_else(|| {
                let set = session.tools();
                (!set.is_empty())
                    .then(|| (set.to_wire(), super::generation::TOOL_PROMPT.to_string()))
            })
        };
        session.offered_fingerprint = offered_fingerprint(tools.as_ref());
        // All hosted turns, including Agent rounds, replay the full transcript.
        // Derive the declarations from the effective set after suppression and narrowing.
        let mut spec = self.spec;
        if let Some(options) = &engine.cloud {
            session.opened = false;
            spec.cloud = Some(Box::new(crate::cloud::CloudTurn {
                options: options.clone(),
                choice: self.remote_choice,
                tools: tools
                    .as_ref()
                    .map(|(t, _)| crate::ToolSet::from(t.clone()))
                    .unwrap_or_default(),
                replay: crate::cloud::Replay::for_model(
                    &mut session.cloud_replay,
                    (engine.id(), engine.model_generation()),
                ),
                cancel: crate::cloud::Cancellation(cancel.clone()),
            }));
        }

        // `opened` is this layer's belief; the prefix digest is the proof
        // (§17.1). The engine may append only to a transcript prefix that is
        // byte-for-byte what it was given — same messages, same ids, same
        // tools — and anything else rebuilds. A session that switched models
        // and came back (§17.2) passes this check when nothing but the tail
        // grew; one whose history was edited, or whose engine forgot it,
        // does not.
        let held = engine.sent_through(session.id().as_str());
        if session.opened
            && !(session.prefix_still_held(held, session.offered_fingerprint)
                && session.tail_is_appendable(held))
        {
            session.opened = false;
        }

        // A conversation the engine already holds gets only what's new; one it
        // doesn't gets the whole history. Either way the system prompt travels
        // at index 0 of what the engine sees — `Session::transcript` is where
        // first-order state rejoins the message list.
        let start = !session.opened;
        let mut messages = match &self.system_override {
            // Reopened above, so the whole transcript goes — under the
            // override's prompt rather than the session's.
            Some(system) => session.transcript_with_system(system.as_deref()),
            None => session.pending(held),
        };
        messages.extend(wire_tail);

        let transcript = (!start).then(|| {
            let mut prefix = session.transcript();
            prefix.truncate(held);
            prefix
        });
        let clock = schedule.clock.unwrap_or_default();
        if !clock.schedule.get().is_some_and(|plan| plan.one_shot) {
            let owner = session.lifetime.get_or_insert_with(Arc::default);
            let _ = clock.session_owner.set(Arc::downgrade(owner));
        }
        let (tx, stream) = TokenStream::managed(engine.event_channel_capacity(), &clock);
        if let Err(error) = engine.send(ControllerCmd::RunTurn {
            priority: schedule.priority,
            start_before: schedule.start_before,
            clock: Some(clock),
            receiver: Arc::downgrade(&stream.receiver_lifetime),
            chat_id: session.id().to_string(),
            messages,
            transcript,
            gen_spec: spec,
            thinking: self.thinking,
            tools,
            tx,
            cancel,
        }) {
            if matches!(error, Error::Busy) {
                self.mark.withdraw(session);
            }
            return Err(error);
        }
        // Deliberately not recording delivery here. `send` only puts the
        // command on the controller's channel; starting the session,
        // appending, and opening the puller can all still fail. Marking the
        // conversation open and its messages delivered before any of that
        // succeeded meant a retry sent only what came *after* messages the
        // backend never took.
        //
        // The engine acknowledges instead, and [`Chat::settle`] records it.
        // A turn nobody reads far enough to see acknowledged simply stays
        // closed, and the next one rebuilds — slower, never wrong.
        Ok((stream, session))
    }
}

/// Record what the engine acknowledged holding.
///
/// Called once a turn's stream has been read far enough to know. Until then
/// the conversation stays closed, so the next turn rebuilds from the
/// authoritative transcript rather than sending a suffix of a conversation the
/// backend may not have.
pub(crate) fn settle(engine: &Engine, session: &mut Session, stream: &TokenStream) {
    let Some(delivered) = stream.accepted() else {
        return;
    };
    let already = if session.opened {
        engine.sent_through(session.id().as_str())
    } else {
        0
    };
    engine.mark_sent(session.id().as_str(), already + delivered);
    session.opened = true;
    session.record_prefix(already + delivered);
}

/// Digest of what a turn offers the model as tools: definitions, order, and
/// the prompt that introduces them. Part of the prefix identity — the same
/// transcript under different tools is a different prefix.
pub(crate) fn offered_fingerprint(tools: Option<&(Vec<ToolSpec>, String)>) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let Some((specs, prompt)) = tools else {
        return 0;
    };
    let mut h = OFFSET;
    let mut feed = |bytes: &[u8]| {
        for b in bytes {
            h ^= u64::from(*b);
            h = h.wrapping_mul(PRIME);
        }
        h ^= 0xff;
        h = h.wrapping_mul(PRIME);
    };
    feed(prompt.as_bytes());
    for spec in specs {
        feed(spec.function.name.as_bytes());
        feed(
            spec.function
                .description
                .as_deref()
                .unwrap_or_default()
                .as_bytes(),
        );
        feed(spec.function.arguments.to_string().as_bytes());
    }
    h
}

/// Translate a streamed tool call into the form a message stores.
///
/// The two differ because they answer different questions: the event carries
/// raw argument text exactly as the model emitted it, while the stored message
/// has to round-trip through the chat template. Arguments that don't parse as
/// JSON are kept as a string rather than dropped — a malformed call is still
/// part of the transcript.
fn as_message_call(call: &ToolCall) -> MessageToolCall {
    MessageToolCall {
        // Models using native tool syntax emit no id; the template only needs
        // one to be present and distinct within the turn.
        id: call.id.clone().unwrap_or_else(|| call.name.clone()),
        r#type: "function".to_string(),
        function: FunctionDefinition {
            description: None,
            name: call.name.clone(),
            arguments: crate::types::unique_json(&call.arguments)
                .unwrap_or_else(|_| serde_json::Value::String(call.arguments.clone())),
        },
    }
}

impl std::fmt::Debug for Chat<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Chat")
            .field("session", &self.session.id())
            .field("messages", &self.session.len())
            .finish_non_exhaustive()
    }
}
