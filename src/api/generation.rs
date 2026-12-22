//! [`Generation`] — one prompt against a conversation that is thrown away.

use crate::generation::ThinkingMode;
use crate::planning::{Delivery, ExecutionReceipt, GenerationPlan, RequestId};

use super::error::Result;
use super::event::{EventStream, SessionSlot, StreamCore};
use super::input::Input;
use super::model::Model;
use super::response::Response;
use super::session::Session;
use super::tool_defs::{ToolDefinition, ToolSet};
#[cfg(feature = "llama-prompt-lookup")]
use super::turn::PromptLookupRequest;
use super::turn::{GenerationOptions, Invocation, InvocationSchedule, ToolChoice, Turn};

/// How tools are introduced to a model that is offered them one-shot. The
/// same wording the agent loop uses, so a model behaves the same either way.
pub(crate) const TOOL_PROMPT: &str =
    "Call a tool when you need information or an action. Answer directly when you don't.";

/// A one-shot generation being configured.
///
/// Built by [`Model::generate`]. Runs as a [`Turn`] against an ephemeral
/// [`Session`] (api_spec.md §6): the system prompt, the input, and the reply
/// exist only for this call. When a later turn might refer back to this one —
/// a tool call that needs a follow-up, say — use a `Session` and
/// [`Model::turn`] instead.
///
/// ```no_run
/// # let model = gen2::load("m.gguf")?;
/// let response = model
///     .generate("Write a short story")
///     .system("You write terse speculative fiction.")
///     .temperature(0.8)
///     .max_tokens(512)
///     .run()?;
/// println!("{}", response.text());
/// # Ok::<(), gen2::Error>(())
/// ```
#[must_use = "call .prepare_context() to prepare or .run(), .stream(), .text(), or .structured() to generate"]
pub struct Generation<'m> {
    model: &'m Model,
    request_id: Option<RequestId>,
    scheduling: InvocationSchedule,
    input: Input,
    system: Option<String>,
    options: GenerationOptions,
    tools: Option<ToolSet>,
    tool_choice: ToolChoice,
}

impl<'m> Generation<'m> {
    pub(crate) fn new(model: &'m Model, input: Input) -> Self {
        Self {
            model,
            request_id: None,
            scheduling: InvocationSchedule::default(),
            input,
            system: None,
            options: GenerationOptions::default(),
            tools: None,
            tool_choice: ToolChoice::Auto,
        }
    }

    pub(crate) fn with_request_id(mut self, id: RequestId) -> Self {
        self.request_id = Some(id);
        self
    }

    // ── Context ─────────────────────────────────────────────────────────────

    /// A system prompt for this call.
    pub fn system(mut self, text: impl Into<String>) -> Self {
        self.system = Some(text.into());
        self
    }

    /// Attach an image to the input, by path or URL.
    ///
    /// Same as building the [`Input`] with [`Input::image`]. The model must
    /// accept images, or the call is refused before anything is generated.
    pub fn image(mut self, source: impl AsRef<std::path::Path>) -> Self {
        self.input = self.input.image(source);
        self
    }

    /// Offer tools. The model may answer with tool calls instead of text —
    /// see [`Response::tool_calls`] — and it is the caller's to run them.
    ///
    /// One-shot generation runs no tool loop: a call that needs a follow-up
    /// belongs in a `Session`. Takes a [`ToolSet`], a list of
    /// [`ToolDefinition`]s, or wire [`ToolSpec`](crate::advanced::wire::ToolSpec)s.
    pub fn tools<I>(mut self, tools: I) -> Self
    where
        I: IntoIterator,
        I::Item: Into<ToolDefinition>,
    {
        self.tools = Some(tools.into_iter().collect());
        self
    }

    /// How the model may use the tools it is offered.
    pub fn tool_choice(mut self, choice: ToolChoice) -> Self {
        self.tool_choice = choice;
        self
    }

    // ── Sampling ────────────────────────────────────────────────────────────

    /// Cap how many tokens may be generated.
    pub fn max_tokens(mut self, n: usize) -> Self {
        self.options.max_tokens = Some(n);
        self
    }

    /// Sampling temperature. `0.0` is greedy — but prefer
    /// [`Generation::greedy`], which also pins the seed.
    pub fn temperature(mut self, t: f32) -> Self {
        self.options.temperature = Some(t);
        self
    }

    /// Set the sampler seed. Backend computations can still vary.
    pub fn seed(mut self, seed: u64) -> Self {
        self.options.seed = Some(seed);
        self
    }

    /// Use temperature zero and a fixed seed. The answer may still vary.
    pub fn greedy(mut self) -> Self {
        self.options = std::mem::take(&mut self.options).greedy();
        self
    }

    /// Ask llama.cpp to try target-verified prompt lookup for this generation.
    /// Use greedy text with an explicit limit of 4 through 4096 tokens.
    /// The controller can skip proposals under load or host pressure.
    /// See [Self::explain_schedule] for eligibility. This opt-in excludes the
    /// request from ordinary generation forecasts and calibration.
    #[cfg(feature = "llama-prompt-lookup")]
    pub fn prompt_lookup(mut self) -> Self {
        self.options.prompt_lookup = Some(PromptLookupRequest::Default);
        self
    }

    /// Try [Self::prompt_lookup] with a fixed ceiling on proposals per block.
    /// The anchor is separate. Context, batch and output limits can shorten
    /// blocks. This replaces any previous lookup setting, including a time limit.
    #[cfg(feature = "llama-prompt-lookup")]
    pub fn prompt_lookup_trial(mut self, width: crate::planning::LookupWidth) -> Self {
        self.options.prompt_lookup = Some(PromptLookupRequest::Trial(width));
        self
    }

    /// Snapshot a streaming comparison for one foreground request. Use only
    /// for the same task and generation settings after validating held-out
    /// inputs. Mismatched profiles and missing measurements keep ordinary
    /// decoding. Replaces any previous lookup setting.
    #[cfg(feature = "llama-prompt-lookup")]
    pub fn calibrated_prompt_lookup(
        mut self,
        trials: &crate::planning::LookupCalibration,
        limits: crate::planning::LookupLimits,
    ) -> Self {
        self.options.prompt_lookup = Some(PromptLookupRequest::Measured(std::sync::Arc::new(
            trials.snapshot(self.model, limits),
        )));
        self
    }

    /// Try [Self::prompt_lookup] with a soft time limit per block for proposal
    /// and verification together. An overrun on more than two tokens limits
    /// future proposals to two tokens. An overrun on two or fewer stops new
    /// proposals for this generation. In-flight work can exceed the limit.
    ///
    /// Limits below one microsecond disable proposals. Calling any lookup
    /// method replaces the previous setting.
    #[cfg(feature = "llama-prompt-lookup")]
    pub fn prompt_lookup_with_block_limit(mut self, max_block: std::time::Duration) -> Self {
        self.options.prompt_lookup = Some(PromptLookupRequest::Limited(max_block));
        self
    }

    /// Nucleus sampling threshold.
    pub fn top_p(mut self, p: f32) -> Self {
        self.options.top_p = Some(p);
        self
    }

    /// Top-k truncation.
    pub fn top_k(mut self, k: i32) -> Self {
        self.options.top_k = Some(k);
        self
    }

    /// Min-p threshold.
    pub fn min_p(mut self, p: f32) -> Self {
        self.options.min_p = Some(p);
        self
    }

    /// The reasoning channel, on models that expose one.
    pub fn reasoning(mut self, mode: ThinkingMode) -> Self {
        self.options.reasoning = mode;
        self
    }

    /// Request a text, speech, or interleaved reply.
    pub fn output_mode(mut self, mode: crate::generation::OutputMode) -> Self {
        self.options.output_mode = mode;
        self
    }

    /// Every common control at once, replacing what was set so far.
    pub fn options(mut self, options: GenerationOptions) -> Self {
        #[cfg(feature = "llama-prompt-lookup")]
        let options = GenerationOptions {
            prompt_lookup: self.options.prompt_lookup,
            ..options
        };
        self.options = options;
        self
    }

    /// Schedule this generation as foreground (default) or background work.
    pub fn priority(mut self, priority: crate::Priority) -> Self {
        self.scheduling.set_priority(priority);
        self
    }

    /// Change this generation's priority while queued or running.
    /// Take the handle before consuming the builder. Later calls are independent.
    pub fn priority_handle(&self) -> crate::planning::PriorityHandle {
        self.scheduling.priority_handle()
    }

    /// Refuse to begin work at or after this monotonic deadline.
    /// The deadline does not interrupt inference once it starts.
    pub fn start_before(mut self, deadline: std::time::Instant) -> Self {
        self.scheduling.start_before = Some(deadline);
        self
    }

    /// Override the runtime's prefill preference for this text generation.
    pub fn prefill_policy(mut self, policy: crate::planning::PrefillPolicy) -> Self {
        self.scheduling.prefill_request =
            Some(Box::new(crate::planning::PrefillRequest::Fixed(policy)));
        self
    }

    /// Compare Responsive and FirstText on resident greedy text with
    /// a positive explicit output cap. Pair trials with the same native
    /// context allocation and without prompt lookup.
    /// The last prefill builder on this request wins.
    pub fn prefill_trial(mut self, policy: crate::planning::PrefillPolicy) -> Self {
        self.scheduling.prefill_request =
            Some(Box::new(crate::planning::PrefillRequest::Trial(policy)));
        self
    }

    /// Apply measured one-shot prefill to matching greedy text. Use the same
    /// explicit output cap as the trials. The step budget applies to measured
    /// performance and does not guarantee a deadline for future batches.
    /// The last prefill builder on this request wins.
    pub fn calibrated_prefill(
        mut self,
        profile: &crate::planning::PrefillCalibration,
        max_step: std::time::Duration,
    ) -> Self {
        self.scheduling.prefill_request = Some(Box::new(
            crate::planning::PrefillRequest::Calibrated(profile.snapshot(self.model), max_step),
        ));
        self
    }

    /// Keep this invocation's report through history eviction, even on failure
    /// or cancellation. Repeated calls share a receipt. A dropped builder
    /// never publishes a report. Returns None when execution history is off.
    pub fn execution_receipt(&mut self) -> Option<ExecutionReceipt> {
        self.scheduling.execution_receipt(self.model)
    }

    /// Snapshot the schedule and forecast inputs for this delivery method.
    /// This reserves nothing. Dispatch rechecks host and model state.
    pub fn explain_for(&self, delivery: Delivery) -> GenerationPlan {
        let bucket = match self.input.parts() {
            [super::input::InputPart::Text(text)] => {
                crate::planning::InputSizeEstimate::bucket(text.len())
            }
            _ => None,
        };
        GenerationPlan::new(
            self.schedule(Invocation::OneShot(delivery)),
            self.options.max_tokens,
            bucket,
        )
    }

    /// Preview the streaming schedule without staging input or dispatching.
    /// For a blocking request use [`Self::explain_blocking_schedule`].
    /// A later structured request adds a schema and is planned at dispatch.
    pub fn explain_schedule(&self) -> crate::planning::SchedulePlan {
        *self.explain_for(Delivery::Stream).schedule()
    }

    /// Preview [`Self::run`] or [`Self::text`]. The controller rechecks
    /// host pressure, competing work and backend support at each batch.
    pub fn explain_blocking_schedule(&self) -> crate::planning::SchedulePlan {
        *self.explain_for(Delivery::Complete).schedule()
    }

    /// Forecast elapsed time for a streamed one-shot text reply at this generation's
    /// positive token limit. Supply the original trial key before any profile
    /// derivation. Enable `reuse_one_shot_contexts(true)` and use eligible greedy
    /// text. Without a context prediction this returns `ForecastMiss::NoContextPlan`.
    /// The preview reserves no context and may race with dispatch.
    pub fn explain_reply_forecast(
        &self,
        table: &crate::planning::Calibration,
        base: crate::planning::CalibrationKey,
    ) -> crate::planning::GenerationForecast {
        self.explain_for(Delivery::Stream).forecast(table, base)
    }

    /// Preview the scheduling and allocation policy for [`Self::validated_request`].
    /// Schema validation and the exact token budget check still run on submission.
    #[cfg(feature = "validation")]
    pub fn explain_checked_schedule(&self) -> crate::planning::SchedulePlan {
        self.schedule(Invocation::CheckedJson)
    }

    fn schedule(&self, invocation: Invocation) -> crate::planning::SchedulePlan {
        self.options.schedule(
            self.model,
            self.scheduling.current_priority(),
            self.scheduling.prefill_request.as_deref().copied(),
            self.model.loaded().requires_restore(),
            invocation,
            || {
                (matches!(self.tool_choice, ToolChoice::None)
                    || self.tools.as_ref().is_none_or(ToolSet::is_empty))
                    && self
                        .input
                        .parts()
                        .iter()
                        .all(|part| matches!(part, super::input::InputPart::Text(_)))
            },
        )
    }

    /// Prepare an empty llama.cpp context on a worker before the first request.
    /// Returns true on allocation or false if a spare is already available.
    /// This blocks until the controller replies. It never restores a model,
    /// processes the prompt or reserves the spare for this particular request.
    ///
    /// Requires [`reuse_one_shot_contexts`](crate::advanced::runtime::RuntimeBuilder::reuse_one_shot_contexts) and a
    /// [crate::planning::ContextPolicy::TryReuse] schedule. Ineligible requests
    /// return [crate::Error::Unsupported]. Host restrictions, competing work or
    /// a full controller return [crate::Error::Busy]. An evicted model returns
    /// [crate::Error::ModelNotLoaded].
    pub fn prepare_context(&self) -> crate::Result<bool> {
        self.prepare_native(false)
    }

    /// Prepare a spare GPU context with one synthetic prefill and one decode.
    ///
    /// Run on an idle worker before the first independent request. This blocks
    /// until the native work finishes. It never reads the prompt or samples
    /// an answer. The next request still processes its entire prompt.
    ///
    /// Has the same eligibility and errors as [Self::prepare_context] and
    /// requires GPU offload. Returns false if the spare already completed
    /// this preparation. An interrupted preparation discards the context.
    pub fn prepare_inference(&self) -> crate::Result<bool> {
        self.prepare_native(true)
    }

    fn prepare_native(&self, compute: bool) -> crate::Result<bool> {
        let unsupported = || crate::Error::Unsupported("one-shot context preparation".into());
        #[cfg(not(feature = "backend-llamacpp"))]
        {
            let _ = compute;
            Err(unsupported())
        }
        #[cfg(feature = "backend-llamacpp")]
        {
            use crate::planning::ContextPolicy;
            let loaded = self.model.loaded();
            let generation = loaded
                .session_cache
                .as_ref()
                .map(crate::kv::Cache::prewarm_generation);
            let plan = self.explain_schedule();
            match plan.context_policy {
                Some(ContextPolicy::Host) => return Err(crate::Error::Busy),
                Some(ContextPolicy::TryReuse) => {}
                _ => return Err(unsupported()),
            }
            let _pin = loaded.pin()?;
            if !loaded.is_resident() {
                return Err(crate::Error::ModelNotLoaded);
            }
            if !loaded.engine.controller().model.sole_pin()
                || plan.residency_generation != loaded.residency_generation()
            {
                return Err(crate::Error::Busy);
            }
            loaded.engine.prepare_context(
                generation.ok_or_else(unsupported)?,
                if compute {
                    plan.preparation_tokens()
                } else {
                    None
                },
            )
        }
    }

    // ── Running ─────────────────────────────────────────────────────────────

    /// Run it and return the reply text.
    pub fn text(self) -> Result<String> {
        Ok(self.run()?.text())
    }

    /// Run it and return the full [`Response`].
    /// By default, blocking one-shot text favors throughput on idle Metal.
    /// Set [`Self::prefill_policy`] to Responsive to retain smaller batches.
    pub fn run(self) -> Result<Response> {
        let (core, session) = self.begin(Delivery::Complete)?;
        EventStream::new(core, session).finish()
    }

    /// Run it as a stream of semantic [`Event`](super::event::Event)s.
    ///
    /// The stream owns the ephemeral session, so it borrows nothing:
    /// [`EventStream::finish`] returns the same [`Response`] as
    /// [`run`](Generation::run), with no message id to name.
    pub fn stream(self) -> Result<EventStream<'static>> {
        let (core, session) = self.begin(Delivery::Stream)?;
        Ok(EventStream::new(core, session))
    }

    pub(super) fn begin(
        mut self,
        delivery: Delivery,
    ) -> Result<(StreamCore, SessionSlot<'static>)> {
        self.scheduling.delivery = Some(delivery);
        let (model, session, staged) = self.prepare();
        let (core, session) = staged.begin(model, session)?;
        Ok((core, SessionSlot::Owned(Box::new(session))))
    }

    /// Run it and decode the reply as `T` (api_spec.md §13, §28.11).
    ///
    /// See [`Turn::structured`] for how the schema is enforced.
    ///
    /// ```no_run
    /// # let model = gen2::load("m.gguf")?;
    /// #[derive(serde::Deserialize, gen2::schemars::JsonSchema)]
    /// struct Invoice { vendor: String, total: f64 }
    ///
    /// let invoice: Invoice = model
    ///     .generate("Acme Ltd — total $1,240.00")
    ///     .system("Extract the invoice fields")
    ///     .structured()?;
    /// # Ok::<(), gen2::Error>(())
    /// ```
    pub fn structured<T>(self) -> Result<T>
    where
        T: serde::de::DeserializeOwned + schemars::JsonSchema,
    {
        let (model, mut session, staged) = self.prepare();
        let done = staged.turn(model, &mut session).structured::<T>();
        model.engine().forget(&session);
        done
    }

    /// The ephemeral session, and what the turn on it will carry.
    pub(crate) fn prepare(self) -> (&'m Model, Session, Staged) {
        let mut session = Session::new();
        if let Some(system) = self.system {
            session.set_system(system);
        }
        if let Some(tools) = self.tools {
            session.set_tools(tools);
        }
        let staged = Staged {
            request_id: self.request_id,
            scheduling: self.scheduling,
            message: self.input.into_message(),
            options: self.options,
            tool_choice: self.tool_choice,
        };
        (self.model, session, staged)
    }
}

/// What a one-shot call stages on its turn.
pub(crate) struct Staged {
    request_id: Option<RequestId>,
    scheduling: InvocationSchedule,
    message: crate::types::message::Message,
    options: GenerationOptions,
    tool_choice: ToolChoice,
}

impl Staged {
    pub(crate) fn turn<'a>(self, model: &'a Model, session: &'a mut Session) -> Turn<'a> {
        Turn::new(model, session, self.request_id)
            .one_shot(self.scheduling)
            .message(self.message)
            .options(self.options)
            .tool_choice(self.tool_choice)
    }

    /// Dispatch the turn on a session the stream will own. A turn refused
    /// before dispatch forgets the session, as a finished one would.
    pub(crate) fn begin(
        self,
        model: &Model,
        mut session: Session,
    ) -> Result<(StreamCore, Session)> {
        match self.turn(model, &mut session).begin() {
            Ok((core, _)) => Ok((core, session)),
            Err(e) => {
                model.engine().forget(&session);
                Err(e)
            }
        }
    }
}

impl std::fmt::Debug for Generation<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Generation")
            .field("model", &self.model.id())
            .field("input", &self.input)
            .field("system", &self.system)
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::output::FinishReason;
    use crate::api::runtime::Runtime;
    use crate::test_support::{Gate, Script, Step};

    #[test]
    fn interruptible_prefill_survives_a_priority_change_without_history() {
        use crate::{Priority, planning::PrefillPolicy::*};

        for history in [0, 4] {
            let runtime = Runtime::builder()
                .prefill_policy(FirstText)
                .execution_history(history)
                .build()
                .unwrap();
            let script = Script::new().say(["ok"]);
            let gate = Gate::new();
            script.block_next_prefill(gate.clone());
            let model = runtime.scripted_in(script.clone(), 1);
            let generation = model.generate("go").prefill_policy(Interruptible);
            let handle = generation.priority_handle();
            let plan = generation.explain_schedule();
            assert_eq!(plan.prefill_policy, Interruptible);
            assert_eq!(plan.adaptive_prefill_limit.unwrap().get(), 4);
            let stream = generation.stream().unwrap();
            assert!(gate.wait_until_reached());
            handle.set(Priority::Background);
            gate.open();
            let reply = stream.finish().unwrap();
            assert_eq!(reply.text(), "ok");
            model.info();
            assert_eq!(script.count("limited_prompt_batch"), 2);
            assert_eq!(
                model.generate("next").explain_schedule().prefill_policy,
                FirstText
            );
            if history > 0 {
                let id = reply.execution_report().unwrap().request_id;
                assert_eq!(runtime.schedule_plan(id), Some(plan));
                let analysis = runtime.explain_analyze(id).unwrap();
                assert_eq!(analysis.prefill.unwrap().limited_requests, 2);
                assert!(
                    analysis
                        .to_string()
                        .contains("Adaptive prompt batch limit 4 tokens")
                );
            } else {
                assert!(reply.execution_report().is_none());
            }
        }
    }

    #[test]
    fn priority_preview_matches_dispatch_and_promotion_reaches_the_next_batch() {
        use crate::{Priority, planning::PrefillPolicy};

        let runtime = Runtime::builder()
            .prefill_policy(PrefillPolicy::FirstText)
            .execution_history(4)
            .build()
            .unwrap();
        let script = Script::new().say(["ok"]);
        let gate = Gate::new();
        script.block_next_prefill(gate.clone());
        let model = runtime.scripted_in(script, 1);
        let generation = model.generate("hello");
        let handle = generation.priority_handle();
        let generation = generation
            .priority(Priority::Background)
            .options(GenerationOptions::new().max_tokens(8));
        assert_eq!(handle.get(), Priority::Background);
        let plan = generation.explain_schedule();
        assert_eq!(plan.prefill_policy, PrefillPolicy::Responsive);
        let stream = generation.stream().unwrap();
        assert!(gate.wait_until_reached());
        handle.set(Priority::Foreground);
        gate.open();
        let response = stream.finish().unwrap();
        assert_eq!(response.text(), "ok");
        let report = response.execution_report().unwrap();
        assert_eq!(report.plan.priority, Priority::Background);
        assert_eq!(runtime.schedule_plan(report.request_id), Some(plan));
        // The terminal event precedes slot release. Wait for the next
        // controller command before reading the post-release counters.
        model.info();
        let stats = runtime.prefill_stats(report.request_id).unwrap();
        assert_eq!(stats.steps, 2);
        assert_eq!(stats.first_text_requests, 1);
    }

    #[test]
    fn refused_generations_leave_the_next_call_independent() {
        use crate::{Error, Priority, planning::HostSignals};
        use std::time::Instant;

        let runtime = Runtime::builder().execution_history(0).build().unwrap();
        let script = Script::new().say(["ok"]);
        let model = runtime.scripted_in(script.clone(), 1);
        let mut host = HostSignals::at(Instant::now());
        host.paused = true;
        crate::api::runtime::host::publish_host_sample(&runtime, host);

        let generation = model.generate("deferred");
        let handle = generation.priority_handle();
        handle.set(Priority::Background);
        assert!(matches!(generation.run(), Err(Error::Busy)));
        let expired = model
            .generate("expired")
            .start_before(Instant::now())
            .options(GenerationOptions::new());
        assert!(matches!(
            expired.structured::<Invoice>(),
            Err(Error::DeadlineExceeded)
        ));
        assert!(script.specs_seen().is_empty());
        assert_eq!(model.generate("fresh").text().unwrap(), "ok");
    }

    #[cfg(feature = "llama-prompt-lookup")]
    #[test]
    fn prompt_lookup_preview_matches_dispatch_with_and_without_history() {
        use crate::backend::common::speculative::SpeculativeMode;
        use crate::planning::{
            ContextPolicy, DecodeStats, DraftStats, PrefillPolicy, PromptLookupPolicy,
        };
        for history in [0, 4] {
            let runtime = Runtime::builder()
                .execution_history(history)
                .reuse_one_shot_contexts(history != 0)
                .prefill_policy(PrefillPolicy::FirstText)
                .build()
                .unwrap();
            let script = Script::new().say(["ok"]);
            let model = runtime.scripted_in(script.clone(), 0);
            let ordinary = model
                .generate("go")
                .greedy()
                .max_tokens(4)
                .explain_schedule();
            assert!(
                serde_json::to_value(ordinary)
                    .unwrap()
                    .get("prompt_lookup")
                    .is_none()
            );
            let generation = model
                .generate("go")
                .prompt_lookup()
                .options(GenerationOptions::new().greedy().max_tokens(4));
            let preview = generation.explain_schedule();
            assert_eq!(preview.prompt_lookup, Some(PromptLookupPolicy::TryLookup));
            assert_eq!(preview.prefill_policy, PrefillPolicy::FirstText);
            assert_eq!(
                preview.context_policy,
                Some(if history == 0 {
                    ContextPolicy::Disabled
                } else {
                    ContextPolicy::TryReuse
                })
            );
            assert_eq!(preview.expected_context, ordinary.expected_context);
            assert!(script.seen().is_empty());
            assert!(runtime.execution_reports().is_empty());
            generation.stream().unwrap().finish().unwrap();
            assert_eq!(
                script.specs_seen()[0].speculative,
                Some(SpeculativeMode::Pld)
            );
            if history == 0 {
                assert!(runtime.execution_reports().is_empty());
                continue;
            }
            let id = runtime.execution_reports()[0].request_id;
            let mut analysis = runtime.explain_analyze(id).unwrap();
            assert_eq!(analysis.schedule, Some(preview));
            assert!(analysis.draft.is_none());
            assert_eq!(
                serde_json::to_value(&analysis).unwrap()["schedule"]["prompt_lookup"],
                "TryLookup"
            );
            analysis.decode = Some(DecodeStats {
                draft: Some(DraftStats {
                    blocks: 1,
                    ..Default::default()
                }),
                ..Default::default()
            });
            let display = analysis.to_string();
            assert!(display.contains("Prompt lookup policy TryLookup"));
            assert!(display.contains("Prompt lookup 1 blocks"));
            assert!(!display.contains("DFlash2"));
        }
    }

    #[cfg(feature = "llama-prompt-lookup")]
    #[test]
    fn lookup_trial_replaces_limits_and_matches_dispatch() {
        use crate::planning::{LookupWidth::*, PromptLookupPolicy::*};
        use std::time::Duration;

        for (history, width, proposals) in [(0, Two, 2), (4, Two, 2), (4, Four, 4)] {
            let runtime = Runtime::builder()
                .execution_history(history)
                .build()
                .unwrap();
            let script = Script::new().say(["ok"]);
            let model = runtime.scripted_in(script.clone(), 0);
            let trial = || {
                model
                    .generate("go")
                    .prompt_lookup_with_block_limit(Duration::ZERO)
                    .prompt_lookup_trial(width)
                    .options(GenerationOptions::new().greedy().max_tokens(8))
            };
            let preview = trial().explain_blocking_schedule();
            assert_eq!(preview.lookup_trial, Some(width));
            assert_eq!(preview.lookup_block_budget_us, None);
            assert_eq!(preview.prompt_lookup, Some(TryLookup));
            assert_eq!(
                serde_json::to_value(preview).unwrap()["lookup_trial"],
                format!("{width:?}")
            );
            assert_eq!(
                trial().temperature(0.4).explain_schedule().prompt_lookup,
                Some(NonGreedy)
            );
            let reset = trial().prompt_lookup().explain_schedule();
            assert!(
                serde_json::to_value(reset)
                    .unwrap()
                    .get("lookup_trial")
                    .is_none()
            );
            let limited = trial()
                .prompt_lookup_with_block_limit(Duration::ZERO)
                .explain_schedule();
            assert_eq!(limited.lookup_trial, None);
            assert_eq!(limited.prompt_lookup, Some(StepBudget));
            trial().run().unwrap();
            assert_eq!(
                script.specs_seen()[0].speculative,
                Some(crate::backend::common::speculative::SpeculativeMode::Pld)
            );
            if history != 0 {
                let id = runtime.execution_reports()[0].request_id;
                let analysis = runtime.explain_analyze(id).unwrap();
                assert_eq!(analysis.schedule, Some(preview));
                assert!(
                    analysis
                        .to_string()
                        .contains(&format!("Lookup trial width {proposals} proposals"))
                );
            }
        }
    }

    #[cfg(feature = "llama-prompt-lookup")]
    #[test]
    fn prompt_lookup_block_limit_survives_options_and_dispatch() {
        use crate::backend::common::speculative::SpeculativeMode;
        use crate::planning::PromptLookupPolicy::{StepBudget, TryLookup};
        use std::time::Duration;

        for (history, limit, budget_us, policy) in [
            (0, Duration::from_nanos(1999), 1, TryLookup),
            (4, Duration::from_millis(5), 5000, TryLookup),
            (4, Duration::MAX, u64::MAX, TryLookup),
            (4, Duration::from_nanos(999), 0, StepBudget),
            (0, Duration::ZERO, 0, StepBudget),
        ] {
            let runtime = Runtime::builder()
                .execution_history(history)
                .build()
                .unwrap();
            let script = Script::new().say(["ok"]);
            let model = runtime.scripted_in(script.clone(), 0);
            let generation = model
                .generate("go")
                .prompt_lookup()
                .prompt_lookup_with_block_limit(limit)
                .options(GenerationOptions::new().greedy().max_tokens(4));
            let preview = generation.explain_blocking_schedule();
            assert_eq!(preview.prompt_lookup, Some(policy));
            assert_eq!(preview.lookup_block_budget_us, Some(budget_us));
            assert_eq!(
                serde_json::to_value(preview).unwrap()["lookup_block_budget_us"],
                budget_us
            );
            generation.run().unwrap();
            assert_eq!(
                script.specs_seen()[0].speculative,
                (policy == TryLookup).then_some(SpeculativeMode::Pld)
            );
            if history == 0 {
                assert!(runtime.execution_reports().is_empty());
            } else {
                let id = runtime.execution_reports()[0].request_id;
                assert_eq!(runtime.schedule_plan(id), Some(preview));
            }
        }
    }

    #[cfg(feature = "llama-prompt-lookup")]
    #[test]
    fn prompt_lookup_declines_incompatible_requests_and_host_pressure() {
        use crate::planning::{HostSignals, PromptLookupPolicy::*};
        let mut settings = crate::engine::Settings::default();
        settings.stopping.max_tokens = Some(16);
        let runtime = Runtime::builder()
            .settings(settings)
            .execution_history(4)
            .build()
            .unwrap();
        let script = Script::new().say(["ok"]);
        let model = runtime.scripted_in(script.clone(), 0);
        let text = || model.generate("go").greedy().prompt_lookup();
        let policy = |g: Generation<'_>| g.explain_schedule().prompt_lookup.unwrap();
        assert_eq!(policy(text()), OutputLimit);
        for cap in [0, 1, 3, 4097] {
            assert_eq!(policy(text().max_tokens(cap)), OutputLimit);
        }
        let capped = || text().max_tokens(4096);
        assert_eq!(policy(capped()), TryLookup);
        let limited = || capped().prompt_lookup_with_block_limit(std::time::Duration::ZERO);
        assert_eq!(policy(limited().temperature(0.4)), NonGreedy);
        let reset = limited().prompt_lookup().explain_schedule();
        assert_eq!(reset, capped().explain_schedule());
        assert!(
            serde_json::to_value(reset)
                .unwrap()
                .get("lookup_block_budget_us")
                .is_none()
        );
        assert_eq!(policy(capped().temperature(0.4)), NonGreedy);
        assert_eq!(policy(capped().image("never-opened.png")), Incompatible);
        assert_eq!(
            policy(capped().output_mode(crate::generation::OutputMode::Speech)),
            Incompatible
        );
        assert_eq!(
            policy(capped().tools([ToolDefinition::new("weather")])),
            Incompatible
        );
        let (model, mut session, staged) = capped().prepare();
        let structured = staged
            .turn(model, &mut session)
            .json_schema::<Invoice>()
            .unwrap();
        assert_eq!(
            structured.explain_schedule().prompt_lookup,
            Some(Incompatible)
        );

        let mut host = HostSignals::at(std::time::Instant::now());
        host.power_saving = Some(true);
        crate::api::runtime::host::publish_host_sample(&runtime, host);
        let preview = capped().explain_blocking_schedule();
        assert_eq!(preview.prompt_lookup, Some(Host));
        assert_eq!(policy(limited()), Host);
        assert_eq!(
            policy(capped().prompt_lookup_with_block_limit(std::time::Duration::from_millis(1))),
            Host
        );
        capped().run().unwrap();
        let id = runtime.execution_reports()[0].request_id;
        assert_eq!(runtime.schedule_plan(id), Some(preview));
        assert_eq!(script.specs_seen()[0].speculative, None);
    }

    #[cfg(all(feature = "llama-prompt-lookup", feature = "backend-llamacpp"))]
    #[test]
    #[ignore = "requires a local Qwen3 or Llama chat GGUF in PIO_TEST_MODEL"]
    fn injected_lookup_limit_drains_verified_tokens_then_stops_new_blocks() {
        use crate::planning::{
            GenerationContext, LookupSnapshot, LookupWidth, NativePhase, PrefillPolicy,
        };
        use std::sync::Arc;

        let runtime = Runtime::builder()
            .execution_history(4)
            .reuse_one_shot_contexts(true)
            .include_meta(false)
            .prefill_policy(PrefillPolicy::FirstText)
            .build()
            .unwrap();
        let model = runtime
            .load_with(std::env::var_os("PIO_TEST_MODEL").unwrap())
            .context(4096)
            .load()
            .unwrap();
        let words = ["apple"; 16].join(" ");
        let input = format!("Repeat this sequence. Respond with only the sequence.\n{words}");
        let generate = || {
            model
                .generate(input.clone())
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(16)
        };
        generate().prepare_context().unwrap();
        let run = |request: Generation<'_>| {
            let reply = request.run().unwrap();
            assert_eq!(reply.text(), words);
            assert_eq!(runtime.stats().active_sessions, 0);
            let a = runtime
                .explain_analyze(reply.execution_report().unwrap().request_id)
                .unwrap();
            assert_eq!(a.generation_context(), Some(GenerationContext::Reused));
            assert_eq!(a.report.outcome, crate::planning::Outcome::Length);
            assert_eq!(a.report.completion_tokens, Some(16));
            a
        };
        let control = run(generate());
        for width in [LookupWidth::Two, LookupWidth::Four] {
            for us in [1, u64::MAX] {
                let mut request = generate();
                request.options.prompt_lookup = Some(PromptLookupRequest::Measured(Arc::new(
                    LookupSnapshot::with_test_budget(&control, width, us),
                )));
                let a = run(request);
                let work = a.decode.unwrap().draft.unwrap();
                let state = work.lookup.unwrap();
                assert_eq!(a.schedule.unwrap().lookup_block_budget_us, Some(us));
                assert_eq!(a.prefill.unwrap().lookup_width, Some(width));
                assert!(work.accepted > 0);
                let decodes = a.native[&NativePhase::Decode];
                assert_eq!(
                    decodes.submitted_tokens,
                    Some(decodes.calls + work.verified)
                );
                if us == 1 {
                    assert_eq!(work.blocks, 1);
                    assert_eq!(decodes.calls + work.accepted, 15);
                    assert_eq!((state.overruns, state.proposal_limit), (1, 0));
                } else {
                    assert!(work.blocks > 1);
                    assert_eq!(
                        (state.overruns, state.proposal_limit),
                        (0, width.proposals())
                    );
                }
                eprintln!(
                    "width {width:?} budget {us} µs blocks {} verified {} accepted {} decode calls {} overruns {}",
                    work.blocks, work.verified, work.accepted, decodes.calls, state.overruns
                );
            }
        }
    }

    #[test]
    fn independent_prefill_trials_require_capped_greedy_text() {
        use crate::planning::{PrefillFallback::Incompatible, PrefillPolicy::*};
        let runtime = Runtime::builder().execution_history(4).build().unwrap();
        let model = runtime.scripted_in(Script::new().say(["ok"]), 0);
        let trial = || model.generate("hello").greedy().prefill_trial(FirstText);
        let capped = || trial().max_tokens(4);
        assert_eq!(
            trial().explain_schedule().prefill_fallback,
            Some(Incompatible)
        );
        assert_eq!(
            capped()
                .temperature(0.4)
                .explain_schedule()
                .prefill_fallback,
            Some(Incompatible)
        );
        #[cfg(feature = "validation")]
        assert_eq!(
            capped().explain_checked_schedule().prefill_fallback,
            Some(Incompatible)
        );
        #[cfg(feature = "llama-prompt-lookup")]
        assert_eq!(
            capped().prompt_lookup().explain_schedule().prefill_fallback,
            Some(Incompatible)
        );
        assert!(
            !capped()
                .prefill_policy(Responsive)
                .explain_schedule()
                .prefill_trial
        );
        let preview = capped().explain_blocking_schedule();
        assert!(preview.prefill_trial);
        assert_eq!(preview.prefill_policy, FirstText);
        let id = capped()
            .run()
            .unwrap()
            .execution_report()
            .unwrap()
            .request_id;
        assert_eq!(runtime.schedule_plan(id), Some(preview));
    }

    #[test]
    fn context_policy_preview_is_read_only_and_matches_dispatch() {
        use crate::planning::{ContextPolicy, PrefillPolicy};
        let runtime = Runtime::builder()
            .execution_history(4)
            .prefill_policy(PrefillPolicy::FirstText)
            .reuse_one_shot_contexts(true)
            .build()
            .unwrap();
        let script = Script::new().say(["ok"]);
        let model = runtime.scripted_in(script.clone(), 0);
        let generation = model.generate("hello").greedy();
        let plan = generation.explain_blocking_schedule();
        let expected = if cfg!(feature = "backend-llamacpp") {
            ContextPolicy::TryReuse
        } else {
            ContextPolicy::Incompatible
        };
        assert_eq!(plan.context_policy, Some(expected));
        assert_eq!(
            plan.expected_context,
            cfg!(feature = "backend-llamacpp")
                .then_some(crate::planning::GenerationContext::Created)
        );
        assert_eq!(plan.prefill_policy, PrefillPolicy::FirstText);
        assert_eq!(generation.explain_blocking_schedule(), plan);
        assert!(matches!(
            generation.prepare_context(),
            Err(crate::Error::Unsupported(_))
        ));
        assert_eq!(runtime.stats().active_sessions, 0);
        assert!(runtime.execution_reports().is_empty());
        assert!(script.seen().is_empty());
        generation.run().unwrap();
        let id = runtime.execution_reports()[0].request_id;
        assert_eq!(serde_json::to_value(id).unwrap(), 1);
        let analysis = runtime.explain_analyze(id).unwrap();
        assert_eq!(analysis.schedule, Some(plan));
        assert_eq!(
            serde_json::to_value(&analysis).unwrap()["schedule"]["context_policy"],
            format!("{expected:?}")
        );
        assert!(
            analysis
                .to_string()
                .contains(&format!("Context policy {expected:?}"))
        );
        if plan.expected_context.is_some() {
            assert_eq!(
                serde_json::to_value(plan).unwrap()["expected_context"],
                "Created"
            );
            assert!(
                analysis
                    .to_string()
                    .contains("Context expected Created   Actual Unobserved")
            );
        }
        let conversation = model.turn(&mut Session::new()).greedy().explain_schedule();
        assert!(
            serde_json::to_value(conversation)
                .unwrap()
                .get("expected_context")
                .is_none()
        );
        assert!(
            serde_json::to_value(conversation)
                .unwrap()
                .get("context_policy")
                .is_none()
        );
    }

    #[test]
    fn context_policy_reports_why_reuse_is_declined() {
        use crate::planning::{ContextPolicy::*, HostSignals};
        let model = Runtime::scripted(Script::new());
        let policy = |generation: Generation<'_>| {
            let plan = generation.explain_schedule();
            assert_eq!(
                plan.expected_context.is_some(),
                plan.context_policy == Some(TryReuse)
            );
            plan.context_policy.unwrap()
        };
        assert_eq!(policy(model.generate("x").greedy()), Disabled);

        let runtime = Runtime::builder()
            .reuse_one_shot_contexts(true)
            .build()
            .unwrap();
        let model = runtime.scripted_in(Script::new(), 0);
        let text = || model.generate("x").greedy();
        if !cfg!(feature = "backend-llamacpp") {
            assert_eq!(policy(text()), Incompatible);
            return;
        }
        assert_eq!(policy(text()), TryReuse);
        let pin = model.loaded().pin().unwrap();
        assert!(matches!(text().prepare_context(), Err(crate::Error::Busy)));
        drop(pin);
        assert!(matches!(
            text().image("never-opened.png").prepare_context(),
            Err(crate::Error::Unsupported(_))
        ));
        assert_eq!(policy(text().temperature(0.7)), NonGreedy);
        assert_eq!(policy(text().image("never-opened.png")), Incompatible);
        assert_eq!(
            policy(
                model
                    .generate(Input::new().audio_pcm(vec![0.; 320]))
                    .greedy()
            ),
            Incompatible
        );
        assert_eq!(
            policy(text().tools([ToolDefinition::new("weather")])),
            Incompatible
        );
        let mut host = HostSignals::at(std::time::Instant::now());
        host.power_saving = Some(true);
        crate::api::runtime::host::publish_host_sample(&runtime, host);
        assert_eq!(policy(text()), Host);
        assert!(matches!(text().prepare_context(), Err(crate::Error::Busy)));
        runtime.evict(&model).unwrap();
    }

    #[cfg(feature = "backend-llamacpp")]
    #[test]
    fn forecasts_freeze_context_and_keep_delivery_profiles_separate() {
        use crate::planning::{
            Calibration, CalibrationKey, CostSample, ForecastMiss, GenerationContext, HostSignals,
            Measurement, PrefillPolicy,
        };
        let runtime = Runtime::builder()
            .reuse_one_shot_contexts(true)
            .execution_history(1)
            .build()
            .unwrap();
        let model = runtime.scripted_in(Script::new().say(["done"]), 0);
        let generation = model
            .generate("go")
            .greedy()
            .max_tokens(4)
            .prefill_policy(PrefillPolicy::Responsive);
        let complete = generation.explain_for(Delivery::Complete);
        let stream = generation.explain_for(Delivery::Stream);
        assert_eq!(complete.schedule(), &generation.explain_blocking_schedule());
        assert_eq!(stream.schedule(), &generation.explain_schedule());
        assert_eq!(
            complete.schedule().prefill_policy,
            stream.schedule().prefill_policy
        );
        let base = CalibrationKey {
            environment: [1; 32],
            workload: [2; 32],
            variant: [3; 32],
            context_tokens: 2048,
            output_tokens: 4,
            warm: true,
            power_saving: false,
        };
        let key = base
            .for_generation_delivery(GenerationContext::Created, Delivery::Complete)
            .for_reply(4);
        let mut table = Calibration::new(1);
        for _ in 0..30 {
            table
                .record(
                    key,
                    Measurement::Success(CostSample {
                        setup_us: 0,
                        queue_us: 0,
                        first_visible_us: 1,
                        remaining_decode_us: 20,
                        decode_intervals: 3,
                        validation_us: 0,
                        peak_bytes: 0,
                        energy_microjoules: None,
                    }),
                )
                .unwrap();
        }
        let predicted = complete.forecast(&table, base);
        assert_eq!(predicted.outcome.unwrap().successes, 30);
        assert_eq!(predicted.max_tokens, Some(4));
        let streamed = generation.explain_reply_forecast(&table, base);
        assert_eq!(streamed, stream.forecast(&table, base));
        assert!(matches!(
            streamed.outcome,
            Err(ForecastMiss::InsufficientEvidence { successes: 0, .. })
        ));
        let mut host = HostSignals::at(std::time::Instant::now());
        host.power_saving = Some(true);
        crate::api::runtime::host::publish_host_sample(&runtime, host);
        assert_eq!(complete.forecast(&table, base), predicted);
        assert_eq!(
            generation
                .explain_for(Delivery::Complete)
                .forecast(&table, base)
                .outcome,
            Err(ForecastMiss::NoContextPlan)
        );
        assert!(runtime.execution_reports().is_empty());
        let response = generation.run().unwrap();
        let id = response.execution_report().unwrap().request_id;
        assert_eq!(runtime.schedule_plan(id).unwrap().expected_context, None);
    }

    #[test]
    fn generation_receipts_are_optional_and_keep_one_terminal_report() {
        use crate::planning::Outcome;
        let disabled = Runtime::scripted(Script::new());
        assert!(disabled.generate("off").execution_receipt().is_none());
        let rt = Runtime::builder().execution_history(1).build().unwrap();
        let script = Script::new().say(["done"]);
        let model = rt.scripted_in(script.clone(), 0);
        let unused = model.generate("discard").execution_receipt().unwrap();
        assert!(unused.report().is_none());
        assert!(rt.execution_reports().is_empty());
        let mut generation = model.generate("once");
        let receipt = generation.execution_receipt().unwrap();
        let duplicate = generation.execution_receipt().unwrap();
        assert!(receipt.report().is_none());
        assert_eq!(generation.text().unwrap(), "done");
        let id = receipt.report().unwrap().request_id;
        let mut expired = model
            .generate("late")
            .start_before(std::time::Instant::now());
        let refusal = expired.execution_receipt().unwrap();
        assert!(matches!(expired.run(), Err(crate::Error::DeadlineExceeded)));
        assert_eq!(refusal.report().unwrap().outcome, Outcome::Refused);
        assert!(rt.execution_report(id).is_none());
        assert_eq!(receipt.report().unwrap().outcome, Outcome::Stop);
        assert_eq!(duplicate.explain_analyze().unwrap().report.request_id, id);
        assert_eq!(script.seen(), ["once"]);
    }

    #[test]
    fn a_dropped_stream_and_a_drained_cancellation_have_distinct_receipts() {
        use crate::planning::Outcome;
        for drain in [false, true] {
            let rt = Runtime::builder().execution_history(1).build().unwrap();
            let gate = Gate::new();
            let script = Script::new().program([
                Step::token("first"),
                Step::Hold(gate.clone()),
                Step::eos(),
            ]);
            let model = rt.scripted_in(script, 1);
            let mut generation = model.generate("go");
            let receipt = generation.execution_receipt().unwrap();
            let mut stream = generation.stream().unwrap();
            assert_eq!(
                stream.next().unwrap().unwrap(),
                crate::Event::TextDelta("first".into())
            );
            assert!(gate.wait_until_reached());
            if drain {
                stream.canceller().cancel();
                gate.open();
                let response = stream.finish().unwrap();
                assert_eq!(response.execution_report(), receipt.report());
                assert_eq!(receipt.report().unwrap().outcome, Outcome::Cancelled);
            } else {
                drop(stream);
                gate.open();
                assert_eq!(receipt.report().unwrap().outcome, Outcome::Dropped);
            }
            assert_eq!(receipt.report().unwrap().text_events, 1);
            assert_eq!(rt.execution_reports().len(), 1);
        }
    }

    #[test]
    fn one_shot_runs_over_a_throwaway_session_and_produces_a_response() {
        let model = Runtime::scripted(Script::new().say(["hi ", "there"]));
        let script = model.engine().script().clone();
        let response = model
            .generate("hello")
            .system("Be brief.")
            .max_tokens(8)
            .run()
            .unwrap();
        assert_eq!(response.text(), "hi there");
        assert_eq!(*response.finish_reason(), FinishReason::Stop);
        assert_eq!(response.message_id(), None, "there is no session to name");
        assert_eq!(script.seen(), ["Be brief.", "hello"]);
        assert_eq!(script.specs_seen()[0].max_tokens, Some(8));
    }

    #[test]
    fn a_discarded_branch_yields_its_slot_before_an_older_live_parent() {
        for history in [0, 8] {
            let runtime = Runtime::builder()
                .execution_history(history)
                .max_active_sessions(2)
                .build()
                .unwrap();
            let model = runtime.scripted_in(Script::new().say(["hi"]), 0);
            let mut parent = Session::new();
            model.turn(&mut parent).user("start").run().unwrap();
            let mut left = parent.fork();
            model.turn(&mut left).user("left").run().unwrap();
            let mut right = parent.fork();
            drop(left);
            model.turn(&mut right).user("right").run().unwrap();
            let resident = |session: &Session| {
                model
                    .engine()
                    .controller()
                    .get_controller_runtime_snapshot()
                    .unwrap()
                    .chats
                    .iter()
                    .any(|chat| chat.chat_id == session.id().as_str())
            };
            assert!(resident(&parent));
            assert!(resident(&right));
            let mut third = parent.fork();
            model.turn(&mut third).user("third").run().unwrap();
            assert!(!resident(&parent));
            assert!(resident(&right));
            assert!(resident(&third));
        }
    }

    #[test]
    fn generation_releases_its_chat_while_ordinary_turns_stay_resident() {
        for capacity in [0, 4] {
            let runtime = Runtime::builder()
                .execution_history(capacity)
                .build()
                .unwrap();
            let script = Script::new().say(["hi"]);
            let model = runtime.scripted_in(script.clone(), 0);
            let chats = || {
                model
                    .engine()
                    .controller()
                    .get_controller_runtime_snapshot()
                    .unwrap()
                    .chats
                    .len()
            };
            model.generate("hello").run().unwrap();
            assert_eq!(chats(), 0);
            let batch = Gate::new();
            batch.open();
            script.block_next_prefill(batch);
            model.generate("hello").stream().unwrap().finish().unwrap();
            assert_eq!(chats(), 0);

            let blocked = Gate::new();
            script.block_next_prefill(blocked.clone());
            let stream = model.generate("cancel").stream().unwrap();
            assert!(blocked.wait_until_reached());
            stream.canceller().cancel();
            blocked.open();
            assert_eq!(
                *stream.finish().unwrap().finish_reason(),
                FinishReason::Cancelled
            );
            assert_eq!(chats(), 0);
            let mut session = Session::new();
            model.turn(&mut session).user("hello").run().unwrap();
            assert_eq!(chats(), 1);
        }
    }

    #[test]
    fn one_shot_tools_come_back_as_calls() {
        let model = Runtime::scripted(Script::new().program([
            Step::tool_call("get_weather", r#"{"city":"Paris"}"#),
            Step::eos(),
        ]));
        let script = model.engine().script().clone();
        let response = model
            .generate("Weather in Paris?")
            .tools([ToolDefinition::new("get_weather").description("Weather")])
            .run()
            .unwrap();
        assert_eq!(*response.finish_reason(), FinishReason::ToolCall);
        assert_eq!(response.tool_calls()[0].name(), "get_weather");
        assert_eq!(script.tools_seen(), vec![vec!["get_weather".to_string()]]);
    }

    #[derive(Debug, PartialEq, serde::Deserialize, schemars::JsonSchema)]
    struct Invoice {
        vendor: String,
        total: f64,
    }

    #[test]
    fn one_shot_structured_output_decodes() {
        let model = Runtime::scripted(Script::new().say([r#"{"vendor":"Acme","total":1240.0}"#]));
        let invoice: Invoice = model
            .generate("Acme Ltd — total $1,240.00")
            .system("Extract the invoice fields")
            .structured()
            .unwrap();
        assert_eq!(
            invoice,
            Invoice {
                vendor: "Acme".into(),
                total: 1240.0
            }
        );
    }
}
