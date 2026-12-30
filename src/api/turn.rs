//! [`Turn`] — one invocation of one [`Model`] against one [`Session`]
//! (api_spec.md §11), with the options (§12) and tool protocol (§10) it takes.
//!
//! A turn stages messages, sets per-turn controls, and runs — blocking to a
//! [`Response`], or streaming as [`EventStream`]. Whatever the model replies
//! is appended to the session: text with its reasoning kept apart, or the
//! tool calls it asked for, under ids a result can be pushed back against.
//! The inference core never runs a tool (invariant 4); the loop that does is
//! the caller's, and §28.5 is all it takes:
//!
//! ```no_run
//! use gen2::Session;
//! use gen2::tool_defs::{ToolDefinition, ToolSet};
//! # #[derive(gen2::schemars::JsonSchema)] struct ReadArgs { path: String }
//! # fn execute(_: &gen2::output::ToolCall) -> gen2::Result<String> { Ok("...".into()) }
//! # let model = gen2::load("m.gguf")?;
//!
//! let read = ToolDefinition::new("read")
//!     .description("Read a file")
//!     .input_schema::<ReadArgs>();
//! let mut session = Session::new()
//!     .with_system("Inspect before editing.")
//!     .with_tools(ToolSet::new().with(read));
//!
//! let response = model
//!     .turn(&mut session)
//!     .user("What files are in this repository?")
//!     .run()?;
//!
//! for call in response.tool_calls() {
//!     let result = execute(call)?;
//!     session.push_tool_result(call.id(), result);
//! }
//!
//! let response = model.turn(&mut session).run()?;
//! # Ok::<(), gen2::Error>(())
//! ```

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::channel;

use crate::backend::common::grammar::GrammarSpec;
use crate::controller::ControllerCmd;
use crate::generation::{GenSpec, OutputMode, ThinkingMode};
use crate::planning::Delivery;
use crate::types::message::Message;

use super::error::{Error, Result};
use super::event::{Canceller, EventStream, SessionSlot, Settled, StreamCore};
use super::generation::TOOL_PROMPT;
use super::input::Input;
use super::model::Model;
use super::response::Response;
use super::session::Session;
use super::stream::TokenStream;
use super::tool_defs::ToolSet;

/// How the model may use the tools it is offered (api_spec.md §10.3).
///
/// Local backends render tools through the chat template and cannot force a
/// call at the decoder; `Required` and `Tool` narrow the set offered and
/// instruct the model, and the response's [`finish_reason`](Response::finish_reason)
/// says honestly whether a call came back.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ToolChoice {
    /// The model decides. The default.
    #[default]
    Auto,
    /// Offer no tools this turn, whatever the session holds.
    None,
    /// The model must call one of the tools offered.
    Required,
    /// The model must call this tool, and is offered only it.
    Tool(String),
}

impl ToolChoice {
    /// Force a call to a named tool.
    pub fn named(name: impl Into<String>) -> Self {
        Self::Tool(name.into())
    }
}

#[cfg(feature = "llama-prompt-lookup")]
#[derive(Clone, Debug, PartialEq)]
pub(super) enum PromptLookupRequest {
    Measured(Arc<crate::planning::LookupSnapshot>),
    Default,
    Limited(std::time::Duration),
    Trial(crate::planning::LookupWidth),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Invocation {
    Conversation,
    OneShot(Delivery),
    CheckedJson,
}

/// The controls that mean the same thing on every backend (api_spec.md §12).
///
/// Everything here maps onto the sampler every backend exposes. Expert
/// controls — repetition penalties, DRY, XTC, speculative decoding, grammars —
/// stay reachable through [`gen2::advanced`](crate::advanced) and the
/// [`GenSpec`] it exposes, so the ordinary surface stays small (§12.1).
///
/// Stop sequences are not a per-turn field: the engine applies them from
/// its [`Settings`](crate::advanced::generation::Settings), and a per-turn list has no sampler
/// slot to land in yet.
///
/// ```
/// use gen2::{GenerationOptions, model::ThinkingMode};
///
/// let options = GenerationOptions::default()
///     .temperature(0.7)
///     .max_tokens(512)
///     .reasoning(ThinkingMode::Off);
/// assert_eq!(options.max_tokens, Some(512));
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct GenerationOptions {
    /// Cap on generated tokens. `None` is the engine's default.
    pub max_tokens: Option<usize>,
    /// Sampling temperature; `0.0` is greedy.
    pub temperature: Option<f32>,
    /// Sampler seed.
    pub seed: Option<u64>,
    /// Nucleus sampling threshold.
    pub top_p: Option<f32>,
    /// Top-k truncation.
    pub top_k: Option<i32>,
    /// Min-p threshold.
    pub min_p: Option<f32>,
    /// The reasoning channel, on models that expose one.
    pub reasoning: ThinkingMode,
    /// The requested reply format.
    pub output_mode: OutputMode,
    #[cfg(feature = "llama-prompt-lookup")]
    pub(super) prompt_lookup: Option<PromptLookupRequest>,
}

impl GenerationOptions {
    /// Every field at its default: the engine decides.
    pub fn new() -> Self {
        Self::default()
    }

    /// Cap how many tokens may be generated.
    pub fn max_tokens(mut self, n: usize) -> Self {
        self.max_tokens = Some(n);
        self
    }

    /// Sampling temperature. `0.0` is greedy — but prefer
    /// [`GenerationOptions::greedy`], which also pins the seed.
    pub fn temperature(mut self, t: f32) -> Self {
        self.temperature = Some(t);
        self
    }

    /// Set the sampler seed. Backend computations can still vary.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Use temperature zero and a fixed seed. The answer may still vary.
    pub fn greedy(mut self) -> Self {
        self.temperature = Some(0.0);
        self.seed = Some(self.seed.unwrap_or(0));
        self
    }

    /// Nucleus sampling threshold.
    pub fn top_p(mut self, p: f32) -> Self {
        self.top_p = Some(p);
        self
    }

    /// Top-k truncation.
    pub fn top_k(mut self, k: i32) -> Self {
        self.top_k = Some(k);
        self
    }

    /// Min-p threshold.
    pub fn min_p(mut self, p: f32) -> Self {
        self.min_p = Some(p);
        self
    }

    /// The reasoning channel: on, off, or the model's default.
    pub fn reasoning(mut self, mode: ThinkingMode) -> Self {
        self.reasoning = mode;
        self
    }

    /// Request a text, speech, or interleaved reply.
    pub fn output_mode(mut self, mode: OutputMode) -> Self {
        self.output_mode = mode;
        self
    }

    pub(super) fn schedule(
        &self,
        model: &Model,
        priority: crate::Priority,
        request: Option<crate::planning::PrefillRequest>,
        requires_restore: bool,
        invocation: Invocation,
        text_input: impl FnOnce() -> bool,
    ) -> crate::planning::SchedulePlan {
        use crate::planning::PrefillRequest;
        let runtime = model.runtime();
        let one_shot = invocation != Invocation::Conversation;
        let checked = invocation == Invocation::CheckedJson;
        let enabled = one_shot && runtime.reuse_one_shot_contexts(model);
        #[cfg(feature = "llama-prompt-lookup")]
        let lookup = self.prompt_lookup.is_some();
        #[cfg(not(feature = "llama-prompt-lookup"))]
        let lookup = false;
        let request = request.unwrap_or_else(|| {
            if invocation == Invocation::OneShot(Delivery::Complete)
                && !lookup
                && model.loaded().draft_mode == crate::planning::Speculation::Off
                && model.loaded().header.is_some()
                && !model.loaded().cpu_only()
                && runtime.automatic_prefill()
            {
                PrefillRequest::blocking()
            } else {
                PrefillRequest::Fixed(runtime.prefill_policy())
            }
        });
        let residency_generation = model.loaded().residency_generation();
        let prefill = request != PrefillRequest::default()
            && !matches!(request, PrefillRequest::Calibrated(r, _) if r.residency_generation != residency_generation)
            && (matches!(request, PrefillRequest::Fixed(_))
                || (!requires_restore && self.max_tokens.is_some_and(|n| n > 0)));
        let demand = one_shot
            && !checked
            && !lookup
            && runtime.dynamic_kv()
            && self.max_tokens.is_some_and(|n| n > 0)
            && model.loaded().can_reuse_text_context();
        let candidate = (enabled || lookup || demand)
            && cfg!(feature = "backend-llamacpp")
            && model.loaded().source.is_local()
            && model.loaded().draft_mode == crate::planning::Speculation::Off;
        let spec = ((prefill || candidate) && !(checked && lookup) && text_input()).then(|| {
            let mut spec = model.engine().default_gen_spec();
            self.apply_to(&mut spec);
            runtime.apply_generation_defaults(&mut spec);
            spec
        });
        let plain = spec.as_ref().is_some_and(GenSpec::plain_text);
        let mut plan = runtime.host_schedule();
        plan.runtime_prefill = runtime.prefill_policy();
        plan.residency_generation = residency_generation;
        #[cfg(feature = "backend-llamacpp")]
        {
            plan.calibration_variant = model.loaded().calibration_variant.get().copied();
        }
        let greedy = spec.as_ref().is_some_and(|s| s.temperature == Some(0.0));
        if one_shot {
            let delivery = match invocation {
                Invocation::OneShot(delivery) => Some(delivery),
                Invocation::CheckedJson | Invocation::Conversation => None,
            };
            plan = plan.for_generation(enabled, candidate && plain, greedy, delivery);
            plan.checked_json = checked;
            if demand && candidate && plain {
                plan.context_policy = Some(crate::planning::ContextPolicy::DemandSized);
            }
            #[cfg(feature = "backend-llamacpp")]
            if plan.context_policy == Some(crate::planning::ContextPolicy::TryReuse) {
                use crate::planning::GenerationContext;
                let available = !requires_restore
                    && model.loaded().session_cache.as_ref().is_some_and(|cache| {
                        model.engine().controller().model.spare_generation()
                            == Some(cache.prewarm_generation())
                    });
                plan.expected_context = Some(if available {
                    GenerationContext::Reused
                } else {
                    GenerationContext::Created
                });
            }
        }
        #[cfg(feature = "llama-prompt-lookup")]
        if let Some(request) = &self.prompt_lookup {
            use crate::planning::PromptLookupPolicy;
            let policy = match spec {
                Some(spec) if candidate && model.engine().controller().model.is_llama_backend() => {
                    PromptLookupPolicy::for_spec(&spec, self.max_tokens, plan.prewarm_allowed)
                }
                _ => PromptLookupPolicy::Incompatible,
            };
            match request {
                PromptLookupRequest::Default | PromptLookupRequest::Measured(_) => {}
                PromptLookupRequest::Trial(width) => plan.lookup_trial = Some(*width),
                PromptLookupRequest::Limited(limit) => {
                    plan.lookup_block_budget_us =
                        Some(u64::try_from(limit.as_micros()).unwrap_or(u64::MAX));
                }
            }
            plan.prompt_lookup = Some(policy.with_block_budget(plan.lookup_block_budget_us));
        }
        let measurable = !lookup && (!one_shot || greedy);
        let compatible = match request {
            PrefillRequest::Fixed(_) => true,
            PrefillRequest::Trial(_) => measurable,
            PrefillRequest::Calibrated(review, _) => {
                measurable
                    && (review.pairs == 0
                        || (review.delivery == plan.delivery
                            && review.generation_context == plan.projected_context()))
            }
        };
        plan = plan.for_request(
            request,
            priority,
            prefill && plain && !checked && compatible,
            self.max_tokens,
        );
        #[cfg(feature = "llama-prompt-lookup")]
        if let Some(PromptLookupRequest::Measured(profile)) = &self.prompt_lookup {
            profile.apply(&mut plan, priority, self.max_tokens, requires_restore);
        }
        plan
    }

    /// Lay these options over a backend spec. A field left `None` keeps
    /// whatever the spec had — the engine's configured default.
    pub(crate) fn apply_to(&self, spec: &mut GenSpec) {
        spec.output_mode = self.output_mode;
        if let Some(n) = self.max_tokens {
            spec.max_tokens = Some(n);
        }
        if let Some(t) = self.temperature {
            spec.temperature = Some(t);
        }
        if let Some(s) = self.seed {
            spec.seed = Some(s);
        }
        if let Some(p) = self.top_p {
            spec.top_p = Some(p);
        }
        if let Some(k) = self.top_k {
            spec.top_k = Some(k);
        }
        if let Some(p) = self.min_p {
            spec.min_p = Some(p);
        }
    }
}

enum DraftPolicy {
    Trial(crate::planning::Speculation),
    Estimated {
        costs: crate::planning::DraftCosts,
        review: Option<Box<crate::planning::DraftReview>>,
    },
}

#[derive(Default)]
pub(super) struct InvocationSchedule {
    pub(super) delivery: Option<Delivery>,
    receipt: Option<crate::planning::ExecutionReceipt>,
    pub(super) prefill_request: Option<Box<crate::planning::PrefillRequest>>,
    priority: crate::Priority,
    priority_handle: std::sync::OnceLock<crate::planning::PriorityHandle>,
    pub(super) start_before: Option<std::time::Instant>,
}

impl InvocationSchedule {
    pub(super) fn execution_receipt(
        &mut self,
        model: &Model,
    ) -> Option<crate::planning::ExecutionReceipt> {
        model.history()?;
        Some(
            self.receipt
                .get_or_insert_with(crate::planning::ExecutionReceipt::new)
                .clone(),
        )
    }

    pub(super) fn set_priority(&mut self, priority: crate::Priority) {
        self.priority = priority;
        if let Some(handle) = self.priority_handle.get() {
            handle.set(priority);
        }
    }

    pub(super) fn priority_handle(&self) -> crate::planning::PriorityHandle {
        self.priority_handle
            .get_or_init(|| crate::planning::PriorityHandle::new(self.priority))
            .clone()
    }

    pub(super) fn current_priority(&self) -> crate::Priority {
        self.priority_handle
            .get()
            .map_or(self.priority, |handle| handle.get())
    }
}

/// One invocation of a model against a session, being configured.
///
/// Built by [`Model::turn`]. Stage messages, set controls, then
/// [`run`](Turn::run) or [`stream`](Turn::stream). Nothing touches the
/// session until execution begins; a turn refused before that leaves it as
/// it was.
///
/// ```no_run
/// # let model = gen2::load("m.gguf")?;
/// # let mut session = gen2::Session::new();
/// let response = model
///     .turn(&mut session)
///     .user("Fix the failing parser test")
///     .temperature(0.2)
///     .max_tokens(4096)
///     .run()?;
/// # Ok::<(), gen2::Error>(())
/// ```
#[must_use = "a Turn does nothing until .run(), .stream(), or .structured() is called"]
pub struct Turn<'a> {
    model: &'a Model,
    session: &'a mut Session,
    resume_costs: Option<crate::planning::ResumeCosts>,
    draft_policy: Option<DraftPolicy>,
    staged: Vec<Message>,
    options: GenerationOptions,
    tool_choice: ToolChoice,
    system_override: Option<String>,
    tools_override: Option<ToolSet>,
    grammar: Option<GrammarSpec>,
    require_full_context: bool,
    request_schema: bool,
    raw_grammar: bool,
    schema_prepared: bool,
    observation: Option<(
        crate::planning::RequestId,
        Arc<crate::planning::ControllerClock>,
    )>,
    scheduling: InvocationSchedule,
    cancel: Arc<AtomicBool>,
}

impl<'a> Turn<'a> {
    pub(crate) fn new(
        model: &'a Model,
        session: &'a mut Session,
        request_id: Option<crate::planning::RequestId>,
    ) -> Self {
        Self {
            model,
            session,
            staged: Vec::new(),
            options: GenerationOptions::default(),
            tool_choice: ToolChoice::Auto,
            system_override: None,
            tools_override: None,
            grammar: None,
            require_full_context: false,
            request_schema: false,
            raw_grammar: false,
            schema_prepared: false,
            resume_costs: None,
            draft_policy: None,
            observation: model
                .history()
                .map(|h| (request_id.unwrap_or_else(|| h.next()), Arc::default())),
            scheduling: InvocationSchedule::default(),
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }

    pub(super) fn one_shot(mut self, scheduling: InvocationSchedule) -> Self {
        self.scheduling = scheduling;
        self.scheduling.delivery.get_or_insert(Delivery::Complete);
        self
    }

    /// Compare exact scoped restore with cold prefix prefill at dispatch.
    /// Live appends and independent shared prompt matches remain eligible.
    pub fn resume_costs(mut self, costs: crate::planning::ResumeCosts) -> Self {
        self.resume_costs = Some(costs);
        self
    }

    /// Try target-verified prompt lookup for this turn. Use greedy, capped text
    /// with repeated input, such as a copy or edit. A different verification
    /// batch can change the response. Check the plan and actual draft counts.
    #[cfg(feature = "llama-prompt-lookup")]
    pub fn prompt_lookup(mut self) -> Self {
        self.options.prompt_lookup = Some(PromptLookupRequest::Default);
        self
    }

    /// Set a proposal ceiling for one arm of a retained conversation comparison.
    #[cfg(feature = "llama-prompt-lookup")]
    pub fn prompt_lookup_trial(mut self, width: crate::planning::LookupWidth) -> Self {
        self.options.prompt_lookup = Some(PromptLookupRequest::Trial(width));
        self
    }

    /// Use a snapshot of [crate::planning::LookupCalibration::for_turns] for
    /// one matching task. The controller checks actual prefix reuse after prefill.
    #[cfg(feature = "llama-prompt-lookup")]
    pub fn calibrated_prompt_lookup(
        mut self,
        trials: &crate::planning::LookupCalibration,
        limits: crate::planning::LookupLimits,
    ) -> Self {
        self.options.prompt_lookup = Some(PromptLookupRequest::Measured(Arc::new(
            trials.snapshot(self.model, limits),
        )));
        self
    }

    /// Choose a measured width after matching the actual prefix. Supply two
    /// profiles for the same task and prompt length, shorter prefix first.
    /// The longer profile may cover a complete prepared message. Each
    /// profile needs its own measurements before it can propose tokens.
    #[cfg(feature = "llama-prompt-lookup")]
    pub fn calibrated_prompt_lookup_with_preparation(
        mut self,
        ordinary: &crate::planning::LookupCalibration,
        prepared: &crate::planning::LookupCalibration,
        limits: crate::planning::LookupLimits,
    ) -> Result<Self> {
        let profile = ordinary
            .snapshot(self.model, limits)
            .with_prepared(prepared.snapshot(self.model, limits))?;
        self.options.prompt_lookup = Some(PromptLookupRequest::Measured(Arc::new(profile)));
        Ok(self)
    }

    /// Like [Self::prompt_lookup], with a soft time limit on each block.
    /// A slow block reduces the next proposal limit. The last lookup setting wins.
    #[cfg(feature = "llama-prompt-lookup")]
    pub fn prompt_lookup_with_block_limit(mut self, limit: std::time::Duration) -> Self {
        self.options.prompt_lookup = Some(PromptLookupRequest::Limited(limit));
        self
    }

    /// Override the runtime's prefill preference for this text turn.
    /// The last prefill builder wins.
    pub fn prefill_policy(mut self, policy: crate::planning::PrefillPolicy) -> Self {
        self.scheduling.prefill_request =
            Some(Box::new(crate::planning::PrefillRequest::Fixed(policy)));
        self
    }

    /// Compare Responsive and FirstText on resident ordinary text with
    /// a positive explicit output cap. Interruptible is ineligible for
    /// this comparison. Scheduling constraints still apply.
    /// The last prefill builder on this turn wins.
    pub fn prefill_trial(mut self, policy: crate::planning::PrefillPolicy) -> Self {
        self.scheduling.prefill_request =
            Some(Box::new(crate::planning::PrefillRequest::Trial(policy)));
        self
    }

    /// Freeze prefill evidence for this model and workload. Use the same
    /// explicit output cap as the trials. The step budget applies to measured
    /// performance and does not guarantee a deadline for future batches.
    /// The last prefill builder on this turn wins.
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

    /// Run one arm of a held-out comparison on a resident pair without forecasts.
    /// Use greedy text with an explicit positive token cap. Host pressure can
    /// veto drafting. The last draft policy set on the turn wins.
    pub fn draft_trial(mut self, choice: crate::planning::Speculation) -> Self {
        self.draft_policy = Some(DraftPolicy::Trial(choice));
        self
    }

    /// Compare ordinary and drafted pulls on the same qualified pair.
    /// This changes neither model residency nor the sampling temperature.
    pub fn draft_costs(mut self, costs: crate::planning::DraftCosts) -> Self {
        self.draft_policy = Some(DraftPolicy::Estimated {
            costs,
            review: None,
        });
        self
    }

    /// Freeze evidence for this resident model and fixed output cap. Use only
    /// on the calibrated workload. The optional target applies to p95 time to
    /// first visible text. The last draft policy set on the turn wins.
    pub fn calibrated_draft(
        self,
        profile: &crate::planning::DraftCalibration,
        first_visible_target: Option<std::time::Duration>,
    ) -> Self {
        self.with_draft_calibration(profile, first_visible_target, None)
    }

    /// Allow a calibrated draft only when every observed backend pull on the
    /// drafted arm fit `max_step`. The limit excludes prefill and queueing.
    /// It cannot interrupt a native call or guarantee future cancellation time.
    pub fn calibrated_draft_with_step_limit(
        self,
        profile: &crate::planning::DraftCalibration,
        first_visible_target: Option<std::time::Duration>,
        max_step: std::time::Duration,
    ) -> Self {
        self.with_draft_calibration(profile, first_visible_target, Some(max_step))
    }

    fn with_draft_calibration(
        mut self,
        profile: &crate::planning::DraftCalibration,
        first_visible_target: Option<std::time::Duration>,
        decode_step_limit: Option<std::time::Duration>,
    ) -> Self {
        let (costs, mut review) = profile.snapshot(self.model, first_visible_target);
        review.decode_step_limit = decode_step_limit;
        self.draft_policy = Some(DraftPolicy::Estimated {
            costs,
            review: Some(Box::new(review)),
        });
        self
    }

    /// Preview the optional draft decision without restoring the model.
    pub fn explain_draft(&self) -> Option<crate::planning::DraftPlan> {
        self.draft_policy.as_ref()?;
        self.plan_draft(
            &self.generation_spec(),
            self.explain_schedule().host,
            false,
            self.model.loaded().requires_restore(),
        )
    }

    fn generation_spec(&self) -> GenSpec {
        let mut spec = self.model.engine().default_gen_spec();
        self.options.apply_to(&mut spec);
        if self.draft_policy.is_some() {
            self.model.runtime().apply_generation_defaults(&mut spec);
        }
        spec.require_full_context = self.require_full_context;
        spec
    }

    fn ordinary_text(&self, spec: &GenSpec) -> bool {
        self.ordinary_input() && spec.grammar.is_none() && spec.output_mode == OutputMode::Text
    }

    fn ordinary_input(&self) -> bool {
        !self.require_full_context && self.grammar.is_none() && self.text_without_tools()
    }

    fn text_without_tools(&self) -> bool {
        self.resume_costs.is_none()
            && (matches!(self.tool_choice, ToolChoice::None)
                || self
                    .tools_override
                    .as_ref()
                    .unwrap_or(self.session.tools())
                    .is_empty())
            && crate::session_rt::media_util::media_parts(
                self.session.messages().iter().chain(&self.staged),
            )
            .next()
            .is_none()
    }

    fn schedule_at(
        &self,
        priority: crate::Priority,
        microphone: bool,
        requires_restore: bool,
    ) -> crate::planning::SchedulePlan {
        let invocation = match self.scheduling.delivery {
            None => Invocation::Conversation,
            Some(_) if self.request_schema && self.require_full_context => Invocation::CheckedJson,
            Some(delivery) => Invocation::OneShot(delivery),
        };
        self.options.schedule(
            self.model,
            priority,
            self.scheduling.prefill_request.as_deref().copied(),
            requires_restore,
            invocation,
            || {
                #[cfg(feature = "llama-prompt-lookup")]
                if self.options.prompt_lookup.is_some() && self.schema_prepared {
                    return false;
                }
                !microphone
                    && self.draft_policy.is_none()
                    && match invocation {
                        Invocation::CheckedJson => self.text_without_tools(),
                        _ => self.ordinary_input(),
                    }
            },
        )
    }

    fn plan_draft(
        &self,
        spec: &GenSpec,
        host: crate::planning::HostState,
        microphone: bool,
        requires_restore: bool,
    ) -> Option<crate::planning::DraftPlan> {
        use crate::planning::DraftReason;
        let policy = self.draft_policy.as_ref()?;
        let mode = self.model.loaded().draft_mode;
        let refusal = if mode == crate::planning::Speculation::Off {
            Some(DraftReason::NoPair)
        } else if matches!(
            spec.speculative,
            Some(crate::backend::common::speculative::SpeculativeMode::Off)
        ) {
            Some(DraftReason::ExplicitOff)
        } else if matches!(policy, DraftPolicy::Trial(requested)
            if *requested != crate::planning::Speculation::Off && *requested != mode)
            || microphone
            || !self.ordinary_text(spec)
            || (requires_restore && !matches!(policy, DraftPolicy::Estimated { review: None, .. }))
            || matches!(policy, DraftPolicy::Estimated { review: Some(r), .. }
                if r.residency_generation != self.model.loaded().residency_generation())
        {
            Some(DraftReason::Incompatible)
        } else if spec.temperature != Some(0.0) {
            Some(DraftReason::NonGreedy)
        } else {
            None
        };
        Some(match policy {
            DraftPolicy::Trial(choice) => {
                crate::planning::DraftPlan::trial(*choice, host, self.options.max_tokens, refusal)
            }
            DraftPolicy::Estimated { costs, review } => {
                let mut plan =
                    costs.plan(host, spec.max_tokens, refusal, review.as_deref().copied());
                if plan.choice != crate::planning::Speculation::Off {
                    plan.choice = mode;
                }
                plan
            }
        })
    }

    /// Lookup key for this invocation when the runtime collects reports.
    pub fn request_id(&self) -> Option<crate::planning::RequestId> {
        self.observation.as_ref().map(|(id, _)| *id)
    }

    /// Keep this turn's report and analysis even after runtime history eviction.
    /// Request before dispatch. Returns None when execution history is disabled.
    pub fn execution_receipt(&mut self) -> Option<crate::planning::ExecutionReceipt> {
        self.scheduling.execution_receipt(self.model)
    }

    /// Preview scheduling advice without dispatch. The controller can
    /// revise this plan at a safe boundary if the host updates its signals.
    pub fn explain_schedule(&self) -> crate::planning::SchedulePlan {
        self.schedule_at(
            self.scheduling.current_priority(),
            false,
            self.model.loaded().requires_restore(),
        )
    }

    /// Estimate the wait from dispatch for a repeat of an observed live append. Supply the
    /// original verified workload key and the expected input from a comparable
    /// turn. An edit, eviction or revoked hint can change actual reuse.
    #[cfg(feature = "backend-llamacpp")]
    pub fn retained_forecast(
        &self,
        table: &crate::planning::Calibration,
        base: crate::planning::CalibrationKey,
        input: crate::planning::RetainedInput,
    ) -> Option<crate::planning::ReplyForecast> {
        let (plan, schedule) = self.retained_scope(base)?;
        if input.prompt_tokens > base.context_tokens || !input.matches(&plan, &schedule) {
            return None;
        }
        table.turn_forecast(base.retained_key(Some(input)))
    }

    /// Preview a submitted message from its completed resident hint and
    /// a verified workload key. No token counts or previous report are needed.
    /// A later edit, withdrawal or eviction can change reuse at dispatch.
    #[cfg(feature = "backend-llamacpp")]
    pub fn prepared_message_forecast(
        &self,
        table: &crate::planning::Calibration,
        base: crate::planning::CalibrationKey,
        hint: &crate::planning::PromptHint,
    ) -> Option<crate::planning::ReplyForecast> {
        let (plan, schedule) = self.retained_scope(base)?;
        let context = schedule.calibration_variant?.context_tokens;
        let prompt_tokens = hint.message_tokens(self.model, self.session, &self.staged)?;
        let reserve =
            crate::session_rt::prompt::generation_reserve(context as usize, plan.max_tokens);
        if prompt_tokens as usize > (context as usize).saturating_sub(reserve) {
            return None;
        }
        let input = crate::planning::RetainedInput {
            prompt_tokens,
            retained_tokens: prompt_tokens,
            max_tokens: plan.max_tokens?.try_into().ok()?,
            prefill_policy: schedule.prefill_policy,
        };
        table.turn_forecast(base.retained_key(Some(input)))
    }

    #[cfg(feature = "backend-llamacpp")]
    fn retained_scope(
        &self,
        base: crate::planning::CalibrationKey,
    ) -> Option<(crate::planning::TurnPlan, crate::planning::SchedulePlan)> {
        let schedule = self.explain_schedule();
        let plan = self.explain();
        if !base.warm
            || schedule.check_calibration(&base).is_err()
            || !crate::planning::RetainedInput::eligible(&plan, &schedule)
            || self.draft_policy.is_some()
            || self.model.loaded().draft_mode != crate::planning::Speculation::Off
            || self.system_override.is_some()
            || !self.ordinary_text(&self.generation_spec())
            || !self
                .session
                .can_prepare_on(self.model.engine(), self.options.reasoning)
        {
            return None;
        }
        Some((plan, schedule))
    }

    /// Preview the request without restoring weights, staging input, or invoking the controller.
    pub fn explain(&self) -> crate::planning::TurnPlan {
        self.explain_at(
            self.scheduling.current_priority(),
            self.model.loaded().requires_restore(),
        )
    }

    fn explain_at(
        &self,
        priority: crate::Priority,
        requires_restore: bool,
    ) -> crate::planning::TurnPlan {
        crate::planning::TurnPlan {
            priority,
            has_start_deadline: self.scheduling.start_before.is_some(),
            version: 1,
            model_id: self.model.id().0,
            session_revision: self.session.revision().as_u64(),
            active_messages: self.session.len(),
            staged_messages: self.staged.len(),
            max_tokens: self.options.max_tokens,
            full_context: self.require_full_context,
            grammar: self.grammar.is_some(),
            requires_restore,
            load: self.model.load_preview().cloned(),
        }
    }

    // ── Staging (§11.1) ─────────────────────────────────────────────────────

    /// Stage a user message.
    pub fn user(self, text: impl Into<String>) -> Self {
        self.message(Message::user(text))
    }

    /// Stage a user message built from [`Input`] parts — text and images.
    pub fn input(self, input: impl Into<Input>) -> Self {
        self.message(input.into().into_message())
    }

    /// Stage a user message with an image, by path or URL.
    ///
    /// The model must accept images, or the turn is refused before anything
    /// is staged or generated.
    pub fn image(self, source: impl AsRef<std::path::Path>) -> Self {
        self.input(Input::new().image(source))
    }

    /// Stage an already-built message.
    pub fn message(mut self, message: Message) -> Self {
        self.staged.push(message);
        self
    }

    /// Stage several messages.
    pub fn messages(mut self, messages: impl IntoIterator<Item = Message>) -> Self {
        self.staged.extend(messages);
        self
    }

    // ── Per-turn controls (§11.3) ───────────────────────────────────────────

    /// Cap how many tokens this turn may generate.
    pub fn max_tokens(mut self, n: usize) -> Self {
        self.options.max_tokens = Some(n);
        self
    }

    /// Sampling temperature. `0.0` is greedy — but prefer [`Turn::greedy`],
    /// which also pins the seed.
    pub fn temperature(mut self, t: f32) -> Self {
        self.options.temperature = Some(t);
        self
    }

    /// Set the sampler seed. Backend computations can still vary.
    pub fn seed(mut self, seed: u64) -> Self {
        self.options.seed = Some(seed);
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

    /// Use temperature zero and a fixed seed. The answer may still vary.
    pub fn greedy(mut self) -> Self {
        self.options = std::mem::take(&mut self.options).greedy();
        self
    }

    /// The reasoning channel, on models that expose one.
    pub fn reasoning(mut self, mode: ThinkingMode) -> Self {
        self.options.reasoning = mode;
        self
    }

    /// Request a text, speech, or interleaved reply.
    pub fn output_mode(mut self, mode: OutputMode) -> Self {
        self.options.output_mode = mode;
        self
    }

    /// How the model may use the tools it is offered.
    pub fn tool_choice(mut self, choice: ToolChoice) -> Self {
        self.tool_choice = choice;
        self
    }

    #[cfg(feature = "validation")]
    pub(super) fn validation_clock(&self) -> Option<&crate::planning::ControllerClock> {
        self.observation.as_ref().map(|(_, clock)| clock.as_ref())
    }

    pub(super) fn tool_contract(&self) -> (&ToolSet, &ToolChoice) {
        (
            self.tools_override.as_ref().unwrap_or(self.session.tools()),
            &self.tool_choice,
        )
    }

    /// Check the effective messages, tools and output contract without
    /// dispatching, restoring an evicted model or staging any history.
    /// This reports guaranteed support. Ordinary `run` can still use the
    /// documented best-effort prompt for a schema or required tool.
    pub fn check_request(&self) -> Result<crate::model::RequestSupport> {
        use crate::model::{CapabilityError, RequestCapabilities as Caps, RequestSupport};
        use crate::types::message::MessageChunk;
        let mut required = Caps::empty();
        if self.require_full_context {
            if !self.options.max_tokens.is_some_and(|n| n > 0) {
                return Ok(RequestSupport::Unsupported(CapabilityError::OutputBudget));
            }
            required |= Caps::EXACT_CONTEXT;
        }
        if self.schema_prepared {
            required |= Caps::GRAMMAR;
        }
        if self.request_schema {
            if !self.require_full_context {
                return Ok(RequestSupport::Unsupported(
                    CapabilityError::ExactContextRequired,
                ));
            }
            required |= Caps::REQUEST_SCHEMA;
        }
        if self.options.output_mode != OutputMode::Text {
            required |= Caps::SPEECH;
        }
        for part in crate::session_rt::media_util::media_parts(
            self.session.messages().iter().chain(&self.staged),
        ) {
            required |= match part {
                MessageChunk::ImageUrl { .. } => Caps::IMAGES,
                MessageChunk::AudioPcm { .. } => Caps::AUDIO,
                MessageChunk::Microphone => Caps::MICROPHONE,
                MessageChunk::Video { .. } => Caps::VIDEO,
                MessageChunk::Text { .. } => continue,
            };
        }
        let (tools, choice) = self.tool_contract();
        required |= match choice {
            ToolChoice::None => Caps::empty(),
            ToolChoice::Auto if tools.is_empty() => Caps::empty(),
            ToolChoice::Auto => Caps::TOOL_DECLARATIONS,
            ToolChoice::Required if !tools.is_empty() => Caps::REQUIRED_TOOL,
            ToolChoice::Tool(name) if tools.get(name).is_some() => Caps::NAMED_TOOL,
            _ => return Ok(RequestSupport::Unsupported(CapabilityError::ToolChoice)),
        };
        self.model.check_request(required)
    }

    /// Every common control at once, replacing what was set so far.
    pub fn options(mut self, options: GenerationOptions) -> Self {
        #[cfg(feature = "llama-prompt-lookup")]
        let options = GenerationOptions {
            prompt_lookup: self.options.prompt_lookup.or(options.prompt_lookup),
            ..options
        };
        self.options = options;
        self
    }

    // ── Per-turn overrides (§11.4) ──────────────────────────────────────────

    /// A system prompt for this turn only.
    ///
    /// The session's own prompt is neither read nor changed: its
    /// [`revision`](Session::revision) is the same after the turn as before
    /// it, apart from the messages the turn appended.
    pub fn system_override(mut self, text: impl Into<String>) -> Self {
        self.system_override = Some(text.into());
        self
    }

    /// A tool set for this turn only. The session's own set is untouched.
    pub fn tools_override(mut self, tools: impl Into<ToolSet>) -> Self {
        self.tools_override = Some(tools.into());
        self
    }

    /// Schedule this turn as foreground (default) or background work.
    /// Background turns remain eligible for service while foreground turns run.
    pub fn priority(mut self, priority: crate::Priority) -> Self {
        self.scheduling.set_priority(priority);
        self
    }

    /// Change the priority of this invocation while queued or running.
    /// Take the handle before consuming the turn. A new turn gets its own
    /// priority even when it continues the same session.
    pub fn priority_handle(&self) -> crate::planning::PriorityHandle {
        self.scheduling.priority_handle()
    }

    /// Refuse to begin work at or after this monotonic deadline.
    /// A queued refusal leaves staged input out of the session history.
    /// Once inference starts, use cancellation to interrupt it.
    pub fn start_before(mut self, deadline: std::time::Instant) -> Self {
        self.scheduling.start_before = Some(deadline);
        self
    }

    // ── Running ─────────────────────────────────────────────────────────────

    /// A handle that can stop this turn once it is running — or, used
    /// before [`run`](Turn::run), make it not run at all.
    ///
    /// The one from [`EventStream::canceller`] is the same handle; this exists
    /// for a caller that must hand the stop out before it can block on
    /// `run()`.
    pub fn canceller(&self) -> Canceller {
        Canceller::new(
            self.model.clone(),
            self.session.id().to_string(),
            Arc::clone(&self.cancel),
            self.observation.as_ref().map(|(_, c)| c.clone()),
        )
    }

    /// Run the turn and return the [`Response`]. The assistant message is
    /// appended to the session.
    pub fn run(self) -> Result<Response> {
        self.stream()?.finish()
    }

    /// Run the turn as a stream of semantic [`Event`](super::event::Event)s.
    ///
    /// Iterate to the end, then [`EventStream::finish`] for the same
    /// [`Response`] [`run`](Turn::run) would have returned.
    pub fn stream(self) -> Result<EventStream<'a>> {
        let (core, session) = self.begin()?;
        Ok(EventStream::new(core, SessionSlot::Borrowed(session)))
    }

    /// Stream normally and track a forecast using the prefix retained by this
    /// request. Requires execution history and the original verified workload
    /// key. Ineligible requests still run without a forecast handle.
    #[cfg(feature = "backend-llamacpp")]
    pub fn stream_with_retained_forecast<'t>(
        self,
        table: &'t crate::planning::Calibration,
        base: crate::planning::CalibrationKey,
    ) -> Result<(
        EventStream<'a>,
        Option<crate::planning::RetainedForecast<'t>>,
    )> {
        let forecast = self.observation.as_ref().and_then(|(_, clock)| {
            let (plan, schedule) = self.retained_scope(base)?;
            let watch = Arc::new(crate::planning::RetainedWatch {
                host: schedule.host,
                policy: schedule.prefill_policy,
                max_tokens: plan.max_tokens?.try_into().ok()?,
                boundary: Default::default(),
            });
            clock.retained.set(watch.clone()).ok()?;
            Some(crate::planning::RetainedForecast { watch, table, base })
        });
        Ok((self.stream()?, forecast))
    }

    /// Start a turn that accepts microphone audio in chunks before replying.
    ///
    /// This waits until the model has prepared the conversation prefix. Feed
    /// mono 16 kHz PCM with [`MicrophoneTurn::push`], then call
    /// [`MicrophoneTurn::commit`] to generate a reply.
    ///
    /// Staged messages precede the captured audio. The session records the
    /// recording once it is committed.
    pub fn start_microphone(self) -> Result<MicrophoneTurn<'a>> {
        let Dispatch::Started(pending) = self.dispatch(true)? else {
            return Err(microphone_cancelled());
        };
        let mut capture = MicrophoneTurn {
            pending: Some(pending),
        };
        capture
            .pending
            .as_mut()
            .unwrap()
            .stream
            .wait_until_accepted()?;
        capture.active()?;
        Ok(capture)
    }

    /// Validate, commit, and dispatch: the stream's engine half, and the
    /// session it will settle into. What [`stream`](Turn::stream) is made of;
    /// the async surface bridges the two halves across a worker.
    pub(crate) fn begin(self) -> Result<(StreamCore, &'a mut Session)> {
        match self.dispatch(false)? {
            Dispatch::Started(pending) => Ok(pending.into_core()),
            Dispatch::Cancelled {
                session,
                model,
                cancel,
                recording,
            } => Ok((
                StreamCore::cancelled_before_start(
                    session.next_message_id(),
                    model,
                    cancel,
                    recording,
                ),
                session,
            )),
        }
    }

    fn dispatch(mut self, microphone: bool) -> Result<Dispatch<'a>> {
        let priority = self.scheduling.current_priority();
        // Pin before freezing the plan. Defer a pin error to the usual
        // admission point so rejected turns still get a report.
        let residency = DispatchResidency {
            pin: self.model.loaded().pin(),
            requires_restore: self.model.loaded().requires_restore(),
        };
        let schedule = self.schedule_at(priority, microphone, residency.requires_restore);
        let receipt = self.scheduling.receipt.take();
        let mut recording =
            self.observation
                .as_ref()
                .zip(self.model.history())
                .map(|((id, clock), history)| {
                    let _ = clock.schedule.set(schedule);
                    #[cfg(feature = "llama-prompt-lookup")]
                    if let Some(PromptLookupRequest::Measured(profile)) =
                        &self.options.prompt_lookup
                    {
                        let _ = clock.lookup_profile.set(Arc::clone(profile));
                    }
                    crate::planning::Recording::start(
                        Arc::clone(history),
                        *id,
                        self.explain_at(priority, residency.requires_restore),
                        self.model.handle_load_trace.clone(),
                        clock.clone(),
                        receipt,
                    )
                });
        let result = self.begin_dispatch(microphone, schedule, priority, residency, &mut recording);
        if let (Err(error), Some(recording)) = (&result, recording.as_mut()) {
            recording.fail(error);
        }
        result
    }

    fn begin_dispatch(
        self,
        microphone: bool,
        schedule: crate::planning::SchedulePlan,
        priority: crate::Priority,
        residency: DispatchResidency,
        recording: &mut Option<Box<crate::planning::Recording>>,
    ) -> Result<Dispatch<'a>> {
        let mut spec = self.generation_spec();
        let draft = self.plan_draft(&spec, schedule.host, microphone, residency.requires_restore);
        let mut clock = recording.as_ref().map(|r| r.clock.clone());
        if schedule.needs_controller_slot() && clock.is_none() {
            let _ = clock
                .get_or_insert_with(Arc::default)
                .schedule
                .set(schedule);
        }
        let policy = schedule.prefill_request();
        if policy != crate::planning::PrefillRequest::default() {
            let _ = clock
                .get_or_insert_with(Arc::default)
                .prefill_policy
                .set(policy);
        }
        if let Some(plan) = draft
            && (clock.is_some() || plan.choice != crate::planning::Speculation::Off)
        {
            let _ = clock
                .get_or_insert_with(Arc::default)
                .draft
                .set(Box::new(crate::planning::DraftRequest::new(plan)));
        }
        if microphone && self.require_full_context {
            return Err(Error::InvalidRequest(
                "microphone input cannot be combined with full context enforcement".into(),
            ));
        }
        if self.request_schema
            && (!self.require_full_context || !self.options.max_tokens.is_some_and(|n| n > 0))
        {
            return Err(Error::InvalidRequest(
                "request schemas require full context and a positive explicit output budget".into(),
            ));
        }
        let model = self.model.clone();
        // Weights first: a handle whose model was evicted restores it here,
        // transparently (api_spec.md §4.2). Before validation, so an
        // evicted model's capabilities are read from a loaded one.
        if self
            .scheduling
            .start_before
            .is_some_and(|deadline| std::time::Instant::now() >= deadline)
        {
            return Err(Error::DeadlineExceeded);
        }
        if self.model.loaded().source.is_local() && !schedule.host.allows_local_start() {
            if let Some(clock) = &clock {
                let _ = clock
                    .emergency_action
                    .set(crate::planning::EmergencyAction::RefusedAtSubmission);
            }
            return Err(Error::Busy);
        }
        if priority == crate::Priority::Background && !schedule.background_allowed {
            return Err(Error::Busy);
        }
        let pin = residency.pin?;
        {
            let _scope = clock
                .as_ref()
                .and_then(|c| c.native.get())
                .map(crate::planning::NativeRecorder::enter);
            self.model.ensure_resident()?;
        }
        if self.require_full_context && self.options.max_tokens.is_some_and(|n| n > 0) {
            use crate::model::{CapabilityError, RequestSupport};
            match self.check_request()? {
                RequestSupport::Supported => {}
                RequestSupport::RequiresLoad => return Err(Error::ModelNotLoaded),
                RequestSupport::Unsupported(CapabilityError::Missing(_)) if self.request_schema => {
                    return Err(Error::Unsupported(
                        "strict request-scoped JSON schemas on this backend".into(),
                    ));
                }
                RequestSupport::Unsupported(reason) => return Err(reason.into()),
            }
        }
        let engine = self.model.engine();
        let session = self.session;

        // ── Validate before anything is committed (§11.1) ──
        if microphone
            && !engine
                .capabilities()
                .contains(crate::engine::Capabilities::MICROPHONE)
        {
            return Err(Error::Unsupported("microphone input".into()));
        }
        if self.require_full_context && !self.options.max_tokens.is_some_and(|n| n > 0) {
            return Err(Error::InvalidRequest(
                "full context requires a positive explicit output budget".into(),
            ));
        }
        if let Some(media) = crate::session_rt::media_util::unsupported_media(
            session.messages().iter().chain(&self.staged),
            || engine.capabilities(),
        ) {
            return Err(Error::Unsupported(media.into()));
        }
        if self.options.output_mode != OutputMode::Text {
            if !engine
                .capabilities()
                .contains(crate::engine::Capabilities::SPEECH)
            {
                return Err(Error::Unsupported("speech output".into()));
            }
            if self.grammar.is_some() || self.require_full_context {
                return Err(Error::InvalidRequest(
                    "speech output cannot be combined with grammar or full context enforcement"
                        .into(),
                ));
            }
        }
        let effective: &ToolSet = self.tools_override.as_ref().unwrap_or(session.tools());
        // Offer nothing: asked for, or an override that is the empty set.
        let suppress = matches!(self.tool_choice, ToolChoice::None)
            || (matches!(self.tool_choice, ToolChoice::Auto)
                && self.tools_override.as_ref().is_some_and(ToolSet::is_empty));
        if (self.request_schema || self.raw_grammar) && !effective.is_empty() && !suppress {
            return Err(Error::InvalidRequest(
                "request schemas require tools to be suppressed".into(),
            ));
        }
        let tools: Option<(Vec<_>, String)> = match &self.tool_choice {
            ToolChoice::None => None,
            ToolChoice::Auto => self
                .tools_override
                .as_ref()
                .filter(|set| !set.is_empty())
                .map(|set| (set.to_wire(), TOOL_PROMPT.to_string())),
            ToolChoice::Required => {
                if effective.is_empty() {
                    return Err(Error::InvalidRequest(
                        "tool_choice is Required but no tools are offered".into(),
                    ));
                }
                Some((
                    effective.to_wire(),
                    format!("{TOOL_PROMPT} You must call one of the tools before answering."),
                ))
            }
            ToolChoice::Tool(name) => {
                let Some(only) = effective.get(name) else {
                    return Err(Error::InvalidRequest(format!(
                        "tool_choice names `{name}`, which is not among the tools offered"
                    )));
                };
                Some((
                    ToolSet::new().with(only.clone()).to_wire(),
                    format!("{TOOL_PROMPT} You must call the tool `{name}`."),
                ))
            }
        };
        // A per-turn prefix — prompt, or a tool set other than the session's
        // — is not the one the engine holds: rebuild for this turn, and
        // again after it.
        let per_turn_prefix = self.require_full_context
            || self.system_override.is_some()
            || self.tools_override.is_some()
            || !matches!(self.tool_choice, ToolChoice::Auto);

        if self.cancel.load(Ordering::SeqCst) {
            // Cancelled before it began: nothing runs, nothing is staged.
            return Ok(Dispatch::Cancelled {
                recording: recording.take(),
                session,
                model,
                cancel: self.cancel,
            });
        }

        // ── Commit (§11.1) ──
        let mark = session.len();
        let session_has_staged_input = !microphone && !self.staged.is_empty();
        let staged = if microphone {
            self.staged
        } else {
            for message in self.staged {
                session.push(message);
            }
            Vec::new()
        };
        if per_turn_prefix {
            session.opened = false;
        }

        if self.require_full_context
            || draft.is_some_and(|plan| {
                plan.choice == crate::planning::Speculation::Off
                    && plan.reason != crate::planning::DraftReason::NoPair
            })
        {
            spec.speculative = Some(crate::backend::common::speculative::SpeculativeMode::Off);
        }
        let max_tokens = spec.max_tokens;
        #[cfg(feature = "validation")]
        let schema_receipt = match &self.grammar {
            Some(GrammarSpec::JsonSchema(schema)) if self.require_full_context => Some(Box::new(
                super::validated::SchemaReceipt::new(schema, max_tokens),
            )),
            _ => None,
        };
        if let Some(grammar) = self.grammar {
            spec.grammar = Some(grammar);
        }

        let mut chat = engine
            .chat(session)
            .remote_choice(self.tool_choice)
            .mark_before_staging(mark)
            .gen_spec(spec)
            .thinking(self.options.reasoning);
        match tools {
            Some((specs, prompt)) => chat = chat.tools(specs, prompt),
            None if suppress => chat = chat.without_tools(),
            None => {}
        }
        if let Some(system) = self.system_override {
            chat = chat.system_override(Some(system));
        }
        let pending_input = session_has_staged_input.then(|| super::event::PendingInput {
            mark,
            clock: clock.get_or_insert_with(Arc::default).clone(),
        });
        if let Some(handle) = self.scheduling.priority_handle.into_inner() {
            let _ = clock.get_or_insert_with(Arc::default).priority.set(handle);
        }
        if let Some(costs) = self.resume_costs {
            let _ = clock.get_or_insert_with(Arc::default).resume.set(Box::new(
                crate::planning::ResumeRequest {
                    costs,
                    plan: Default::default(),
                },
            ));
        }
        let schedule = super::chat::Schedule {
            priority,
            start_before: self.scheduling.start_before,
            clock,
        };
        let (stream, session) = if microphone {
            chat.begin_microphone(&staged, self.cancel.clone(), schedule)?
        } else {
            chat.begin_turn(Vec::new(), self.cancel.clone(), schedule)?
        };

        Ok(Dispatch::Started(PendingTurn {
            stream,
            session,
            model,
            cancel: self.cancel,
            settled: Settled {
                pending_input,
                pin: Some(pin),
                recording: recording.take().map(|mut recording| {
                    recording.started();
                    recording
                }),
                #[cfg(feature = "validation")]
                schema_receipt,
                max_tokens,
                close_after: per_turn_prefix || self.scheduling.delivery.is_some(),
            },
            staged,
        }))
    }

    /// Run the turn and decode the reply as `T` (api_spec.md §13).
    ///
    /// The schema is derived from `T` and, where the backend constrains
    /// decoding by grammar, enforced token by token — see
    /// [`ModelCapabilities::structured_output`](super::model::ModelCapabilities::structured_output).
    /// A backend that cannot is asked for JSON and the reply is parsed; a
    /// reply that does not decode is [`Error::Extraction`], carrying what the
    /// model wrote. The reasoning channel is off unless set explicitly, since
    /// the schema has no place for it.
    ///
    /// ```no_run
    /// # let model = gen2::load("m.gguf")?;
    /// # let mut session = gen2::Session::new();
    /// #[derive(serde::Deserialize, gen2::schemars::JsonSchema)]
    /// struct Decision { option: String, confidence: f32 }
    ///
    /// let decision: Decision = model
    ///     .turn(&mut session)
    ///     .user("Choose the best option")
    ///     .structured()?;
    /// # Ok::<(), gen2::Error>(())
    /// ```
    pub fn structured<T>(self) -> Result<T>
    where
        T: serde::de::DeserializeOwned + schemars::JsonSchema,
    {
        let response = self.json_schema::<T>()?.run()?;
        decode::<T>(&response.text())
    }

    /// Constrain a local text turn to a native grammar with exact context.
    /// Supply a positive output limit and suppress native tools. Validate any
    /// proposed action in the host after checking the terminal reason.
    pub fn grammar(mut self, grammar: GrammarSpec) -> Result<Self> {
        if self.schema_prepared || self.grammar.is_some() {
            return Err(Error::InvalidRequest(
                "a prepared grammar or schema cannot be replaced".into(),
            ));
        }
        self.grammar = Some(grammar);
        self.raw_grammar = true;
        self.schema_prepared = true;
        self.require_full_context = true;
        if self.options.reasoning == ThinkingMode::Auto {
            self.options.reasoning = ThinkingMode::Off;
        }
        Ok(self)
    }

    /// Send an explicit JSON Schema to a hosted model with native schemas enabled.
    pub fn provider_schema(mut self, schema: serde_json::Value) -> Result<Self> {
        if !self
            .model
            .engine()
            .cloud
            .as_ref()
            .is_some_and(|c| c.native_schema)
        {
            return Err(Error::Unsupported("provider schemas are disabled".into()));
        }
        if self.schema_prepared || self.grammar.is_some() || !schema.is_object() {
            return Err(Error::InvalidRequest(
                "expected a single JSON Schema object".into(),
            ));
        }
        self.schema_prepared = true;
        self.grammar = Some(GrammarSpec::JsonSchema(schema));
        Ok(self)
    }

    /// Prepare the schema of `T`, keeping `run`/`stream` and full response metadata.
    /// Always decode/validate the result and inspect its finish reason. Combine
    /// with `full_context` for fail-closed local grammar/context enforcement.
    pub fn json_schema<T: schemars::JsonSchema>(mut self) -> Result<Self> {
        if self.request_schema
            || self.raw_grammar
            || (self.schema_prepared && self.model.engine().cloud.is_some())
        {
            return Err(Error::InvalidRequest(
                "a prepared request schema or grammar cannot be replaced".into(),
            ));
        }
        let schema = schema_of::<T>()?;
        self.schema_prepared = true;
        if self.model.capabilities().structured_output {
            self.grammar = Some(GrammarSpec::JsonSchema(schema));
        } else if self.system_override.is_none() {
            // No grammar to lean on: say what shape is wanted.
            let mut prompt = self.session.system().unwrap_or_default().to_string();
            if !prompt.is_empty() {
                prompt.push('\n');
            }
            prompt.push_str(&format!(
                "Respond with a single JSON object matching this JSON Schema, and nothing else:\n{schema}"
            ));
            self.system_override = Some(prompt);
        }
        if self.options.reasoning == ThinkingMode::Auto {
            self.options.reasoning = ThinkingMode::Off;
        }
        if self.options.max_tokens.is_none() {
            self.options.max_tokens = Some(STRUCTURED_MAX_TOKENS);
        }
        Ok(self)
    }

    /// Install the exact immutable schema prepared for this request.
    ///
    /// Unlike the legacy static-schema helper, this never falls back to prompt
    /// instructions. It requires `full_context`, a positive explicit output
    /// budget and a qualified local strict backend (currently llama.cpp).
    /// Tools must be absent or suppressed. Run/stream retain full response and
    /// cancellation control; decode as the same `T` and validate application
    /// membership/authority after normal completion. A later schema setter or
    /// `structured` call is refused rather than replacing these constraints.
    pub fn request_schema<T: schemars::JsonSchema>(
        mut self,
        schema: &super::RequestSchema<T>,
    ) -> Result<Self> {
        if self.schema_prepared || self.grammar.is_some() {
            return Err(Error::InvalidRequest(
                "a turn may install only one request schema".into(),
            ));
        }
        self.grammar = Some(GrammarSpec::JsonSchema(schema.as_json().clone()));
        self.request_schema = true;
        self.schema_prepared = true;
        if self.options.reasoning == ThinkingMode::Auto {
            self.options.reasoning = ThinkingMode::Off;
        }
        Ok(self)
    }

    /// Preserve the entire supplied text conversation. Requires an explicit
    /// positive max_tokens. Each turn rebuilds context; cache/append/resume and
    /// unsupported backends are refused. Exact native budget enforcement runs
    /// before prefill, and its receipt is returned in response statistics.
    pub fn full_context(mut self) -> Self {
        self.require_full_context = true;
        self
    }
}

/// Enough for a substantial object without letting a model that has started
/// repeating itself run indefinitely. Overridable, because a document-sized
/// struct is a legitimate thing to ask for.
pub(crate) const STRUCTURED_MAX_TOKENS: usize = 1024;

/// The JSON schema for `T`, generated from the type itself: the constraint
/// the model decodes under and the type the reply is parsed into are the
/// same declaration, so they cannot drift.
pub(crate) fn schema_of<T: schemars::JsonSchema>() -> Result<serde_json::Value> {
    serde_json::to_value(schemars::schema_for!(T)).map_err(|e| {
        Error::InvalidRequest(format!(
            "could not build a JSON schema for {}: {e}",
            std::any::type_name::<T>()
        ))
    })
}

/// Read a reply as `T`. Generation succeeded; anything wrong from here is a
/// decode problem, and the error says so with what the model actually wrote.
pub(crate) fn decode<T: serde::de::DeserializeOwned>(raw: &str) -> Result<T> {
    let text = strip_fence(raw.trim());
    serde_json::from_str::<T>(text).map_err(|e| Error::Extraction {
        type_name: std::any::type_name::<T>(),
        message: e.to_string(),
        raw: raw.to_string(),
    })
}

/// A model without a grammar often wraps JSON in a Markdown fence; the
/// fence is not the answer.
fn strip_fence(text: &str) -> &str {
    let Some(rest) = text.strip_prefix("```") else {
        return text;
    };
    let rest = rest.strip_prefix("json").unwrap_or(rest);
    rest.trim().strip_suffix("```").unwrap_or(rest).trim()
}

struct DispatchResidency {
    pin: Result<super::runtime::ResidencyPin>,
    requires_restore: bool,
}

enum Dispatch<'a> {
    Started(PendingTurn<'a>),
    Cancelled {
        recording: Option<Box<crate::planning::Recording>>,
        session: &'a mut Session,
        model: Model,
        cancel: Arc<AtomicBool>,
    },
}

struct PendingTurn<'a> {
    stream: TokenStream,
    session: &'a mut Session,
    model: Model,
    cancel: Arc<AtomicBool>,
    settled: Settled,
    staged: Vec<Message>,
}

impl<'a> PendingTurn<'a> {
    fn into_core(self) -> (StreamCore, &'a mut Session) {
        let core = StreamCore::new(
            self.stream,
            self.session.next_message_id(),
            self.model,
            self.cancel,
            self.settled,
        );
        (core, self.session)
    }
}

/// An open microphone turn. Dropping it before committing discards the
/// recording and the messages staged for this turn.
#[must_use = "a microphone turn is discarded unless committed"]
pub struct MicrophoneTurn<'a> {
    pending: Option<PendingTurn<'a>>,
}

impl<'a> MicrophoneTurn<'a> {
    /// Feed up to one second of finite mono 16 kHz PCM in `[-1, 1]`.
    ///
    /// Blocks until the model has processed the chunk. Returns the number
    /// of new audio rows added to the conversation. The model may buffer
    /// small chunks and return zero until it has enough samples.
    pub fn push(&mut self, mono_16khz: &[f32]) -> Result<usize> {
        let pending = self.active()?;
        if !(1..=16_000).contains(&mono_16khz.len())
            || mono_16khz
                .iter()
                .any(|sample| !(-1.0..=1.0).contains(sample))
        {
            return Err(Error::InvalidRequest(
                "expected 1 to 16000 finite mono 16 kHz PCM samples in [-1, 1]".into(),
            ));
        }
        let (resp, rx) = channel();
        pending.model.engine().send(ControllerCmd::PushMicrophone {
            chat_id: pending.session.id().to_string(),
            samples: mono_16khz.to_vec(),
            resp,
        })?;
        let rows = rx.recv().map_err(|_| Error::ControllerGone)??;
        self.active()?;
        Ok(rows)
    }

    /// Finish capturing and return the reply stream. A recording must be
    /// at least 20 ms long. This consumes the capture even on failure.
    pub fn commit(mut self) -> Result<EventStream<'a>> {
        let pending = self.active()?;
        let (resp, rx) = channel();
        pending
            .model
            .engine()
            .send(ControllerCmd::CommitMicrophone {
                chat_id: pending.session.id().to_string(),
                resp,
            })?;
        let pcm = rx.recv().map_err(|_| Error::ControllerGone)??;
        let mut pending = self.pending.take().unwrap();
        for message in pending.staged.drain(..) {
            pending.session.push(message);
        }
        pending
            .session
            .push(Input::new().audio_pcm(pcm).into_message());
        let (core, session) = pending.into_core();
        Ok(EventStream::new(core, SessionSlot::Borrowed(session)))
    }

    /// A handle that can stop this turn from another thread.
    pub fn canceller(&self) -> Canceller {
        let pending = self.pending.as_ref().unwrap();
        Canceller::new(
            pending.model.clone(),
            pending.session.id().to_string(),
            Arc::clone(&pending.cancel),
            pending.settled.recording.as_ref().map(|r| r.clock.clone()),
        )
    }

    fn active(&self) -> Result<&PendingTurn<'a>> {
        let pending = self.pending.as_ref().unwrap();
        if pending.cancel.load(Ordering::SeqCst) {
            return Err(microphone_cancelled());
        }
        Ok(pending)
    }
}

impl Drop for MicrophoneTurn<'_> {
    fn drop(&mut self) {
        if let Some(pending) = self.pending.take() {
            let engine = pending.model.engine();
            pending.cancel.store(true, Ordering::SeqCst);
            let _ = engine.stop_turn(pending.session.id().to_string(), pending.cancel);
            engine.forget(pending.session);
            pending.session.opened = false;
        }
    }
}

impl std::fmt::Debug for MicrophoneTurn<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MicrophoneTurn").finish_non_exhaustive()
    }
}

pub(super) fn microphone_cancelled() -> Error {
    Error::Generation {
        code: "cancelled".into(),
        message: "microphone capture was cancelled".into(),
    }
}

impl std::fmt::Debug for Turn<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Turn")
            .field("model", &self.model.id())
            .field("session", &self.session.id())
            .field("staged", &self.staged.len())
            .field("options", &self.options)
            .field("tool_choice", &self.tool_choice)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::event::Event;
    use crate::api::output::FinishReason;
    use crate::api::runtime::{Runtime, host::publish_host_sample};
    use crate::api::tool_defs::ToolDefinition;
    use crate::test_support::{Gate, Script, Step};

    fn tools() -> ToolSet {
        ToolSet::new()
            .with(ToolDefinition::new("read").description("Read a file"))
            .with(ToolDefinition::new("write").description("Write a file"))
    }

    #[test]
    fn microphone_rejects_a_text_only_model_before_staging() {
        let model = Runtime::scripted(Script::new());
        let mut session = Session::new();
        let error = model
            .turn(&mut session)
            .user("Do not record this.")
            .start_microphone()
            .unwrap_err();
        assert!(matches!(error, Error::Unsupported(_)));
        assert!(session.all_messages().is_empty());
    }

    #[test]
    fn microphone_start_propagates_backend_failure_without_journaling() {
        use crate::engine::{Capabilities, ExecError};
        let model = Runtime::scripted(
            Script::new()
                .capable_of(Capabilities::TEXT | Capabilities::MICROPHONE)
                .failing_start_session(|| ExecError::ContextOverflow("capture prefix".into())),
        );
        let mut session = Session::new();
        session.push_user("Keep this.");
        let error = model
            .turn(&mut session)
            .user("Do not record this.")
            .start_microphone()
            .unwrap_err();
        assert_eq!(error.code(), Some("context_overflow"));
        assert_eq!(session.all_messages().len(), 1);
        assert_eq!(session.latest_text().as_deref(), Some("Keep this."));
        assert!(serde_json::to_vec(&session).is_ok());
    }

    #[test]
    fn a_context_refusal_keeps_its_recovery_code_through_the_runtime() {
        let model = Runtime::scripted(Script::new().failing_start_session(|| {
            crate::engine::ExecError::ContextOverflow(
                "exact prompt=7000 output=1400 capacity=8192; input preserved".into(),
            )
        }));
        let mut session = Session::new();
        let Err(error) = model
            .turn(&mut session)
            .user("Keep this request available for review.")
            .run()
        else {
            panic!("an over-capacity request must fail");
        };
        assert_eq!(error.code(), Some("context_overflow"));
        assert!(
            !error.is_retryable(),
            "unchanged capacity cannot fit on retry"
        );
        assert_eq!(session.len(), 1, "no fabricated assistant reply");
        assert_eq!(
            session.messages()[0].text(),
            "Keep this request available for review."
        );
    }

    #[test]
    fn a_pull_capacity_refusal_is_not_reported_as_a_generic_generation_failure() {
        let model = Runtime::scripted(Script::new().failing_pull(|| {
            crate::engine::ExecError::ContextOverflow("reserved output does not fit".into())
        }));
        let mut session = Session::new();
        let Err(error) = model.turn(&mut session).user("Keep the source.").run() else {
            panic!("a refused pull must not produce a reply");
        };
        assert_eq!(error.code(), Some("context_overflow"));
        assert_eq!(session.len(), 1);
        assert_eq!(session.messages()[0].text(), "Keep the source.");
    }

    #[test]
    fn continuation_preserves_a_capacity_error_and_prior_conversation() {
        let script = Script::new().say(["First reply"]);
        let model = Runtime::scripted(script.clone());
        let mut session = Session::new();
        model.turn(&mut session).user("First input").run().unwrap();
        script.failing_pull(|| {
            crate::engine::ExecError::ContextOverflow("continuation does not fit".into())
        });
        let Err(error) = model.turn(&mut session).user("Second input").run() else {
            panic!("a refused continuation must not produce a reply");
        };
        assert_eq!(error.code(), Some("context_overflow"));
        let text: Vec<_> = session.messages().iter().map(|m| m.text()).collect();
        assert_eq!(text, ["First input", "First reply", "Second input"]);
    }

    #[test]
    fn a_backend_refusal_keeps_its_explicit_error_code() {
        let model =
            Runtime::scripted(
                Script::new().failing_pull(|| crate::engine::ExecError::Coded {
                    code: "strict_grammar_construction_failed".into(),
                    message: "required grammar could not be prepared".into(),
                }),
            );
        let mut session = Session::new();
        let Err(error) = model
            .turn(&mut session)
            .user("Return the required form.")
            .run()
        else {
            panic!("a grammar refusal must not produce an unconstrained reply");
        };
        assert_eq!(error.code(), Some("strict_grammar_construction_failed"));
        assert!(
            !error.is_retryable(),
            "retry cannot prepare the same invalid grammar"
        );
        assert_eq!(session.len(), 1);
    }

    #[test]
    fn a_typed_midstream_failure_keeps_its_code_without_committing_a_partial_reply() {
        let model = Runtime::scripted(Script::new().program([
            Step::token("unfinished"),
            Step::FailWith(|| crate::engine::ExecError::Coded {
                code: "strict_grammar_mask_failed".into(),
                message: "required grammar mask failed".into(),
            }),
        ]));
        let mut session = Session::new();
        let Err(error) = model
            .turn(&mut session)
            .user("Return the required form.")
            .run()
        else {
            panic!("an interrupted strict reply must not become a result");
        };
        assert_eq!(error.code(), Some("strict_grammar_mask_failed"));
        assert!(
            !error.is_retryable(),
            "a strict grammar failure requires investigation"
        );
        assert_eq!(session.len(), 1, "partial output is not a saved reply");
    }

    #[test]
    fn finishing_an_already_failed_stream_preserves_the_failure_category() {
        let model = Runtime::scripted(Script::new().program([
            Step::token("unfinished"),
            Step::FailWith(|| crate::engine::ExecError::Coded {
                code: "strict_grammar_consumption_failed".into(),
                message: "required grammar consumption failed".into(),
            }),
        ]));
        let mut session = Session::new();
        let mut stream = model
            .turn(&mut session)
            .user("Keep the required form.")
            .stream()
            .unwrap();
        assert!(matches!(stream.next(), Some(Ok(Event::TextDelta(text))) if text == "unfinished"));
        let Some(Err(error)) = stream.next() else {
            panic!("the stream must expose its terminal error");
        };
        assert_eq!(error.code(), Some("strict_grammar_consumption_failed"));
        let Err(error) = stream.finish() else {
            panic!("draining an already failed stream must not produce a response");
        };
        assert_eq!(error.code(), Some("strict_grammar_consumption_failed"));
        assert!(
            !error.is_retryable(),
            "a strict grammar failure requires investigation"
        );
        assert_eq!(session.len(), 1, "partial output must remain uncommitted");
    }

    #[test]
    fn a_turn_appends_the_user_message_and_the_reply() {
        let model = Runtime::scripted(Script::new().say(["Hel", "lo"]));
        let mut session = Session::new().with_system("Be brief.");
        let before = session.revision();

        let response = model.turn(&mut session).user("Hi").run().unwrap();

        assert_eq!(response.text(), "Hello");
        assert_eq!(*response.finish_reason(), FinishReason::Stop);
        let roles: Vec<&str> = session.messages().iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["user", "assistant"]);
        assert_eq!(session.latest_text().as_deref(), Some("Hello"));
        assert_eq!(
            response.message_id(),
            Some(*session.active_ids().last().unwrap()),
            "the response names the message it appended"
        );
        assert_eq!(
            session.revision().as_u64(),
            before.as_u64() + 2,
            "two messages, nothing else"
        );
    }

    #[test]
    fn staged_messages_commit_only_when_execution_begins() {
        // Images on a text-only model are refused before dispatch (§11.1):
        // the staged message must not be left behind.
        let model = Runtime::scripted(Script::new().say(["never"]));
        let mut session = Session::new();
        session.push_user("earlier");
        let revision = session.revision();

        let err = model
            .turn(&mut session)
            .user("look")
            .image("/tmp/photo.png")
            .run()
            .expect_err("a text-only model refuses images");
        assert!(matches!(err, Error::Unsupported(ref what) if what == "images"));
        assert_eq!(session.len(), 1, "nothing staged was committed");
        assert_eq!(session.revision(), revision);

        // A tool choice naming a tool nobody offered is refused the same way.
        let err = model
            .turn(&mut session)
            .user("go")
            .tool_choice(ToolChoice::named("nope"))
            .run()
            .expect_err("an unknown tool cannot be required");
        assert_eq!(err.code(), Some("invalid_request"));
        assert_eq!(session.len(), 1);
        assert_eq!(session.revision(), revision);
    }

    #[test]
    fn a_turn_with_no_new_message_runs_on_the_session_as_it_is() {
        let model = Runtime::scripted(Script::new().say(["continued"]));
        let script = model.engine().script().clone();
        let mut session = Session::new();
        session.push_user("first");
        let response = model.turn(&mut session).run().unwrap();
        assert_eq!(response.text(), "continued");
        assert_eq!(
            script.seen(),
            ["first"],
            "the existing message reached the model"
        );
        assert_eq!(session.len(), 2);
    }

    #[test]
    fn the_tool_loop_continues_after_results_with_no_user_message() {
        // §28.5 verbatim, over a scripted model.
        let model = Runtime::scripted(Script::new().turns([
            vec![
                Step::tool_call("read", r#"{"path":"Cargo.toml"}"#),
                Step::eos(),
            ],
            vec![Step::token("It is a Rust crate."), Step::eos()],
        ]));
        let script = model.engine().script().clone();
        let mut session = Session::new()
            .with_system("Inspect before editing.")
            .with_tools(tools());

        let response = model
            .turn(&mut session)
            .user("What files are in this repository?")
            .run()
            .unwrap();
        assert_eq!(*response.finish_reason(), FinishReason::ToolCall);
        let calls = response.tool_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name(), "read");
        assert_eq!(calls[0].arguments()["path"], "Cargo.toml");

        for call in response.tool_calls() {
            session.push_tool_result(call.id(), "[package]\nname = \"gen2\"");
        }
        let response = model.turn(&mut session).run().unwrap();
        assert_eq!(response.text(), "It is a Rust crate.");
        assert_eq!(*response.finish_reason(), FinishReason::Stop);

        let roles: Vec<&str> = session.messages().iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["user", "assistant", "tool", "assistant"]);
        assert_eq!(
            session.messages()[2].tool_call_id.as_deref(),
            Some(calls[0].id().as_str()),
            "the result answers the call by id"
        );
        assert_eq!(
            script.tools_seen(),
            vec![vec!["read".to_string(), "write".to_string()]],
            "the session's tools were offered when the conversation opened"
        );
    }

    #[test]
    fn tool_call_ids_are_unique_across_a_session() {
        let model = Runtime::scripted(Script::new().turns([
            vec![Step::tool_call("read", "{}"), Step::eos()],
            vec![Step::tool_call("read", "{}"), Step::eos()],
        ]));
        let mut session = Session::new().with_tools(tools());
        let first = model.turn(&mut session).user("a").run().unwrap();
        let first_id = first.tool_calls()[0].id().clone();
        session.push_tool_result(&first_id, "x");
        let second = model.turn(&mut session).run().unwrap();
        let second_id = second.tool_calls()[0].id().clone();
        assert_ne!(first_id, second_id);
    }

    #[test]
    fn overrides_are_for_the_turn_only_and_never_persist() {
        let model = Runtime::scripted(Script::new().say(["ok"]));
        let script = model.engine().script().clone();
        let mut session = Session::new()
            .with_system("Persistent prompt.")
            .with_tools(tools());
        let revision = session.revision();
        let context_events = |s: &Session| {
            s.events()
                .iter()
                .filter(|e| {
                    matches!(
                        e,
                        crate::api::session::SessionEvent::SystemSet { .. }
                            | crate::api::session::SessionEvent::ToolsSet { .. }
                    )
                })
                .count()
        };
        let logged = context_events(&session);
        let temp = ToolSet::new().with(ToolDefinition::new("bash").description("Run a command"));

        model
            .turn(&mut session)
            .user("One")
            .system_override("For this turn only, answer as JSON.")
            .tools_override(temp)
            .run()
            .unwrap();

        assert_eq!(session.system(), Some("Persistent prompt."));
        assert_eq!(session.tools().names(), ["read", "write"]);
        assert_eq!(
            session.revision().as_u64(),
            revision.as_u64() + 2,
            "only the two messages moved the revision"
        );
        assert_eq!(
            context_events(&session),
            logged,
            "no system or tools event was logged"
        );
        assert_eq!(
            script.seen()[0],
            "For this turn only, answer as JSON.",
            "the override reached the model as the system prompt"
        );
        assert_eq!(script.tools_seen(), vec![vec!["bash".to_string()]]);

        // The next turn rebuilds under the session's own prefix.
        model.turn(&mut session).user("Two").run().unwrap();
        let seen = script.seen();
        assert!(
            seen.contains(&"Persistent prompt.".to_string()),
            "the session's prompt is back: {seen:?}"
        );
        assert_eq!(
            script.tools_seen().last(),
            Some(&vec!["read".to_string(), "write".to_string()])
        );
    }

    #[test]
    fn tool_choice_none_offers_nothing_and_named_offers_only_that() {
        let model = Runtime::scripted(Script::new().say(["ok"]));
        let script = model.engine().script().clone();
        let mut session = Session::new().with_tools(tools());
        model
            .turn(&mut session)
            .user("a")
            .tool_choice(ToolChoice::None)
            .run()
            .unwrap();
        model
            .turn(&mut session)
            .user("b")
            .tool_choice(ToolChoice::named("write"))
            .run()
            .unwrap();
        model.turn(&mut session).user("c").run().unwrap();
        assert_eq!(
            script.tools_seen(),
            vec![
                vec![],
                vec!["write".to_string()],
                vec!["read".to_string(), "write".to_string()]
            ]
        );
        let err = model
            .turn(&mut Session::new())
            .user("d")
            .tool_choice(ToolChoice::Required)
            .run()
            .expect_err("nothing to require");
        assert_eq!(err.code(), Some("invalid_request"));
    }

    #[test]
    fn options_land_on_the_backend_spec() {
        let model = Runtime::scripted(Script::new().say(["ok"]));
        let script = model.engine().script().clone();
        let mut session = Session::new();
        model
            .turn(&mut session)
            .user("a")
            .options(
                GenerationOptions::new()
                    .top_p(0.5)
                    .top_k(7)
                    .min_p(0.1)
                    .seed(9),
            )
            .max_tokens(33)
            .temperature(0.25)
            .run()
            .unwrap();
        let spec = script.specs_seen().pop().unwrap();
        assert_eq!(spec.max_tokens, Some(33));
        assert_eq!(spec.temperature, Some(0.25));
        assert_eq!(spec.top_p, Some(0.5));
        assert_eq!(spec.top_k, Some(7));
        assert_eq!(spec.min_p, Some(0.1));
        assert_eq!(spec.seed, Some(9));
        model.turn(&mut session).user("b").greedy().run().unwrap();
        let spec = script.specs_seen().pop().unwrap();
        assert_eq!((spec.temperature, spec.seed), (Some(0.0), Some(0)));
    }

    #[test]
    fn a_stream_yields_semantic_events_and_finishes_with_the_same_response() {
        let model = Runtime::scripted(Script::new().program([
            Step::token("<think>\n"),
            Step::token("plan"),
            Step::token("\n</think>\n\n"),
            Step::token("Done"),
            Step::tool_call("write", r#"{"path":"a"}"#),
            Step::eos(),
        ]));
        let mut session = Session::new().with_tools(tools());
        // The user message takes the next id; the assistant's is the one after.
        let assistant_id = session.next_message_id().as_u64() + 1;
        let mut stream = model.turn(&mut session).user("go").stream().unwrap();
        let mut events = Vec::new();
        for event in stream.by_ref() {
            events.push(event.unwrap());
        }
        let id = crate::api::output::ToolCallId(format!("call_{assistant_id}_0"));
        assert_eq!(
            events,
            vec![
                Event::ReasoningDelta("plan".into()),
                Event::TextDelta("Done".into()),
                Event::ToolCallStart {
                    id: id.clone(),
                    name: "write".into()
                },
                Event::ToolCallArgumentsDelta {
                    id: id.clone(),
                    delta: r#"{"path":"a"}"#.into()
                },
                Event::ToolCallEnd {
                    call: crate::api::output::ToolCall {
                        id,
                        name: "write".into(),
                        arguments: serde_json::json!({"path": "a"}),
                    }
                },
                Event::Finished(FinishReason::ToolCall),
            ]
        );
        let response = stream.finish().unwrap();
        assert_eq!(response.text(), "Done");
        assert_eq!(response.reasoning().as_deref(), Some("plan"));
        assert_eq!(response.tool_calls().len(), 1);
        assert_eq!(
            session.len(),
            2,
            "the reply was appended when the stream ended"
        );
        assert_eq!(response.message_id(), session.active_ids().last().copied());
    }

    #[test]
    fn a_foreground_turn_can_be_submitted_during_a_blocked_background_batch() {
        let gate = Gate::new();
        let script = Script::new().turns([
            vec![Step::token("first"), Step::eos()],
            vec![Step::token("second"), Step::eos()],
        ]);
        script.block_next_prefill(gate.clone());
        let runtime = Runtime::builder().execution_history(4).build().unwrap();
        let model = runtime.scripted_in(script, 1);
        let mut peer = Session::new();
        let turn = model
            .turn(&mut peer)
            .priority(crate::Priority::Background)
            .user("background");
        let id = turn.request_id().unwrap();
        let background = turn.stream().unwrap();
        assert!(gate.wait_until_reached());
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let worker = scope.spawn(|| {
                let mut session = Session::new();
                let foreground = model
                    .turn(&mut session)
                    .user("foreground")
                    .stream()
                    .unwrap();
                tx.send(()).unwrap();
                foreground.finish().unwrap()
            });
            let submitted = rx.recv_timeout(std::time::Duration::from_secs(2));
            gate.open();
            submitted.expect("submission blocked on the controller");
            assert_eq!(worker.join().unwrap().text(), "first");
        });
        assert_eq!(background.finish().unwrap().text(), "second");
        model.info();
        let waits = runtime.yield_stats(id).unwrap();
        assert!(waits.other_turn_us > 0);
        assert_eq!(waits.host_us + waits.gpu_permit_us, 0);
    }

    #[test]
    fn advance_notice_is_visible_at_dispatch_without_pausing_foreground_work() {
        use std::time::{Duration, Instant};
        let rt = Runtime::builder().execution_history(1).build().unwrap();
        let script = Script::new().turns([vec![Step::token("visible"), Step::eos()]]);
        let model = rt.scripted_in(script, 1);
        let start = Instant::now() + Duration::from_secs(10);
        assert!(rt.defer_background_between(start, start + Duration::from_secs(1)));
        let turn = model.generate("prompt");
        let preview = turn.explain_schedule();
        assert!(preview.background_allowed && !preview.background_deferred);
        assert_eq!(preview.next_deferral, Some(start));
        let reply = turn.run().unwrap();
        assert_eq!(reply.text(), "visible");
        let analysis = rt
            .explain_analyze(reply.execution_report().unwrap().request_id)
            .unwrap();
        let frozen = analysis.schedule.unwrap();
        assert!(frozen.background_window_us.unwrap() <= preview.background_window_us.unwrap());
        assert!(analysis.to_string().contains("Next timed host deferral"));
        let json = serde_json::to_value(frozen).unwrap();
        assert!(json.get("next_deferral").is_none());
        assert_eq!(
            json["background_window_us"],
            frozen.background_window_us.unwrap()
        );
    }

    #[test]
    fn timed_deferral_resumes_an_active_peer_and_preserves_the_frozen_schedule() {
        use crate::{Priority, planning::HostSignals};
        use std::time::{Duration, Instant};
        let first = Gate::new();
        let next = Gate::new();
        let script = Script::new().turns([
            vec![
                Step::Hold(first.clone()),
                Step::token("one"),
                Step::Hold(next.clone()),
                Step::token("two"),
                Step::eos(),
            ],
            vec![Step::token("foreground"), Step::eos()],
        ]);
        let rt = Runtime::builder().execution_history(8).build().unwrap();
        let model = rt.scripted_in(script, 1);
        let mut peer = Session::new();
        let turn = model
            .turn(&mut peer)
            .priority(Priority::Background)
            .user("peer");
        let id = turn.request_id().unwrap();
        let stream = turn.stream().unwrap();
        assert!(first.wait_until_reached());
        let until = Instant::now() + Duration::from_secs(1);
        assert!(rt.defer_background_until(until));
        publish_host_sample(&rt, HostSignals::at(Instant::now()));
        first.open();
        let foreground = model.generate("urgent");
        let plan = foreground.explain_blocking_schedule();
        assert!(plan.host.paused && plan.background_deferred);
        assert!(!plan.background_allowed && !plan.prewarm_allowed);
        assert!(plan.adaptive_prefill_limit.is_some());
        let reply = foreground.run().unwrap();
        assert_eq!(reply.text(), "foreground");
        assert!(!next.is_reached());
        let fg = reply.execution_report().unwrap().request_id;
        assert!(next.wait_until_reached());
        next.open();
        assert!(Instant::now() >= until);
        assert_eq!(stream.finish().unwrap().text(), "onetwo");
        model.info();
        assert!(rt.yield_stats(id).unwrap().host_us > 0);
        let prior = rt.explain_analyze(id).unwrap();
        assert!(!prior.schedule.unwrap().background_deferred);
        assert!(prior.decode.unwrap().deferral_overlap_us > 0);
        assert!(
            prior
                .to_string()
                .contains("Background decode during host deferral")
        );
        let analysis = rt.explain_analyze(fg).unwrap();
        assert_eq!(analysis.decode.unwrap().deferral_overlap_us, 0);
        assert_eq!(analysis.schedule, Some(plan));
        assert!(analysis.to_string().contains("Timed host deferral"));
        let current = model.generate("again").explain_schedule();
        assert!(current.background_allowed && !current.background_deferred);
        assert!(
            !serde_json::to_value(current)
                .unwrap()
                .as_object()
                .unwrap()
                .contains_key("background_deferred")
        );
    }

    #[test]
    fn timed_deferral_does_not_extend_a_queued_start_deadline() {
        use crate::{Error, Priority};
        use std::time::{Duration, Instant};
        let gate = Gate::new();
        let script = Script::new().say(["first"]);
        script.block_next_prefill(gate.clone());
        let rt = Runtime::builder().execution_history(4).build().unwrap();
        let model = rt.scripted_in(script.clone(), 1);
        let owner = model.generate("occupy").stream().unwrap();
        assert!(gate.wait_until_reached());
        let mut waiting = Session::new();
        let deadline = Instant::now() + Duration::from_millis(100);
        let queued = model
            .turn(&mut waiting)
            .user("peer")
            .priority(Priority::Background)
            .start_before(deadline);
        let id = queued.request_id().unwrap();
        let stream = queued.stream().unwrap();
        assert!(rt.defer_background_until(deadline + Duration::from_secs(2)));
        gate.open();
        assert_eq!(owner.finish().unwrap().text(), "first");
        assert!(matches!(stream.finish(), Err(Error::DeadlineExceeded)));
        assert!(Instant::now() >= deadline && rt.host_state().paused);
        assert!(waiting.is_empty());
        assert_eq!(rt.controller_timing(id).unwrap().started_us, None);
        assert_eq!(
            rt.explain_analyze(id).unwrap().failure_code,
            Some("deadline_exceeded")
        );
        assert!(matches!(
            model.generate("later").priority(Priority::Background).run(),
            Err(Error::Busy)
        ));
        assert_eq!(script.specs_seen().len(), 1);
    }

    #[test]
    fn host_pause_defers_live_background_tokens_without_blocking_foreground_or_cancel() {
        use crate::planning::HostSignals;
        for stop in [true, false] {
            let gate = Gate::new();
            let after_pause = Gate::new();
            let script = Script::new().turns([
                vec![
                    Step::Hold(gate.clone()),
                    Step::token("one"),
                    Step::Hold(after_pause.clone()),
                    Step::token("two"),
                    Step::eos(),
                ],
                vec![Step::token("foreground"), Step::eos()],
            ]);
            let runtime = Runtime::builder().execution_history(4).build().unwrap();
            let model = runtime.scripted_in(script, 1);

            let mut peer = Session::new();
            let turn = model
                .turn(&mut peer)
                .priority(crate::Priority::Background)
                .user("peer");
            let id = turn.request_id().unwrap();
            let cancel = turn.canceller();
            let background = turn.stream().unwrap();
            assert!(gate.wait_until_reached());
            let mut pause = HostSignals::at(std::time::Instant::now());
            pause.paused = true;
            publish_host_sample(&runtime, pause);
            gate.open();
            let mut local = Session::new();
            let response = model.turn(&mut local).user("now").run().unwrap();
            assert_eq!(response.text(), "foreground");
            assert!(!after_pause.is_reached());
            if stop {
                cancel.cancel();
                background.finish().unwrap();
                assert!(!after_pause.is_reached());
            } else {
                publish_host_sample(&runtime, HostSignals::at(std::time::Instant::now()));
                assert!(after_pause.wait_until_reached());
                after_pause.open();
                assert_eq!(background.finish().unwrap().text(), "onetwo");
            }
            model.info();
            let waits = runtime.yield_stats(id).unwrap();
            assert!(waits.host_us > 0);
            assert_eq!(waits.gpu_permit_us, 0);
        }
    }

    #[test]
    fn yield_stats_separate_active_permit_wait_from_queue_delay() {
        use std::time::{Duration, Instant};
        let runtime = Runtime::builder()
            .execution_history(4)
            .shared_gpu_permit(true)
            .build()
            .unwrap();
        let first = Gate::new();
        let second = Gate::new();
        let a = Script::new().on_gpu().say(["one"]);
        let b = Script::new().on_gpu().say(["two"]);
        a.block_next_prefill(first.clone());
        b.block_next_prefill(second.clone());
        let a = runtime.scripted_in(a, 1);
        let b = runtime.scripted_in(b, 1);
        let mut session = Session::new();
        let turn = a.turn(&mut session).user("go");
        let id = turn.request_id().unwrap();
        let stream = turn.stream().unwrap();
        assert!(first.wait_until_reached());
        let peer = b.generate("peer").stream().unwrap();
        let wait_for_peer = || {
            let until = Instant::now() + Duration::from_secs(2);
            while runtime.gpu_permit_stats().unwrap().waiters == 0 {
                assert!(Instant::now() < until);
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        wait_for_peer();
        first.open();
        assert!(second.wait_until_reached());
        wait_for_peer();
        // Let the first controller observe the denied permit before release.
        a.info();
        second.open();
        assert_eq!(stream.finish().unwrap().text(), "one");
        assert_eq!(peer.finish().unwrap().text(), "two");
        a.info();
        let waits = runtime.yield_stats(id).unwrap();
        assert!(waits.gpu_permit_us > 0);
        assert_eq!(waits.host_us + waits.other_turn_us, 0);
    }

    #[test]
    fn priority_updates_apply_to_queued_work_before_a_permit() {
        use crate::{Priority, planning::HostSignals};
        use std::time::{Duration, Instant};
        let runtime = Runtime::builder()
            .execution_history(4)
            .shared_gpu_permit(true)
            .build()
            .unwrap();
        let gate = Gate::new();
        let owner = Script::new().on_gpu().say(["held"]);
        owner.block_next_prefill(gate.clone());
        let a = runtime.scripted_in(owner, 1);
        let peer = Script::new().on_gpu().say(["next"]);
        let b = runtime.scripted_in(peer.clone(), 1);
        let held = a.generate("hold").stream().unwrap();
        assert!(gate.wait_until_reached());
        let mut session = Session::new();
        let turn = b.turn(&mut session).user("once");
        let priority = turn.priority_handle();
        let stream = turn.stream().unwrap();
        let wait_for = |count| {
            let until = Instant::now() + Duration::from_secs(1);
            while runtime.gpu_permit_stats().unwrap().waiters != count {
                assert!(
                    Instant::now() < until,
                    "expected {count} waiting controller(s)"
                );
                std::thread::sleep(Duration::from_millis(2));
            }
        };
        wait_for(1);
        let mut sample = HostSignals::at(Instant::now());
        sample.paused = true;
        publish_host_sample(&runtime, sample);
        priority.set(Priority::Background);
        wait_for(0);
        priority.set(Priority::Foreground);
        wait_for(1);
        assert_eq!(peer.count("start_session"), 0);
        gate.open();
        assert_eq!(held.finish().unwrap().text(), "held");
        let result = stream.finish().unwrap();
        assert_eq!(result.text(), "next");
        assert_eq!(
            result.execution_report().unwrap().plan.priority,
            Priority::Foreground
        );
        assert_eq!(peer.count("start_session"), 1);
        assert_eq!(session.len(), 2);
    }

    #[test]
    fn explicit_pause_preserves_a_turn_across_foreground_work() {
        let first = Gate::new();
        let later = Gate::new();
        let model = Runtime::scripted(Script::new().turns([
            vec![
                Step::Hold(first.clone()),
                Step::token("a"),
                Step::Hold(later.clone()),
                Step::token("b"),
                Step::eos(),
            ],
            vec![Step::token("other"), Step::eos()],
        ]));
        let request = model.generate("chat");
        let handle = request.priority_handle();
        let stream = request.stream().unwrap();
        assert!(first.wait_until_reached());
        handle.pause();
        handle.set(crate::Priority::Foreground);
        first.open();
        assert_eq!(model.generate("urgent").text().unwrap(), "other");
        assert!(!later.is_reached());
        handle.resume();
        assert!(later.wait_until_reached());
        later.open();
        assert_eq!(stream.finish().unwrap().text(), "ab");
    }

    #[test]
    fn explicit_pause_does_not_block_queued_cancellation() {
        let model = Runtime::scripted(Script::new().say(["unused"]));
        let mut session = Session::new();
        let request = model.turn(&mut session).user("queued");
        let handle = request.priority_handle();
        handle.pause();
        let stream = request.stream().unwrap();
        stream.canceller().cancel();
        let result = stream.finish();
        assert!(result.is_err() || result.unwrap().text().is_empty());
    }

    #[test]
    fn priority_updates_pause_and_resume_only_the_active_invocation() {
        use crate::{Priority, planning::HostSignals};
        let first = Gate::new();
        let later = Gate::new();
        let script = Script::new().turns([
            vec![
                Step::Hold(first.clone()),
                Step::token("a"),
                Step::Hold(later.clone()),
                Step::token("b"),
                Step::eos(),
            ],
            vec![Step::token("local"), Step::eos()],
            vec![Step::token("next"), Step::eos()],
        ]);
        let runtime = Runtime::builder().execution_history(0).build().unwrap();
        let model = runtime.scripted_in(script, 1);
        let mut session = Session::new();
        session.push_user("start");
        let turn = model.turn(&mut session);
        let control = turn.priority_handle();
        let promote = turn.priority_handle();
        control.set(Priority::Background);
        assert_eq!(turn.explain().priority, Priority::Background);
        promote.set(Priority::Foreground);
        let stream = turn.stream().unwrap();
        assert!(first.wait_until_reached());
        let mut pause = HostSignals::at(std::time::Instant::now());
        pause.paused = true;
        publish_host_sample(&runtime, pause);
        control.set(Priority::Background);
        first.open();
        assert_eq!(model.generate("urgent").text().unwrap(), "local");
        assert!(!later.is_reached());
        promote.set(Priority::Foreground);
        assert!(later.wait_until_reached());
        later.open();
        assert_eq!(stream.finish().unwrap().text(), "ab");
        control.set(Priority::Background);
        let next = model
            .turn(&mut session)
            .user("next")
            .start_before(std::time::Instant::now() + std::time::Duration::from_secs(2));
        assert_eq!(next.run().unwrap().text(), "next");
    }

    #[test]
    fn priority_updates_during_setup_apply_before_the_first_batch() {
        use crate::{Priority, planning::HostSignals};
        let start = Gate::new();
        let batch = Gate::new();
        batch.open();
        let script = Script::new().say(["ok"]);
        script.block_next_start(start.clone());
        script.block_next_prefill(batch.clone());
        let runtime = Runtime::builder().build().unwrap();
        let model = runtime.scripted_in(script, 1);
        let mut session = Session::new();
        let turn = model.turn(&mut session).user("start");
        let control = turn.priority_handle();
        let stream = turn.stream().unwrap();
        assert!(start.wait_until_reached());
        let mut pause = HostSignals::at(std::time::Instant::now());
        pause.paused = true;
        publish_host_sample(&runtime, pause);
        control.set(Priority::Background);
        start.open();
        // The controller answers the snapshot after its dispatch/tick cycle.
        model.info();
        assert!(!batch.is_reached());
        control.set(Priority::Foreground);
        assert_eq!(stream.finish().unwrap().text(), "ok");
        assert!(batch.is_reached());
    }

    #[test]
    fn priority_updates_cannot_strand_a_dropped_decoder_in_the_only_slot() {
        use crate::{Priority, planning::HostSignals};
        let first = Gate::new();
        let later = Gate::new();
        let script = Script::new().turns([
            vec![
                Step::Hold(first.clone()),
                Step::token("a"),
                Step::Hold(later.clone()),
                Step::eos(),
            ],
            vec![Step::token("next"), Step::eos()],
        ]);
        let runtime = Runtime::builder().max_active_sessions(1).build().unwrap();
        let model = runtime.scripted_in(script, 1);
        let mut session = Session::new();
        let turn = model.turn(&mut session).user("start");
        let control = turn.priority_handle();
        let stream = turn.stream().unwrap();
        assert!(first.wait_until_reached());
        let mut pause = HostSignals::at(std::time::Instant::now());
        pause.paused = true;
        publish_host_sample(&runtime, pause);
        control.set(Priority::Background);
        first.open();
        model.info();
        drop(stream);
        assert_eq!(model.generate("urgent").text().unwrap(), "next");
        assert!(!later.is_reached());
        assert_eq!(session.len(), 1);
        let metrics = model
            .engine()
            .controller()
            .get_controller_metrics()
            .unwrap();
        assert_eq!(metrics.receiver_disconnects, 1);
    }

    #[test]
    fn prefill_trials_reach_the_controller_without_history() {
        use crate::planning::{
            HostSignals, PrefillFallback, PrefillPolicy::*, PrefillRequest, Thermal,
        };
        use std::time::Instant;
        for policy in [Responsive, FirstText] {
            let runtime = Runtime::builder().build().unwrap();
            let script = Script::new().say(["ok"]);
            let start = Gate::new();
            let batch = Gate::new();
            script.block_next_start(start.clone());
            script.block_next_prefill(batch.clone());
            let model = runtime.scripted_in(script, 1);
            let mut session = Session::new();
            let turn = model
                .turn(&mut session)
                .user("hello")
                .prefill_trial(FirstText)
                .prefill_trial(policy)
                .max_tokens(8);
            assert!(turn.request_id().is_none());
            let schedule = turn.explain_schedule();
            assert!(schedule.prefill_trial);
            assert_eq!(schedule.prefill_policy, policy);
            let Dispatch::Started(pending) = turn.dispatch(false).unwrap() else {
                panic!("expected a running turn");
            };
            let input = pending.settled.pending_input.as_ref().unwrap();
            assert_eq!(
                input.clock.prefill_policy.get(),
                Some(&PrefillRequest::Trial(policy))
            );
            let clock = input.clock.clone();
            let (core, session) = pending.into_core();
            let stream = EventStream::new(core, SessionSlot::Borrowed(session));
            assert!(start.wait_until_reached());
            let mut sample = HostSignals::at(Instant::now());
            sample.thermal = Some(Thermal::Serious);
            publish_host_sample(&runtime, sample);
            start.open();
            assert!(batch.wait_until_reached());
            publish_host_sample(&runtime, HostSignals::at(Instant::now()));
            batch.open();
            assert_eq!(stream.finish().unwrap().text(), "ok");
            model.info();
            let stats = clock.prefill.get().unwrap();
            assert_eq!(stats.steps, 2);
            assert_eq!(stats.limited_requests, 1);
            assert_eq!(stats.first_text_requests, 0);
            assert_eq!(stats.fallback, Some(PrefillFallback::Host));
        }
    }

    #[test]
    fn interruptible_prefill_respects_pressure_and_stays_out_of_first_text_trials() {
        use crate::planning::{HostSignals, PrefillFallback, PrefillPolicy::*, Thermal};
        let runtime = Runtime::builder()
            .execution_history(4)
            .prefill_policy(Interruptible)
            .build()
            .unwrap();
        let script = Script::new().say(["ok"]);
        let gate = Gate::new();
        script.block_next_prefill(gate.clone());
        let model = runtime.scripted_in(script, 1);
        let mut chat = Session::new();
        let turn = model.turn(&mut chat).user("first").max_tokens(8);
        assert_eq!(turn.explain_schedule().prefill_policy, Interruptible);
        let turn = turn.prefill_trial(Interruptible);
        let trial = turn.explain_schedule();
        assert_eq!(trial.prefill_fallback, Some(PrefillFallback::Incompatible));
        assert_eq!(trial.prefill_policy, Responsive);
        let turn = turn.prefill_policy(Responsive);
        assert_eq!(turn.explain_schedule().prefill_policy, Responsive);
        let turn = turn.prefill_policy(Interruptible);
        let frozen = turn.explain_schedule();
        assert!(!frozen.prefill_trial);
        let id = turn.request_id().unwrap();
        let stream = turn.stream().unwrap();
        assert!(gate.wait_until_reached());
        let mut sample = HostSignals::at(std::time::Instant::now());
        sample.thermal = Some(Thermal::Fair);
        publish_host_sample(&runtime, sample);
        gate.open();
        assert_eq!(stream.finish().unwrap().text(), "ok");
        model.info();
        assert_eq!(runtime.schedule_plan(id), Some(frozen));
        assert_eq!(runtime.prefill_stats(id).unwrap().limited_requests, 2);
        let pressured = model.turn(&mut chat).user("next").explain_schedule();
        assert_eq!(pressured.host.thermal, Some(Thermal::Fair));
        assert_eq!(pressured.adaptive_prefill_limit.unwrap().get(), 4);
    }

    #[test]
    fn unqualified_prefill_uses_responsive_and_the_last_builder_wins() {
        use crate::planning::{PrefillCalibration, PrefillPolicy::*};
        let runtime = Runtime::builder()
            .execution_history(2)
            .prefill_policy(FirstText)
            .build()
            .unwrap();
        let model = runtime.scripted_in(Script::new(), 1);
        let profile = PrefillCalibration::new(&model).unwrap();
        let mut session = Session::new();
        let turn = model
            .turn(&mut session)
            .max_tokens(8)
            .prefill_trial(FirstText)
            .calibrated_prefill(&profile, std::time::Duration::from_millis(16));
        drop(profile);
        let plan = turn.explain_schedule();
        assert!(!plan.prefill_trial);
        assert_eq!(plan.prefill_policy, Responsive);
        let plan = turn.prefill_trial(FirstText).explain_schedule();
        assert!(plan.prefill_trial);
        assert_eq!(plan.prefill_policy, FirstText);
    }

    #[test]
    fn prefill_trials_require_resident_ordinary_text_and_a_positive_explicit_cap() {
        use crate::planning::{PrefillPolicy::*, PrefillRequest, SchedulePlan};
        let runtime = Runtime::builder()
            .prefill_policy(FirstText)
            .build()
            .unwrap();
        let model = runtime.scripted_in(Script::new(), 1);
        let mut session = Session::new();
        let fallback = |plan: SchedulePlan| {
            assert_eq!(plan.prefill_policy, Responsive);
            assert_eq!(plan.prefill_request(), PrefillRequest::default());
        };
        fn trial<'a>(model: &'a Model, session: &'a mut Session) -> Turn<'a> {
            model.turn(session).prefill_trial(FirstText)
        }
        fallback(trial(&model, &mut session).explain_schedule());
        fallback(trial(&model, &mut session).max_tokens(0).explain_schedule());
        fallback(
            trial(&model, &mut session)
                .max_tokens(8)
                .tools_override(tools())
                .explain_schedule(),
        );
        fallback(
            trial(&model, &mut session)
                .max_tokens(8)
                .draft_trial(crate::planning::Speculation::Off)
                .explain_schedule(),
        );
        fallback(
            trial(&model, &mut session)
                .max_tokens(8)
                .full_context()
                .explain_schedule(),
        );
        fallback(trial(&model, &mut session).max_tokens(8).schedule_at(
            crate::Priority::Foreground,
            true,
            false,
        ));
        fallback(trial(&model, &mut session).max_tokens(8).schedule_at(
            crate::Priority::Foreground,
            false,
            true,
        ));
        let fixed = model
            .turn(&mut session)
            .schedule_at(crate::Priority::Foreground, false, true);
        assert_eq!(fixed.prefill_policy, FirstText);
        assert!(!fixed.prefill_trial);
    }

    #[cfg(feature = "llama-prompt-lookup")]
    #[test]
    fn retained_lookup_reaches_only_the_requested_turn() {
        use crate::{
            backend::common::speculative::SpeculativeMode, planning::PromptLookupPolicy::*,
        };
        for history in [0, 4] {
            let runtime = Runtime::builder()
                .execution_history(history)
                .build()
                .unwrap();
            let script = Script::new().say(["one"]).say(["two"]);
            let model = runtime.scripted_in(script.clone(), 0);
            let mut chat = Session::new();
            let lookup = model
                .turn(&mut chat)
                .user("repeat")
                .prompt_lookup_with_block_limit(std::time::Duration::from_millis(12))
                .options(GenerationOptions::new().greedy().max_tokens(12));
            let plan = lookup.explain_schedule();
            assert!(!plan.one_shot);
            assert_eq!(plan.prompt_lookup, Some(TryLookup));
            assert_eq!(plan.lookup_block_budget_us, Some(12_000));
            assert!(plan.context_policy.is_none());
            assert!(script.seen().is_empty());
            let first = lookup.run().unwrap();
            if let Some(report) = first.execution_report() {
                assert_eq!(
                    runtime.explain_analyze(report.request_id).unwrap().schedule,
                    Some(plan)
                );
            } else {
                assert_eq!(history, 0);
            }
            model
                .turn(&mut chat)
                .user("next")
                .greedy()
                .max_tokens(12)
                .run()
                .unwrap();
            let seen = script.specs_seen();
            assert_eq!(seen[0].speculative, Some(SpeculativeMode::Pld));
            assert_eq!(seen[1].speculative, None);
        }
    }

    #[cfg(feature = "llama-prompt-lookup")]
    #[test]
    fn retained_lookup_checks_eligibility_and_limits() {
        use crate::planning::PromptLookupPolicy::*;
        let runtime = Runtime::builder().build().unwrap();
        let model = runtime.scripted_in(Script::new(), 0);
        let mut chat = Session::new();
        let base = model
            .turn(&mut chat)
            .user("repeat")
            .prompt_lookup()
            .greedy()
            .max_tokens(3);
        assert_eq!(base.explain_schedule().prompt_lookup, Some(OutputLimit));
        let base = base
            .max_tokens(8)
            .prompt_lookup_with_block_limit(std::time::Duration::ZERO);
        assert_eq!(base.explain_schedule().prompt_lookup, Some(StepBudget));
        let base = base.prompt_lookup();
        assert_eq!(base.explain_schedule().prompt_lookup, Some(TryLookup));
        assert_eq!(base.explain_schedule().lookup_block_budget_us, None);
        let draft = base.draft_trial(crate::planning::Speculation::Off);
        assert_eq!(draft.explain_schedule().prompt_lookup, Some(Incompatible));
    }

    #[test]
    fn first_text_rechecks_priority_between_batches_and_preserves_dispatch_advice() {
        use crate::{Priority, planning::PrefillPolicy};
        let runtime = Runtime::builder()
            .prefill_policy(PrefillPolicy::FirstText)
            .execution_history(4)
            .build()
            .unwrap();
        let script = Script::new().say(["ok"]);
        let model = runtime.scripted_in(script.clone(), 1);
        let mut session = Session::new();
        assert_eq!(
            model
                .turn(&mut session)
                .output_mode(crate::generation::OutputMode::Speech)
                .explain_schedule()
                .prefill_policy,
            PrefillPolicy::Responsive
        );
        for priority in [Priority::Foreground, Priority::Background] {
            let gate = Gate::new();
            script.block_next_prefill(gate.clone());
            let turn = model.turn(&mut session).user("hello").priority(priority);
            let id = turn.request_id().unwrap();
            let control = turn.priority_handle();
            let plan = turn.explain_schedule();
            let (expected, next) = match priority {
                Priority::Foreground => (PrefillPolicy::FirstText, Priority::Background),
                Priority::Background => (PrefillPolicy::Responsive, Priority::Foreground),
            };
            assert_eq!(plan.prefill_policy, expected);
            let stream = turn.stream().unwrap();
            assert!(gate.wait_until_reached());
            control.set(next);
            gate.open();
            assert_eq!(stream.finish().unwrap().text(), "ok");
            model.info();
            assert_eq!(runtime.schedule_plan(id).unwrap(), plan);
            let stats = runtime.prefill_stats(id).unwrap();
            assert_eq!(stats.steps, 2);
            assert_eq!(stats.first_text_requests, 1);
            assert_eq!(stats.limited_requests, 0);
            let analysis = runtime.explain_analyze(id).unwrap().to_string();
            assert!(analysis.contains(&format!("Prefill {expected:?}")));
            assert!(analysis.contains("FirstText requests 1"));
        }
    }

    #[test]
    fn first_text_yields_to_a_peer_queued_during_setup() {
        use crate::planning::PrefillPolicy;
        let runtime = Runtime::builder()
            .prefill_policy(PrefillPolicy::FirstText)
            .execution_history(4)
            .max_active_sessions(2)
            .build()
            .unwrap();
        let script = Script::new().say(["ok"]);
        let start = Gate::new();
        let batch = Gate::new();
        batch.open();
        script.block_next_start(start.clone());
        script.block_next_prefill(batch);
        let model = runtime.scripted_in(script, 1);
        let mut session = Session::new();
        let turn = model.turn(&mut session).user("first");
        let id = turn.request_id().unwrap();
        let first = turn.stream().unwrap();
        assert!(start.wait_until_reached());
        let peer = model.generate("peer").stream().unwrap();
        start.open();
        assert_eq!(first.finish().unwrap().text(), "ok");
        assert_eq!(peer.finish().unwrap().text(), "ok");
        model.info();
        let stats = runtime.prefill_stats(id).unwrap();
        assert_eq!(stats.steps, 2);
        assert_eq!(stats.first_text_requests, 0);
    }

    #[test]
    fn host_pressure_replans_only_the_next_cooperative_step() {
        use crate::planning::{HostSignals, Thermal};
        use std::time::Instant;
        for history in [0, 4] {
            let script = Script::new().say(["ok"]);
            let runtime = Runtime::builder()
                .execution_history(history)
                .build()
                .unwrap();
            let model = runtime.scripted_in(script.clone(), 1);
            let mut session = Session::new();
            let gate = Gate::new();
            script.block_next_prefill(gate.clone());
            let turn = model.turn(&mut session).user("first");
            let stream = turn.stream().unwrap();
            assert!(gate.wait_until_reached());
            let mut sample = HostSignals::at(Instant::now());
            sample.thermal = Some(Thermal::Serious);
            publish_host_sample(&runtime, sample);
            gate.open();
            let response = stream.finish().unwrap();
            assert_eq!(response.text(), "ok");
            assert_eq!(script.count("prompt_batch"), 2);
            assert_eq!(script.count("limited_prompt_batch"), 1);
            if history > 0 {
                let report = response.execution_report().unwrap();
                let frozen = runtime.schedule_plan(report.request_id).unwrap();
                assert_eq!(frozen.host.thermal, None);
                assert!(frozen.background_allowed);
                let deadline = Instant::now() + std::time::Duration::from_secs(2);
                while runtime
                    .controller_timing(report.request_id)
                    .unwrap()
                    .slot_released_us
                    .is_none()
                {
                    assert!(Instant::now() < deadline);
                    std::thread::yield_now();
                }
                let stats = runtime.prefill_stats(report.request_id).unwrap();
                assert_eq!(stats.steps, 2);
                assert_eq!(stats.limited_requests, 1);
                assert_eq!(stats.adaptive_steps, 0);
            }
            let gate = Gate::new();
            script.block_next_prefill(gate.clone());
            let turn = model.turn(&mut session).user("append");
            assert_eq!(turn.explain_schedule().host.thermal, Some(Thermal::Serious));
            let stream = turn.stream().unwrap();
            assert!(gate.wait_until_reached());
            publish_host_sample(&runtime, HostSignals::at(Instant::now()));
            gate.open();
            assert_eq!(stream.finish().unwrap().text(), "ok");
            assert_eq!(script.count("append_messages"), 1);
            assert_eq!(script.count("prompt_batch"), 4);
            assert_eq!(script.count("limited_prompt_batch"), 2);
        }
    }

    #[test]
    fn cancel_during_prefill_stops_before_the_next_batch_and_replays_history() {
        for warm in [false, true] {
            let gate = Gate::new();
            let script = Script::new().say(["ok"]);
            let model = Runtime::scripted(script.clone());
            let mut session = Session::new();
            if warm {
                model.turn(&mut session).user("first").run().unwrap();
            }
            script.block_next_prefill(gate.clone());
            let turn = model.turn(&mut session).user("interrupted");
            let cancel = turn.canceller();
            let mut stream = turn.stream().unwrap();
            assert!(gate.wait_until_reached());
            cancel.cancel();
            gate.open();
            let events: Vec<_> = stream.by_ref().map(Result::unwrap).collect();
            assert_eq!(script.count("prompt_batch"), 1);
            assert_eq!(events, [Event::Finished(FinishReason::Cancelled)]);
            assert_eq!(stream.finish().unwrap().message_id(), None);
            assert_eq!(script.live_sessions(), 0);
            assert_eq!(session.latest_text().as_deref(), Some("interrupted"));
            assert_eq!(script.count("append_messages"), usize::from(warm));
            let before = script.seen().len();
            let reply = model.turn(&mut session).user("next").run().unwrap();
            assert_eq!(reply.text(), "ok");
            let expected = if warm {
                vec!["first", "ok", "interrupted", "next"]
            } else {
                vec!["interrupted", "next"]
            };
            assert_eq!(&script.seen()[before..], expected);
            assert_eq!(script.live_sessions(), 1);
        }
    }

    #[test]
    fn dropping_during_decode_releases_the_conversation_before_another_request() {
        let gate = Gate::new();
        let script = Script::new().turns([
            vec![
                Step::token("first"),
                Step::Hold(gate.clone()),
                Step::token("undelivered"),
                Step::eos(),
            ],
            vec![Step::token("next"), Step::eos()],
        ]);
        let runtime = Runtime::builder().max_active_sessions(1).build().unwrap();
        let model = runtime.scripted_in(script.clone(), 1);
        let mut chat = Session::new();
        let mut stream = model.turn(&mut chat).user("start").stream().unwrap();
        assert!(matches!(
            stream.next().unwrap().unwrap(),
            crate::Event::TextDelta(_)
        ));
        assert!(gate.wait_until_reached());
        drop(stream);
        gate.open();
        let metrics = model
            .engine()
            .controller()
            .get_controller_metrics()
            .unwrap();
        assert_eq!(metrics.receiver_disconnects, 1);
        assert_eq!(script.live_sessions(), 0);
        assert_eq!(chat.len(), 1);
        let response = model.turn(&mut chat).user("again").run().unwrap();
        assert_eq!(response.text(), "next");
        assert_eq!(script.count("append_messages"), 0);
    }

    #[test]
    fn dropping_during_final_prefill_counts_one_disconnect_and_releases_the_slot() {
        for (warm, cooperative) in [(false, true), (false, false), (true, false), (true, true)] {
            let gate = Gate::new();
            let mut turns = Vec::new();
            if warm {
                turns.push(vec![Step::token("prior"), Step::eos()]);
            }
            turns.push(vec![Step::token("abandoned"), Step::eos()]);
            turns.push(vec![Step::token("next"), Step::eos()]);
            let script = Script::new().turns(turns);
            let runtime = Runtime::builder().max_active_sessions(1).build().unwrap();
            let model = runtime.scripted_in(script.clone(), 1);
            let mut session = Session::new();
            if warm {
                assert_eq!(
                    model.turn(&mut session).user("seed").run().unwrap().text(),
                    "prior"
                );
            }
            if cooperative {
                let batch = Gate::new();
                batch.open();
                script.block_next_prefill(batch);
            }
            script.block_next_pull(gate.clone());
            let stream = model.turn(&mut session).user("start").stream().unwrap();
            assert!(gate.wait_until_reached());
            drop(stream);
            gate.open();
            let metrics = model
                .engine()
                .controller()
                .get_controller_metrics()
                .unwrap();
            assert_eq!(
                script.count("prompt_batch"),
                if cooperative { 2 } else { 0 }
            );
            assert_eq!(script.count("append_messages"), usize::from(warm));
            assert_eq!(script.live_sessions(), 0);
            assert_eq!(
                metrics.receiver_disconnects, 1,
                "warm={warm} cooperative={cooperative}"
            );
            assert_eq!(model.generate("again").text().unwrap(), "next");
            assert_eq!(session.len(), if warm { 3 } else { 1 });
        }
    }

    #[test]
    fn abandoning_a_prompt_between_batches_releases_it_for_a_fresh_turn() {
        let gate = Gate::new();
        let script = Script::new().say(["ok"]);
        let model = Runtime::scripted(script.clone());
        let mut session = Session::new();
        script.block_next_prefill(gate.clone());
        let stream = model.turn(&mut session).user("abandoned").stream().unwrap();
        assert!(gate.wait_until_reached());
        drop(stream);
        gate.open();
        let reply = model.turn(&mut session).user("next").run().unwrap();
        assert_eq!(reply.text(), "ok");
        assert_eq!(session.len(), 3);
        assert_eq!(script.count("prompt_batch"), 1);
        assert_eq!(script.live_sessions(), 1);
    }

    #[test]
    fn late_cancellation_cannot_stop_a_successor_on_the_same_session() {
        let gate = Gate::new();
        let model = Runtime::scripted(Script::new().turns(vec![
            vec![Step::token("first"), Step::eos()],
            vec![
                Step::Hold(gate.clone()),
                Step::token("still"),
                Step::token(" here"),
                Step::eos(),
            ],
        ]));
        let mut session = Session::new();
        let first = model.turn(&mut session).user("go");
        let stale = first.canceller();
        first.run().unwrap();
        let stream = model.turn(&mut session).user("again").stream().unwrap();
        assert!(gate.wait_until_reached());
        stale.cancel();
        gate.open();
        assert_eq!(stream.finish().unwrap().text(), "still here");
    }

    #[test]
    fn cancelling_mid_stream_ends_with_cancelled_and_records_the_partial_reply() {
        // §16.1 walkthrough.
        let gate = Gate::new();
        let model = Runtime::scripted(Script::new().program([
            Step::token("kept"),
            Step::Hold(Arc::clone(&gate)),
            Step::token(" never seen"),
            Step::eos(),
        ]));
        let mut session = Session::new();
        let mut stream = model
            .turn(&mut session)
            .user("Write a novel")
            .stream()
            .unwrap();
        let cancel = stream.canceller();
        assert!(!cancel.is_cancelled());

        let first = stream.next().unwrap().unwrap();
        assert_eq!(first, Event::TextDelta("kept".into()));
        assert!(gate.wait_until_reached(), "mid-flight");
        let stopper = std::thread::spawn({
            let gate = Arc::clone(&gate);
            move || {
                cancel.cancel();
                gate.open();
            }
        });
        let rest: Vec<Event> = stream.by_ref().map(|e| e.unwrap()).collect();
        stopper.join().unwrap();
        assert_eq!(
            rest.last(),
            Some(&Event::Finished(FinishReason::Cancelled)),
            "{rest:?}"
        );

        let response = stream.finish().unwrap();
        assert_eq!(*response.finish_reason(), FinishReason::Cancelled);
        assert_eq!(response.text(), "kept");
        let id = response
            .message_id()
            .expect("the partial reply was recorded");
        assert_eq!(session.latest_text(), Some(response.text()));
        session.remove_message(id).unwrap();
        assert_eq!(
            session.len(),
            1,
            "and can be removed from the active context"
        );
        assert_eq!(session.all_messages().len(), 2, "without losing the record");
    }

    #[test]
    fn a_canceller_taken_before_run_stops_the_turn_from_running() {
        let model = Runtime::scripted(Script::new().say(["never"]));
        let script = model.engine().script().clone();
        let mut session = Session::new();
        let turn = model.turn(&mut session).user("go");
        let cancel = turn.canceller();
        cancel.cancel();
        let response = turn.run().unwrap();
        assert_eq!(*response.finish_reason(), FinishReason::Cancelled);
        assert_eq!(response.message_id(), None);
        assert!(session.is_empty(), "nothing was staged or generated");
        assert_eq!(script.count("pull"), 0);
    }

    #[derive(Debug, PartialEq, serde::Deserialize, schemars::JsonSchema)]
    #[serde(rename_all = "lowercase")]
    enum Sentiment {
        Positive,
        Negative,
    }

    #[derive(Debug, PartialEq, serde::Deserialize, schemars::JsonSchema)]
    struct Verdict {
        sentiment: Sentiment,
        score: f32,
    }

    #[test]
    fn structured_output_decodes_the_reply_into_the_type() {
        let model =
            Runtime::scripted(Script::new().say([r#"{"sentiment":"positive","score":0.9}"#]));
        let script = model.engine().script().clone();
        let mut session = Session::new();
        let verdict: Verdict = model
            .turn(&mut session)
            .user("I loved it")
            .structured()
            .unwrap();
        assert_eq!(
            verdict,
            Verdict {
                sentiment: Sentiment::Positive,
                score: 0.9
            }
        );
        assert_eq!(
            session.len(),
            2,
            "the JSON reply is part of the conversation"
        );
        if model.capabilities().structured_output {
            let grammar = script.grammars_seen().into_iter().next();
            assert!(
                matches!(grammar, Some(GrammarSpec::JsonSchema(ref s)) if s["properties"]["sentiment"].is_object()),
                "the grammar is the schema of the type: {grammar:?}"
            );
        } else {
            assert!(
                script.seen()[0].contains("JSON Schema"),
                "without a grammar the schema is asked for in the prompt"
            );
        }
    }

    #[cfg(feature = "backend-llamacpp")]
    #[test]
    #[ignore = "requires a local GGUF in PIO_TEST_MODEL"]
    fn native_prefill_cancel_releases_the_slot_and_rebuilds_strict_history() {
        let mut settings = crate::engine::Settings::default();
        settings.system.ctx_size = Some(2048);
        settings.system.batch_size = Some(32);
        settings.prompt.include_meta = Some(false);
        let runtime = Runtime::builder().settings(settings).build().unwrap();
        let model = runtime
            .load(std::env::var("PIO_TEST_MODEL").unwrap())
            .unwrap();
        let mut session = Session::new();
        let turn = model
            .turn(&mut session)
            .user(" orange".repeat(768))
            .max_tokens(8)
            .full_context();
        let cancel = turn.canceller();
        let stream = turn.stream().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        cancel.cancel();
        let reply = stream.finish().unwrap();
        assert_eq!(*reply.finish_reason(), FinishReason::Cancelled);
        assert_eq!(reply.message_id(), None);
        let snapshot = model
            .engine()
            .controller()
            .get_controller_runtime_snapshot()
            .unwrap();
        assert!(snapshot.chats.is_empty());
        let mut reference = session.fork();
        let run = |session: &mut Session| {
            model
                .turn(session)
                .user("What fruit?")
                .max_tokens(8)
                .greedy()
                .full_context()
                .run()
                .unwrap()
        };
        let recovered = run(&mut session);
        let cold = run(&mut reference);
        assert_eq!(recovered.text(), cold.text());
        let budget = recovered.stats().request_context().unwrap();
        assert!(budget.prompt_tokens > 768);
        assert_eq!(budget, cold.stats().request_context().unwrap());
    }

    #[test]
    #[ignore = "explicit pinned local strict controller pause/full-history qualification"]
    fn strict_controller_pause_is_refused_and_next_turn_rebuilds_all_evidence() {
        let mut settings = crate::engine::Settings::default();
        settings.system.ctx_size = Some(2048);
        settings.system.gpu_layers = Some(99);
        settings.prompt.include_meta = Some(false);
        let runtime = Runtime::builder().settings(settings).build().unwrap();
        let model = runtime
            .load(std::env::var("PIO_TEST_MODEL").expect("explicit pinned model path"))
            .unwrap();
        let mut session = Session::new();
        let id = session.id().to_string();
        let stream = model
            .turn(&mut session)
            .user("Say one short sentence about apples.")
            .max_tokens(24)
            .full_context()
            .stream()
            .unwrap();
        model
            .engine()
            .controller()
            .send(crate::controller::ControllerCmd::PauseChat {
                chat_id: id.clone(),
            })
            .unwrap();
        model
            .engine()
            .controller()
            .send(crate::controller::ControllerCmd::ResumeChat { chat_id: id })
            .unwrap();
        let first = stream.finish().unwrap();
        assert_ne!(*first.finish_reason(), FinishReason::Cancelled);
        let before = first.stats().request_context().unwrap().prompt_tokens;
        let second = model
            .turn(&mut session)
            .user("Now say one short sentence about pears.")
            .max_tokens(24)
            .full_context()
            .run()
            .unwrap();
        assert!(second.stats().request_context().unwrap().prompt_tokens > before);
        assert_eq!(
            session.messages()[0].text(),
            "Say one short sentence about apples."
        );
        assert_eq!(session.shed(), 0);
    }
    #[test]
    fn schema_preparation_keeps_terminal_response_and_raw_decode_control() {
        let model =
            Runtime::scripted(Script::new().say([r#"{"sentiment":"positive","score":0.9}"#]));
        let script = model.engine().script().clone();
        let mut session = Session::new();
        let response = model
            .turn(&mut session)
            .user("example")
            .json_schema::<Verdict>()
            .unwrap()
            .run()
            .unwrap();
        assert_eq!(*response.finish_reason(), FinishReason::Stop);
        assert_eq!(
            decode::<Verdict>(&response.text()).unwrap().sentiment,
            Sentiment::Positive
        );
        assert_eq!(script.count("pull"), 1);
    }
    #[test]
    fn request_schema_refuses_unsupported_backend_before_staging_or_token_pull() {
        let schema = crate::RequestSchema::<Verdict>::new().unwrap();
        let model = Runtime::scripted(Script::new().say(["never"]));
        let script = model.engine().script().clone();
        let mut session = Session::new();
        let result = model
            .turn(&mut session)
            .user("private source")
            .max_tokens(20)
            .request_schema(&schema)
            .unwrap()
            .full_context()
            .run();
        assert!(matches!(result, Err(Error::Unsupported(_))));
        assert!(session.is_empty());
        assert_eq!(script.count("pull"), 0);
    }
    #[test]
    fn request_schema_cannot_be_overwritten_or_run_without_explicit_strict_budget() {
        let schema = crate::RequestSchema::<Verdict>::new().unwrap();
        let model = Runtime::scripted(Script::new().say(["never"]));
        let mut session = Session::new();
        assert!(matches!(
            model
                .turn(&mut session)
                .request_schema(&schema)
                .unwrap()
                .json_schema::<Verdict>(),
            Err(Error::InvalidRequest(_))
        ));
        assert!(matches!(
            model
                .turn(&mut session)
                .json_schema::<Verdict>()
                .unwrap()
                .request_schema(&schema),
            Err(Error::InvalidRequest(_))
        ));
        assert!(matches!(
            model
                .turn(&mut session)
                .request_schema(&schema)
                .unwrap()
                .run(),
            Err(Error::InvalidRequest(_))
        ));
        assert!(matches!(
            model
                .turn(&mut session)
                .request_schema(&schema)
                .unwrap()
                .full_context()
                .run(),
            Err(Error::InvalidRequest(_))
        ));
        assert!(session.is_empty());
    }
    #[test]
    fn strict_context_rejects_implicit_output_budget_before_staging() {
        let model = Runtime::scripted(Script::new().say(["never"]));
        let script = model.engine().script().clone();
        let mut session = Session::new();
        assert!(matches!(
            model
                .turn(&mut session)
                .user("preserve")
                .full_context()
                .run(),
            Err(Error::InvalidRequest(_))
        ));
        assert!(session.is_empty());
        assert_eq!(script.count("pull"), 0);
    }
    #[test]
    fn strict_context_refuses_backend_without_enforcement() {
        let model = Runtime::scripted(Script::new().say(["never"]));
        let script = model.engine().script().clone();
        let mut session = Session::new();
        assert!(
            model
                .turn(&mut session)
                .user("evidence")
                .max_tokens(10)
                .full_context()
                .run()
                .is_err()
        );
        assert_eq!(script.count("pull"), 0);
    }
    #[test]
    fn a_reply_that_does_not_fit_the_type_is_an_extraction_error() {
        let model = Runtime::scripted(Script::new().say([r#"```json{"sentiment":"meh"}```"#]));
        let mut session = Session::new();
        let err = model
            .turn(&mut session)
            .user("x")
            .structured::<Verdict>()
            .expect_err("`meh` is not a sentiment");
        match err {
            Error::Extraction { raw, .. } => assert!(raw.contains("meh")),
            other => panic!("expected an extraction failure, got {other:?}"),
        }
        assert_eq!(
            decode::<Verdict>("```json\n{\"sentiment\":\"negative\",\"score\":0}\n```")
                .unwrap()
                .sentiment,
            Sentiment::Negative,
            "a fence is stripped"
        );
    }

    #[test]
    fn a_reasoning_change_between_turns_reopens_the_conversation() {
        let model = Runtime::scripted(Script::new().say(["ok"]));
        let script = model.engine().script().clone();
        let mut session = Session::new();
        model.turn(&mut session).user("a").run().unwrap();
        model
            .turn(&mut session)
            .user("b")
            .reasoning(ThinkingMode::Off)
            .run()
            .unwrap();
        assert_eq!(
            script.count("start_session"),
            2,
            "a different thinking policy is a different session"
        );
    }
}
