use super::LoadPreview;
use crate::{Event, Response, output::FinishReason};
use serde::Serialize;
use std::{
    collections::VecDeque,
    fmt,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

/// Unique within one runtime. Never derived from conversation contents.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct RequestId(u64);

/// Frozen before validation, residency restoration, and message staging.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct TurnPlan {
    pub priority: crate::Priority,
    pub has_start_deadline: bool,
    pub version: u8,
    pub model_id: u64,
    pub session_revision: u64,
    pub active_messages: usize,
    pub staged_messages: usize,
    pub max_tokens: Option<usize>,
    pub full_context: bool,
    pub grammar: bool,
    pub requires_restore: bool,
    pub load: Option<LoadPreview>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub enum Outcome {
    Stop,
    Length,
    ToolCall,
    Cancelled,
    Refused,
    Dropped,
    Failed,
    ContentFilter,
    Other,
}

/// Counts and timings for a single invocation. No content or native error text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ExecutionReport {
    pub version: u8,
    pub request_id: RequestId,
    pub plan: TurnPlan,
    pub outcome: Outcome,
    pub elapsed_us: u64,
    pub queue_delay_us: Option<u64>,
    pub first_visible_us: Option<u64>,
    pub first_reasoning_us: Option<u64>,
    pub first_tool_call_us: Option<u64>,
    pub text_events: u64,
    pub longest_text_gap_us: Option<u64>,
    pub backend_first_token_us: Option<u64>,
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
    /// The accepted preparation for this exact invocation, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_reuse: Option<crate::kv::KvReuse>,
}

impl fmt::Display for ExecutionReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Request {} on model {}   {:?}",
            self.request_id.0, self.plan.model_id, self.outcome
        )?;
        write!(f, "Elapsed {} µs", self.elapsed_us)?;
        if let Some(first) = self.first_visible_us {
            write!(f, "   First visible text {first} µs")?;
        }
        if let Some(tokens) = self.completion_tokens {
            write!(f, "   Output {tokens} tokens")?;
        }
        if let Some(reuse) = self.kv_reuse {
            write!(f, "   KV reuse {reuse:?}")?;
        }
        Ok(())
    }
}

/// One planned load invocation in this runtime, including failures and resident hits.
/// Each attempt is identified by this ID and its one-based attempt number.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize)]
pub struct LoadId(pub(crate) u64);

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct LoadTrace {
    pub id: LoadId,
    pub attempts: Vec<super::LoadAttempt>,
    /// Preview-only denials have no commit. Join by attempt number.
    pub commits: Vec<LoadCommit>,
}

/// Final admission under the runtime lock, including concurrent reservations.
/// Elapsed time includes the lock wait and any native load or restoration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct LoadCommit {
    pub attempt: u8,
    pub elapsed_us: u64,
    pub admission: LoadPreview,
    /// Operations observed during this exact load attempt.
    #[serde(skip_serializing_if = "super::NativeTimings::is_empty")]
    pub native: super::NativeTimings,
    /// Paired comparison in the frozen preview for this attempt, when applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub calibration_evidence: Option<Box<super::CalibrationEvidence>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion: Option<super::CompletionRanking>,
    /// Training and holdout decisions for an opt-in fresh-session reply plan.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reply_qualification: Option<Box<super::ReplyQualification>>,
}

/// Action taken on a local turn because of host emergency memory pressure.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub enum EmergencyAction {
    RefusedAtSubmission,
    RefusedInQueue,
    CancelledBackground,
}

/// Detached observation of a terminal turn. Read again after controller
/// teardown to pick up late release and cancellation measurements.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct ExecutionAnalysis {
    pub version: u8,
    pub report: ExecutionReport,
    #[cfg(feature = "validation")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub validation: Option<super::ValidationReport>,
    /// A recognized error category, without backend messages or arbitrary codes.
    pub failure_code: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub emergency_action: Option<EmergencyAction>,
    /// Only handles obtained through the load planner have a parent trace.
    pub load: Option<LoadTrace>,
    pub controller: super::ControllerTiming,
    #[cfg(feature = "backend-llamacpp")]
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retained_boundary: Option<super::RetainedBoundary>,
    /// Operations during this invocation, including any on-demand reload.
    #[serde(skip_serializing_if = "super::NativeTimings::is_empty")]
    pub native: super::NativeTimings,
    pub schedule: Option<super::SchedulePlan>,
    pub prefill: Option<super::PrefillStats>,
    /// Published on slot release if the controller pulled any events.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode: Option<super::DecodeStats>,
    pub yields: Option<super::YieldStats>,
    pub resume: Option<super::ResumePlan>,
    pub draft_at_dispatch: Option<super::DraftPlan>,
    /// Latest decision, including a possible veto after waiting for a permit.
    pub draft: Option<super::DraftPlan>,
}

fn format_load(
    f: &mut fmt::Formatter<'_>,
    id: LoadId,
    attempts: &[super::LoadAttempt],
    commits: &[LoadCommit],
) -> fmt::Result {
    for attempt in attempts {
        write!(
            f,
            "Load {}   Attempt {}   {:?}",
            id.0, attempt.attempt, attempt.status
        )?;
        if let Some(action) = attempt.action {
            write!(f, "   {action:?}")?;
        }
        writeln!(f)?;
        if let Some(snapshot) = attempt.snapshot_release {
            writeln!(f, "Suspended snapshots ({} MiB)", snapshot.charge_mb)?;
        }
        for release in &attempt.released {
            writeln!(
                f,
                "Released {} ({} MiB)",
                release.model_id, release.charge_mb
            )?;
        }
        writeln!(f, "Frozen preview")?;
        let commit = commits.iter().find(|c| c.attempt == attempt.attempt);
        attempt
            .explanation
            .format_preview(f, commit.and_then(|c| c.completion.as_ref()))?;
        if let Some(commit) = commit {
            if let Some(evidence) = &commit.calibration_evidence {
                write!(f, "{evidence}")?;
            }
            if let Some(gate) = &commit.reply_qualification {
                write!(f, "{gate}")?;
            }
            let snapshot = &commit.admission.snapshot;
            writeln!(
                f,
                "Commit {} µs   {:?}   Resident {}   Quota {} MiB",
                commit.elapsed_us,
                commit.admission.decision,
                snapshot.already_resident,
                snapshot.quota_mb
            )?;
            super::native::display(f, &commit.native)?;
            if let Some(mb) = snapshot.committed_mb {
                writeln!(f, "Already committed {mb} MiB")?;
            }
        }
    }

    Ok(())
}

impl fmt::Display for super::LoadReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        format_load(f, self.id, &self.attempts, &self.commits)?;
        if let Some(code) = self.failure_code {
            writeln!(f, "Load {}   Failure {code}", self.id.0)?;
        }
        Ok(())
    }
}

impl fmt::Display for ExecutionAnalysis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{}", self.report)?;
        #[cfg(feature = "backend-llamacpp")]
        if let Some(boundary) = self.retained_boundary {
            writeln!(
                f,
                "Live prefix   {} of {} tokens at {} µs",
                boundary.input.retained_tokens, boundary.input.prompt_tokens, boundary.observed_us
            )?;
        }
        if let Some(action) = self.emergency_action {
            writeln!(f, "Emergency memory pressure   {action:?}")?;
        }
        if let Some(code) = self.failure_code {
            writeln!(f, "Failure {code}")?;
        }
        #[cfg(feature = "validation")]
        if let Some(check) = self.validation {
            write!(
                f,
                "Validation {:?}   {:?}   Prepare {} µs",
                check.kind, check.outcome, check.prepare_us
            )?;
            if let Some(us) = check.check_us {
                write!(f, "   Check {us} µs")?;
            }
            writeln!(f)?;
        }
        if let Some(load) = &self.load {
            format_load(f, load.id, &load.attempts, &load.commits)?;
        }
        if !self.native.is_empty() {
            writeln!(f, "Turn operations")?;
            super::native::display(f, &self.native)?;
        }
        if let Some(plan) = self.schedule {
            writeln!(
                f,
                "{:?}   Prefill {:?}   Target step {} µs   Background allowed {}",
                self.report.plan.priority,
                plan.prefill_policy,
                plan.target_step_us,
                plan.background_allowed
            )?;
            if plan.background_deferred {
                writeln!(f, "Timed host deferral active at dispatch")?;
            }
            if let Some(us) = plan.background_window_us {
                writeln!(f, "Next timed host deferral in {us} µs at dispatch")?;
            }
            if let Some(limit) = plan.adaptive_prefill_limit {
                writeln!(f, "Adaptive prompt batch limit {limit} tokens at dispatch")?;
            }
            if plan.one_shot {
                writeln!(f, "One-shot generation   Release session after turn")?;
            }
            if let Some(delivery) = plan.delivery {
                writeln!(f, "Delivery {delivery:?}")?;
            }
            #[cfg(feature = "llama-prompt-lookup")]
            if let Some(policy) = plan.prompt_lookup {
                writeln!(f, "Prompt lookup policy {policy:?}")?;
                for selection in [plan.lookup_selection, plan.lookup_prepared]
                    .into_iter()
                    .flatten()
                {
                    writeln!(
                        f,
                        "Lookup calibration   {} groups   {} with cancellation",
                        selection.groups, selection.cancellation_groups
                    )?;
                    if let Some(cap) = selection.reply_cap {
                        writeln!(f, "Lookup replies   Up to {cap} tokens")?;
                    }
                    if let Some(tokens) = selection.expected_retained_tokens {
                        writeln!(f, "Lookup requires {tokens} retained tokens")?;
                    }
                    writeln!(
                        f,
                        "Lookup review   2 proposals {:?}   4 proposals {:?}",
                        selection.two_proposals, selection.four_proposals
                    )?;
                    if let Some(width) = selection.width {
                        writeln!(f, "Measured width {} proposals", width.proposals())?;
                    }
                    if let Some(why) = selection.fallback {
                        writeln!(f, "Lookup fallback {why:?}")?;
                    }
                }
                if let Some(why) = self.prefill.and_then(|p| p.lookup_fallback) {
                    writeln!(f, "Lookup fallback {why:?}")?;
                }
                if let Some(width) = self.prefill.and_then(|p| p.lookup_width) {
                    writeln!(f, "Matched width {} proposals", width.proposals())?;
                }
                if let Some(width) = plan.lookup_trial {
                    writeln!(f, "Lookup trial width {} proposals", width.proposals())?;
                }
                if let Some(us) = plan.lookup_block_budget_us {
                    writeln!(f, "Lookup block budget {us} µs")?;
                }
            }
            if let Some(policy) = plan.context_policy {
                writeln!(f, "Context policy {policy:?}")?;
            }
            if let (Some(expected), Some(actual)) =
                (plan.expected_context, self.generation_context())
            {
                writeln!(f, "Context expected {expected:?}   Actual {actual:?}")?;
            }
            if let Some(r) = plan.prefill_review {
                if let Some(context) = r.generation_context {
                    writeln!(f, "Prefill measured with {context:?} context")?;
                }
                writeln!(
                    f,
                    "Prefill calibration {:?}   Objective {:?}   {} pairs   Retained {} of {} tokens   Longest {} µs   Budget {} µs",
                    r.recommendation,
                    r.objective,
                    r.pairs,
                    r.retained_tokens,
                    r.prompt_tokens,
                    r.max_step_us,
                    plan.prefill_budget_us.unwrap_or_default()
                )?;
            }
            if let Some(reason) = plan.prefill_fallback {
                writeln!(f, "Prefill fallback at dispatch {reason:?}")?;
            }
        }
        if let Some(plan) = self.resume {
            writeln!(
                f,
                "Resume {:?}   Skip reason {:?}",
                plan.choice, plan.skip_reason
            )?;
        }
        if let Some(plan) = self.draft_at_dispatch {
            writeln!(f, "Draft {:?}   {:?}", plan.choice, plan.reason)?;
            if let Some(r) = plan.review {
                writeln!(
                    f,
                    "Draft calibration {:?}   {} pairs   Accepted {} of {} verified   Proposal {} µs   Verification {} µs",
                    r.recommendation,
                    r.pairs,
                    r.work.accepted,
                    r.work.verified,
                    r.work.proposal_us,
                    r.work.verification_us
                )?;
                if let Some(cap) = r.reply_cap {
                    writeln!(f, "Draft reply cap {cap} tokens")?;
                    if let Some([ordinary, drafted]) = r.completion_p95 {
                        writeln!(
                            f,
                            "Draft completion p95   Ordinary {ordinary:?}   Drafted {drafted:?}   Median output {} tokens",
                            plan.costs.expected_output_tokens
                        )?;
                    }
                }
                if let Some(limit) = r.decode_step_limit {
                    write!(f, "Draft decode step limit {limit:?}")?;
                    if let Some(longest) = r.longest_drafted_pull {
                        write!(f, "   Longest observed pull {longest:?}")?;
                    }
                    writeln!(f)?;
                }
            }
        }
        if let Some(plan) = self.draft.filter(|p| Some(*p) != self.draft_at_dispatch) {
            writeln!(f, "Rechecked draft {:?}   {:?}", plan.choice, plan.reason)?;
        }
        if let Some(us) = self.report.queue_delay_us {
            writeln!(f, "Queue {us} µs")?;
        }
        if let Some(stats) = self.prefill {
            writeln!(
                f,
                "Prefill {} steps   FirstText requests {}   Longest {} µs   Over target {}",
                stats.steps, stats.first_text_requests, stats.max_step_us, stats.over_target_steps
            )?;
            if stats.deferral_overlap_us > 0 {
                writeln!(
                    f,
                    "Background prefill during host deferral {} µs",
                    stats.deferral_overlap_us
                )?;
            }
            if stats.spaced_steps > 0 {
                writeln!(
                    f,
                    "Background batches spaced after one-token overruns {}",
                    stats.spaced_steps
                )?;
            }
            if !stats.batch_tokens().is_empty() {
                writeln!(
                    f,
                    "Adaptive batch sizes {:?}   Shown {} of {}",
                    stats.batch_tokens(),
                    stats.batch_tokens().len(),
                    stats.adaptive_steps
                )?;
                if let Some(n) = stats.overflow_batch_tokens {
                    writeln!(f, "Last reported adaptive batch {n} tokens")?;
                }
            }
            if stats.measured_steps > 0 {
                writeln!(
                    f,
                    "Synchronized prefill {} steps   {} tokens",
                    stats.measured_steps, stats.measured_tokens
                )?;
            }
            if let Some(reason) = stats.fallback {
                writeln!(f, "Live prefill fallback {reason:?}")?;
            }
        }
        if let Some(stats) = self.decode {
            writeln!(
                f,
                "Decode {} pulls   Total {} µs   First {} µs   Longest {} µs",
                stats.pulls, stats.total_us, stats.first_us, stats.max_us
            )?;
            if stats.deferral_overlap_us > 0 {
                writeln!(
                    f,
                    "Background decode during host deferral {} µs",
                    stats.deferral_overlap_us
                )?;
            }
            if let Some(sample) = stats.first_sample {
                write!(
                    f,
                    "First sample including logits wait {} µs",
                    sample.sample_us
                )?;
                if let Some(us) = sample.advance_us {
                    write!(f, "   Context advance {us} µs")?;
                }
                writeln!(f)?;
            }
            if let Some(draft) = stats.draft {
                let method = "DFlash2";
                #[cfg(feature = "llama-prompt-lookup")]
                let method = if self.schedule.is_some_and(|plan| {
                    plan.prompt_lookup == Some(super::PromptLookupPolicy::TryLookup)
                }) {
                    "Prompt lookup"
                } else {
                    method
                };
                writeln!(
                    f,
                    "{method} {} blocks   Proposed {}   Verified {}   Accepted {}   Proposal {} µs   Verification {} µs   Longest block {} µs",
                    draft.blocks,
                    draft.proposed,
                    draft.verified,
                    draft.accepted,
                    draft.proposal_us,
                    draft.verification_us,
                    draft.max_block_us
                )?;
                #[cfg(feature = "llama-prompt-lookup")]
                if let Some(state) = draft.lookup {
                    writeln!(
                        f,
                        "Lookup overruns {}   Next proposal limit {}",
                        state.overruns, state.proposal_limit
                    )?;
                }
            }
        }
        #[cfg(feature = "llama-prompt-lookup")]
        if let Some(count @ 1..) = self.unfinished_lookup_proposals() {
            writeln!(f, "Lookup proposals in unfinished block {count}")?;
        }
        if let Some(y) = self.yields {
            writeln!(
                f,
                "Waits   Host {} µs   GPU permit {} µs   Other turns {} µs   Consumer {} µs",
                y.host_us, y.gpu_permit_us, y.other_turn_us, y.consumer_us
            )?;
        }
        if let Some(us) = self.controller.slot_released_us {
            writeln!(f, "Slot released at {us} µs")?;
        }
        if let Some(us) = self.controller.cancel_to_release_us {
            writeln!(f, "Cancel to release {us} µs")?;
        }
        Ok(())
    }
}

#[derive(Clone)]
struct Entry {
    failure_code: Option<&'static str>,
    load: Option<Arc<LoadTrace>>,
    report: Arc<ExecutionReport>,
    clock: Arc<super::ControllerClock>,
}

impl Entry {
    fn analysis(&self) -> ExecutionAnalysis {
        let Entry {
            failure_code,
            report,
            load,
            clock,
        } = self;
        let draft = clock.draft.get();
        ExecutionAnalysis {
            version: 1,
            report: (**report).clone(),
            #[cfg(feature = "validation")]
            validation: clock.validation.get().map(|v| v.snapshot()),
            failure_code: *failure_code,
            emergency_action: clock.emergency_action.get().copied(),
            load: load.as_deref().cloned(),
            controller: clock.snapshot(),
            #[cfg(feature = "backend-llamacpp")]
            retained_boundary: clock.retained.get().and_then(|w| w.boundary.get()).copied(),
            native: clock
                .native
                .get()
                .map(super::NativeRecorder::snapshot)
                .unwrap_or_default(),
            schedule: clock.schedule.get().copied(),
            prefill: clock.prefill.get().map(|stats| **stats),
            decode: clock.decode.get().map(|stats| **stats),
            yields: clock.yields.get().copied(),
            resume: clock.resume.get().and_then(|r| r.plan.get()).copied(),
            draft_at_dispatch: draft.map(|r| r.initial),
            draft: draft.map(|r| r.decision()),
        }
    }
}

/// A single turn's diagnostics, retained independently of runtime history eviction.
/// Clones share the same report and live controller timings.
#[derive(Clone)]
pub struct ExecutionReceipt(Arc<OnceLock<Entry>>);

impl ExecutionReceipt {
    pub(crate) fn new() -> Self {
        Self(Arc::default())
    }

    /// Returns None until the turn ends, or if it was never dispatched.
    pub fn report(&self) -> Option<&ExecutionReport> {
        Some(&self.0.get()?.report)
    }

    /// Includes any controller timings that have settled since the turn ended.
    pub fn explain_analyze(&self) -> Option<ExecutionAnalysis> {
        self.0.get().map(Entry::analysis)
    }
}

pub(crate) struct History {
    capacity: usize,
    next: AtomicU64,
    entries: Mutex<VecDeque<Entry>>,
}

impl History {
    pub(crate) fn new(capacity: usize) -> Option<Arc<Self>> {
        (capacity != 0).then(|| {
            Arc::new(Self {
                capacity,
                next: AtomicU64::new(1),
                entries: Mutex::default(),
            })
        })
    }

    pub(crate) fn next(&self) -> RequestId {
        RequestId(self.next.fetch_add(1, Ordering::Relaxed))
    }

    pub(crate) fn reports(&self) -> Vec<Arc<ExecutionReport>> {
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|e| e.report.clone())
            .collect()
    }

    fn lookup<T>(&self, id: RequestId, read: impl FnOnce(&Entry) -> T) -> Option<T> {
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .rev()
            .find(|e| e.report.request_id == id)
            .map(read)
    }

    pub(crate) fn get(&self, id: RequestId) -> Option<Arc<ExecutionReport>> {
        self.lookup(id, |e| e.report.clone())
    }

    pub(crate) fn clock(&self, id: RequestId) -> Option<Arc<super::ControllerClock>> {
        self.lookup(id, |e| e.clock.clone())
    }

    pub(crate) fn analysis(&self, id: RequestId) -> Option<ExecutionAnalysis> {
        self.lookup(id, Entry::clone).map(|entry| entry.analysis())
    }

    fn record(&self, entry: Entry) {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if entries.len() == self.capacity {
            entries.pop_front();
        }
        entries.push_back(entry);
    }
}

#[derive(Default)]
struct Clocks {
    visible: OnceLock<u64>,
    reasoning: OnceLock<u64>,
    tool: OnceLock<u64>,
    text_events: AtomicU64,
    last_text: AtomicU64,
    max_gap: AtomicU64,
}

pub(crate) struct DeliveryClock {
    start: Instant,
    clocks: Clocks,
}

impl DeliveryClock {
    pub(crate) fn observe(&self, event: &Event) {
        self.observe_at(event, elapsed(self.start));
    }

    fn observe_at(&self, event: &Event, at: u64) {
        let clocks = &self.clocks;
        match event {
            Event::TextDelta(text) if !text.is_empty() => {
                clocks.visible.get_or_init(|| at);
                let previous = clocks.last_text.swap(at, Ordering::Relaxed);
                if clocks.text_events.fetch_add(1, Ordering::Relaxed) > 0 {
                    clocks
                        .max_gap
                        .fetch_max(at.saturating_sub(previous), Ordering::Relaxed);
                }
            }
            Event::ReasoningDelta(text) if !text.is_empty() => {
                clocks.reasoning.get_or_init(|| at);
            }
            Event::ToolCallStart { .. } => {
                clocks.tool.get_or_init(|| at);
            }
            _ => {}
        }
    }
}

fn elapsed(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX)
}

pub(crate) struct Recording {
    receipt: Option<ExecutionReceipt>,
    load: Option<Arc<LoadTrace>>,
    history: Arc<History>,
    report: Option<ExecutionReport>,
    pub(crate) delivery: DeliveryClock,
    pub(crate) clock: Arc<super::ControllerClock>,
    pub(crate) reuse: Option<Arc<OnceLock<crate::kv::KvReuse>>>,
}

impl Recording {
    pub(crate) fn start(
        history: Arc<History>,
        request_id: RequestId,
        plan: TurnPlan,
        load: Option<Arc<LoadTrace>>,
        clock: Arc<super::ControllerClock>,
        receipt: Option<ExecutionReceipt>,
    ) -> Box<Self> {
        let start = *clock.dispatch.get_or_init(Instant::now);
        #[cfg(feature = "backend-llamacpp")]
        clock.native.get_or_init(Default::default);
        Box::new(Self {
            history,
            receipt,
            load,
            clock,
            reuse: None,
            delivery: DeliveryClock {
                start,
                clocks: Clocks::default(),
            },
            report: Some(ExecutionReport {
                version: 1,
                request_id,
                plan,
                outcome: Outcome::Refused,
                elapsed_us: 0,
                queue_delay_us: None,
                first_visible_us: None,
                first_reasoning_us: None,
                first_tool_call_us: None,
                text_events: 0,
                longest_text_gap_us: None,
                backend_first_token_us: None,
                prompt_tokens: None,
                completion_tokens: None,
                kv_reuse: None,
            }),
        })
    }

    pub(crate) fn started(&mut self) {
        if let Some(report) = &mut self.report {
            report.outcome = Outcome::Dropped;
        }
    }

    pub(crate) fn fail(&mut self, error: &crate::Error) {
        let outcome = if self
            .report
            .as_ref()
            .is_some_and(|r| r.outcome == Outcome::Refused)
        {
            Outcome::Refused
        } else {
            Outcome::Failed
        };
        self.end(outcome, Some(error.diagnostic_code()));
    }

    fn end(
        &mut self,
        outcome: Outcome,
        failure_code: Option<&'static str>,
    ) -> Arc<ExecutionReport> {
        let mut report = self
            .report
            .take()
            .expect("one terminal report per recording");
        report.kv_reuse = self.reuse.as_ref().and_then(|r| r.get()).copied();
        report.outcome = if self.clock.refused_start.get().is_some() {
            Outcome::Refused
        } else {
            outcome
        };
        report.elapsed_us = elapsed(self.delivery.start);
        report.queue_delay_us = self.clock.queue_delay.get().copied();
        let clocks = &self.delivery.clocks;
        report.first_visible_us = clocks.visible.get().copied();
        report.first_reasoning_us = clocks.reasoning.get().copied();
        report.first_tool_call_us = clocks.tool.get().copied();
        report.text_events = clocks.text_events.load(Ordering::Relaxed);
        report.longest_text_gap_us =
            (report.text_events > 1).then(|| clocks.max_gap.load(Ordering::Relaxed));
        let report = Arc::new(report);
        let entry = Entry {
            failure_code,
            report: Arc::clone(&report),
            clock: self.clock.clone(),
            load: self.load.take(),
        };
        if let Some(receipt) = self.receipt.take() {
            let _ = receipt.0.set(entry.clone());
        }
        self.history.record(entry);
        report
    }

    pub(crate) fn complete(&mut self, response: &Response) -> Arc<ExecutionReport> {
        let report = self.report.as_mut().expect("unsettled recording");
        if response.stats.reported() {
            report.prompt_tokens = Some(response.usage.prompt_tokens);
            report.completion_tokens = Some(response.usage.completion_tokens);
            report.backend_first_token_us = Some(response.stats.execution().first_token_us);
        }
        let outcome = match response.finish_reason {
            FinishReason::Stop => Outcome::Stop,
            FinishReason::Length => Outcome::Length,
            FinishReason::ToolCall => Outcome::ToolCall,
            FinishReason::Cancelled => Outcome::Cancelled,
            FinishReason::Error => Outcome::Failed,
            FinishReason::ContentFilter => Outcome::ContentFilter,
            FinishReason::Other(_) => Outcome::Other,
        };
        self.end(
            outcome,
            (outcome == Outcome::Failed).then_some("generation_error"),
        )
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        if let Some(report) = &self.report {
            self.end(report.outcome, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Runtime, Session, ToolChoice, test_support::Script};

    #[test]
    fn channel_clocks_ignore_empty_events_and_measure_text_gaps_only() {
        let delivery = DeliveryClock {
            start: Instant::now(),
            clocks: Clocks::default(),
        };
        delivery.observe_at(&Event::TextDelta(String::new()), 1);
        delivery.observe_at(&Event::ReasoningDelta("thought".into()), 5);
        delivery.observe_at(
            &Event::ToolCallStart {
                id: crate::output::ToolCallId("id".into()),
                name: "private".into(),
            },
            12,
        );
        assert!(delivery.clocks.visible.get().is_none());
        for at in [20, 28, 55, 57] {
            delivery.observe_at(&Event::TextDelta("token".into()), at);
        }
        assert_eq!(delivery.clocks.reasoning.get(), Some(&5));
        assert_eq!(delivery.clocks.tool.get(), Some(&12));
        assert_eq!(delivery.clocks.visible.get(), Some(&20));
        assert_eq!(delivery.clocks.max_gap.load(Ordering::Relaxed), 27);
        assert_eq!(delivery.clocks.text_events.load(Ordering::Relaxed), 4);
    }

    #[test]
    #[cfg(feature = "llama-prompt-lookup")]
    fn lookup_submissions_distinguish_an_unfinished_block_from_rejected_tokens() {
        use crate::planning::{
            DecodeStats, DraftStats, LookupWidth, NativePhase, NativeTiming, PromptLookupPolicy,
        };
        let runtime = Runtime::builder().execution_history(1).build().unwrap();
        let model = runtime.scripted_in(Script::new().say(["reply"]), 0);
        let reply = model.turn(&mut Session::new()).user("copy").run().unwrap();
        let mut a = runtime
            .explain_analyze(reply.execution_report().unwrap().request_id)
            .unwrap();
        a.controller.slot_released_us = Some(100);
        a.decode = Some(DecodeStats {
            draft: Some(DraftStats {
                blocks: 1,
                proposed: 4,
                verified: 4,
                accepted: 2,
                ..Default::default()
            }),
            ..Default::default()
        });
        a.native.insert(
            NativePhase::Draft,
            NativeTiming {
                calls: 2,
                ..Default::default()
            },
        );
        a.native.insert(
            NativePhase::Decode,
            NativeTiming {
                calls: 3,
                submitted_tokens: Some(7),
                ..Default::default()
            },
        );
        assert_eq!(a.unfinished_lookup_proposals(), None);
        a.schedule.as_mut().unwrap().prompt_lookup = Some(PromptLookupPolicy::TryLookup);
        assert_eq!(a.unfinished_lookup_proposals(), Some(0));
        a.native
            .get_mut(&NativePhase::Decode)
            .unwrap()
            .submitted_tokens = Some(11);
        assert_eq!(a.unfinished_lookup_proposals(), None);
        a.report.outcome = Outcome::Cancelled;
        assert_eq!(a.unfinished_lookup_proposals(), Some(4));
        assert!(
            a.to_string()
                .contains("Lookup proposals in unfinished block 4")
        );
        for change in [
            |a: &mut ExecutionAnalysis| a.controller.slot_released_us = None,
            |a: &mut ExecutionAnalysis| {
                a.schedule.as_mut().unwrap().lookup_trial = Some(LookupWidth::Two)
            },
            |a: &mut ExecutionAnalysis| {
                a.native
                    .get_mut(&NativePhase::Decode)
                    .unwrap()
                    .submitted_tokens = Some(6)
            },
            |a: &mut ExecutionAnalysis| a.native.get_mut(&NativePhase::Draft).unwrap().calls = 1,
            |a: &mut ExecutionAnalysis| {
                a.native
                    .insert(NativePhase::DraftInjection, NativeTiming::default());
            },
        ] {
            let mut changed = a.clone();
            change(&mut changed);
            assert_eq!(changed.unfinished_lookup_proposals(), None);
        }
        a.decode.as_mut().unwrap().draft = None;
        a.native
            .get_mut(&NativePhase::Decode)
            .unwrap()
            .submitted_tokens = Some(7);
        assert_eq!(a.unfinished_lookup_proposals(), Some(4));
    }

    #[test]
    fn retained_turn_survives_eviction_without_extending_history() {
        let runtime = Runtime::builder().execution_history(1).build().unwrap();
        let model = runtime.scripted_in(Script::new().say(["ok"]), 0);
        let mut session = Session::new();
        let mut turn = model.turn(&mut session).user("first");
        let id = turn.request_id().unwrap();
        let receipt = turn.execution_receipt().unwrap();
        let duplicate = turn.execution_receipt().unwrap();
        assert!(receipt.report().is_none());
        assert!(receipt.explain_analyze().is_none());
        turn.run().unwrap();
        let mut refused = model
            .turn(&mut session)
            .user("second")
            .tool_choice(ToolChoice::Required);
        let other = refused.execution_receipt().unwrap();
        assert!(refused.run().is_err());
        assert_eq!(other.report().unwrap().outcome, Outcome::Refused);
        assert!(runtime.execution_report(id).is_none());
        assert_eq!(receipt.report().unwrap().request_id, id);
        assert_eq!(
            duplicate.explain_analyze().unwrap().report.outcome,
            Outcome::Stop
        );
    }

    #[test]
    fn failure_analysis_discards_arbitrary_backend_text() {
        use crate::test_support::Step;
        let runtime = Runtime::builder().execution_history(1).build().unwrap();
        let model = runtime.scripted_in(Script::new().program([Step::Fail("private failure")]), 0);
        let mut session = Session::new();
        let turn = model.turn(&mut session).user("secret prompt");
        let id = turn.request_id().unwrap();
        assert!(turn.run().is_err());
        let analysis = runtime.explain_analyze(id).unwrap();
        assert_eq!(analysis.report.outcome, Outcome::Failed);
        assert_eq!(analysis.failure_code, Some("generation_error"));
        assert!(
            !serde_json::to_string(&analysis)
                .unwrap()
                .contains("private failure")
        );
        assert!(!analysis.to_string().contains("private failure"));
        let error = crate::Error::Generation {
            code: "private code".into(),
            message: "private message".into(),
        };
        assert_eq!(error.code(), Some("private code"));
        assert_eq!(error.diagnostic_code(), "generation_error");
    }

    #[test]
    fn record_refusal_drop_and_success_without_session_contents() {
        let runtime = Runtime::builder().execution_history(3).build().unwrap();
        let model = runtime.scripted_in(Script::new().say(["private reply"]), 0);
        let mut session = Session::new();
        let invalid = model
            .turn(&mut session)
            .user("secret prompt")
            .tool_choice(ToolChoice::Required);
        let refused = invalid.request_id().unwrap();
        assert!(invalid.run().is_err());
        assert!(session.is_empty());
        assert_eq!(
            runtime.execution_report(refused).unwrap().outcome,
            Outcome::Refused
        );

        let turn = model.turn(&mut session).user("secret prompt");
        let dropped = turn.request_id().unwrap();
        drop(turn.stream().unwrap());
        assert_eq!(
            runtime.execution_report(dropped).unwrap().outcome,
            Outcome::Dropped
        );
        let response = model.generate("secret prompt").run().unwrap();
        assert_eq!(response.text(), "private reply");
        let report = response.execution_report().unwrap();
        assert_eq!(report.outcome, Outcome::Stop);
        assert_eq!(
            report.kv_reuse,
            Some(crate::kv::KvReuse::Miss(crate::kv::KvMiss::Unsupported))
        );
        assert_eq!(runtime.execution_report(refused).unwrap().kv_reuse, None);
        let refusal = runtime.explain_analyze(refused).unwrap();
        assert_eq!(refusal.failure_code, Some("invalid_request"));
        assert!(refusal.decode.is_none());
        assert!(
            serde_json::to_value(refusal)
                .unwrap()
                .get("decode")
                .is_none()
        );
        assert_eq!(runtime.explain_analyze(dropped).unwrap().failure_code, None);
        assert!(
            report
                .first_visible_us
                .is_some_and(|us| us <= report.elapsed_us)
        );
        let reports = runtime.execution_reports();
        assert_eq!(reports.len(), 3);
        for item in reports {
            let analysis = runtime.explain_analyze(item.request_id).unwrap();
            assert_eq!(analysis.report, *item);
            assert!(analysis.load.is_none());
            assert_eq!(analysis.schedule, runtime.schedule_plan(item.request_id));
            let json = serde_json::to_string(&analysis).unwrap();
            assert!(!json.contains("private reply") && !json.contains("secret prompt"));
        }
    }

    #[cfg(feature = "tokio")]
    #[tokio::test]
    async fn async_reports_are_attributed_to_their_own_requests() {
        let runtime = Runtime::builder().execution_history(2).build().unwrap();
        let a = runtime.scripted_in(Script::new().say(["A"]), 0);
        let b = runtime.scripted_in(Script::new().say(["B"]), 0);
        let (a, b) = tokio::join!(a.generate("one").run_async(), b.generate("two").run_async());
        let a = a.unwrap();
        let b = b.unwrap();
        assert_eq!((a.text(), b.text()), ("A".into(), "B".into()));
        let a = a.execution_report().unwrap();
        let b = b.execution_report().unwrap();
        assert_ne!(a.request_id, b.request_id);
        assert_ne!(a.plan.model_id, b.plan.model_id);
        assert!(a.first_visible_us.is_some() && b.first_visible_us.is_some());
        assert_eq!(runtime.execution_reports().len(), 2);
    }
}

#[cfg(test)]
mod resident_tests {
    use super::*;
    use crate::{
        Model, Runtime, Session,
        planning::{
            ControllerClock, Costs, DraftCalibration, DraftCosts, DraftPlan, DraftReason,
            DraftRequest, DraftStats, HostState, Recommendation, Speculation,
        },
        test_support::Script,
    };
    use std::time::Duration;

    fn trial(model: &Model, decision: DraftPlan, accepted: Option<u64>, first: u64) -> RequestId {
        trial_with_pull(model, decision, accepted, first, 30)
    }

    fn trial_with_pull(
        model: &Model,
        decision: DraftPlan,
        accepted: Option<u64>,
        first: u64,
        pull_us: u64,
    ) -> RequestId {
        record_trial(model, decision, accepted, first, pull_us, |_| {})
    }

    fn record_trial(
        model: &Model,
        decision: DraftPlan,
        accepted: Option<u64>,
        first: u64,
        pull_us: u64,
        edit: impl FnOnce(&mut ExecutionReport),
    ) -> RequestId {
        let history = model.history().unwrap();
        let id = history.next();
        let plan = model.turn(&mut Session::new()).max_tokens(4).explain();
        let clock = Arc::new(ControllerClock::default());
        let mut recording = Recording::start(history.clone(), id, plan, None, clock.clone(), None);
        let host = HostState::default();
        clock.schedule.set(host.schedule()).unwrap();
        let drafted = accepted.is_some();
        clock
            .draft
            .set(Box::new(DraftRequest::new(decision)))
            .unwrap();
        let mut slot = clock.clone().acquire().unwrap();
        let decode = slot.decode().unwrap();
        decode.observe(pull_us);
        decode.draft = accepted.map(|accepted| DraftStats {
            blocks: 1,
            proposed: 5,
            verified: 3,
            accepted,
            proposal_us: 8,
            verification_us: 12,
            max_block_us: 20,
            #[cfg(feature = "llama-prompt-lookup")]
            lookup: None,
        });
        drop(slot);
        let mut report = recording.report.take().unwrap();
        report.outcome = Outcome::Length;
        report.elapsed_us = if drafted { 70 } else { 100 };
        report.queue_delay_us = Some(2);
        report.first_visible_us = Some(first);
        report.text_events = 4;
        report.prompt_tokens = Some(15);
        report.completion_tokens = Some(4);
        edit(&mut report);
        history.record(Entry {
            failure_code: None,
            load: None,
            report: Arc::new(report),
            clock,
        });
        id
    }

    fn arm(choice: Speculation) -> DraftPlan {
        DraftPlan::trial(choice, HostState::default(), Some(4), None)
    }

    #[test]
    fn draft_step_limit_freezes_full_pulls_and_ages_out_the_slowest_pair() {
        use crate::backend::common::speculative::SpeculativeMode;
        let rt = Runtime::builder().execution_history(2).build().unwrap();
        let script = Script::new().say(["ok"]);
        let model = rt.scripted_pair(script.clone());
        let mut profile = DraftCalibration::new(&model, 4).unwrap();
        let add = |profile: &mut DraftCalibration, us| {
            let left = trial_with_pull(&model, arm(Speculation::Off), None, 10, 60);
            let right = trial_with_pull(&model, arm(Speculation::DFlash2), Some(2), 10, us);
            profile
                .record_pair(left, right, true, Some([100, 100]))
                .unwrap();
        };
        let budget = Duration::from_micros(30);
        assert!(profile.review().longest_drafted_pull.is_none());
        add(&mut profile, 31);
        for _ in 1..60 {
            add(&mut profile, 30);
        }
        let mut session = Session::new();
        let turn = model
            .turn(&mut session)
            .user("hi")
            .greedy()
            .max_tokens(4)
            .calibrated_draft_with_step_limit(&profile, None, budget);
        let preview = turn.explain_draft().unwrap();
        let evidence = preview.review.unwrap();
        assert_eq!(evidence.recommendation, Recommendation::Candidate);
        assert_eq!(evidence.work.max_block_us, 20);
        assert_eq!(
            evidence.longest_drafted_pull,
            Some(Duration::from_micros(31))
        );
        assert_eq!(evidence.decode_step_limit, Some(budget));
        assert_eq!(
            (preview.choice, preview.reason),
            (Speculation::Off, DraftReason::DecodeStepLimit)
        );
        let id = turn.request_id().unwrap();
        add(&mut profile, 30);
        assert_eq!(profile.review().longest_drafted_pull, Some(budget));
        turn.run().unwrap();
        assert_eq!(
            script.specs_seen().last().unwrap().speculative,
            Some(SpeculativeMode::Off)
        );
        let report = rt.explain_analyze(id).unwrap();
        assert_eq!(report.draft_at_dispatch, Some(preview));
        assert_eq!(report.draft, Some(preview));
        assert!(report.to_string().contains("Longest observed pull 31µs"));
        let mut session = Session::new();
        let eligible = model
            .turn(&mut session)
            .user("hi")
            .greedy()
            .max_tokens(4)
            .calibrated_draft_with_step_limit(&profile, None, budget);
        assert_eq!(
            eligible.explain_draft().unwrap().choice,
            Speculation::DFlash2
        );
        let disabled = eligible.calibrated_draft_with_step_limit(&profile, None, Duration::ZERO);
        assert_eq!(
            disabled.explain_draft().unwrap().reason,
            DraftReason::DecodeStepLimit
        );
        let unlimited = disabled.calibrated_draft(&profile, None);
        assert_eq!(
            unlimited.explain_draft().unwrap().choice,
            Speculation::DFlash2
        );
        assert_eq!(
            unlimited
                .explain_draft()
                .unwrap()
                .review
                .unwrap()
                .decode_step_limit,
            None
        );
        profile.reset();
        assert!(profile.review().longest_drafted_pull.is_none());
    }

    #[test]
    fn resident_profile_rejects_mixed_manual_and_trial_arms() {
        let rt = Runtime::builder().execution_history(2).build().unwrap();
        let model = rt.scripted_in(Script::new(), 0);
        let mut profile = DraftCalibration::new(&model, 4).unwrap();
        let timing = |us| Costs {
            first_visible: Duration::from_micros(us),
            per_token: Duration::ZERO,
            energy_microjoules: None,
        };
        let costs = DraftCosts {
            ordinary: timing(100),
            drafted: timing(130),
            expected_output_tokens: 4,
            first_visible_target: None,
        };
        let manual = costs.plan(HostState::default(), Some(4), None, None);
        assert_eq!(manual.choice, Speculation::Off);
        let a = trial(&model, manual, None, 10);
        let b = trial(&model, arm(Speculation::DFlash2), Some(2), 10);
        assert!(profile.record_pair(a, b, true, None).is_err());
        assert_eq!(profile.review().pairs, 0);
    }

    #[test]
    fn resident_profile_requires_two_productive_windows_and_preserves_vetoes() {
        let rt = Runtime::builder().execution_history(2).build().unwrap();
        let script = Script::new();
        let model = rt.scripted_in(script.clone(), 0);
        let mut profile = DraftCalibration::new(&model, 4).unwrap();
        let pair = |accepted, first| {
            (
                trial(&model, arm(Speculation::Off), None, 10),
                trial(&model, arm(Speculation::DFlash2), Some(accepted), first),
            )
        };
        let (a, b) = pair(4, 10);
        assert!(profile.record_pair(a, b, true, None).is_err());
        for i in 0..60 {
            let (a, b) = pair(
                if i < 30 { 0 } else { 2 },
                if i % 10 == 0 { 20 } else { 10 },
            );
            profile.record_pair(a, b, true, Some([100, 100])).unwrap();
            assert!(profile.record_pair(a, b, true, None).is_err());
        }
        assert_eq!(profile.review().recommendation, Recommendation::KeepControl);
        let (a, b) = pair(2, 10);
        profile.record_pair(a, b, true, Some([100, 100])).unwrap();
        let (mut costs, review) = profile.snapshot(&model, None);
        assert_eq!(review.pairs, 60);
        assert_eq!(review.work.accepted, 62);
        assert_eq!(review.work.proposal_us, 480);
        assert_eq!(review.work.max_block_us, 20);
        assert_eq!(review.recommendation, Recommendation::Candidate);
        let other = Runtime::builder()
            .execution_history(2)
            .build()
            .unwrap()
            .scripted_in(Script::new(), 0);
        assert_eq!(
            profile.snapshot(&other, None).1.recommendation,
            Recommendation::Incompatible
        );
        let host = HostState::default();
        let plan = costs.plan(host, Some(4), None, Some(review));
        assert_eq!(plan.choice, Speculation::DFlash2);
        assert_eq!(plan.drafted_time, Some(Duration::from_micros(70)));
        assert_eq!(
            costs.plan(host, Some(3), None, Some(review)).reason,
            DraftReason::Unqualified
        );
        costs.first_visible_target = Some(Duration::from_micros(15));
        assert_eq!(
            costs.plan(host, Some(4), None, Some(review)).reason,
            DraftReason::FirstVisibleTarget
        );
        let request = DraftRequest::new(plan);
        assert!(request.recheck(HostState {
            power_saving: Some(true),
            ..host
        }));
        assert_eq!(request.decision().choice, Speculation::Off);
        let (a, b) = pair(2, 10);
        profile.record_pair(a, b, true, None).unwrap();
        assert_eq!(
            profile.review().recommendation,
            Recommendation::UnmeasuredEnergy
        );
        let (a, b) = pair(2, 10);
        assert!(profile.record_pair(a, b, false, None).is_err());
        assert_eq!(profile.review().pairs, 0);
        assert!(profile.record_pair(a, b, true, None).is_err());
        assert!(script.specs_seen().is_empty());
    }

    #[test]
    fn natural_drafts_rank_whole_replies_and_keep_the_original_cap() {
        let rt = Runtime::builder().execution_history(2).build().unwrap();
        let script = Script::new().say(["ok"]);
        let model = rt.scripted_pair(script.clone());
        let mut fixed = DraftCalibration::new(&model, 4).unwrap();
        let mut replies = DraftCalibration::for_replies(&model, 4).unwrap();
        let pair = |i: usize| {
            let tokens = if i.is_multiple_of(3) { 4 } else { 1 };
            let row = |choice| {
                let drafted = choice == Speculation::DFlash2;
                record_trial(
                    &model,
                    arm(choice),
                    drafted.then_some(u64::from(tokens > 1)),
                    if drafted { 20 } else { 10 },
                    30,
                    |r| {
                        r.outcome = if tokens == 4 {
                            Outcome::Length
                        } else {
                            Outcome::Stop
                        };
                        r.completion_tokens = Some(tokens);
                        r.text_events = 1;
                        r.first_reasoning_us = (tokens > 1).then_some(5);
                        r.elapsed_us = if tokens == 4 {
                            if drafted { 120 } else { 210 }
                        } else if drafted {
                            70
                        } else {
                            60
                        };
                    },
                )
            };
            (row(Speculation::Off), row(Speculation::DFlash2))
        };
        for i in 0..60 {
            let (a, b) = pair(i);
            assert!(fixed.record_pair(a, b, true, Some([100, 100])).is_err());
            replies.record_pair(a, b, true, Some([100, 100])).unwrap();
            if i < 59 {
                assert_eq!(
                    replies.review().recommendation,
                    Recommendation::InsufficientEvidence
                );
            }
        }
        for window in replies.evidence().unwrap().windows {
            assert_eq!(window.control.completion_p95_us, 210);
            assert_eq!(window.challenger.completion_p95_us, 120);
            assert_eq!(window.challenger.first_visible_p95_us, 20);
        }
        let mut session = Session::new();
        let turn = model
            .turn(&mut session)
            .user("hi")
            .greedy()
            .max_tokens(4)
            .calibrated_draft(&replies, None);
        let preview = turn.explain_draft().unwrap();
        assert_eq!(preview.choice, Speculation::DFlash2);
        assert_eq!(preview.output_tokens, 1);
        assert_eq!(preview.ordinary_time, Some(Duration::from_micros(210)));
        assert_eq!(preview.drafted_time, Some(Duration::from_micros(120)));
        assert_eq!(preview.review.unwrap().reply_cap, Some(4));
        let id = turn.request_id().unwrap();
        turn.run().unwrap();
        let report = rt.explain_analyze(id).unwrap();
        assert_eq!(report.draft, Some(preview));
        assert!(report.to_string().contains("Draft completion p95"));
        let preview = |cap, limit| {
            model
                .turn(&mut Session::new())
                .user("hi")
                .greedy()
                .max_tokens(cap)
                .calibrated_draft(&replies, limit)
                .explain_draft()
                .unwrap()
        };
        let changed = preview(1, None);
        assert_eq!(changed.reason, DraftReason::Unqualified);
        assert_eq!(changed.drafted_time, None);
        assert_eq!(
            preview(4, Some(Duration::from_micros(19))).reason,
            DraftReason::FirstVisibleTarget
        );
        let (a, b) = pair(1);
        replies.record_pair(a, b, true, None).unwrap();
        assert_eq!(
            replies.review().recommendation,
            Recommendation::UnmeasuredEnergy
        );
        assert_eq!(replies.evidence(), Err(Recommendation::UnmeasuredEnergy));
        replies.reset();
        assert!(replies.record_pair(a, b, true, None).is_err());
        assert_eq!(replies.review().pairs, 0);
        assert_eq!(replies.review().completion_p95, None);
    }

    #[test]
    fn reply_calibration_rejects_unusable_deliveries_and_mismatches() {
        let rt = Runtime::builder().execution_history(2).build().unwrap();
        let model = rt.scripted_pair(Script::new());
        let mut profile = DraftCalibration::for_replies(&model, 4).unwrap();
        let pair = |tokens: u32, accepted: u64, change: fn(&mut ExecutionReport)| {
            let row = |choice| {
                let drafted = choice == Speculation::DFlash2;
                record_trial(
                    &model,
                    arm(choice),
                    drafted.then_some(accepted),
                    10,
                    30,
                    |r| {
                        r.completion_tokens = Some(tokens);
                        r.outcome = Outcome::Stop;
                        r.text_events = 1;
                        if drafted {
                            change(r);
                        }
                    },
                )
            };
            (row(Speculation::Off), row(Speculation::DFlash2))
        };
        let mut reject = |(a, b)| assert!(profile.record_pair(a, b, true, None).is_err());
        reject(pair(0, 0, |_| {}));
        reject(pair(5, 1, |_| {}));
        reject(pair(1, 2, |_| {}));
        reject(pair(2, 1, |r| r.first_visible_us = None));
        reject(pair(2, 1, |r| r.first_visible_us = Some(71)));
        reject(pair(2, 1, |r| r.first_tool_call_us = Some(20)));
        reject(pair(2, 1, |r| r.text_events = 0));
        let (a, b) = pair(2, 1, |_| {});
        profile.record_pair(a, b, true, None).unwrap();
        assert_eq!(profile.review().pairs, 1);
        let (a, b) = pair(2, 1, |r| r.completion_tokens = Some(3));
        assert!(profile.record_pair(a, b, true, None).is_err());
        assert_eq!(profile.review().pairs, 0);
    }

    #[test]
    #[ignore = "release decision timing, run in isolation with GEN2_DRAFT_DECISIONS"]
    fn resident_decision_cost() {
        use std::{fs::File, hint::black_box, io::Write};

        if cfg!(debug_assertions) {
            panic!("use --release");
        }
        let mut output =
            File::create_new(std::env::var_os("GEN2_DRAFT_DECISIONS").unwrap()).unwrap();
        let rt = Runtime::builder().execution_history(2).build().unwrap();
        let script = Script::new();
        let model = rt.scripted_pair(script.clone());
        let mut fixed = DraftCalibration::new(&model, 4).unwrap();
        let mut replies = DraftCalibration::for_replies(&model, 4).unwrap();
        let add = |fixed: &mut DraftCalibration, replies: &mut DraftCalibration| {
            let a = trial(&model, arm(Speculation::Off), None, 10);
            let b = trial(&model, arm(Speculation::DFlash2), Some(2), 10);
            for profile in [fixed, replies] {
                profile.record_pair(a, b, true, Some([100, 100])).unwrap();
            }
        };
        for _ in 0..60 {
            add(&mut fixed, &mut replies);
        }
        let refresh = std::env::var_os("GEN2_DRAFT_REFRESH").is_some();
        let static_costs = fixed.snapshot(&model, None).0;
        let mut order = [0, 1, 2];
        for group in 0..360 {
            if refresh {
                add(&mut fixed, &mut replies);
            }
            let mut nanos = [0u128; 3];
            for mode in order {
                let mut session = Session::new();
                let base = model
                    .turn(&mut session)
                    .user("hello")
                    .greedy()
                    .max_tokens(4);
                let start = Instant::now();
                let turn = match mode {
                    0 => base.draft_costs(black_box(static_costs)),
                    1 => base.calibrated_draft(black_box(&fixed), None),
                    _ => base.calibrated_draft(black_box(&replies), None),
                };
                let decision = black_box(turn.explain_draft().unwrap());
                nanos[mode] = start.elapsed().as_nanos();
                assert_eq!(decision.choice, Speculation::DFlash2);
                assert_eq!(decision.ordinary_time, Some(Duration::from_micros(100)));
                assert_eq!(decision.drafted_time, Some(Duration::from_micros(70)));
            }
            if group >= 60 {
                writeln!(output, "{},{},{}", nanos[0], nanos[1], nanos[2]).unwrap();
            }
            order.rotate_left(1);
        }
        assert!(script.specs_seen().is_empty());
    }
}
