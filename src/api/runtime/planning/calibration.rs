use super::{Error, Model, Power, Request, Result};
use crate::planning::{
    Calibration, CalibrationKey, ExecutionAnalysis, GenerationContext, InputSizeEstimate,
    Measurement, MemoryPeaks, ReplyCatalogReview, ReplyReview, RequestId,
};
use sha2::{Digest, Sha256};

/// Non-sensitive profile labels supplied by the host. Change these when
/// conditions outside the load plan change.
#[derive(Clone, Copy)]
pub struct CalibrationScope<'a> {
    /// Device class, OS, driver and application/runtime build identifier.
    pub device: &'a str,
    /// Prompt family, template, cache regime, sampling overrides and validator.
    pub workload: &'a str,
}

pub(super) fn fingerprint(data: impl serde::Serialize) -> Result<[u8; 32]> {
    let bytes = serde_json::to_vec(&data)
        .map_err(|_| Error::InvalidRequest("cannot encode calibration profile".into()))?;
    Ok(Sha256::digest(bytes).into())
}

const DECODER_FEATURES: (bool, bool) = (
    cfg!(feature = "llama-grammar-lookahead"),
    cfg!(feature = "llama-direct-greedy"),
);

fn variant(
    system: &crate::engine::SystemSettings,
    target: [u8; 32],
    draft: Option<([u8; 32], usize)>,
    concurrent: usize,
) -> Result<[u8; 32]> {
    fingerprint((
        system.llama_identity("gen2.gguf.variant.v2"),
        DECODER_FEATURES,
        target,
        draft,
        system,
        concurrent,
    ))
}

#[cfg(feature = "backend-llamacpp")]
impl super::LoadPlan {
    pub(in crate::api::runtime) fn bind_calibration(
        &self,
        loaded: &super::Loaded,
        concurrent: usize,
    ) {
        if loaded.calibration_variant.get().is_none()
            && let Some(variant) = self.selected.calibration_variant(concurrent)
        {
            loaded.calibration_variant.get_or_init(|| variant);
        }
    }
}

#[cfg(feature = "backend-llamacpp")]
impl super::Selection {
    pub(super) fn calibration_variant(
        &self,
        concurrent: usize,
    ) -> Option<crate::planning::CalibrationVariant> {
        let system = &self.settings.system;
        if system.has_draft() {
            return None;
        }
        Some(crate::planning::CalibrationVariant {
            digest: variant(system, self.verified_target?, None, concurrent).ok()?,
            context_tokens: system.ctx_size?,
        })
    }
}

impl Request {
    /// Fingerprint a verified variant in the same snapshot used by EXPLAIN.
    /// Use the expected visible length, independent of the generation limit.
    pub fn calibration_key(&self, scope: CalibrationScope<'_>, id: &str) -> Result<CalibrationKey> {
        let req = &self.requirements;
        if scope.device.trim().is_empty() || scope.workload.trim().is_empty() || req.task.is_none()
        {
            return Err(Error::InvalidRequest(
                "calibration needs device, workload and task".into(),
            ));
        }
        let output_tokens = req
            .expected_output_tokens
            .filter(|n| *n > 0)
            .ok_or_else(|| {
                Error::InvalidRequest("calibration needs an expected output length".into())
            })?;
        let native = option_env!("GEN2_LLAMA_REVISION")
            .ok_or_else(|| Error::InvalidRequest("unknown native revision".into()))?;
        let preview = &self.observe()?.explanation;
        let power_saving = req.power == Power::Saving;
        if preview
            .host
            .power_saving
            .is_some_and(|saving| saving != power_saving)
        {
            return Err(Error::InvalidRequest(
                "calibration power mode disagrees with the host".into(),
            ));
        }
        let unavailable = || Error::InvalidRequest("calibration needs a verified GGUF plan".into());
        let index = preview
            .candidates
            .binary_search_by(|a| a.id.as_str().cmp(id))
            .map_err(|_| unavailable())?;
        let a = &preview.candidates[index];
        let memory = &a
            .admission
            .as_ref()
            .ok_or_else(unavailable)?
            .snapshot
            .memory;
        let candidate = self
            .candidates
            .get(index)
            .filter(|candidate| candidate.id == id)
            .ok_or_else(unavailable)?;
        let target = candidate.digest.ok_or_else(unavailable)?;
        let draft = match a.draft_width {
            Some(width) => Some((
                candidate
                    .draft
                    .as_ref()
                    .and_then(|d| d.digest)
                    .ok_or_else(unavailable)?,
                width,
            )),
            None => None,
        };
        let mut settings = self.variant_settings(a);
        settings.system.ctx_size = Some(memory.context_tokens);
        settings.system.dflash2 = None;
        settings.system.draft = None;
        Ok(CalibrationKey {
            environment: fingerprint((
                if option_env!("GEN2_FIXED_REPACK").is_some() {
                    "gen2.llama.environment.v4.fixed_repack"
                } else if option_env!("GEN2_MAPPED_VOCAB").is_some() {
                    "gen2.llama.environment.v4.mapped_indexes"
                } else {
                    "gen2.llama.environment.v4"
                },
                option_env!("GEN2_LAZY_METAL").is_some(),
                option_env!("GEN2_MAPPED_VOCAB").is_some(),
                DECODER_FEATURES,
                scope.device,
                std::env::consts::OS,
                std::env::consts::ARCH,
                env!("CARGO_PKG_VERSION"),
                native,
                cfg!(debug_assertions),
                cfg!(feature = "metal"),
                cfg!(feature = "cuda"),
                cfg!(feature = "vulkan"),
                cfg!(feature = "llama-dflash2"),
            ))?,
            workload: fingerprint((
                if self.runtime.dynamic_kv() {
                    "gen2.workload.v3.dynamic_kv"
                } else {
                    "gen2.workload.v3"
                },
                self.runtime.prefill_policy(),
                scope.workload,
                req.task,
                req.required_capability_bits,
                req.reservation,
                settings.sampling,
                settings.stopping,
                crate::session_rt::prompt::include_meta(settings.prompt.include_meta),
            ))?,
            variant: variant(&settings.system, target, draft, memory.concurrent_sessions)?,
            context_tokens: memory.context_tokens,
            output_tokens,
            warm: a.resident,
            power_saving,
        })
    }

    /// Compare two verified variants using the current load settings and host scope.
    /// A resident variant can compete with one that needs loading when the
    /// cold measurements include setup. Both residency states must still match.
    pub fn calibrate_verified_pair(
        self,
        table: &Calibration,
        scope: CalibrationScope<'_>,
        control: &str,
        challenger: &str,
    ) -> Result<Self> {
        let left = self.calibration_key(scope, control)?;
        let right = self.calibration_key(scope, challenger)?;
        Ok(self.attach_calibration(
            table,
            (control, left),
            (challenger, right),
            super::PairMode::Placement,
        ))
    }

    /// Rank verified models for a fresh session with cold KV, even when weights
    /// are resident. Use the same scope and positive generation limit as
    /// [CalibrationTrial::reply_turn]. The expected visible length still
    /// identifies the workload. It never scales a measured reply.
    ///
    /// Configure the quality floor and other requirements first. Load the
    /// selected model and set this limit on the new turn. [Self::generate]
    /// uses a separate one-shot workload and ignores this comparison.
    pub fn calibrate_verified_replies(
        self,
        table: &Calibration,
        scope: CalibrationScope<'_>,
        control: &str,
        challenger: &str,
        max_tokens: usize,
    ) -> Result<Self> {
        let left = self.calibration_key(scope, control)?.for_reply(max_tokens);
        let right = self
            .calibration_key(scope, challenger)?
            .for_reply(max_tokens);
        self.check_reply_limit(max_tokens, left.context_tokens.min(right.context_tokens))?;
        Ok(self.attach_calibration(
            table,
            (control, left),
            (challenger, right),
            super::PairMode::Replies { max_tokens },
        ))
    }

    fn check_reply_limit(&self, max_tokens: usize, context_tokens: u32) -> Result<()> {
        if max_tokens == 0
            || max_tokens >= context_tokens as usize
            || self
                .requirements
                .reservation
                .is_some_and(|r| max_tokens > r.output_tokens as usize)
        {
            return Err(Error::InvalidRequest(
                "reply limit must fit the reserved output and leave room for input".into(),
            ));
        }
        Ok(())
    }

    /// Compare each eligible challenger to the static winner of this frozen request.
    /// Uses fresh-session reply measurements for the given limit and scope. Requires
    /// a quality floor and a verified winner. The review never changes the load plan.
    /// With both deadlines set, a suggestion must match or beat the control's
    /// count of replies meeting both targets, including setup, in each window.
    pub fn review_verified_replies(
        &self,
        table: &Calibration,
        scope: CalibrationScope<'_>,
        max_tokens: usize,
    ) -> Result<ReplyCatalogReview> {
        Ok(self.reply_review(table, scope, max_tokens)?.review)
    }

    /// Plan one fresh-session, cold-KV reply with the given turn limit.
    /// Only the training suggestion may replace the static winner. The host
    /// supplies an independent holdout workload on the same device.
    /// With both deadlines set, the same per-window rule as
    /// [Self::review_verified_replies] applies independently to the holdout.
    /// A veto keeps the static winner without trying another challenger.
    pub fn plan_qualified_replies(
        &self,
        table: &Calibration,
        scope: CalibrationScope<'_>,
        holdout_workload: &str,
        max_tokens: usize,
    ) -> Result<super::LoadPlan> {
        if holdout_workload.trim().is_empty() || holdout_workload.trim() == scope.workload.trim() {
            return Err(Error::InvalidRequest(
                "reply qualification needs a distinct holdout workload".into(),
            ));
        }
        let holdout = CalibrationScope {
            workload: holdout_workload,
            ..scope
        };
        let decision = self
            .reply_review(table, scope, max_tokens)?
            .qualify(table, |id| self.reply_key(holdout, id, max_tokens))?;
        self.bind_plan(
            decision.plan,
            decision.calibration_evidence,
            decision.reply_qualification,
        )
    }

    fn reply_key(
        &self,
        scope: CalibrationScope<'_>,
        id: &str,
        max_tokens: usize,
    ) -> Result<CalibrationKey> {
        let key = self.calibration_key(scope, id)?;
        self.check_reply_limit(max_tokens, key.context_tokens)?;
        Ok(key.for_reply(max_tokens))
    }

    fn reply_review(
        &self,
        table: &Calibration,
        scope: CalibrationScope<'_>,
        max_tokens: usize,
    ) -> Result<ReplyReview> {
        if self.calibration.is_some() || self.requirements.min_quality.is_none() {
            return Err(Error::InvalidRequest(
                "reply review needs an uncalibrated request with a quality floor".into(),
            ));
        }
        ReplyReview::new(
            self.explain_detailed()?,
            table,
            max_tokens,
            self.completion_target,
            |id| self.reply_key(scope, id, max_tokens),
        )
    }
}

/// One planned load and at most one turn. Include turn overrides in the workload label.
pub struct CalibrationTrial {
    model: Model,
    key: CalibrationKey,
    state: TrialState,
}

enum TrialState {
    Ready,
    Issued { id: RequestId, kind: TrialKind },
    Finished(Option<CalibrationKey>),
}

#[derive(Clone, Copy)]
enum TrialKind {
    Turn,
    Reply,
    Retained,
    Generation,
    GenerationReply(Option<std::num::NonZeroU32>),
}

impl TrialKind {
    fn one_shot(self) -> bool {
        matches!(self, Self::Generation | Self::GenerationReply(_))
    }

    fn input_bucket(self, analysis: &ExecutionAnalysis) -> Option<std::num::NonZeroU32> {
        match self {
            Self::GenerationReply(bucket) if analysis.schedule?.expected_context.is_some() => {
                bucket
            }
            _ => None,
        }
    }

    fn whole_reply(self) -> bool {
        matches!(self, Self::Reply | Self::GenerationReply(_))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrialOutcome {
    /// The table now contains one outcome for this turn.
    Recorded(Measurement),
    /// Controller teardown or validation is still publishing its result.
    Pending,
    /// No observation was added. Start a fresh trial to collect another.
    Skipped(TrialSkip),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TrialSkip {
    Disabled,
    MissingHistory,
    NoDispatch,
    Residency,
    Host,
    Consumer,
    GpuPermit,
    OtherTurn,
    Unsupported,
}

impl Request {
    /// Commit the verified winner of the frozen plan once, without generating.
    /// Requires execution history and a verified local target without a draft.
    /// Use a new request for each trial so the preview reflects current residency.
    pub fn calibration_trial(&self, scope: CalibrationScope<'_>) -> Result<CalibrationTrial> {
        if self.runtime.inner.history.is_none() {
            return Err(Error::InvalidRequest(
                "enable execution history for calibration".into(),
            ));
        }
        let plan = self.plan()?;
        if plan.selected.binding.draft_width.is_some() {
            return Err(Error::InvalidRequest(
                "draft calibration is unsupported".into(),
            ));
        }
        let id = plan
            .explanation
            .selected()
            .ok_or_else(|| Error::InvalidRequest("no calibration candidate".into()))?;
        let key = self.calibration_key(scope, id)?;
        Ok(CalibrationTrial {
            model: plan.load()?,
            key,
            state: TrialState::Ready,
        })
    }
}

impl CalibrationTrial {
    /// The selected variant and the conditions at planning time.
    pub fn key(&self) -> CalibrationKey {
        self.key
    }

    /// The exact profile written by a completed trial, if any.
    pub fn recorded_key(&self) -> Option<CalibrationKey> {
        match self.state {
            TrialState::Finished(key) => key,
            _ => None,
        }
    }

    fn issue(&mut self, kind: TrialKind) -> Result<RequestId> {
        if !matches!(self.state, TrialState::Ready) {
            return Err(Error::InvalidRequest("trial turn already issued".into()));
        }
        let id = self
            .model
            .history()
            .ok_or_else(|| Error::InvalidRequest("missing trial request ID".into()))?
            .next();
        self.state = TrialState::Issued { id, kind };
        Ok(id)
    }

    /// Issue the only turn for this trial. Dropping it consumes the opportunity.
    pub fn turn<'a>(&'a mut self, session: &'a mut crate::Session) -> Result<crate::Turn<'a>> {
        let id = self.issue(TrialKind::Turn)?;
        Ok(crate::Turn::new(&self.model, session, Some(id)))
    }

    /// Measure elapsed text reply time, including reasoning and merged deliveries.
    /// Set a positive token limit. Use `recorded_key` and `reply_forecast` after
    /// recording. Zero decode intervals here means the token rate is unknown.
    pub fn reply_turn<'a>(
        &'a mut self,
        session: &'a mut crate::Session,
    ) -> Result<crate::Turn<'a>> {
        let id = self.issue(TrialKind::Reply)?;
        Ok(crate::Turn::new(&self.model, session, Some(id)))
    }

    /// Record an ordinary foreground text append under its observed retained
    /// prefix, full prompt length, prefill policy and output limit. A success
    /// without matching live-context evidence is skipped.
    pub fn retained_turn<'a>(
        &'a mut self,
        session: &'a mut crate::Session,
    ) -> Result<crate::Turn<'a>> {
        let id = self.issue(TrialKind::Retained)?;
        Ok(crate::Turn::new(&self.model, session, Some(id)))
    }

    /// Issue a one-shot generation in place of a session turn. Dropping it consumes the trial.
    pub fn generate(
        &mut self,
        input: impl Into<crate::Input>,
    ) -> Result<crate::model::Generation<'_>> {
        let id = self.issue(TrialKind::Generation)?;
        Ok(self.model.generate(input).with_request_id(id))
    }

    /// Measure a whole one-shot text reply under its observed context allocation.
    /// Set a positive token limit. Early stops and merged text deliveries count
    /// toward elapsed time without contributing a token rate.
    pub fn generate_reply(
        &mut self,
        input: impl Into<crate::Input>,
    ) -> Result<crate::model::Generation<'_>> {
        let id = self.issue(TrialKind::GenerationReply(None))?;
        Ok(self.model.generate(input).with_request_id(id))
    }

    /// Like [Self::generate_reply], also record the user text length rounded
    /// up to a 16-byte UTF-8 bucket on success. Calibration exports include
    /// that bucket. Empty or unrepresentable inputs omit it. Only one-shot
    /// schedules with an expected context retain size information.
    pub fn generate_reply_with_input_size(
        &mut self,
        input: impl Into<String>,
    ) -> Result<crate::model::Generation<'_>> {
        let input = input.into();
        let id = self.issue(TrialKind::GenerationReply(InputSizeEstimate::bucket(
            input.len(),
        )))?;
        Ok(self.model.generate(input).with_request_id(id))
    }

    /// Call after the turn ends. Retry Pending after controller release or validation.
    /// A skipped or recorded turn is terminal. Supply the task verdict even for valid JSON.
    /// Use `None` for unmeasured energy and empty peaks for unmeasured memory.
    /// Label sampling, prompt, cache and validation overrides in the workload scope.
    pub fn record(
        &mut self,
        table: &mut Calibration,
        accepted: bool,
        energy_microjoules: Option<u64>,
        peaks: MemoryPeaks,
    ) -> Result<TrialOutcome> {
        use TrialOutcome::*;
        let TrialState::Issued { id, kind } = self.state else {
            return Err(Error::InvalidRequest(
                "trial has no outstanding turn".into(),
            ));
        };
        let mut bucket = None;
        let (key, outcome) = if !table.enabled() {
            (self.key, Skipped(TrialSkip::Disabled))
        } else if let Some(a) = self.model.runtime().explain_analyze(id) {
            bucket = kind.input_bucket(&a);
            self.profile(kind, &a, accepted, energy_microjoules)
        } else {
            (self.key, Skipped(TrialSkip::MissingHistory))
        };
        match outcome {
            Pending => return Ok(Pending),
            Recorded(Measurement::Success(cost)) if kind.whole_reply() => {
                table.record_reply(key, cost, peaks, bucket)?
            }
            Recorded(Measurement::Success(cost)) if peaks != MemoryPeaks::default() => {
                table.record_with_memory(key, cost, peaks)?
            }
            Recorded(m) => table.record(key, m)?,
            Skipped(_) => {}
        }
        self.state = TrialState::Finished(matches!(outcome, Recorded(_)).then_some(key));
        Ok(outcome)
    }

    fn profile(
        &self,
        kind: TrialKind,
        a: &ExecutionAnalysis,
        accepted: bool,
        energy: Option<u64>,
    ) -> (CalibrationKey, TrialOutcome) {
        let outcome = self.assess(a, accepted, energy, kind);
        let key = a.schedule.map_or(self.key, |s| s.prefill_key(self.key));
        let key = if kind.one_shot() {
            let Some(delivery) = a.schedule.and_then(|s| s.delivery) else {
                return (key, TrialOutcome::Skipped(TrialSkip::Unsupported));
            };
            key.for_generation_delivery(
                a.generation_context()
                    .unwrap_or(GenerationContext::Unobserved),
                delivery,
            )
        } else {
            key
        };
        let base = match kind {
            TrialKind::Turn | TrialKind::Generation => return (key, outcome),
            TrialKind::Reply | TrialKind::GenerationReply(_) => {
                let Some(cap) = a.report.plan.max_tokens.filter(|&n| n > 0) else {
                    return (key, TrialOutcome::Skipped(TrialSkip::Unsupported));
                };
                if kind.one_shot() || a.report.kv_reuse == Some(crate::kv::KvReuse::Cold) {
                    return (key.for_reply(cap), outcome);
                }
                self.key.for_reply(cap)
            }
            TrialKind::Retained => self.key,
        };
        let input = a.retained_input();
        let key = base.retained_key(input);
        if matches!(outcome, TrialOutcome::Recorded(Measurement::Success(_)))
            && (!key.warm || input.is_none_or(|i| i.prompt_tokens > key.context_tokens))
        {
            return (key, TrialOutcome::Skipped(TrialSkip::Residency));
        }
        (key, outcome)
    }

    fn assess(
        &self,
        a: &ExecutionAnalysis,
        accepted: bool,
        energy: Option<u64>,
        kind: TrialKind,
    ) -> TrialOutcome {
        use TrialOutcome::*;
        if a.report.outcome == crate::planning::Outcome::Refused
            || a.controller.started_us.is_none()
        {
            return Skipped(TrialSkip::NoDispatch);
        }
        if a.controller.slot_released_us.is_none() {
            return Pending;
        }
        if a.schedule
            .is_some_and(|s| s.lookup_requested() || s.uses_prefill_calibration())
        {
            return Skipped(TrialSkip::Unsupported);
        }
        let Some(load) = &a.load else {
            return Skipped(TrialSkip::MissingHistory);
        };
        let ([attempt], [commit]) = (load.attempts.as_slice(), load.commits.as_slice()) else {
            return Skipped(TrialSkip::Unsupported);
        };
        let report = &a.report;
        let setup = commit.elapsed_us;
        if kind.one_shot() || kind.whole_reply() {
            #[cfg(feature = "validation")]
            if a.validation.is_some() {
                return Skipped(TrialSkip::Unsupported);
            }
            if a.native
                .contains_key(&crate::planning::NativePhase::GrammarSetup)
            {
                return Skipped(TrialSkip::Unsupported);
            }
        }
        let text = || {
            if report.plan.grammar {
                return None;
            }
            if kind.whole_reply() {
                return Measurement::whole_reply(report, accepted, setup, energy);
            }
            Measurement::visible_text(report, accepted, setup, 0, energy)
        };
        #[cfg(feature = "validation")]
        let measurement = if let Some(validation) = a.validation {
            if validation.outcome == crate::planning::ValidationOutcome::Pending {
                return Pending;
            }
            Measurement::validated_json(a, accepted, setup, 0, energy)
        } else {
            text()
        };
        #[cfg(not(feature = "validation"))]
        let measurement = text();
        let Some(m) = measurement else {
            return Skipped(TrialSkip::Unsupported);
        };
        if !matches!(m, Measurement::Success(_)) {
            return Recorded(m);
        }
        if a.schedule
            .is_some_and(|s| s.prefill_policy.requires_metal())
            && a.prefill
                .is_none_or(|stats| stats.fallback.is_some() || stats.adaptive_steps == 0)
        {
            return Skipped(TrialSkip::Unsupported);
        }
        if kind.one_shot() {
            let context = a
                .generation_context()
                .unwrap_or(GenerationContext::Unobserved);
            if context == GenerationContext::Unobserved {
                return Skipped(TrialSkip::Unsupported);
            }
            if (context == GenerationContext::Reused && !self.key.warm)
                || report.kv_reuse != Some(crate::kv::KvReuse::Cold)
                || a.native
                    .contains_key(&crate::planning::NativePhase::Restore)
            {
                return Skipped(TrialSkip::Residency);
            }
        }
        let Some(waits) = a.yields else {
            return Skipped(TrialSkip::Unsupported);
        };
        let host = attempt.explanation.host;
        if waits.consumer_us != 0 {
            Skipped(TrialSkip::Consumer)
        } else if waits.host_us != 0
            || a.schedule.is_none_or(|s| s.host != host)
            || self.model.runtime().host_state() != host
        {
            Skipped(TrialSkip::Host)
        } else if waits.gpu_permit_us != 0 {
            Skipped(TrialSkip::GpuPermit)
        } else if waits.other_turn_us != 0 {
            Skipped(TrialSkip::OtherTurn)
        } else if commit.admission.snapshot.already_resident != self.key.warm
            || report.plan.requires_restore
            || matches!(report.kv_reuse, Some(crate::kv::KvReuse::ExactRestore(_)))
        {
            Skipped(TrialSkip::Residency)
        } else {
            Recorded(m)
        }
    }
}

#[cfg(all(test, feature = "backend-llamacpp"))]
mod tests {
    use super::*;
    use crate::{
        Runtime, Session,
        planning::{Candidate, LoadAttempt, LoadCommit, LoadId, LoadStatus, LoadTrace, Task},
        test_support::{Script, local_gguf::hybrid_header},
    };
    use std::sync::Arc;

    fn verified_file(dir: &tempfile::TempDir) -> (std::path::PathBuf, [u8; 32]) {
        let path = hybrid_header(dir.path());
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(4096)
            .unwrap();
        let hash = crate::planning::artifact_digest(&path).unwrap();
        (path, hash)
    }

    #[test]
    fn verified_replies_rank_whole_turns_without_a_token_rate() {
        use crate::planning::{CostSample, KvType, Recommendation};
        use std::time::Duration;
        let dir = tempfile::tempdir().unwrap();
        let (path, digest) = verified_file(&dir);
        let variant = |id, kv| {
            Candidate::verified_local(id, &path, digest)
                .unwrap()
                .gpu_layers(0)
                .kv_type(kv)
                .quality(Task::Assistant, 90)
        };
        let rt = Runtime::builder()
            .catalog([variant("a", KvType::F16), variant("b", KvType::Q8)])
            .build()
            .unwrap();
        let scope = CalibrationScope {
            device: "lab",
            workload: "reply",
        };
        let us = Duration::from_micros;
        let request = || {
            rt.auto()
                .context(2048)
                .task(Task::Assistant)
                .min_quality(85)
                .expected_output_tokens(8)
        };
        let baseline = request().explain().unwrap();
        let a = baseline.selected().unwrap();
        let b = if a == "a" { "b" } else { "a" };
        let key = |req: &Request, id| req.calibration_key(scope, id).unwrap().for_reply(32);
        let trained = |power, energy, plain| {
            let mut table = Calibration::new(2);
            for (id, first, remaining) in [(a, 7, 90), (b, 27, 10)] {
                let key = key(&request().power(power), id);
                for i in 0..60 {
                    let cost = CostSample {
                        setup_us: 1,
                        queue_us: 2,
                        first_visible_us: first,
                        remaining_decode_us: remaining + if i == 0 { 100 } else { 0 },
                        decode_intervals: 0,
                        validation_us: 0,
                        peak_bytes: 0,
                        energy_microjoules: if id == a { Some(100) } else { energy },
                    };
                    if plain && i == 0 {
                        table.record(key, Measurement::Success(cost)).unwrap();
                    } else {
                        table
                            .record_reply(key, cost, MemoryPeaks::default(), None)
                            .unwrap();
                    }
                }
            }
            Calibration::import(&table.export().unwrap(), 2).unwrap()
        };
        let table = trained(Power::Balanced, Some(105), false);
        let review = |r: Request, table: &Calibration| {
            r.calibrate_verified_replies(table, scope, a, b, 32)
                .unwrap()
        };
        let planned = review(request().completion_target(us(50)), &table);
        let explanation = planned.explain().unwrap();
        assert_eq!(explanation.selected(), Some(b));
        assert_eq!(explanation.ranked_completion_p95(a), Some(us(100)));
        assert_eq!(explanation.ranked_completion_p95(b), Some(us(40)));
        assert_eq!(
            planned.plan().unwrap().explain_detailed(),
            planned.explain_detailed().unwrap()
        );
        assert!(
            explanation
                .candidates
                .iter()
                .all(|c| c.expected_duration(8).is_none())
        );
        assert!(explanation.to_string().contains("60 / 60"));
        assert!(table.estimate(key(&request(), b)).is_none());
        assert!(table.expected_visible_tokens(key(&request(), b)).is_none());
        let guarded = review(
            request()
                .first_visible_target(us(20))
                .completion_target(us(50)),
            &table,
        )
        .explain()
        .unwrap();
        assert_eq!(guarded.selected(), Some(a));
        assert!(guarded.calibration.unwrap().applied);
        assert!(
            planned
                .context(1024)
                .explain()
                .unwrap()
                .calibration
                .is_none()
        );
        for cap in [0, 2048, usize::MAX] {
            assert!(
                request()
                    .calibrate_verified_replies(&table, scope, a, b, cap)
                    .is_err()
            );
        }
        assert!(
            request()
                .context_window(2048, 64, 31)
                .calibrate_verified_replies(&table, scope, a, b, 32)
                .is_err()
        );
        let wrong_cap = request()
            .calibrate_verified_replies(&table, scope, a, b, 31)
            .unwrap();
        let regular = request()
            .calibrate_verified_pair(&table, scope, a, b)
            .unwrap();
        for mismatched in [
            wrong_cap,
            regular,
            review(request().expected_output_tokens(7), &table),
            review(request().context(1024), &table),
        ] {
            let result = mismatched.explain().unwrap();
            assert!(!result.calibration.unwrap().applied);
        }
        for (energy, plain) in [(None, false), (Some(106), false), (Some(90), true)] {
            let other = trained(Power::Balanced, energy, plain);
            let plan = review(request(), &other).explain().unwrap();
            assert_eq!(plan.selected(), Some(a));
            assert!(!plan.calibration.unwrap().applied);
        }
        let saving = trained(Power::Saving, Some(105), false);
        let plan = review(request().power(Power::Saving), &saving)
            .explain()
            .unwrap();
        assert!(plan.calibration.as_ref().unwrap().applied);
        assert_eq!(plan.selected(), Some(a));
        let mut peaks = trained(Power::Balanced, Some(100), false);
        let cost = CostSample {
            setup_us: 1,
            queue_us: 2,
            first_visible_us: 27,
            remaining_decode_us: 10,
            decode_intervals: 0,
            validation_us: 0,
            peak_bytes: 0,
            energy_microjoules: Some(100),
        };
        peaks
            .record_reply(
                key(&request(), b),
                cost,
                MemoryPeaks {
                    managed_bytes: Some(u64::MAX),
                    process_bytes: None,
                },
                None,
            )
            .unwrap();
        let limited = review(request(), &peaks).explain().unwrap();
        assert_eq!(limited.selected(), Some(a));
        assert!(matches!(
            limited.calibration.unwrap().recommendation,
            Recommendation::MemoryLimit {
                challenger: Some(_),
                ..
            }
        ));
        let mut unreliable = table;
        unreliable
            .record(key(&request(), b), Measurement::Failed)
            .unwrap();
        let plan = review(request(), &unreliable).explain().unwrap();
        assert_eq!(
            plan.calibration.unwrap().recommendation,
            Recommendation::Unreliable
        );
    }

    fn ready() -> CalibrationTrial {
        let dir = tempfile::tempdir().unwrap();
        let (path, hash) = verified_file(&dir);
        let rt = Runtime::builder()
            .catalog([Candidate::verified_local("test", &path, hash).unwrap()])
            .execution_history(1)
            .build()
            .unwrap();
        let request = rt
            .auto()
            .task(Task::Assistant)
            .context(2048)
            .expected_output_tokens(2);
        let key = request
            .calibration_key(
                CalibrationScope {
                    device: "test",
                    workload: "plain",
                },
                "test",
            )
            .unwrap();
        let explanation = request.explain().unwrap();
        let admission = explanation.candidates[0].admission.clone().unwrap();
        let mut model = rt.scripted_in(Script::new().say(["a", "b"]), 0);
        model.handle_load_trace = Some(Arc::new(LoadTrace {
            id: LoadId(1),
            attempts: vec![LoadAttempt {
                attempt: 1,
                action: None,
                explanation,
                status: LoadStatus::Loaded,
                released: vec![],
                snapshot_release: None,
            }],
            commits: vec![LoadCommit {
                native: Default::default(),
                calibration_evidence: None,
                reply_qualification: None,
                completion: None,
                attempt: 1,
                elapsed_us: 77,
                admission,
            }],
        }));
        CalibrationTrial {
            model,
            key,
            state: TrialState::Ready,
        }
    }

    fn fixture() -> (CalibrationTrial, ExecutionAnalysis) {
        let mut trial = ready();
        let mut session = Session::new();
        let turn = trial.turn(&mut session).unwrap().user("go");
        let id = turn.request_id().unwrap();
        turn.run().unwrap();
        trial
            .model
            .engine()
            .controller()
            .get_controller_runtime_snapshot()
            .unwrap();
        let mut analysis = trial.model.runtime().explain_analyze(id).unwrap();
        analysis.yields = Some(crate::planning::YieldStats::default());
        analysis.report.text_events = 2;
        analysis.report.completion_tokens = Some(2);
        analysis.report.queue_delay_us = Some(3);
        analysis.report.first_visible_us = Some(11);
        analysis.report.elapsed_us = 25;
        (trial, analysis)
    }

    #[test]
    fn trial_waits_for_teardown_and_excludes_each_scheduling_delay() {
        use TrialOutcome::*;
        let (trial, mut a) = fixture();
        let assess = |a: &_| trial.assess(a, true, None, TrialKind::Turn);
        let released = a.controller.slot_released_us.take().unwrap();
        assert_eq!(assess(&a), Pending);
        a.controller.slot_released_us = Some(released);
        let result = assess(&a);
        let Recorded(Measurement::Success(sample)) = result else {
            panic!("expected clean turn, got {result:?}")
        };
        assert_eq!(
            (
                sample.setup_us,
                sample.queue_us,
                sample.first_visible_us,
                sample.remaining_decode_us
            ),
            (77, 3, 8, 14)
        );
        for reason in [
            TrialSkip::Host,
            TrialSkip::GpuPermit,
            TrialSkip::OtherTurn,
            TrialSkip::Consumer,
        ] {
            let mut waits = crate::planning::YieldStats::default();
            match reason {
                TrialSkip::Host => waits.host_us = 1,
                TrialSkip::GpuPermit => waits.gpu_permit_us = 1,
                TrialSkip::OtherTurn => waits.other_turn_us = 1,
                TrialSkip::Consumer => waits.consumer_us = 1,
                _ => unreachable!(),
            }
            a.yields = Some(waits);
            assert_eq!(assess(&a), Skipped(reason));
            assert_eq!(
                trial.assess(&a, false, None, TrialKind::Turn),
                Recorded(Measurement::Failed)
            );
        }
        a.report.outcome = crate::planning::Outcome::Cancelled;
        assert_eq!(assess(&a), Recorded(Measurement::Cancelled));
    }

    #[test]
    fn reply_profiles_time_merged_text_after_reasoning_without_inventing_token_rates() {
        use crate::{kv::KvReuse, planning::Outcome};
        use TrialOutcome::*;
        use std::time::Duration;
        let (trial, mut a) = fixture();
        a.report.plan.max_tokens = Some(2);
        a.report.kv_reuse = Some(KvReuse::Cold);
        a.report.text_events = 1;
        a.report.first_reasoning_us = Some(6);
        let observe = |a: &_, accepted| trial.profile(TrialKind::Reply, a, accepted, Some(9));
        let (key, Recorded(Measurement::Success(cost))) = observe(&a, true) else {
            panic!("missing elapsed observation")
        };
        assert_eq!(key, trial.key().for_reply(2));
        assert_ne!(key, trial.key());
        assert_ne!(key, trial.key().for_reply(3));
        assert_eq!(cost.energy_microjoules, Some(9));
        assert_eq!(cost.decode_intervals, 0);
        let mut table = Calibration::new(1);
        let peaks = MemoryPeaks {
            managed_bytes: Some(42),
            process_bytes: None,
        };
        for _ in 0..30 {
            assert!(table.reply_forecast(key).is_none());
            table.record_reply(key, cost, peaks, None).unwrap();
        }
        for (outcome, expected) in [
            (Outcome::Length, Measurement::Failed),
            (Outcome::Cancelled, Measurement::Cancelled),
        ] {
            a.report.outcome = outcome;
            assert_eq!(observe(&a, false), (key, Recorded(expected)));
            table.record(key, expected).unwrap();
        }
        let data = table.export().unwrap();
        let table = Calibration::import(&data, 1).unwrap();
        let whole = table.reply_forecast(key).unwrap();
        assert_eq!(
            (whole.successes, whole.failures, whole.cancellations),
            (30, 1, 1)
        );
        assert_eq!(whole.first_visible_p95, Duration::from_micros(88));
        assert_eq!(whole.completion_p95, Duration::from_micros(102));
        let turn = table.turn_forecast(key).unwrap();
        assert_eq!(turn.first_visible_p95, Duration::from_micros(11));
        assert_eq!(turn.completion_p95, Duration::from_micros(25));
        assert_eq!(table.memory_peaks(key), Some(peaks));
        assert_eq!(table.estimate(key), None);
        assert_eq!(table.expected_visible_tokens(key), None);
        let mut archive: serde_json::Value = serde_json::from_slice(&data).unwrap();
        archive["version"] = 2.into();
        assert!(Calibration::import(&serde_json::to_vec(&archive).unwrap(), 1).is_err());
        archive["version"] = 3.into();
        archive["entries"][0]["observations"][0]["reply"]["decode_intervals"] = 1.into();
        assert!(Calibration::import(&serde_json::to_vec(&archive).unwrap(), 1).is_err());
    }

    #[test]
    fn reply_profiles_require_visible_text_and_verifiable_reuse() {
        use crate::kv::KvReuse;
        let (trial, mut a) = fixture();
        a.report.kv_reuse = Some(KvReuse::Cold);
        a.report.plan.max_tokens = Some(2);
        a.report.text_events = 1;
        let observe = |a: &_| trial.profile(TrialKind::Reply, a, true, None).1;
        assert!(matches!(
            observe(&a),
            TrialOutcome::Recorded(Measurement::Success(_))
        ));
        for edit in [
            |a: &mut ExecutionAnalysis| a.report.text_events = 0,
            |a: &mut ExecutionAnalysis| a.report.plan.max_tokens = None,
            |a: &mut ExecutionAnalysis| a.report.first_visible_us = None,
            |a: &mut ExecutionAnalysis| a.report.first_tool_call_us = Some(7),
            |a: &mut ExecutionAnalysis| a.report.plan.grammar = true,
        ] {
            let mut bad = a.clone();
            edit(&mut bad);
            assert_eq!(observe(&bad), TrialOutcome::Skipped(TrialSkip::Unsupported));
        }
        a.report.kv_reuse = Some(KvReuse::PreparedMessage(32));
        assert_eq!(observe(&a), TrialOutcome::Skipped(TrialSkip::Residency));
    }

    #[test]
    fn changed_conditions_and_raw_grammars_cannot_train_the_clean_profile() {
        use TrialOutcome::Skipped;
        let (trial, mut a) = fixture();
        let assess = |a: &_| trial.assess(a, true, None, TrialKind::Turn);
        a.report.text_events = 1;
        assert_eq!(assess(&a), Skipped(TrialSkip::Unsupported));
        a.report.text_events = 2;
        a.report.plan.grammar = true;
        assert_eq!(assess(&a), Skipped(TrialSkip::Unsupported));
        a.report.plan.grammar = false;
        a.schedule.as_mut().unwrap().host.power_saving = Some(true);
        assert_eq!(assess(&a), Skipped(TrialSkip::Host));
        a.schedule.as_mut().unwrap().host.power_saving = None;
        a.report.plan.requires_restore = true;
        assert_eq!(assess(&a), Skipped(TrialSkip::Residency));
        a.report.plan.requires_restore = false;
        a.load.as_mut().unwrap().commits[0]
            .admission
            .snapshot
            .already_resident = true;
        assert_eq!(assess(&a), Skipped(TrialSkip::Residency));
    }

    #[cfg(feature = "llama-prompt-lookup")]
    #[test]
    fn prompt_lookup_cannot_train_the_ordinary_generation_profile() {
        for cap in [3, 4] {
            let mut trial = ready();
            let mut table = Calibration::new(4);
            trial
                .generate("go")
                .unwrap()
                .greedy()
                .max_tokens(cap)
                .prompt_lookup()
                .run()
                .unwrap();
            trial
                .model
                .engine()
                .controller()
                .get_controller_runtime_snapshot()
                .unwrap();
            assert_eq!(
                trial
                    .record(&mut table, false, None, MemoryPeaks::default())
                    .unwrap(),
                TrialOutcome::Skipped(TrialSkip::Unsupported)
            );
            assert_eq!(trial.recorded_key(), None);
        }
    }

    #[test]
    fn generation_consumes_one_trial_and_records_failures_separately() {
        let mut trial = ready();
        let base = trial.key();
        let mut table = Calibration::new(4);
        let generation = trial.generate("go").unwrap();
        assert!(generation.explain_schedule().one_shot);
        let response = generation.stream().unwrap().finish().unwrap();
        let TrialState::Issued { id, .. } = trial.state else {
            panic!()
        };
        assert_eq!(response.execution_report().unwrap().request_id, id);
        assert!(trial.generate("again").is_err());
        assert!(trial.turn(&mut Session::new()).is_err());
        trial
            .model
            .engine()
            .controller()
            .get_controller_runtime_snapshot()
            .unwrap();
        trial.key.output_tokens = 0;
        assert!(
            trial
                .record(&mut table, false, None, MemoryPeaks::default())
                .is_err()
        );
        assert_eq!(trial.recorded_key(), None);
        trial.key = base;
        assert_eq!(
            trial
                .record(&mut table, false, None, MemoryPeaks::default())
                .unwrap(),
            TrialOutcome::Recorded(Measurement::Failed)
        );
        assert_eq!(trial.key(), base);
        assert_eq!(
            trial.recorded_key(),
            Some(base.for_generation(GenerationContext::Unobserved))
        );
        assert!(
            trial
                .record(&mut table, false, None, MemoryPeaks::default())
                .is_err()
        );
    }

    #[test]
    fn dropped_builders_consume_the_trial_without_writing_a_key() {
        let mut trial = ready();
        drop(trial.generate("go").unwrap());
        assert!(trial.turn(&mut Session::new()).is_err());
        assert_eq!(
            trial
                .record(&mut Calibration::new(2), true, None, MemoryPeaks::default())
                .unwrap(),
            TrialOutcome::Skipped(TrialSkip::MissingHistory)
        );
        assert_eq!(trial.recorded_key(), None);
        let mut trial = ready();
        drop(trial.turn(&mut Session::new()).unwrap());
        assert!(trial.generate("go").is_err());
    }

    #[test]
    fn retained_profile_follows_actual_work_and_rejects_ambiguous_appends() {
        use crate::{
            kv::KvReuse,
            planning::{NativePhase::*, NativeTiming, PrefillPolicy},
        };
        let (trial, mut a) = fixture();
        a.report.plan.max_tokens = Some(16);
        a.report.prompt_tokens = Some(140);
        a.report.kv_reuse = Some(KvReuse::WarmAppend(100));
        let prefill = NativeTiming {
            calls: 2,
            submitted_tokens: Some(40),
            ..Default::default()
        };
        a.native.insert(Prefill, prefill);
        let ordinary = a.retained_input().unwrap();
        let base = trial.key();
        let key = base.retained_key(Some(ordinary));
        assert_ne!(key, base);
        assert_ne!(key, base.retained_key(None));
        assert_ne!(key, base.for_generation(GenerationContext::Reused));
        a.report.kv_reuse = Some(KvReuse::WarmAppend(130));
        assert_eq!(a.retained_input(), None);
        a.native.get_mut(&Prefill).unwrap().submitted_tokens = Some(10);
        let prepared = a.retained_input().unwrap();
        assert_ne!(key, base.retained_key(Some(prepared)));
        let mut full = a.clone();
        full.report.kv_reuse = Some(KvReuse::PreparedMessage(140));
        full.native.remove(&Prefill);
        assert_eq!(full.retained_input(), None);
        full.native.insert(
            LogitsCheck,
            NativeTiming {
                calls: 1,
                ..Default::default()
            },
        );
        let input = full.retained_input().unwrap();
        assert_eq!(input.prompt_tokens, input.retained_tokens);
        assert_ne!(
            base.retained_key(Some(input)),
            base.retained_key(Some(prepared))
        );
        for change in [
            |a: &mut ExecutionAnalysis| a.report.kv_reuse = Some(KvReuse::WarmAppend(140)),
            |a: &mut ExecutionAnalysis| a.report.kv_reuse = Some(KvReuse::PreparedMessage(139)),
            |a: &mut ExecutionAnalysis| a.native.get_mut(&LogitsCheck).unwrap().calls = 2,
            |a: &mut ExecutionAnalysis| {
                a.native.insert(Prefill, NativeTiming::default());
            },
        ] {
            let mut changed = full.clone();
            change(&mut changed);
            assert_eq!(changed.retained_input(), None);
        }
        for change in [
            |a: &mut ExecutionAnalysis| a.report.plan.max_tokens = Some(17),
            |a: &mut ExecutionAnalysis| {
                a.schedule.as_mut().unwrap().prefill_policy = PrefillPolicy::FirstText
            },
            |a: &mut ExecutionAnalysis| {
                a.report.prompt_tokens = Some(141);
                a.native.get_mut(&Prefill).unwrap().submitted_tokens = Some(11);
            },
        ] {
            let mut changed = a.clone();
            change(&mut changed);
            assert_ne!(
                base.retained_key(Some(prepared)),
                base.retained_key(Some(changed.retained_input().unwrap()))
            );
        }
        for phase in [
            ContextCreate,
            ContextReuse,
            ContextReset,
            Restore,
            GrammarSetup,
            Draft,
        ] {
            a.native.insert(phase, prefill);
            assert_eq!(a.retained_input(), None);
            a.native.remove(&phase);
        }
        for change in [
            |a: &mut ExecutionAnalysis| a.report.kv_reuse = Some(KvReuse::Cold),
            |a: &mut ExecutionAnalysis| a.report.kv_reuse = Some(KvReuse::SharedPrompt(130)),
            |a: &mut ExecutionAnalysis| a.report.kv_reuse = Some(KvReuse::WarmAppend(140)),
            |a: &mut ExecutionAnalysis| a.report.kv_reuse = None,
            |a: &mut ExecutionAnalysis| a.report.plan.grammar = true,
            |a: &mut ExecutionAnalysis| a.report.plan.full_context = true,
            |a: &mut ExecutionAnalysis| a.report.plan.requires_restore = true,
            |a: &mut ExecutionAnalysis| a.report.plan.priority = crate::Priority::Background,
            |a: &mut ExecutionAnalysis| a.report.plan.max_tokens = None,
            |a: &mut ExecutionAnalysis| a.schedule.as_mut().unwrap().one_shot = true,
            |a: &mut ExecutionAnalysis| a.schedule.as_mut().unwrap().prefill_trial = true,
            |a: &mut ExecutionAnalysis| a.schedule = None,
            |a: &mut ExecutionAnalysis| a.native.get_mut(&Prefill).unwrap().submitted_tokens = None,
            |a: &mut ExecutionAnalysis| a.native.get_mut(&Prefill).unwrap().calls = 0,
            |a: &mut ExecutionAnalysis| a.native.clear(),
        ] {
            let mut changed = a.clone();
            change(&mut changed);
            assert_eq!(changed.retained_input(), None);
        }
    }

    #[test]
    fn retained_trial_skips_cold_success_and_separates_unknown_failures() {
        let (trial, mut a) = fixture();
        a.report.kv_reuse = Some(crate::kv::KvReuse::Cold);
        assert!(matches!(
            trial.profile(TrialKind::Turn, &a, true, None).1,
            TrialOutcome::Recorded(Measurement::Success(_))
        ));
        assert_eq!(
            trial.profile(TrialKind::Retained, &a, true, None).1,
            TrialOutcome::Skipped(TrialSkip::Residency)
        );
        assert_eq!(
            trial.profile(TrialKind::Retained, &a, false, None),
            (
                trial.key().retained_key(None),
                TrialOutcome::Recorded(Measurement::Failed)
            )
        );
        a.report.outcome = crate::planning::Outcome::Cancelled;
        assert_eq!(
            trial.profile(TrialKind::Retained, &a, false, None),
            (
                trial.key().retained_key(None),
                TrialOutcome::Recorded(Measurement::Cancelled)
            )
        );
    }

    #[test]
    fn one_shot_reply_profiles_match_only_the_observed_allocation_and_limit() {
        use crate::planning::{ForecastMiss, NativePhase, NativeTiming, Outcome, PrefillPolicy};
        use TrialOutcome::*;
        let (trial, mut a) = fixture();
        let mut plan = a
            .schedule
            .unwrap()
            .host
            .schedule()
            .for_generation(true, true, true, Some(crate::planning::Delivery::Stream))
            .for_prefill(PrefillPolicy::FirstText, crate::Priority::Foreground);
        plan.expected_context = Some(GenerationContext::Created);
        a.schedule = Some(plan);
        a.report.kv_reuse = Some(crate::kv::KvReuse::Cold);
        a.report.outcome = Outcome::Stop;
        a.report.text_events = 1;
        a.report.plan.max_tokens = Some(16);
        a.native.clear();
        let observe = |a: &_| trial.profile(TrialKind::GenerationReply(None), a, true, None);
        assert_eq!(observe(&a).1, Skipped(TrialSkip::Unsupported));
        a.native.insert(
            NativePhase::ContextCreate,
            NativeTiming {
                calls: 1,
                ..Default::default()
            },
        );
        let (key, Recorded(Measurement::Success(cost))) = observe(&a) else {
            panic!("expected whole reply")
        };
        let base = trial.key();
        let generation = plan
            .prefill_key(base)
            .for_generation(GenerationContext::Created);
        assert_eq!(key, generation.for_reply(16));
        assert_eq!(cost.decode_intervals, 0);
        let mut table = Calibration::new(1);
        for _ in 0..30 {
            table
                .record_reply(key, cost, MemoryPeaks::default(), None)
                .unwrap();
        }
        assert_eq!(table.estimate(key), None);
        assert_eq!(plan.generation_forecast(&table, base), None);
        assert_eq!(
            table.reply_forecast(plan.prefill_key(base).for_reply(16)),
            None
        );
        let preview = plan.explain_reply_forecast(&table, base, Some(16), None);
        assert_eq!(preview.max_tokens, Some(16));
        assert_eq!(
            preview.outcome.unwrap().completion_p95,
            std::time::Duration::from_micros(102)
        );
        assert!(matches!(
            plan.explain_reply_forecast(&table, base, Some(17), None)
                .outcome,
            Err(ForecastMiss::InsufficientEvidence {
                successes: 0,
                required: 30
            })
        ));
        a.report.outcome = Outcome::Cancelled;
        assert_eq!(observe(&a), (key, Recorded(Measurement::Cancelled)));
        for cap in [None, Some(0)] {
            a.report.plan.max_tokens = cap;
            assert_eq!(observe(&a).1, Skipped(TrialSkip::Unsupported));
        }
    }

    #[test]
    fn incompatible_generation_does_not_train_a_text_size_estimate() {
        let (_, mut a) = fixture();
        let bucket = std::num::NonZeroU32::new(4);
        let kind = TrialKind::GenerationReply(bucket);
        let plan = a.schedule.unwrap().host.schedule();
        a.schedule =
            Some(plan.for_generation(true, false, true, Some(crate::planning::Delivery::Stream)));
        assert_eq!(kind.input_bucket(&a), None);
        let mut eligible =
            plan.for_generation(true, true, true, Some(crate::planning::Delivery::Stream));
        eligible.expected_context = Some(GenerationContext::Created);
        a.schedule = Some(eligible);
        assert_eq!(kind.input_bucket(&a), bucket);
        assert_eq!(TrialKind::GenerationReply(None).input_bucket(&a), None);
    }

    #[test]
    fn only_opted_in_trials_retain_the_user_byte_bucket() {
        for (input, expected) in [("", None), ("éééééééé!", std::num::NonZeroU32::new(2))] {
            let mut trial = ready();
            drop(trial.generate_reply_with_input_size(input).unwrap());
            let TrialState::Issued {
                kind: TrialKind::GenerationReply(bucket),
                ..
            } = trial.state
            else {
                panic!("expected one-shot reply")
            };
            assert_eq!(bucket, expected);
            assert!(trial.generate_reply("again").is_err());
        }
        let mut trial = ready();
        drop(trial.generate_reply("ordinary").unwrap());
        assert!(matches!(
            trial.state,
            TrialState::Issued {
                kind: TrialKind::GenerationReply(None),
                ..
            }
        ));
        assert!(trial.generate_reply_with_input_size("again").is_err());
    }

    #[test]
    fn reply_preview_requires_an_explicit_limit_and_does_not_consume_the_builder() {
        use crate::planning::ForecastMiss;
        let mut trial = ready();
        let key = trial.key();
        let table = Calibration::new(1);
        let generation = trial.generate_reply("go").unwrap();
        assert_eq!(
            generation.explain_reply_forecast(&table, key).outcome,
            Err(ForecastMiss::OutputLimit)
        );
        let generation = generation.max_tokens(0);
        assert_eq!(
            generation.explain_reply_forecast(&table, key).outcome,
            Err(ForecastMiss::OutputLimit)
        );
        drop(generation);
        assert!(trial.generate("again").is_err());
    }

    #[test]
    fn forecasts_follow_the_observed_prefill_policy() {
        use crate::planning::{NativePhase, NativeTiming, PrefillPolicy::*};
        let (trial, mut a) = fixture();
        a.report.kv_reuse = Some(crate::kv::KvReuse::Cold);
        a.native.insert(
            NativePhase::ContextCreate,
            NativeTiming {
                calls: 1,
                ..Default::default()
            },
        );
        let mut table = Calibration::new(4);
        let mut previews = vec![];
        let checkpoints = option_env!("GEN2_METAL_CHECKPOINTS")
            .is_some()
            .then_some(GraphCheckpoints);
        for policy in [Responsive, Interruptible, FirstText]
            .into_iter()
            .chain(checkpoints)
        {
            let mut plan = a
                .schedule
                .unwrap()
                .host
                .schedule()
                .for_generation(true, true, true, Some(crate::planning::Delivery::Stream))
                .for_prefill(policy, crate::Priority::Foreground);
            plan.expected_context = Some(GenerationContext::Created);
            a.schedule = Some(plan);
            assert_eq!(plan.generation_forecast(&table, trial.key()), None);
            if policy == GraphCheckpoints {
                let stats = a.prefill.get_or_insert_default();
                stats.adaptive_steps = 1;
                stats.fallback = Some(crate::planning::PrefillFallback::Unsupported);
                assert_eq!(
                    trial.profile(TrialKind::Generation, &a, true, None).1,
                    TrialOutcome::Skipped(TrialSkip::Unsupported)
                );
                a.prefill.as_mut().unwrap().fallback = None;
            }
            let (key, result) = trial.profile(TrialKind::Generation, &a, true, None);
            let TrialOutcome::Recorded(sample) = result else {
                panic!("{result:?}")
            };
            for _ in 0..30 {
                table.record(key, sample).unwrap();
            }
            previews.push(plan);
        }
        for plan in previews {
            let mut measured = plan;
            measured.prefill_trial = true;
            a.schedule = Some(measured);
            assert_eq!(
                trial.profile(TrialKind::Generation, &a, true, None).1,
                TrialOutcome::Skipped(TrialSkip::Unsupported)
            );
            assert_eq!(
                measured
                    .explain_generation_forecast(&table, trial.key())
                    .outcome,
                Err(crate::planning::ForecastMiss::MeasuredPrefill)
            );
            assert_eq!(
                plan.generation_forecast(&table, trial.key())
                    .unwrap()
                    .successes,
                30
            );
        }
    }

    #[test]
    fn one_shot_cost_needs_unambiguous_allocation_and_cold_kv() {
        use crate::planning::{ContextPolicy, NativePhase::*, NativeTiming};
        use GenerationContext::*;
        use TrialOutcome::*;
        let (mut trial, mut a) = fixture();
        let assess = |trial: &CalibrationTrial, a: &ExecutionAnalysis| {
            trial.assess(a, true, None, TrialKind::Generation)
        };
        assert_eq!(a.generation_context(), None);
        a.schedule.as_mut().unwrap().one_shot = true;
        a.report.kv_reuse = Some(crate::kv::KvReuse::Cold);
        let once = NativeTiming {
            calls: 1,
            ..Default::default()
        };
        for (create, reuse) in [
            (None, None),
            (Some(1), Some(1)),
            (Some(1), Some(0)),
            (Some(2), None),
            (None, Some(2)),
            (None, Some(1)),
        ] {
            a.native.clear();
            for (phase, calls) in [(ContextCreate, create), (ContextReuse, reuse)] {
                if let Some(calls) = calls {
                    a.native.insert(phase, NativeTiming { calls, ..once });
                }
            }
            assert_eq!(a.generation_context(), Some(Unobserved));
            assert_eq!(assess(&trial, &a), Skipped(TrialSkip::Unsupported));
        }
        a.native.clear();
        a.native.insert(ContextReuse, once);
        a.schedule.as_mut().unwrap().context_policy = Some(ContextPolicy::TryReuse);
        assert_eq!(a.generation_context(), Some(Reused));
        assert_eq!(assess(&trial, &a), Skipped(TrialSkip::Residency));
        trial.key.warm = true;
        a.load.as_mut().unwrap().commits[0]
            .admission
            .snapshot
            .already_resident = true;
        assert!(matches!(
            assess(&trial, &a),
            Recorded(Measurement::Success(_))
        ));
        a.native.remove(&ContextReuse);
        a.native.insert(ContextCreate, once);
        assert_eq!(a.generation_context(), Some(Created));
        assert!(matches!(
            assess(&trial, &a),
            Recorded(Measurement::Success(_))
        ));
        a.native.insert(Restore, once);
        assert_eq!(assess(&trial, &a), Skipped(TrialSkip::Residency));
        a.native.remove(&Restore);
        for kv in [
            None,
            Some(crate::kv::KvReuse::SharedPrompt(3)),
            Some(crate::kv::KvReuse::WarmAppend(3)),
        ] {
            a.report.kv_reuse = kv;
            assert_eq!(assess(&trial, &a), Skipped(TrialSkip::Residency));
        }
    }
}
