use super::{Error, Model, Power, Request, Result};
use crate::planning::{
    Calibration, CalibrationKey, ExecutionAnalysis, Measurement, MemoryPeaks, RequestId,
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

fn fingerprint(data: impl serde::Serialize) -> Result<[u8; 32]> {
    let bytes = serde_json::to_vec(&data)
        .map_err(|_| Error::InvalidRequest("cannot encode calibration profile".into()))?;
    Ok(Sha256::digest(bytes).into())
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
        let a = preview
            .candidates
            .iter()
            .find(|a| a.id == id)
            .ok_or_else(unavailable)?;
        let memory = &a
            .admission
            .as_ref()
            .ok_or_else(unavailable)?
            .snapshot
            .memory;
        let candidate = self
            .candidates
            .iter()
            .find(|c| c.id == id)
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
        Ok(CalibrationKey {
            environment: fingerprint((
                "gen2.llama.environment.v1",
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
                // Old keys did not distinguish the effective process override.
                "gen2.workload.v2",
                scope.workload,
                req.task,
                req.required_capability_bits,
                req.reservation,
                settings.sampling,
                settings.stopping,
                crate::session_rt::prompt::include_meta(settings.prompt.include_meta),
            ))?,
            variant: fingerprint((
                settings.system.llama_identity("gen2.gguf.variant.v1"),
                target,
                draft,
                &settings.system,
                memory.concurrent_sessions,
            ))?,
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
            table.placement_evidence(left, right),
        ))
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
    Issued(RequestId),
    Finished,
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
        if plan.selected.binding.draft.is_some() {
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

    /// Issue the only turn for this trial. Dropping it consumes the opportunity.
    pub fn turn<'a>(&'a mut self, session: &'a mut crate::Session) -> Result<crate::Turn<'a>> {
        if !matches!(self.state, TrialState::Ready) {
            return Err(Error::InvalidRequest("trial turn already issued".into()));
        }
        let turn = self.model.turn(session);
        self.state = TrialState::Issued(
            turn.request_id()
                .ok_or_else(|| Error::InvalidRequest("missing trial request ID".into()))?,
        );
        Ok(turn)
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
        let TrialState::Issued(id) = self.state else {
            return Err(Error::InvalidRequest(
                "trial has no outstanding turn".into(),
            ));
        };
        let outcome = if !table.enabled() {
            Skipped(TrialSkip::Disabled)
        } else if let Some(a) = self.model.runtime().explain_analyze(id) {
            self.assess(&a, accepted, energy_microjoules)
        } else {
            Skipped(TrialSkip::MissingHistory)
        };
        match outcome {
            Pending => return Ok(Pending),
            Recorded(Measurement::Success(cost)) if peaks != MemoryPeaks::default() => {
                table.record_with_memory(self.key, cost, peaks)?
            }
            Recorded(m) => table.record(self.key, m)?,
            Skipped(_) => {}
        }
        self.state = TrialState::Finished;
        Ok(outcome)
    }

    fn assess(&self, a: &ExecutionAnalysis, accepted: bool, energy: Option<u64>) -> TrialOutcome {
        use TrialOutcome::*;
        if a.report.outcome == crate::planning::Outcome::Refused
            || a.controller.started_us.is_none()
        {
            return Skipped(TrialSkip::NoDispatch);
        }
        if a.controller.slot_released_us.is_none() {
            return Pending;
        }
        let Some(load) = &a.load else {
            return Skipped(TrialSkip::MissingHistory);
        };
        let ([attempt], [commit]) = (load.attempts.as_slice(), load.commits.as_slice()) else {
            return Skipped(TrialSkip::Unsupported);
        };
        let report = &a.report;
        let setup = commit.elapsed_us;
        let text = || {
            if report.plan.grammar {
                return None;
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

    fn fixture() -> (CalibrationTrial, ExecutionAnalysis) {
        let dir = tempfile::tempdir().unwrap();
        let path = hybrid_header(dir.path());
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(4096)
            .unwrap();
        let hash = crate::planning::artifact_digest(&path).unwrap();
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
                attempt: 1,
                elapsed_us: 77,
                admission,
            }],
        }));
        let mut trial = CalibrationTrial {
            model,
            key,
            state: TrialState::Ready,
        };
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
        let mut analysis = rt.explain_analyze(id).unwrap();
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
        let assess = |a: &_| trial.assess(a, true, None);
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
            assert_eq!(trial.assess(&a, false, None), Recorded(Measurement::Failed));
        }
        a.report.outcome = crate::planning::Outcome::Cancelled;
        assert_eq!(assess(&a), Recorded(Measurement::Cancelled));
    }

    #[test]
    fn changed_conditions_and_raw_grammars_cannot_train_the_clean_profile() {
        use TrialOutcome::Skipped;
        let (trial, mut a) = fixture();
        let assess = |a: &_| trial.assess(a, true, None);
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
}
