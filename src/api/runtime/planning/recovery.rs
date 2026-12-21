use super::{Error, Explanation, LoadPlan, Model, Request, Result, Runtime, Speculation};
use serde::Serialize;
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub enum Degradation {
    Cpu,
    DisableSpeculation,
    SmallerModel,
    ReduceContext,
    EvictIdle,
    SuspendSnapshots,
}

impl Degradation {
    pub(super) fn reclaims_memory(self) -> bool {
        matches!(self, Self::EvictIdle | Self::SuspendSnapshots)
    }
}

/// A single invocation can make at most one additional load, before any generation.
#[derive(Clone, Default)]
pub struct DegradationPolicy {
    actions: Vec<Degradation>,
    deadline: Option<Instant>,
    cancel: Option<Arc<AtomicBool>>,
}

impl DegradationPolicy {
    pub fn new(actions: impl IntoIterator<Item = Degradation>) -> Self {
        let mut policy = Self::default();
        for action in actions {
            if !policy.actions.contains(&action) {
                policy.actions.push(action);
            }
        }
        policy
    }

    pub fn start_before(mut self, deadline: Instant) -> Self {
        self.deadline = Some(deadline);
        self
    }

    pub fn cancel_when(mut self, flag: Arc<AtomicBool>) -> Self {
        self.cancel = Some(flag);
        self
    }

    pub(super) fn check_cancelled(&self) -> Result<()> {
        if self
            .cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            return Err(Error::LoadCancelled);
        }
        Ok(())
    }

    pub(super) fn check(&self) -> Result<()> {
        self.check_cancelled()?;
        if self.deadline.is_some_and(|d| Instant::now() >= d) {
            return Err(Error::DeadlineExceeded);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub enum LoadStatus {
    Loaded,
    Denied,
    AllocationFailed,
    Cancelled,
    Expired,
    Failed,
}

impl LoadStatus {
    fn classify(result: &Result<Model>) -> Self {
        match result {
            Ok(_) => Self::Loaded,
            Err(Error::ResourceLimit { .. } | Error::Admission(_)) => Self::Denied,
            Err(Error::BackendCapacity) => Self::AllocationFailed,
            Err(Error::LoadCancelled) => Self::Cancelled,
            Err(Error::DeadlineExceeded) => Self::Expired,
            Err(_) => Self::Failed,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LoadAttempt {
    pub attempt: u8,
    pub action: Option<Degradation>,
    pub explanation: Explanation,
    pub status: LoadStatus,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub released: Vec<super::IdleRelease>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snapshot_release: Option<crate::planning::SnapshotRelease>,
}

/// An explicit load report is available independently of execution history.
/// Serialization omits the model and raw error in `result`.
#[derive(Serialize)]
pub struct LoadReport {
    pub version: u8,
    pub id: crate::planning::LoadId,
    #[serde(skip)]
    pub result: Result<Model>,
    pub failure_code: Option<&'static str>,
    pub attempts: Vec<LoadAttempt>,
    pub commits: Vec<crate::planning::LoadCommit>,
}

#[derive(Default)]
struct LoadLog {
    unrecorded: bool,
    attempts: Vec<LoadAttempt>,
    commits: Vec<crate::planning::LoadCommit>,
}

impl LoadLog {
    fn run(&mut self, runtime: &Runtime, plan: &LoadPlan) -> Result<Model> {
        if self.unrecorded {
            return runtime.commit_plan(plan, 1, None, &mut super::Releases::default());
        }
        let attempt = self.attempts.len() as u8 + 1;
        let mut released = super::Releases::default();
        let result = runtime.commit_plan(plan, attempt, Some(&mut self.commits), &mut released);
        self.attempts.push(LoadAttempt {
            attempt,
            action: plan.action,
            released: released.models,
            snapshot_release: released.snapshots,
            explanation: plan.explanation.clone(),
            status: LoadStatus::classify(&result),
        });
        result
    }
}

impl Runtime {
    /// Commit only this frozen plan, including its approved idle releases.
    /// No alternative is selected if the live checks fail.
    pub fn load_plan_report(&self, plan: &LoadPlan) -> LoadReport {
        self.report_load(|log| log.run(self, plan))
    }

    fn report_load(&self, run: impl FnOnce(&mut LoadLog) -> Result<Model>) -> LoadReport {
        let id = self.next_load_id();
        let mut log = LoadLog::default();
        let mut result = run(&mut log);
        let LoadLog {
            attempts, commits, ..
        } = log;
        if let Ok(model) = &mut result
            && self.inner.history.is_some()
        {
            model.handle_load_trace = Some(Arc::new(crate::planning::LoadTrace {
                id,
                attempts: attempts.clone(),
                commits: commits.clone(),
            }));
        }
        let failure_code = result.as_ref().err().map(Error::diagnostic_code);
        LoadReport {
            version: 1,
            id,
            result,
            failure_code,
            attempts,
            commits,
        }
    }
}

impl Request {
    /// Honors the frozen primary plan. Only an explicitly authorized alternative
    /// gets a fresh observation. No turn, tool, or conversation is replayed.
    pub fn load_with_policy(&self, policy: &DegradationPolicy) -> LoadReport {
        self.runtime
            .report_load(|log| self.recover_load(policy, log))
    }

    pub(super) fn load_automatic(&self) -> Result<Model> {
        let policy = DegradationPolicy::new([Degradation::EvictIdle, Degradation::Cpu]);
        if self.runtime.inner.history.is_some() {
            return self.load_with_policy(&policy).result;
        }
        self.recover_load(
            &policy,
            &mut LoadLog {
                unrecorded: true,
                ..Default::default()
            },
        )
    }

    fn recover_load(&self, policy: &DegradationPolicy, log: &mut LoadLog) -> Result<Model> {
        policy.check()?;
        let mut primary = match self.plan() {
            Ok(plan) => plan,
            Err(error @ Error::Admission(_)) => {
                log.attempts.push(LoadAttempt {
                    attempt: 1,
                    action: None,
                    explanation: self.explain()?,
                    status: LoadStatus::Denied,
                    released: Vec::new(),
                    snapshot_release: None,
                });
                if let Some(plan) = self.recovery_plan(policy)? {
                    return log.run(&self.runtime, &plan);
                }
                return Err(error);
            }
            Err(error) => return Err(error),
        };
        primary.policy = policy.clone();
        let result = log.run(&self.runtime, &primary);
        let status = LoadStatus::classify(&result);
        if !matches!(status, LoadStatus::Denied | LoadStatus::AllocationFailed) {
            return result;
        }
        for &action in &policy.actions {
            policy.check()?;
            if action.reclaims_memory() && status != LoadStatus::Denied {
                continue;
            }
            let Some(mut plan) = self.alternative(action, &primary)? else {
                continue;
            };
            plan.action = Some(action);
            plan.policy = policy.clone();
            return log.run(&self.runtime, &plan);
        }
        result
    }

    /// Preview the first permitted recovery after an admission refusal.
    /// A returned plan retains the original start deadline and cancellation flag.
    pub fn recovery_plan(&self, policy: &DegradationPolicy) -> Result<Option<LoadPlan>> {
        use crate::planning::Reason;
        policy.check()?;
        let primary = self.observe()?;
        if primary.selected.is_some() {
            return Ok(None);
        }
        for &action in &policy.actions {
            policy.check()?;
            let eligible = |candidate: &super::Candidate| {
                primary.explanation.candidates.iter().any(|a| {
                    a.id == candidate.id
                        && !a.reasons.is_empty()
                        && a.reasons.iter().all(|reason| {
                            matches!(reason, Reason::MemoryLimit)
                                || (action == Degradation::ReduceContext
                                    && matches!(
                                        reason,
                                        Reason::ProcessLimit | Reason::MemoryPressure
                                    ))
                        })
                })
            };
            let proposed = match action {
                Degradation::ReduceContext => self.reduced_window(eligible)?,
                _ if action.reclaims_memory() => {
                    self.reclaim_plan(action, &primary.explanation, eligible)?
                }
                _ => continue,
            };
            if let Some(mut plan) = proposed {
                plan.action = Some(action);
                plan.policy = policy.clone();
                return Ok(Some(plan));
            }
        }
        Ok(None)
    }

    fn reclaim_plan(
        &self,
        action: Degradation,
        primary: &Explanation,
        eligible: impl Fn(&super::Candidate) -> bool,
    ) -> Result<Option<LoadPlan>> {
        let mut next = self.fresh_request();
        next.retain_candidates(eligible);
        let observation = next.evaluate_catalog(Some((action, primary)))?;
        Ok(observation.selected.map(|selected| LoadPlan {
            calibration_evidence: None,
            reply_qualification: None,
            completion_target: self.completion_target,
            selected,
            origin: Arc::downgrade(&self.runtime.inner),
            explanation: observation.explanation,
            action: None,
            policy: DegradationPolicy::default(),
        }))
    }

    fn reduced_window(
        &self,
        eligible: impl Fn(&super::Candidate) -> bool,
    ) -> Result<Option<LoadPlan>> {
        let req = &self.requirements;
        let Some(tokens) = req.reservation.and_then(|s| s.total()) else {
            return Ok(None);
        };
        let floor = tokens.max(req.context_at_least.unwrap_or_default());
        if req.context.is_none_or(|n| floor >= n) {
            return Ok(None);
        }
        let mut next = self.fresh_request();
        next.retain_candidates(eligible);
        if next.candidates.is_empty() {
            return Ok(None);
        }
        next.requirements.context = Some(floor);
        if next.observe()?.selected.is_none() {
            return Ok(None);
        }
        next.plan().map(Some)
    }

    fn retain_candidates(&mut self, eligible: impl Fn(&super::Candidate) -> bool) {
        self.frozen.take();
        self.calibration = None;
        Arc::make_mut(&mut self.candidates).retain(eligible);
    }

    fn alternative(&self, action: Degradation, primary: &LoadPlan) -> Result<Option<LoadPlan>> {
        let binding = &primary.selected.binding;
        if action.reclaims_memory() {
            let selected = primary.explanation.selected();
            return self.reclaim_plan(action, &primary.explanation, |c| {
                Some(c.id.as_str()) == selected
            });
        }
        if action == Degradation::ReduceContext {
            return self.reduced_window(|c| Some(c.id.as_str()) == primary.explanation.selected());
        }
        let mut next = self.fresh_request();
        // A retry recomputes live admission without applying the old ranking.
        // Keep its measured exclusions for the same context and candidate.
        for veto in primary
            .explanation
            .candidates
            .iter()
            .filter(|a| a.reasons.contains(&super::Reason::MeasuredMemoryLimit))
        {
            next.retain_candidates(|c| c.id != veto.id);
        }
        let ordinary = |c: &super::Candidate| {
            c.approved.as_ref() == Some(&binding.model)
                && c.draft.is_none()
                && c.kv_type.is_none_or(|kv| Some(kv) == binding.kv)
        };
        match action {
            Degradation::Cpu if binding.gpu.is_none() => {
                next.retain_candidates(|c| Some(c.id.as_str()) == primary.explanation.selected());
                next.requirements.gpu_layers = Some(0);
            }
            Degradation::Cpu
                if self.requirements.gpu_layers.is_none()
                    && self.runtime.inner.settings.system.gpu_layers.is_none()
                    && binding.gpu != Some(0)
                    && binding.draft.is_none() =>
            {
                // A GPU-specific score cannot be used for a CPU retry.
                next.retain_candidates(|c| ordinary(c) && c.gpu_layers == Some(0));
                next.requirements.gpu_layers = Some(0);
                next.requirements.kv_type = binding.kv;
            }
            Degradation::DisableSpeculation
                if binding.draft.is_some() && next.requirements.speculation.is_none() =>
            {
                next.retain_candidates(|c| {
                    ordinary(c) && c.gpu_layers.is_none_or(|gpu| Some(gpu) == binding.gpu)
                });
                next.requirements.speculation = Some(Speculation::Off);
                next.requirements.gpu_layers = binding.gpu;
                next.requirements.kv_type = binding.kv;
            }
            Degradation::SmallerModel if !self.pinned => {
                next.retain_candidates(|c| c.approved.as_ref() != Some(&binding.model));
            }
            _ => return Ok(None),
        }
        next.requirements.context = Some(binding.context);
        if action == Degradation::SmallerModel {
            let preview = next.explain()?;
            next.retain_candidates(|candidate| {
                preview.candidates.iter().any(|a| {
                    a.id == candidate.id
                        && a.reasons.is_empty()
                        && a.admission
                            .as_ref()
                            .is_some_and(|p| p.snapshot.memory.total_mb < binding.charge)
                })
            });
        }
        if next.observe()?.selected.is_none() {
            return Ok(None);
        }
        let plan = next.plan()?;
        if plan.selected.binding.matches(binding) {
            return Ok(None);
        }
        Ok(Some(plan))
    }
}

#[cfg(all(test, feature = "backend-llamacpp"))]
mod tests {
    use super::*;
    use crate::{
        api::runtime::planning::{Engine, Loaded, ModelSourceKind},
        engine::ExecError,
        test_support::{Script, local_gguf::hybrid_header},
    };

    fn scripted_model(rt: &Runtime, plan: &LoadPlan, script: Script) -> Model {
        let binding = plan.binding().clone();
        let mut loaded = Loaded::new(
            Engine::scripted(script.context(binding.context as usize)),
            None,
            ModelSourceKind::LocalFile,
            None,
            binding.charge,
        );
        loaded.binding = Some(binding);
        rt.register(loaded)
    }

    #[test]
    fn cpu_retry_of_a_fixed_gpu_variant_needs_its_own_approved_entry() {
        use crate::planning::{Candidate, KvType, Task};
        let dir = tempfile::tempdir().unwrap();
        let path = hybrid_header(dir.path());
        let rt = Runtime::builder()
            .resident_memory_budget_mb(4096)
            .build()
            .unwrap();
        let variant = |id, layers, kv, score| {
            Candidate::local(id, &path)
                .gpu_layers(layers)
                .kv_type(kv)
                .quality(Task::Assistant, score)
        };
        let request = |score| {
            rt.auto().task(Task::Assistant).min_quality(85).candidates([
                variant("gpu", 12, KvType::Q8, 99),
                variant("cpu-other", 0, KvType::F16, 95),
                variant("cpu", 0, KvType::Q8, score),
            ])
        };
        use crate::hardware::{GpuBackend, HardwareProfile};
        let cpu = request(89)
            .evaluate_on(None, &GpuBackend::Cpu)
            .unwrap()
            .explanation;
        assert_eq!(cpu.selected(), Some("cpu-other"));
        let gpu = cpu.candidates.iter().find(|v| v.id == "gpu").unwrap();
        assert_eq!(gpu.reasons, [crate::planning::Reason::GpuLayers]);
        assert!(gpu.admission.is_none());
        let forced = request(89)
            .gpu_layers(12)
            .evaluate_on(None, &GpuBackend::Cpu)
            .unwrap();
        assert!(forced.selected.is_none());
        if HardwareProfile::cached().gpu_backend == GpuBackend::Cpu {
            assert_eq!(request(89).explain().unwrap().selected(), Some("cpu-other"));
            return;
        }
        let retry = |request: Request| {
            let primary = request.plan().unwrap();
            assert_eq!(primary.explanation().selected(), Some("gpu"));
            request.alternative(Degradation::Cpu, &primary).unwrap()
        };
        assert_eq!(
            retry(request(89)).unwrap().explanation().selected(),
            Some("cpu")
        );
        assert!(retry(request(84)).is_none());
        assert!(retry(request(89).gpu_layers(12)).is_none());
    }

    #[test]
    fn planned_handle_keeps_allocation_errors_on_preload_and_lazy_restore() {
        let dir = tempfile::tempdir().unwrap();
        let path = hybrid_header(dir.path());
        let rt = Runtime::builder()
            .max_active_sessions(1)
            .resident_memory_budget_mb(8192)
            .build()
            .unwrap();
        let plan = rt.load_with(&path).context(2048).plan().unwrap();
        let script = Script::new();
        let model = scripted_model(&rt, &plan, script.clone());
        rt.evict(&model).unwrap();
        let script = script.failing_load(|| ExecError::OutOfMemory("buffer".into()));
        let preload = rt.preload(&model);
        let turn = model.generate("Hello").max_tokens(1).run();
        assert_eq!(script.count("reload_model"), 2);
        assert_eq!(script.count("start_session"), 0);
        assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(0));
        assert!(
            matches!(preload, Err(Error::BackendCapacity)),
            "{preload:?}"
        );
        assert!(matches!(turn, Err(Error::BackendCapacity)), "{turn:?}");
    }

    #[test]
    fn backend_cancelled_reload_is_terminal() {
        let dir = tempfile::tempdir().unwrap();
        let path = hybrid_header(dir.path());
        let rt = Runtime::builder()
            .max_active_sessions(1)
            .resident_memory_budget_mb(8192)
            .build()
            .unwrap();
        let request = rt.load_with(&path).context_window(4096, 1536, 512);
        let script = Script::new();
        let model = scripted_model(&rt, &request.plan().unwrap(), script.clone());
        rt.evict(&model).unwrap();
        let script = script.failing_load(|| ExecError::Cancelled);
        let report =
            request.load_with_policy(&DegradationPolicy::new([Degradation::ReduceContext]));
        assert_eq!(script.count("reload_model"), 1);
        assert_eq!(report.attempts.len(), 1);
        assert_eq!(report.attempts[0].status, LoadStatus::Cancelled);
        assert_eq!(report.failure_code, Some("load_cancelled"));
        assert_eq!(
            report.result.as_ref().unwrap_err().failure_kind(),
            crate::FailureKind::LoadCancelled
        );
        assert!(matches!(report.result, Err(Error::LoadCancelled)));
        assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(0));
    }

    #[test]
    fn planned_restore_retries_only_typed_capacity_failure() {
        for (allocation, cancel) in [(false, false), (true, false), (true, true)] {
            let dir = tempfile::tempdir().unwrap();
            let path = hybrid_header(dir.path());
            let rt = Runtime::builder()
                .max_active_sessions(1)
                .resident_memory_budget_mb(8192)
                .build()
                .unwrap();
            let request = rt.load_with(&path).context_window(4096, 1536, 512);
            let script = Script::new();
            let original = scripted_model(&rt, &request.plan().unwrap(), script.clone());
            rt.evict(&original).unwrap();
            let small = rt.load_with(&path).context(2048).plan().unwrap();
            let fallback = scripted_model(&rt, &small, Script::new());
            let flag = Arc::new(AtomicBool::new(false));
            let policy =
                DegradationPolicy::new([Degradation::ReduceContext]).cancel_when(flag.clone());
            let script = script.failing_load(move || {
                if cancel {
                    flag.store(true, Ordering::Release);
                }
                if allocation {
                    ExecError::OutOfMemory("buffer".into())
                } else {
                    ExecError::InvalidModelFile("out of memory".into())
                }
            });
            let report = request.load_with_policy(&policy);
            assert_eq!(script.count("reload_model"), 1);
            assert_eq!(rt.residency().resident(), vec![fallback.id()]);
            assert_eq!(
                rt.admission_ledger().unwrap().total_mb,
                Some(small.binding().charge)
            );
            if cancel {
                assert!(matches!(report.result, Err(Error::LoadCancelled)));
                assert_eq!(report.attempts.len(), 1);
                assert_eq!(report.attempts[0].status, LoadStatus::Cancelled);
            } else if allocation {
                assert_eq!(report.failure_code, None);
                assert_eq!(report.attempts[0].status, LoadStatus::AllocationFailed);
                assert_eq!(report.attempts.len(), 2);
                assert_eq!(report.attempts[1].action, Some(Degradation::ReduceContext));
                assert_eq!(report.attempts[1].status, LoadStatus::Loaded);
                assert_eq!(report.result.unwrap().id(), fallback.id());
            } else {
                assert!(
                    matches!(&report.result, Err(Error::Load(message)) if message == "invalid model file: out of memory"),
                    "{:?}",
                    report.result
                );
                assert_eq!(report.attempts.len(), 1);
                assert_eq!(report.failure_code, Some("load_failed"));
                assert_eq!(report.attempts[0].status, LoadStatus::Failed);
            }
        }
    }
}
