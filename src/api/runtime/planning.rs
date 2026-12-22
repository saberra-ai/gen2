mod background;
pub use background::ModelPrewarm;
mod calibration;
mod descriptor;
pub use descriptor::ModelDescriptor;
mod eviction;
mod index;
pub use index::CatalogIndex;
#[cfg(feature = "backend-llamacpp")]
mod quality;
mod recovery;
use super::{
    Engine, Error, Loaded, Model, ModelId, ModelSourceKind, Result, Runtime, RuntimeBuilder,
    RuntimeInner, Settings,
};
use crate::model::RequestCapabilities as Caps;
use crate::planning::{
    AdmissionRefusal, Alternative, Backend, CalibrationEvidence, ContextScore, Costs, Decision,
    DetailedExplanation, Explanation, KvType, LoadSnapshot, PairMode, Power, Reason,
    ReplyQualification, Requirements, Speculation, Task, TaskQuality,
};
use crate::residency_policy::ModelMemoryPlan;
pub use calibration::{CalibrationScope, CalibrationTrial, TrialOutcome, TrialSkip};
pub use eviction::IdleRelease;
pub use recovery::{Degradation, DegradationPolicy, LoadAttempt, LoadReport, LoadStatus};
use std::{
    collections::BTreeMap,
    fmt,
    path::{Path, PathBuf},
    sync::{Arc, OnceLock, Weak},
    time::{Duration, SystemTime},
};

#[derive(Default)]
struct Releases {
    models: Vec<IdleRelease>,
    snapshots: Option<crate::planning::SnapshotRelease>,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Artifact {
    pub(crate) path: PathBuf,
    size: u64,
    modified: SystemTime,
    #[cfg(unix)]
    version: (u64, u64, i64, i64),
}

impl Artifact {
    pub(crate) fn read(path: &Path) -> Option<Self> {
        let path = path.canonicalize().ok()?;
        let m = path.metadata().ok()?;
        if !m.is_file() {
            return None;
        }
        Some(Self {
            path,
            size: m.len(),
            modified: m.modified().ok()?,
            #[cfg(unix)]
            version: {
                use std::os::unix::fs::MetadataExt;
                (m.dev(), m.ino(), m.ctime(), m.ctime_nsec())
            },
        })
    }

    fn verify(&self, sha256: [u8; 32]) -> Result<()> {
        let digest = crate::planning::artifact_digest(&self.path)
            .map_err(|_| Error::Load("cannot read approved artifact".into()))?;
        if digest != sha256 || !self.current() {
            return Err(Error::InvalidRequest(
                "approved artifact changed or SHA-256 does not match".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn current(&self) -> bool {
        Self::read(&self.path).as_ref() == Some(self)
    }
}

#[derive(Clone)]
struct DraftArtifact {
    file: Option<Artifact>,
    width: usize,
    digest: Option<[u8; 32]>,
}

#[derive(Clone, Copy, Default)]
struct Estimates {
    cold: Option<Costs>,
    resident: Option<Costs>,
}

#[derive(Clone)]
enum TaskEstimates {
    All(Estimates),
    ByContext(BTreeMap<u32, Estimates>),
}

/// A host-approved local variant. IDs appear in reports and must be safe to log.
#[derive(Clone)]
pub struct Candidate {
    id: String,
    path: PathBuf,
    shared_path: bool,
    approved: Option<Artifact>,
    indexed: Option<index::Verification>,
    header: Arc<OnceLock<crate::api::fit::ModelInfo>>,
    digest: Option<[u8; 32]>,
    draft: Option<DraftArtifact>,
    gpu_layers: Option<u32>,
    kv_type: Option<KvType>,
    scores: BTreeMap<Task, TaskQuality>,
    estimates: Estimates,
    by_task: BTreeMap<Task, TaskEstimates>,
}

impl Candidate {
    pub fn local(id: impl Into<String>, path: impl AsRef<Path>) -> Self {
        Self {
            id: id.into(),
            path: path.as_ref().to_owned(),
            shared_path: false,
            approved: Artifact::read(path.as_ref()),
            indexed: None,
            header: Arc::default(),
            digest: None,
            draft: None,
            gpu_layers: None,
            kv_type: None,
            scores: BTreeMap::new(),
            estimates: Estimates::default(),
            by_task: BTreeMap::new(),
        }
    }

    /// Verify the approved file once at catalog registration. Keep it in a
    /// trusted, immutable directory. Planning and loading recheck its metadata.
    pub fn verified_local(
        id: impl Into<String>,
        path: impl AsRef<Path>,
        sha256: [u8; 32],
    ) -> Result<Self> {
        let mut candidate = Self::local(id, path);
        let artifact = candidate
            .approved
            .as_ref()
            .ok_or_else(|| Error::InvalidRequest("approved artifact is unavailable".into()))?;
        artifact.verify(sha256)?;
        candidate.digest = Some(sha256);
        Ok(candidate)
    }

    /// Register an already cached text model. Acquire missing weights explicitly.
    pub fn verified_hub(
        id: impl Into<String>,
        reference: &crate::hf::HfModel,
        sha256: [u8; 32],
    ) -> Result<Self> {
        let cached = reference
            .cached()
            .ok_or_else(|| Error::InvalidRequest("approved model is not cached".into()))?;
        if cached.mmproj.is_some() {
            return Err(Error::InvalidRequest(
                "projectors need a separate explicit load".into(),
            ));
        }
        Self::verified_local(id, cached.model, sha256)
    }

    /// Bind this variant to an exact number of GPU layers. Zero selects CPU.
    /// A conflicting load request excludes the variant instead of relabeling it.
    pub fn gpu_layers(mut self, layers: u32) -> Self {
        self.gpu_layers = Some(layers);
        self
    }

    /// Bind the variant's quality and cost evidence to one target KV format.
    pub fn kv_type(mut self, kind: KvType) -> Self {
        self.kv_type = Some(kind);
        self
    }

    /// Host score from 0 to 100 for this task across all supported windows.
    /// Replaces the previous score or table for this task.
    pub fn quality(mut self, task: Task, score: u8) -> Self {
        self.scores.insert(task, TaskQuality::All(score));
        self
    }

    /// Approve exact context windows for a task, replacing its previous scores.
    /// Supply 1–16 pairs of (configured window in tokens, host score from 0 to 100).
    /// With no fixed size the planner ranks approved windows at or above the requested minimum.
    /// An unlisted window is ineligible for this task even without a score floor.
    pub fn quality_by_context(
        mut self,
        task: Task,
        scores: impl IntoIterator<Item = (u32, u8)>,
    ) -> Result<Self> {
        let mut windows = BTreeMap::new();
        for (context, score) in scores {
            if windows.len() == 16 {
                return Err(Error::InvalidRequest(
                    "expected at most 16 context scores per task".into(),
                ));
            }
            if context == 0
                || score > 100
                || windows.insert(context, ContextScore::Host(score)).is_some()
            {
                return Err(Error::InvalidRequest(
                    "expected distinct positive context windows and scores from 0 to 100".into(),
                ));
            }
        }
        if windows.is_empty() {
            return Err(Error::InvalidRequest(
                "expected at least one context score".into(),
            ));
        }
        self.scores.insert(task, TaskQuality::ByContext(windows));
        Ok(self)
    }

    /// Approve a specific target and draft pair. Register a separate ordinary
    /// candidate to make both configurations available for scoring.
    pub fn dflash2(mut self, path: impl AsRef<Path>, width: usize) -> Self {
        self.draft = Some(DraftArtifact {
            file: Artifact::read(path.as_ref()),
            width,
            digest: None,
        });
        self
    }

    /// Bind a digest-verified draft to a target registered with `verified_local`
    /// or `verified_hub`. Both files must stay in trusted immutable storage.
    /// Artifact identity alone does not establish pair quality or compatibility.
    pub fn verified_dflash2(
        mut self,
        path: impl AsRef<Path>,
        width: usize,
        sha256: [u8; 32],
    ) -> Result<Self> {
        if self.digest.is_none() {
            return Err(Error::InvalidRequest(
                "verify the target before pairing a verified draft".into(),
            ));
        }
        let draft = Artifact::read(path.as_ref())
            .ok_or_else(|| Error::InvalidRequest("approved draft is unavailable".into()))?;
        draft.verify(sha256)?;
        self.draft = Some(DraftArtifact {
            file: Some(draft),
            width,
            digest: Some(sha256),
        });
        Ok(self)
    }

    /// Replace both static estimates for one task. None leaves that state unknown.
    /// Workload tasks only use their own estimates. Built-in tasks without an
    /// override use the general estimates.
    pub fn task_costs(mut self, task: Task, cold: Option<Costs>, resident: Option<Costs>) -> Self {
        self.by_task
            .insert(task, TaskEstimates::All(Estimates { cold, resident }));
        self
    }

    /// Replace this task's estimates with 1–16 distinct positive context windows.
    /// Each (tokens, cold, resident) row needs at least one estimate.
    /// Missing windows and states stay unknown even when general estimates exist.
    pub fn task_costs_by_context(
        mut self,
        task: Task,
        costs: impl IntoIterator<Item = (u32, Option<Costs>, Option<Costs>)>,
    ) -> Result<Self> {
        let mut windows = BTreeMap::new();
        for (context, cold, resident) in costs {
            if windows.len() == 16 || (cold.is_none() && resident.is_none()) {
                return Err(Error::InvalidRequest(
                    "expected at most 16 windows with cold or resident costs".into(),
                ));
            }
            let estimates = Estimates { cold, resident };
            if context == 0 || windows.insert(context, estimates).is_some() {
                return Err(Error::InvalidRequest(
                    "expected distinct positive context windows for costs".into(),
                ));
            }
        }
        if windows.is_empty() {
            return Err(Error::InvalidRequest(
                "expected at least one context cost estimate".into(),
            ));
        }
        self.by_task.insert(task, TaskEstimates::ByContext(windows));
        Ok(self)
    }

    fn estimates_for(&self, task: Option<Task>, context: Option<u32>) -> Estimates {
        match task.and_then(|t| self.by_task.get(&t)) {
            Some(TaskEstimates::All(estimates)) => *estimates,
            Some(TaskEstimates::ByContext(windows)) => context
                .and_then(|size| windows.get(&size))
                .copied()
                .unwrap_or_default(),
            None if matches!(task, Some(Task::Workload(_))) => Estimates::default(),
            None => self.estimates,
        }
    }

    /// Set the same general estimate for a new load and a resident hit.
    /// A later state-specific setter replaces only that state's estimate.
    pub fn costs(self, costs: Costs) -> Self {
        self.cold_costs(costs).resident_costs(costs)
    }

    /// Apply this estimate only when loading the weights is necessary.
    /// Include the load in first-visible time and any energy estimate.
    pub fn cold_costs(mut self, costs: Costs) -> Self {
        self.estimates.cold = Some(costs);
        self
    }

    /// Apply this estimate only to a matching resident handle.
    pub fn resident_costs(mut self, costs: Costs) -> Self {
        self.estimates.resident = Some(costs);
        self
    }
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct Binding {
    model: Artifact,
    projector: Option<Artifact>,
    draft: Option<Artifact>,
    draft_width: Option<usize>,
    speculation: Speculation,
    required: Caps,
    context: u32,
    gpu: Option<u32>,
    kv: Option<KvType>,
    charge: u64,
}

impl Binding {
    pub(super) fn cpu_only(&self) -> bool {
        self.gpu == Some(0)
    }

    pub(super) fn can_reuse_text_context(&self) -> bool {
        self.projector.is_none() && self.speculation == Speculation::Off
    }

    pub(super) fn check_artifacts(&self) -> Result<()> {
        if !self.model.current()
            || self.projector.as_ref().is_some_and(|p| !p.current())
            || self.draft.as_ref().is_some_and(|d| !d.current())
        {
            return Err(Error::InvalidRequest(
                "selected artifact changed, refresh the local catalog".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn matches(&self, other: &Self) -> bool {
        self.model == other.model
            && self.projector == other.projector
            && self.draft == other.draft
            && self.draft_width == other.draft_width
            && self.speculation == other.speculation
            && self.context == other.context
            && self.gpu == other.gpu
            && self.kv == other.kv
            && self.charge == other.charge
    }

    pub(super) fn verify_capabilities(&self, engine: &Engine) -> Result<()> {
        if self.required.is_empty() && self.projector.is_none() {
            return Ok(());
        }
        let (resp, rx) = std::sync::mpsc::channel();
        engine
            .controller()
            .send(crate::controller::ControllerCmd::GetRequestCapabilities { resp })
            .map_err(|_| Error::ControllerGone)?;
        let available = rx
            .recv()
            .map_err(|_| Error::ControllerGone)?
            .ok_or(Error::ModelNotLoaded)?;
        if self.projector.is_some() && !available.intersects(Caps::IMAGES | Caps::AUDIO) {
            return Err(Error::Load(
                "projector did not enable image or audio input".into(),
            ));
        }
        let missing = self.required - available;
        if !missing.is_empty() {
            return Err(crate::model::CapabilityError::Missing(missing).into());
        }
        Ok(())
    }

    pub(super) fn verify(&self, engine: &Engine, memory: Option<&ModelMemoryPlan>) -> Result<()> {
        self.check_artifacts()?;
        self.verify_capabilities(engine)?;
        let (resp, rx) = std::sync::mpsc::channel();
        engine
            .controller()
            .send(crate::controller::ControllerCmd::GetActiveBackendName { resp })
            .map_err(|_| Error::ControllerGone)?;
        let name = rx.recv().map_err(|_| Error::ControllerGone)?;
        let snapshot = engine
            .controller()
            .get_controller_runtime_snapshot()
            .map_err(|_| Error::ControllerGone)?;
        if name != "llamacpp"
            || memory.is_none_or(|m| m.context_tokens != self.context || m.total_mb != self.charge)
            || snapshot
                .loaded_model_context
                .is_none_or(|n| n != self.context)
            || self
                .gpu
                .is_some_and(|n| snapshot.loaded_model_offload.is_none_or(|o| o.layers != n))
        {
            return Err(Error::Load(
                "loaded backend, memory, context or GPU offload deviated from the plan".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone)]
struct Selection {
    direct_source: Option<ModelSourceKind>,
    indexed: Option<index::Verification>,
    context_reduced: bool,
    #[cfg(feature = "backend-llamacpp")]
    verified_target: Option<[u8; 32]>,
    binding: Binding,
    settings: Settings,
}

// Scope observations to one evaluation. Distinct symlink names can be
// retargeted independently, even when their approved headers are shared.
#[derive(Default)]
struct ObservedFiles<'a>(BTreeMap<&'a std::ffi::OsStr, Option<Artifact>>);

impl<'a> ObservedFiles<'a> {
    fn read(&mut self, candidate: &'a Candidate) -> std::result::Result<Artifact, Reason> {
        let path = &candidate.path;
        if !candidate.shared_path {
            return Artifact::read(path).ok_or(Reason::MissingArtifact);
        }
        self.0
            .entry(path.as_os_str())
            .or_insert_with(|| Artifact::read(path))
            .clone()
            .ok_or(Reason::MissingArtifact)
    }
}

struct Observation {
    explanation: Explanation,
    selected: Option<Selection>,
    challengers: BTreeMap<String, Selection>,
}

/// A runtime-bound, non-reserving plan. Only the explanation is serializable.
pub struct LoadPlan {
    origin: Weak<RuntimeInner>,
    explanation: Explanation,
    completion_target: Option<Duration>,
    calibration_evidence: Option<Box<CalibrationEvidence>>,
    reply_qualification: Option<Box<ReplyQualification>>,
    selected: Selection,
    action: Option<Degradation>,
    policy: DegradationPolicy,
}

impl LoadPlan {
    pub(super) fn context_reduced(&self) -> bool {
        self.selected.context_reduced
    }

    pub(super) fn binding(&self) -> &Binding {
        &self.selected.binding
    }

    pub(super) fn check_cancelled(&self) -> Result<()> {
        self.policy.check_cancelled()
    }

    pub fn explanation(&self) -> &Explanation {
        &self.explanation
    }
    /// Inspect the same targets and cost estimates frozen by the request.
    pub fn explain_detailed(&self) -> DetailedExplanation {
        let mut detail = DetailedExplanation::new(
            self.explanation.clone(),
            self.calibration_evidence.clone(),
            self.completion_target,
        );
        detail.reply_qualification = self.reply_qualification.clone();
        detail
    }

    pub fn calibration_evidence(&self) -> Option<&CalibrationEvidence> {
        self.calibration_evidence.as_deref()
    }

    pub fn load(&self) -> Result<Model> {
        Runtime {
            inner: self
                .origin
                .upgrade()
                .ok_or_else(|| Error::InvalidRequest("original runtime closed".into()))?,
        }
        .load_plan(self)
    }
}

impl fmt::Debug for LoadPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.explanation.fmt(f)
    }
}

#[derive(Clone)]
struct DirectLoad {
    source: ModelSourceKind,
    projector: Option<Artifact>,
}

pub struct Request {
    direct: Option<DirectLoad>,
    runtime: Runtime,
    candidates: Arc<Vec<Candidate>>,
    pinned: bool,
    requirements: Requirements,
    completion_target: Option<Duration>,
    frozen: OnceLock<Observation>,
    calibration: Option<crate::planning::Pair>,
}

fn collect_catalog(candidates: impl IntoIterator<Item = Candidate>) -> Arc<Vec<Candidate>> {
    let mut headers = BTreeMap::new();
    let mut entries: Vec<_> = candidates
        .into_iter()
        .take(257)
        .map(|mut candidate| {
            if candidate.indexed.is_none()
                && let Some(file) = &candidate.approved
            {
                let header = headers
                    .entry(file.clone())
                    .or_insert_with(|| candidate.header.clone());
                candidate.header = header.clone();
            }
            candidate
        })
        .collect();
    entries.sort_unstable_by(|a, b| a.path.as_os_str().cmp(b.path.as_os_str()));
    for group in entries.chunk_by_mut(|a, b| a.path.as_os_str() == b.path.as_os_str()) {
        let shared = group.len() > 1;
        for candidate in group {
            candidate.shared_path = shared
                || candidate
                    .scores
                    .values()
                    .any(|s| matches!(s, TaskQuality::ByContext(w) if w.len() > 1));
        }
    }
    entries.sort_unstable_by(|a, b| a.id.cmp(&b.id));
    Arc::new(entries)
}

pub(super) fn validate_catalog(catalog: &[Candidate]) -> Result<()> {
    if catalog.len() > 256
        || catalog.windows(2).any(|p| p[0].id == p[1].id)
        || catalog.iter().any(|c| {
            c.id.is_empty()
                || c.id.len() > 96
                || !c
                    .id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
                || c.scores
                    .values()
                    .any(|s| matches!(s, TaskQuality::All(101..)))
        })
    {
        return Err(Error::InvalidRequest(
            "expected up to 256 distinct local IDs and quality scores from 0 to 100".into(),
        ));
    }
    Ok(())
}

impl RuntimeBuilder {
    /// Register up to 256 variants. Build rejects duplicate or unsafe IDs
    /// and quality scores outside 0..=100 before allocating runtime resources.
    pub fn catalog(mut self, candidates: impl IntoIterator<Item = Candidate>) -> Self {
        self.catalog = collect_catalog(candidates);
        self
    }
}

impl Runtime {
    pub fn auto(&self) -> Request {
        Request {
            runtime: self.clone(),
            candidates: self.inner.catalog.clone(),
            pinned: false,
            direct: None,
            requirements: Requirements::default(),
            completion_target: None,
            frozen: OnceLock::new(),
            calibration: None,
        }
    }

    /// Pin a local text model. Acquisition is always a separate operation.
    pub fn load_with(&self, path: impl AsRef<Path>) -> Request {
        Request {
            candidates: Arc::new(vec![Candidate::local("pinned", path)]),
            pinned: true,
            ..self.auto()
        }
    }

    pub(crate) fn load_default(
        &self,
        path: &Path,
        projector: Option<&Path>,
        source: ModelSourceKind,
    ) -> Result<Model> {
        self.direct_request(path, projector, source)?
            .load_automatic()
    }

    /// Plan one local multimodal model and charge its paired projector at admission.
    pub fn plan_with_projector(
        &self,
        path: impl AsRef<Path>,
        projector: impl AsRef<Path>,
    ) -> Result<Request> {
        self.direct_request(
            path.as_ref(),
            Some(projector.as_ref()),
            ModelSourceKind::LocalFile,
        )
    }

    pub(super) fn direct_request(
        &self,
        path: &Path,
        projector: Option<&Path>,
        source: ModelSourceKind,
    ) -> Result<Request> {
        let mut request = self.load_with(path);
        request.direct = Some(DirectLoad {
            source,
            projector: projector
                .map(|p| {
                    Artifact::read(p)
                        .ok_or_else(|| Error::Load("cannot read projector file".into()))
                })
                .transpose()?,
        });
        Ok(request)
    }

    fn matching(&self, key: &Binding) -> Result<Option<(ModelId, Arc<Loaded>)>> {
        let models = self
            .inner
            .models
            .lock()
            .map_err(|_| Error::Load("model registry poisoned".into()))?;
        Ok(models
            .iter()
            .find(|(_, m)| m.binding.as_ref().is_some_and(|b| b.matches(key)))
            .map(|(&id, m)| (id, m.clone())))
    }

    fn next_load_id(&self) -> crate::planning::LoadId {
        crate::planning::LoadId(
            self.inner
                .next_load
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        )
    }

    pub fn load_plan(&self, plan: &LoadPlan) -> Result<Model> {
        let mut commits = Vec::new();
        let mut released = Releases::default();
        let recording = self.inner.history.as_ref().map(|_| &mut commits);
        let mut model = self.commit_plan(plan, 1, recording, &mut released)?;
        if self.inner.history.is_some() {
            model.handle_load_trace = Some(Arc::new(crate::planning::LoadTrace {
                id: self.next_load_id(),
                attempts: vec![LoadAttempt {
                    attempt: 1,
                    action: plan.action,
                    released: released.models,
                    snapshot_release: released.snapshots,
                    explanation: plan.explanation.clone(),
                    status: LoadStatus::Loaded,
                }],
                commits,
            }));
        }
        Ok(model)
    }

    fn commit_plan(
        &self,
        plan: &LoadPlan,
        attempt: u8,
        commits: Option<&mut Vec<crate::planning::LoadCommit>>,
        released: &mut Releases,
    ) -> Result<Model> {
        let recording = commits.map(|sink| (sink, std::time::Instant::now()));
        let mut admission = None;
        let native = recording
            .as_ref()
            .filter(|_| cfg!(feature = "backend-llamacpp"))
            .map(|_| crate::planning::NativeRecorder::default());
        let _scope = native.as_ref().map(crate::planning::NativeRecorder::enter);
        let result = self
            .admit_plan(plan, &mut admission, released)
            .map(|mut model| {
                if let Some(preview) = &admission {
                    model.record_plan(
                        plan.selected.direct_source.clone(),
                        plan.explanation.clone(),
                        preview.clone(),
                    );
                }
                model
            });
        if let (Some((commits, start)), Some(admission)) = (recording, admission) {
            commits.push(crate::planning::LoadCommit {
                attempt,
                elapsed_us: start.elapsed().as_micros().try_into().unwrap_or(u64::MAX),
                native: native
                    .as_ref()
                    .map(crate::planning::NativeRecorder::snapshot)
                    .unwrap_or_default(),
                calibration_evidence: plan.calibration_evidence.clone(),
                reply_qualification: plan.reply_qualification.clone(),
                completion: plan.explanation.completion_ranking(plan.completion_target),
                admission,
            });
        }
        result
    }

    fn admit_plan(
        &self,
        plan: &LoadPlan,
        admission: &mut Option<crate::planning::LoadPreview>,
        released: &mut Releases,
    ) -> Result<Model> {
        if !Weak::ptr_eq(&Arc::downgrade(&self.inner), &plan.origin) {
            return Err(Error::InvalidRequest(
                "plan belongs to another runtime".into(),
            ));
        }
        if let Some(indexed) = &plan.selected.indexed {
            plan.policy.check()?;
            plan.selected.binding.check_artifacts()?;
            indexed.check(&plan.selected.binding.model)?;
        }
        let key = &plan.selected.binding;
        let mut guard = self.start_load(super::LoadKey::Planned(Box::new(key.clone())), || {
            plan.policy.check()
        })?;
        plan.policy.check()?;
        key.check_artifacts()?;
        let existing = self.matching(key)?;
        let governor = self.inner.governor();
        let ledger = self.admission_ledger()?;
        let cap = plan
            .explanation
            .requirements
            .memory_budget_mb
            .unwrap_or(u64::MAX);
        let mut memory = crate::residency_policy::plan_gguf_inner(
            &key.model.path,
            key.projector.as_ref().map(|p| p.path.as_path()),
            &plan.selected.settings,
            self.inner.config.max_active_chats,
            ledger.available_mb(&governor),
            true,
        )
        .map_err(Error::Load)?
        .ok_or_else(|| Error::InvalidRequest("invalidated model plan".into()))?;
        memory.context_reduced = plan.context_reduced();
        if memory.total_mb != key.charge || memory.context_tokens != key.context {
            return Err(Error::InvalidRequest(
                "model footprint changed, plan again".into(),
            ));
        }
        let mut snapshot = LoadSnapshot::capture(memory, &ledger, &governor);
        snapshot.quota_mb = snapshot.quota_mb.min(cap);
        snapshot.already_resident = existing.as_ref().is_some_and(|(_, m)| m.is_resident());
        let checked = admission.insert(snapshot.into());
        if checked.decision != Decision::Eligible
            && plan.action.is_some_and(Degradation::reclaims_memory)
        {
            self.reclaim_memory(
                &mut guard,
                plan,
                existing.as_ref().map(|(id, _)| *id),
                checked,
                released,
            )?;
            key.check_artifacts()?;
        }
        if checked.decision != Decision::Eligible {
            return Err(Error::ResourceLimit {
                requested_mb: key.charge,
            });
        }
        plan.policy.check()?;
        if let Some((id, loaded)) = existing {
            self.restore_locked(
                guard,
                id,
                &loaded,
                super::RestoreReason::OnDemand,
                Some(plan),
                false,
            )?;
            #[cfg(feature = "backend-llamacpp")]
            plan.bind_calibration(&loaded, self.inner.config.max_active_chats);
            loaded.touch();
            return Ok(Model::new(self.inner.clone(), id, loaded));
        }
        self.admit_local(
            guard,
            &key.model.path,
            key.projector.as_ref().map(|p| p.path.clone()),
            plan.selected
                .direct_source
                .clone()
                .unwrap_or(ModelSourceKind::LocalFile),
            plan.selected.settings.clone(),
            Some(plan),
        )
    }
}

impl Request {
    fn fresh_request(&self) -> Self {
        Self {
            runtime: self.runtime.clone(),
            candidates: self.candidates.clone(),
            pinned: self.pinned,
            direct: self.direct.clone(),
            requirements: self.requirements.clone(),
            completion_target: self.completion_target,
            frozen: OnceLock::new(),
            calibration: None,
        }
    }

    fn change(mut self, change: impl FnOnce(&mut Requirements)) -> Self {
        self.frozen.take();
        self.calibration = None;
        change(&mut self.requirements);
        self
    }

    pub fn candidates(mut self, candidates: impl IntoIterator<Item = Candidate>) -> Self {
        self.frozen.take();
        self.calibration = None;
        self.candidates = collect_catalog(candidates);
        self.pinned = false;
        self
    }

    pub fn require(self, required: Caps) -> Self {
        self.change(|r| r.required_capability_bits |= required.bits())
    }
    /// Infer a task from declared request mechanisms. An explicit task or workload
    /// takes precedence. No prompt text is inspected or retained.
    pub fn classify(self) -> Self {
        if self.requirements.task.is_some() {
            return self;
        }
        let caps = Caps::from_bits_retain(self.requirements.required_capability_bits);
        let task = if caps.intersects(Caps::NATIVE_TOOLS | Caps::REQUIRED_TOOL | Caps::NAMED_TOOL) {
            Task::Tools
        } else if caps.intersects(Caps::GRAMMAR | Caps::REQUEST_SCHEMA) {
            Task::Extraction
        } else {
            Task::Assistant
        };
        self.task(task)
    }

    pub fn task(self, task: Task) -> Self {
        self.change(|r| r.task = Some(task))
    }
    pub fn min_quality(self, floor: u8) -> Self {
        self.change(|r| r.min_quality = Some(floor))
    }
    pub fn power(self, power: Power) -> Self {
        self.change(|r| r.power = power)
    }
    pub fn backend(self, backend: Backend) -> Self {
        self.change(|r| r.backend = Some(backend))
    }
    pub fn context(self, n: u32) -> Self {
        self.change(|r| {
            r.context = Some(n);
            r.reservation = None;
        })
    }
    /// Permit a smaller window only with an explicit ReduceContext policy.
    /// Supply the full rendered prompt count for the selected tokenizer and
    /// the maximum generated token count. Use upper bounds across variants.
    pub fn context_window(self, preferred: u32, prompt_tokens: u32, output_tokens: u32) -> Self {
        self.change(|r| {
            r.context = Some(preferred);
            r.reservation = Some(crate::planning::ContextReservation {
                prompt_tokens,
                output_tokens,
            });
        })
    }

    pub fn context_at_least(self, n: u32) -> Self {
        self.change(|r| r.context_at_least = Some(n))
    }
    pub fn gpu_layers(self, n: u32) -> Self {
        self.change(|r| r.gpu_layers = Some(n))
    }
    pub fn kv_type(self, t: KvType) -> Self {
        self.change(|r| r.kv_type = Some(t))
    }
    pub fn quantization(self, q: impl Into<String>) -> Self {
        let label = q.into();
        self.change(|r| {
            r.quantization = Some(if crate::bundle::gguf::known_quantization(&label) {
                label
            } else {
                "unknown".into()
            })
        })
    }
    pub fn speculation(self, s: Speculation) -> Self {
        self.change(|r| r.speculation = Some(s))
    }
    pub fn memory_budget_mb(self, n: u64) -> Self {
        self.change(|r| r.memory_budget_mb = Some(n))
    }
    pub fn expected_output_tokens(self, n: u32) -> Self {
        self.change(|r| r.expected_output_tokens = Some(n))
    }
    pub fn first_visible_target(self, d: Duration) -> Self {
        self.change(|r| r.first_visible_target = Some(d))
    }
    /// Prefer an eligible model expected to finish by this soft target.
    /// Set a positive expected output length for a forecast. The first-visible
    /// target takes precedence. No request is cancelled by this setting.
    pub fn completion_target(mut self, d: Duration) -> Self {
        self.frozen.take();
        self.calibration = None;
        self.completion_target = Some(d);
        self
    }

    /// All planner requests operate offline.
    pub fn offline(self) -> Self {
        self
    }

    /// Attach held-out observations after configuring the request. The host
    /// attests that both fingerprints describe the current device, task and
    /// catalog variants. Changing the request invalidates this comparison.
    pub fn calibrate_pair(
        self,
        table: &crate::planning::Calibration,
        control: (&str, crate::planning::CalibrationKey),
        challenger: (&str, crate::planning::CalibrationKey),
    ) -> Self {
        self.attach_calibration(table, control, challenger, PairMode::Matched)
    }

    fn attach_calibration(
        mut self,
        table: &crate::planning::Calibration,
        control: (&str, crate::planning::CalibrationKey),
        challenger: (&str, crate::planning::CalibrationKey),
        mode: PairMode,
    ) -> Self {
        self.frozen.take();
        let known = |(id, key)| {
            let catalog_id = self
                .candidates
                .iter()
                .find(|c| c.id == id)
                .map_or("", |c| c.id.as_str());
            (catalog_id, key)
        };
        self.calibration = Some(crate::planning::Pair::new(
            table,
            known(control),
            known(challenger),
            self.requirements.first_visible_target,
            mode,
        ));
        self
    }

    pub fn explain(&self) -> Result<Explanation> {
        Ok(self.observe()?.explanation.clone())
    }

    fn evidence_for(&self, plan: &Explanation) -> Option<Box<CalibrationEvidence>> {
        self.calibration.as_ref()?.evidence_for(plan)
    }

    /// Inspect the cost windows behind an applicable calibration review.
    /// Reuses the frozen catalog observation shared with explain() and plan().
    pub fn explain_detailed(&self) -> Result<DetailedExplanation> {
        let plan = self.explain()?;
        let evidence = self.evidence_for(&plan);
        Ok(DetailedExplanation::new(
            plan,
            evidence,
            self.completion_target,
        ))
    }

    pub fn plan(&self) -> Result<LoadPlan> {
        let explanation = &self.observe()?.explanation;
        self.bind_plan(explanation.clone(), self.evidence_for(explanation), None)
    }

    pub(super) fn direct_preview(&self) -> Result<crate::planning::LoadPreview> {
        let explanation = &self.observe()?.explanation;
        explanation
            .candidates
            .first()
            .and_then(|candidate| candidate.admission.clone())
            .ok_or_else(|| {
                Error::Admission(Box::new(AdmissionRefusal::from_explanation(explanation)))
            })
    }

    fn bind_plan(
        &self,
        explanation: Explanation,
        calibration_evidence: Option<Box<CalibrationEvidence>>,
        reply_qualification: Option<Box<ReplyQualification>>,
    ) -> Result<LoadPlan> {
        let observation = self.observe()?;
        let selected = if explanation.selected() == observation.explanation.selected() {
            observation.selected.as_ref()
        } else {
            explanation
                .selected()
                .and_then(|id| observation.challengers.get(id))
        }
        .ok_or_else(|| {
            Error::Admission(Box::new(AdmissionRefusal::from_explanation(&explanation)))
        })?;
        Ok(LoadPlan {
            calibration_evidence,
            reply_qualification,
            completion_target: self.completion_target,
            origin: Arc::downgrade(&self.runtime.inner),
            explanation,
            selected: selected.clone(),
            action: None,
            policy: DegradationPolicy::default(),
        })
    }

    pub fn load(&self) -> Result<Model> {
        self.runtime.load_plan(&self.plan()?)
    }

    /// Each invocation takes a new snapshot. Use load() to commit a prior preview.
    pub fn generate(&self, input: impl Into<crate::Input>) -> Result<crate::Response> {
        let mut request = self.fresh_request();
        request.calibration = self
            .calibration
            .as_ref()
            .filter(|pair| pair.supports_generation())
            .cloned();
        request.load()?.generate(input).run()
    }

    fn observe(&self) -> Result<&Observation> {
        if let Some(o) = self.frozen.get() {
            return Ok(o);
        }
        let observation = self.evaluate_catalog(None)?;
        Ok(self.frozen.get_or_init(|| observation))
    }

    fn evaluate_catalog(
        &self,
        reclaim: Option<(Degradation, &Explanation)>,
    ) -> Result<Observation> {
        self.evaluate_on(
            reclaim,
            &crate::hardware::HardwareProfile::cached().gpu_backend,
        )
    }

    fn evaluate_on(
        &self,
        reclaim: Option<(Degradation, &Explanation)>,
        backend: &crate::hardware::GpuBackend,
    ) -> Result<Observation> {
        let catalog = self.candidates.as_slice();
        if !self.pinned && !Arc::ptr_eq(&self.candidates, &self.runtime.inner.catalog) {
            validate_catalog(catalog)?;
        }
        let req = &self.requirements;
        if matches!(req.task, Some(Task::Workload(id)) if id.is_nil()) {
            return Err(Error::InvalidRequest(
                "expected a non-nil workload UUID".into(),
            ));
        }
        if req
            .min_quality
            .is_some_and(|n| n > 100 || req.task.is_none())
        {
            return Err(Error::InvalidRequest(
                "quality floor requires a task and a score from 0 to 100".into(),
            ));
        }
        let invalid_window = req.context == Some(0)
            || req.context_at_least == Some(0)
            || matches!((req.context, req.context_at_least), (Some(exact), Some(min)) if exact < min)
            || req.reservation.is_some_and(|reserve| {
                reserve
                    .total()
                    .is_none_or(|n| req.context.is_none_or(|window| n > window))
            });
        if invalid_window && catalog.is_empty() {
            return Err(Error::InvalidRequest(
                "invalid context window or token reservation".into(),
            ));
        }
        let inner = &self.runtime.inner;
        let _lock = inner
            .admission
            .lock()
            .map_err(|_| Error::Load("admission lock poisoned".into()))?;
        let governor = inner.governor();
        let ledger = self.runtime.admission_ledger()?;
        let mut candidates = Vec::with_capacity(catalog.len());
        let mut selections = BTreeMap::new();
        let mut files = ObservedFiles::default();
        let gpu = req.gpu_layers.or(inner.settings.system.gpu_layers);
        let kv = req
            .kv_type
            .or(match inner.settings.system.kv_cache_type.as_deref() {
                Some("q8_0") => Some(KvType::Q8),
                Some("f16") => Some(KvType::F16),
                _ => None,
            });
        for candidate in catalog {
            let evidence = req.task.and_then(|task| candidate.scores.get(&task));
            let mut a = Alternative {
                id: candidate.id.clone(),
                verified_sha256: candidate
                    .digest
                    .filter(|_| {
                        !candidate
                            .indexed
                            .as_ref()
                            .is_some_and(index::Verification::pending)
                    })
                    .map(hex::encode),
                quality: None,
                costs: candidate.estimates_for(req.task, None).cold,
                validation: Duration::ZERO,
                quantization: None,
                gpu_layers: candidate.gpu_layers.or(gpu),
                kv_type: candidate.kv_type.or(kv),
                speculation: Speculation::Off,
                admission: None,
                resident: false,
                capabilities_pending: req.required_capability_bits != 0,
                draft_width: None,
                reasons: vec![],
                outranked_by: None,
                idle_releases: Vec::new(),
                snapshot_release: None,
            };
            if invalid_window {
                a.reasons.extend([Reason::InvalidSettings, Reason::Context]);
                candidates.push(a);
                continue;
            }
            if matches!(req.task, Some(Task::Workload(_))) {
                #[cfg(feature = "backend-llamacpp")]
                if candidate.draft.is_some() && evidence.is_some_and(TaskQuality::is_reviewed) {
                    a.reasons.push(Reason::UnqualifiedVariant);
                }
                if evidence.is_none() {
                    a.reasons.push(Reason::MissingEvidence);
                } else if candidate.digest.is_none()
                    || candidate
                        .draft
                        .as_ref()
                        .is_some_and(|draft| draft.digest.is_none())
                {
                    a.reasons.push(Reason::UnverifiedWorkload);
                }
                if !a.reasons.is_empty() {
                    candidates.push(a);
                    continue;
                }
            }
            if (gpu.is_some() && a.gpu_layers != gpu)
                || (a.gpu_layers.is_some_and(|layers| layers > 0)
                    && *backend == crate::hardware::GpuBackend::Cpu)
            {
                a.reasons.push(Reason::GpuLayers);
            }
            if kv.is_some() && a.kv_type != kv {
                a.reasons.push(Reason::KvType);
            }
            if !a.reasons.is_empty() {
                if let Some(TaskQuality::All(score)) = evidence {
                    a.quality = Some(*score);
                }
                candidates.push(a);
                continue;
            }
            let context = reclaim.and_then(|(_, prior)| {
                let old = prior.candidates.iter().find(|v| v.id == a.id)?;
                Some(old.admission.as_ref()?.snapshot.memory.context_tokens)
            });
            let mut inspect = |mut alt: Alternative, size| {
                let selection =
                    match self.prepare(candidate, &mut alt, &ledger, &governor, size, &mut files) {
                        Ok(selected) => Some(selected),
                        Err(reason) => {
                            alt.reasons.push(reason);
                            None
                        }
                    };
                alt.evaluate(
                    req,
                    evidence,
                    #[cfg(feature = "backend-llamacpp")]
                    || {
                        let variant = selection
                            .as_ref()?
                            .calibration_variant(inner.config.max_active_chats)?;
                        quality::profile(&self.runtime, variant).ok()
                    },
                );
                (alt, selection)
            };
            let mut best = None;
            if let Some(TaskQuality::ByContext(scores)) = evidence
                && req.context.is_none()
                && inner.settings.system.ctx_size.is_none()
                && reclaim.is_none()
                && req.context_at_least != Some(0)
            {
                best = scores
                    .range(req.context_at_least.unwrap_or(1)..)
                    .map(|(&size, _)| inspect(a.clone(), Some(size)))
                    .min_by(|(left, _), (right, _)| {
                        left.compare_windows(right, req, self.completion_target)
                    });
            }
            let (mut a, selection) = best.unwrap_or_else(|| inspect(a, context));
            if let Some(selection) = selection {
                if let Some((action, _)) = reclaim {
                    self.runtime
                        .project_reclaim(action, &mut a, &selection.binding)?;
                }
                selections.insert(a.id.clone(), selection);
            }
            candidates.push(a);
        }
        let mut explanation = Explanation {
            version: 1,
            pinned: self.pinned,
            host: self.runtime.host_state(),
            requirements: req.clone(),
            candidates,
            calibration: None,
        };
        if let Some(pair) = &self.calibration {
            pair.evaluate(&mut explanation, self.completion_target);
        }
        explanation.explain_ranking(self.completion_target);
        let selected = explanation.selected().and_then(|id| selections.remove(id));
        if reclaim.is_some()
            || self.calibration.is_some()
            || req.min_quality.is_none()
            || req.expected_output_tokens.unwrap_or_default() == 0
            || selected.is_none()
        {
            selections.clear();
        } else {
            for (candidate, entry) in explanation.candidates.iter().zip(catalog) {
                if !candidate.reasons.is_empty() || entry.digest.is_none() {
                    selections.remove(&candidate.id);
                }
            }
        }
        Ok(Observation {
            explanation,
            selected,
            challengers: selections,
        })
    }

    fn variant_settings(&self, a: &Alternative) -> Settings {
        let mut settings = self.runtime.inner.settings.clone();
        let system = &mut settings.system;
        system.gpu_layers = a.gpu_layers;
        if let Some(kv) = a.kv_type {
            system.kv_cache_type = Some(
                match kv {
                    KvType::F16 => "f16",
                    KvType::Q8 => "q8_0",
                }
                .into(),
            );
        }
        settings
    }

    fn prepare<'a>(
        &self,
        c: &'a Candidate,
        a: &mut Alternative,
        ledger: &super::AdmissionLedger,
        governor: &crate::memory::MemoryGovernor,
        frozen_context: Option<u32>,
        files: &mut ObservedFiles<'a>,
    ) -> std::result::Result<Selection, Reason> {
        let model = files.read(c)?;
        if Some(&model) != c.approved.as_ref() {
            return Err(Reason::StaleEvidence);
        }
        if !crate::backend::Engine::backend_is_compiled("llamacpp")
            || crate::backend::Engine::detect_backend_for_path(&model.path) != "llamacpp"
        {
            return Err(Reason::UnsupportedBackend);
        }
        let fresh = OnceLock::new();
        let cache = if cfg!(unix) || c.indexed.is_some() {
            &*c.header
        } else {
            &fresh
        };
        let info = if let Some(header) = cache.get() {
            header
        } else {
            let header = crate::api::fit::ModelInfo::read(&model.path)
                .map_err(|_| Reason::InvalidArtifact)?;
            if !model.current() {
                return Err(Reason::StaleEvidence);
            }
            cache.get_or_init(|| header)
        };
        a.quantization = info.quantization.clone();
        if a.kv_type == Some(KvType::Q8)
            && crate::bundle::gguf::incompatible_q8_width(&info.metadata)
        {
            return Err(Reason::KvType);
        }
        if let (Some(layers), Some(blocks)) = (a.gpu_layers, info.metadata.block_count)
            && u64::from(layers) > blocks.saturating_add(1)
        {
            // Direct loads accept the llama.cpp convention of requesting all
            // layers with a large upper bound. Catalog variants are exact.
            if self.direct.is_none() {
                return Err(Reason::GpuLayers);
            }
            a.gpu_layers = Some((blocks + 1) as u32);
        }
        let req = &self.requirements;
        let inner = &self.runtime.inner;
        let mut settings = self.variant_settings(a);
        let system = &mut settings.system;
        system.ctx_size = req
            .context
            .or(frozen_context)
            .or(system.ctx_size)
            .or(req.context_at_least);
        if system
            .ctx_size
            .is_some_and(|n| n == 0 || info.train_context.is_some_and(|limit| n > limit))
        {
            return Err(Reason::Context);
        }
        let required = Caps::from_bits_retain(req.required_capability_bits)
            .requirements()
            .map_err(|_| Reason::Capability)?;
        let text = Caps::GRAMMAR
            | Caps::EXACT_CONTEXT
            | Caps::REQUEST_SCHEMA
            | Caps::SNAPSHOT_RESTORE
            | Caps::TOOL_DECLARATIONS
            | Caps::NATIVE_TOOLS
            | Caps::SPECULATION
            | Caps::COOPERATIVE_PREFILL
            | Caps::ADAPTIVE_PREFILL;
        if !text.contains(required)
            || (required.contains(Caps::TOOL_DECLARATIONS) && !info.supports_tools)
            || (required.contains(Caps::NATIVE_TOOLS) && !info.references_tools_and_calls())
        {
            return Err(Reason::Capability);
        }
        // Runtime settings describe an explicit load. Each automatic variant
        // must name its own draft, even when the target happens to match.
        if !self.pinned || req.speculation == Some(Speculation::Off) {
            system.dflash2 = None;
            system.draft = None;
        }
        if let Some(pair) = &c.draft {
            if req.speculation == Some(Speculation::Off) {
                return Err(Reason::IncompatibleDraft);
            }
            let draft = pair.file.as_ref().ok_or(Reason::MissingArtifact)?;
            system.draft = None;
            system.dflash2 = Some(crate::engine::DFlash2Config {
                model_path: draft.path.clone(),
                max_tokens: pair.width,
            });
        }
        a.speculation = system.speculation();
        a.draft_width = system.draft_width();
        if req.speculation.is_some_and(|mode| mode != a.speculation) {
            return Err(Reason::IncompatibleDraft);
        }
        let draft = if system.has_draft() {
            if required.intersects(
                Caps::EXACT_CONTEXT
                    | Caps::GRAMMAR
                    | Caps::SNAPSHOT_RESTORE
                    | Caps::COOPERATIVE_PREFILL,
            ) {
                return Err(Reason::Capability);
            }
            if !cfg!(feature = "llama-dflash2") {
                return Err(Reason::IncompatibleDraft);
            }
            if let Some(path) = system.draft_path() {
                let file = Artifact::read(path).ok_or(Reason::MissingArtifact)?;
                if let Some(pair) = &c.draft
                    && pair.file.as_ref() != Some(&file)
                {
                    return Err(Reason::StaleEvidence);
                }
                if let Some(d) = system.dflash2.as_mut() {
                    d.model_path = file.path.clone();
                }
                if let Some(crate::engine::DraftConfig::Standard { model_path, .. }) =
                    system.draft.as_mut()
                {
                    *model_path = file.path.clone();
                }
                Some(file)
            } else {
                None
            }
        } else {
            if required.contains(Caps::SPECULATION) {
                return Err(Reason::IncompatibleDraft);
            }
            None
        };
        let cap = req
            .memory_budget_mb
            .unwrap_or(u64::MAX)
            .min(governor.budgets().inference_resident_mb);
        let available = ledger
            .available_mb(governor)
            .min(cap.saturating_sub(ledger.total_mb.unwrap_or(u64::MAX)));
        if settings.system.q8_without_flash() {
            a.reasons.push(Reason::InvalidSettings);
            return Err(Reason::Q8RequiresFlashAttention);
        }
        settings.validate().map_err(|_| Reason::InvalidSettings)?;
        let projector = self.direct.as_ref().and_then(|d| d.projector.as_ref());
        let pending = inner.pending.lock().map_err(|_| Reason::InvalidArtifact)?;
        if settings.system.ctx_size.is_none() {
            let models = inner.models.lock().map_err(|_| Reason::InvalidArtifact)?;
            let warm = models
                .values()
                .filter(|entry| entry.is_resident())
                .filter_map(|entry| entry.binding.as_ref())
                .chain(pending.iter().filter_map(|load| load.binding()))
                .filter(|b| {
                    b.model == model
                        && b.projector.as_ref() == projector
                        && b.draft == draft
                        && b.draft_width == a.draft_width
                        && b.speculation == a.speculation
                        && b.gpu == a.gpu_layers
                        && b.kv == a.kv_type
                })
                .map(|b| b.context)
                .filter(|&n| n == 2048 || n == 4096.min(info.train_context.unwrap_or(4096)))
                .max();
            settings.system.ctx_size = warm;
        }
        let memory = crate::residency_policy::inspect_header(
            &model.path,
            projector.map(|p| p.path.as_path()),
            info,
            &settings,
            inner.config.max_active_chats,
            available,
            true,
        )
        .map_err(|_| Reason::InvalidArtifact)?;
        let context_reduced = memory.context_reduced;
        settings.system.ctx_size = Some(memory.context_tokens);
        let required = if projector.is_some()
            && matches!(
                self.direct.as_ref().map(|d| &d.source),
                Some(ModelSourceKind::LocalFile)
            ) {
            required | Caps::IMAGES
        } else {
            required
        };
        let binding = Binding {
            model,
            projector: projector.cloned(),
            draft,
            draft_width: a.draft_width,
            speculation: a.speculation,
            required,
            context: memory.context_tokens,
            gpu: a.gpu_layers,
            kv: a.kv_type,
            charge: memory.total_mb,
        };
        // A matching load will wait and recheck. Preview its one charge
        // without treating unverified weights as resident.
        let mut projected = ledger.clone();
        if pending
            .iter()
            .any(|load| load.binding().is_some_and(|b| b.matches(&binding)))
        {
            projected.total_mb = projected
                .total_mb
                .and_then(|n| n.checked_sub(binding.charge));
            projected.loading_mb = projected.loading_mb.saturating_sub(binding.charge);
        }
        drop(pending);
        let mut snapshot = LoadSnapshot::capture(memory, &projected, governor);
        a.resident = self
            .runtime
            .matching(&binding)
            .map_err(|_| Reason::InvalidArtifact)?
            .is_some_and(|(_, m)| m.is_resident());
        let estimates = c.estimates_for(req.task, Some(binding.context));
        a.costs = if a.resident {
            estimates.resident
        } else {
            estimates.cold
        };
        snapshot.already_resident = a.resident;
        snapshot.quota_mb = cap;
        a.admission = Some(snapshot.into());
        Ok(Selection {
            direct_source: self.direct.as_ref().map(|d| d.source.clone()),
            indexed: c.indexed.clone(),
            context_reduced,
            #[cfg(feature = "backend-llamacpp")]
            verified_target: c.digest,
            binding,
            settings,
        })
    }
}

#[cfg(all(test, feature = "backend-llamacpp"))]
mod direct_tests {
    use super::*;
    use crate::test_support::local_gguf::hybrid_header;

    #[test]
    fn projector_is_charged_and_bound_even_when_two_files_have_the_same_size() {
        let dir = tempfile::tempdir().unwrap();
        let model = hybrid_header(dir.path());
        let a = dir.path().join("a.gguf");
        let b = dir.path().join("b.gguf");
        std::fs::write(&a, [1]).unwrap();
        std::fs::write(&b, [2]).unwrap();
        let rt = Runtime::builder()
            .max_active_sessions(1)
            .resident_memory_budget_mb(8192)
            .build()
            .unwrap();
        let plan = |projector| {
            rt.direct_request(&model, projector, ModelSourceKind::LocalFile)
                .unwrap()
                .plan()
                .unwrap()
        };
        let text = plan(None);
        let first = plan(Some(&a));
        let second = plan(Some(&b));
        assert!(first.binding().charge > text.binding().charge);
        assert_eq!(first.binding().charge, second.binding().charge);
        assert!(!first.binding().matches(second.binding()));
        assert!(first.binding().matches(plan(Some(&a)).binding()));
        std::fs::write(a, [3, 4]).unwrap();
        assert!(first.binding().check_artifacts().is_err());
        assert!(second.binding().check_artifacts().is_ok());
        assert!(rt.models().is_empty());
    }

    #[test]
    fn direct_load_only_reduces_an_unspecified_context() {
        let dir = tempfile::tempdir().unwrap();
        let path = hybrid_header(dir.path());
        let runtime = |ctx, budget| {
            let mut settings = Settings::default();
            settings.system.ctx_size = ctx;
            Runtime::builder()
                .settings(settings)
                .max_active_sessions(1)
                .resident_memory_budget_mb(budget)
                .build()
                .unwrap()
        };
        let budget = runtime(Some(2048), 8192)
            .explain_load(&path)
            .unwrap()
            .snapshot
            .memory
            .total_mb;
        let auto = runtime(None, budget);
        let plan = auto
            .direct_request(&path, None, ModelSourceKind::LocalFile)
            .unwrap()
            .plan()
            .unwrap();
        assert_eq!(plan.binding().context, 2048);
        assert!(plan.context_reduced());
        let fixed = runtime(Some(4096), budget);
        let preview = fixed.explain_load(&path).unwrap();
        assert_eq!(preview.snapshot.memory.context_tokens, 4096);
        assert!(!preview.snapshot.memory.context_reduced);
        assert_ne!(preview.decision, Decision::Eligible);
        assert!(fixed.load(&path).is_err());
        assert!(fixed.models().is_empty());
    }
}
