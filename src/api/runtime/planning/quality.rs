use super::{
    Artifact, Candidate, ContextScore, Error, Model, Result, Runtime, Task, TaskQuality,
    calibration,
};
use crate::planning::CalibrationVariant;
use std::collections::{BTreeMap, HashSet};

pub(super) fn profile(runtime: &Runtime, variant: CalibrationVariant) -> Result<[u8; 32]> {
    let settings = &runtime.inner.settings;
    calibration::fingerprint((
        if runtime.dynamic_kv() {
            "gen2.workload.quality.v1.dynamic_kv"
        } else {
            "gen2.workload.quality.v1"
        },
        variant.digest,
        &settings.sampling,
        &settings.stopping,
        &settings.prompt,
        runtime.prefill_policy(),
    ))
}

fn percentages(qualification: &[(u64, bool)], holdout: &[(u64, bool)]) -> Result<(u8, u8)> {
    let count = qualification.len().saturating_add(holdout.len());
    if qualification.is_empty() || holdout.is_empty() || count > 65_536 {
        return Err(Error::InvalidRequest(
            "expected nonempty qualification and holdout sets with at most 65536 cases total"
                .into(),
        ));
    }
    let mut ids = HashSet::with_capacity(count);
    if qualification
        .iter()
        .chain(holdout)
        .any(|&(id, _)| !ids.insert(id))
    {
        return Err(Error::InvalidRequest(
            "case IDs must be unique within and across both sets".into(),
        ));
    }
    let percent = |cases: &[(u64, bool)]| {
        (100 * cases.iter().filter(|(_, passed)| *passed).count() / cases.len()) as u8
    };
    Ok((percent(qualification), percent(holdout)))
}

impl TaskQuality {
    pub(super) fn is_reviewed(&self) -> bool {
        matches!(self, Self::ByContext(scores) if matches!(scores.values().next(), Some(ContextScore::Reviewed { .. })))
    }
}

impl Candidate {
    /// Review one verified, draft-free workload window. Pin the same explicit
    /// GPU layer count and KV setting as the loaded model. The first review
    /// replaces ordinary scores for this UUID. Later reviews add or replace
    /// one window, up to 16 windows.
    ///
    /// Supply two nonempty sets of (case ID, passed), up to 65,536 unique IDs
    /// total. Include failed runs as false. Only whole percentages survive.
    /// Qualification ranks candidates. A requested floor applies to both sets.
    pub fn reviewed_workload(
        mut self,
        id: uuid::Uuid,
        model: &Model,
        qualification: &[(u64, bool)],
        holdout: &[(u64, bool)],
    ) -> Result<Self> {
        if id.is_nil() {
            return Err(Error::InvalidRequest(
                "expected a non-nil workload UUID".into(),
            ));
        }
        let invalid = || {
            Error::InvalidRequest(
                "review requires matching verified weights, explicit GPU layers, matching KV and no draft"
                    .into(),
            )
        };
        let loaded = model.loaded();
        let binding = loaded.binding.as_ref().ok_or_else(invalid)?;
        let variant = loaded.calibration_variant.get().ok_or_else(invalid)?;
        if self.digest.is_none()
            || self.approved.as_ref() != Some(&binding.model)
            || Artifact::read(&self.path).as_ref() != Some(&binding.model)
            || self.draft.is_some()
            || binding.draft.is_some()
            || binding.gpu.is_none()
            || self.gpu_layers != binding.gpu
            || self.kv_type != binding.kv
        {
            return Err(invalid());
        }
        let (ranking, holdout) = percentages(qualification, holdout)?;
        let score = ContextScore::Reviewed {
            ranking,
            holdout,
            fingerprint: profile(&model.runtime(), *variant)?,
        };
        let task = Task::Workload(id);
        let mut windows = match self.scores.remove(&task).filter(TaskQuality::is_reviewed) {
            Some(TaskQuality::ByContext(windows)) => windows,
            _ => BTreeMap::new(),
        };
        windows.insert(variant.context_tokens, score);
        if windows.len() > 16 {
            return Err(Error::InvalidRequest(
                "expected at most 16 context scores per task".into(),
            ));
        }
        self.scores.insert(task, TaskQuality::ByContext(windows));
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Engine, Loaded, ModelSourceKind, Settings};
    use super::*;
    use crate::{
        planning::{KvType, Reason},
        test_support::{Script, local_gguf::hybrid_header},
    };

    #[test]
    fn cases_are_unique_and_bounded_and_failures_count() {
        let one = [(1, true)];
        let two = [(2, false)];
        let repeated = [(1, false), (1, true)];
        for (left, right) in [
            (&[][..], &one[..]),
            (&one, &[]),
            (&one, &one),
            (&repeated, &two),
            (&two, &repeated),
        ] {
            assert!(matches!(
                percentages(left, right),
                Err(Error::InvalidRequest(_))
            ));
        }
        assert_eq!(
            percentages(&[(0, true), (1, false), (3, true)], &two).unwrap(),
            (66, 0)
        );
        let cases: Vec<_> = (2..=65_537).map(|id| (id, true)).collect();
        assert_eq!(percentages(&one, &cases[..65_535]).unwrap(), (100, 100));
        assert!(matches!(
            percentages(&one, &cases),
            Err(Error::InvalidRequest(_))
        ));
    }

    #[test]
    fn review_ranks_on_qualification_and_checks_both_floors_and_the_profile() {
        let dir = tempfile::tempdir().unwrap();
        let path = hybrid_header(dir.path());
        let digest = crate::planning::artifact_digest(&path).unwrap();
        let candidate = Candidate::verified_local("review", &path, digest)
            .unwrap()
            .gpu_layers(0);
        let rt = Runtime::builder()
            .resident_memory_budget_mb(8192)
            .build()
            .unwrap();
        let plan = rt
            .auto()
            .candidates([candidate.clone()])
            .context(2048)
            .plan()
            .unwrap();
        let mut loaded = Loaded::new(
            Engine::scripted(Script::new().context(2048)),
            None,
            ModelSourceKind::LocalFile,
            None,
            plan.binding().charge,
        );
        loaded.binding = Some(plan.binding().clone());
        plan.bind_calibration(&loaded, rt.inner.config.max_active_chats);
        let model = rt.register(loaded);
        let id = uuid::Uuid::from_u128(1);
        let task = Task::Workload(id);
        let reviewed = candidate
            .quality_by_context(task, [(4096, 100)])
            .unwrap()
            .reviewed_workload(
                id,
                &model,
                &[(0, true), (1, false), (2, true)],
                &[(3, true), (4, false)],
            )
            .unwrap();
        let request = |rt: &Runtime, candidate| rt.auto().candidates([candidate]).task(task);
        let preview = || request(&rt, reviewed.clone());
        let qualified = preview().min_quality(50).explain().unwrap();
        assert_eq!(qualified.selected(), Some("review"));
        assert_eq!(qualified.candidates[0].quality, Some(66));
        let refused = preview().min_quality(51).explain().unwrap();
        assert_eq!(refused.selected(), None);
        assert_eq!(
            refused.candidates[0].reasons,
            [Reason::HoldoutBelowQualityFloor]
        );
        assert!(
            preview().min_quality(67).explain().unwrap().candidates[0]
                .reasons
                .contains(&Reason::BelowQualityFloor)
        );
        assert_eq!(
            preview().context(4096).explain().unwrap().candidates[0].reasons,
            [Reason::UnqualifiedContext]
        );
        let mut settings = Settings::default();
        settings.sampling.temperature = Some(0.5);
        let changed = Runtime::builder()
            .settings(settings)
            .resident_memory_budget_mb(8192)
            .build()
            .unwrap();
        let mut invalid = Settings::default();
        invalid.sampling.penalty_repeat = Some(f32::INFINITY);
        let invalid = Runtime::builder().settings(invalid).build().unwrap();
        let plan = request(&invalid, reviewed.clone()).explain().unwrap();
        assert_eq!(plan.selected(), None);
        assert!(
            plan.candidates[0]
                .reasons
                .contains(&Reason::InvalidSettings)
        );
        for mismatch in [
            request(&changed, reviewed.clone()),
            request(&rt, reviewed.clone().kv_type(KvType::F16)),
            request(&rt, reviewed.verified_dflash2(&path, 4, digest).unwrap()),
        ] {
            let denied = mismatch.explain().unwrap();
            assert_eq!(denied.selected(), None);
            assert_eq!(denied.candidates[0].quality, None);
            assert_eq!(denied.candidates[0].reasons, [Reason::UnqualifiedVariant]);
        }
    }
}
