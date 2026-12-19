use super::{Degradation, LoadPlan, ModelId, Reason, Releases, Result, Runtime};
use crate::api::runtime::EvictionCandidate;
use crate::planning::{Decision, LoadPreview, LoadSnapshot, Pressure};
use std::{sync::atomic::Ordering, time::Instant};

/// One local model's charge in the managed ledger. The ID is runtime-local.
#[derive(Clone, Debug, Eq, PartialEq, serde::Serialize)]
pub struct IdleRelease {
    pub model_id: ModelId,
    pub charge_mb: u64,
    #[serde(skip)]
    last_used: Option<Instant>,
}

impl EvictionCandidate {
    fn release(&self) -> IdleRelease {
        let (last_used, model_id) = self.order();
        IdleRelease {
            model_id,
            charge_mb: self.charge(),
            last_used,
        }
    }
}

fn project_snapshots(
    preview: &LoadPreview,
    release: crate::planning::SnapshotRelease,
) -> Option<LoadPreview> {
    if !quota_only(preview) {
        return None;
    }
    let mut projected = preview.snapshot.clone();
    projected.committed_mb = Some(projected.committed_mb?.checked_sub(release.charge_mb)?);
    (projected.evaluate() == Decision::Eligible).then(|| projected.into())
}

impl Runtime {
    fn needed_releases(
        &self,
        preview: &LoadPreview,
        keep: Option<ModelId>,
    ) -> Option<(LoadPreview, Vec<EvictionCandidate>)> {
        if !quota_only(preview) || self.inner.governor().pressure() >= Pressure::Severe {
            return None;
        }
        let mut candidates = self.eviction_candidates(keep)?;
        candidates.retain(|c| c.charge() > 0);
        candidates.sort_by_cached_key(EvictionCandidate::order);
        let mut projected = preview.snapshot.clone();
        for (index, candidate) in candidates.iter().enumerate() {
            projected.committed_mb = Some(projected.committed_mb?.checked_sub(candidate.charge())?);
            if projected.evaluate() == Decision::Eligible {
                candidates.truncate(index + 1);
                return Some((projected.into(), candidates));
            }
        }
        None
    }

    pub(super) fn project_reclaim(
        &self,
        action: Degradation,
        variant: &mut super::Alternative,
        binding: &super::Binding,
    ) -> Result<()> {
        if variant.reasons != [Reason::MemoryLimit] {
            return Ok(());
        }
        let Some(preview) = &mut variant.admission else {
            return Ok(());
        };
        if action == Degradation::SuspendSnapshots {
            if let Some(release) = self.inner.kv_cache.reclaimable()
                && let Some(projected) = project_snapshots(preview, release)
            {
                variant.snapshot_release = Some(release);
                *preview = projected;
                variant.reasons.clear();
            }
            return Ok(());
        }
        let keep = self.matching(binding)?.map(|(id, _)| id);
        if let Some((projected, victims)) = self.needed_releases(preview, keep) {
            variant.idle_releases = victims.iter().map(EvictionCandidate::release).collect();
            *preview = projected;
            variant.reasons.clear();
        }
        Ok(())
    }

    pub(super) fn reclaim_memory(
        &self,
        plan: &LoadPlan,
        keep: Option<ModelId>,
        checked: &mut LoadPreview,
        released: &mut Releases,
    ) -> Result<()> {
        let selected = plan.explanation.selected();
        let Some(variant) = plan
            .explanation
            .candidates
            .iter()
            .find(|a| Some(a.id.as_str()) == selected)
        else {
            return Ok(());
        };
        if let Some(expected) = variant.snapshot_release {
            if project_snapshots(checked, expected).is_some() {
                released.snapshots = self.inner.kv_cache.suspend_if(|actual| {
                    expected == actual
                        && plan.policy.check().is_ok()
                        && self.host_state().pressure < Some(Pressure::Severe)
                });
                self.refresh_admission(checked)?;
                plan.policy.check()?;
            }
            return Ok(());
        }
        let allowed = &variant.idle_releases;
        if allowed.is_empty() {
            return Ok(());
        }
        let Some((_, victims)) = self.needed_releases(checked, keep) else {
            return Ok(());
        };
        if victims.iter().any(|v| !allowed.contains(&v.release())) {
            return Ok(());
        }
        for victim in victims {
            plan.policy.check()?;
            let release = victim.release();
            if !allowed.contains(&release) || self.inner.governor().pressure() >= Pressure::Severe {
                break;
            }
            match &victim {
                EvictionCandidate::Text(_, loaded) => {
                    Self::unload_if(loaded, || loaded.last_used() == release.last_used)?
                }
                EvictionCandidate::Image(..) => victim.unload()?,
            }
            self.inner.evictions.fetch_add(1, Ordering::SeqCst);
            released.models.push(release);
            self.refresh_admission(checked)?;
            if !quota_only(checked) {
                break;
            }
        }
        Ok(())
    }

    fn refresh_admission(&self, checked: &mut LoadPreview) -> Result<()> {
        let old = &checked.snapshot;
        let mut next = LoadSnapshot::capture(
            old.memory.clone(),
            &self.admission_ledger()?,
            &self.inner.governor(),
        );
        next.quota_mb = next.quota_mb.min(old.quota_mb);
        next.already_resident = old.already_resident;
        *checked = next.into();
        Ok(())
    }
}

fn quota_only(preview: &LoadPreview) -> bool {
    matches!(&preview.decision, Decision::Refused {reasons} if reasons.as_slice() == [Reason::MemoryLimit])
}
