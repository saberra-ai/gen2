use super::PrewarmStatus;
use serde::Serialize;

/// Estimates for reconstructing the same prefix, excluding common suffix work.
/// Supply measurements for this device, model, context and prefix length.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ResumeCosts {
    pub cold_prefill_us: u64,
    /// Native restore from validated bytes already in memory.
    pub restore_us: u64,
    /// File read, expansion and validation. Used until this snapshot has a sample.
    pub prepare_us: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub enum ResumeChoice {
    Cold,
    /// A candidate may exist on disk but its cost is unknown. Check on demand.
    Probe,
    Exact,
    Prewarm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct ResumePlan {
    pub choice: ResumeChoice,
    pub costs: ResumeCosts,
    pub resident: bool,
    pub snapshot_bytes: Option<u64>,
    /// Additional cache space during the read, including decompression.
    pub peak_extra_bytes: Option<u64>,
    /// Spare bytes for prewarming without evicting other snapshots.
    pub available_bytes: u64,
    /// Maximum additional space after evicting idle entries, excluding in-flight reads.
    pub reclaimable_limit_bytes: u64,
    pub skip_reason: Option<crate::kv::KvMiss>,
    pub prepare_us: Option<u64>,
    pub exact_on_demand_us: Option<u64>,
    pub lead_us: u64,
    pub prewarm_status: PrewarmStatus,
}

#[derive(Debug)]
pub(crate) struct ResumeRequest {
    pub costs: ResumeCosts,
    pub plan: std::sync::OnceLock<ResumePlan>,
}

#[derive(Default)]
pub(crate) struct Snapshot {
    pub resident: Option<u64>,
    pub disk_enabled: bool,
    pub reclaimable_limit_bytes: u64,
    pub bytes: Option<u64>,
    pub peak: Option<u64>,
    pub measured_us: Option<u64>,
}

impl Snapshot {
    pub(crate) fn evaluate(
        self,
        costs: ResumeCosts,
        lead_us: u64,
        available_bytes: u64,
        mut status: PrewarmStatus,
    ) -> ResumePlan {
        use ResumeChoice::*;
        let resident = self.resident.is_some();
        let peak = if resident { Some(0) } else { self.peak };
        let prepare_us = if resident {
            Some(0)
        } else if self.disk_enabled {
            self.measured_us.or(costs.prepare_us)
        } else {
            None
        };
        if status == PrewarmStatus::Eligible && peak.is_some_and(|n| n > available_bytes) {
            status = PrewarmStatus::Budget;
        }
        let exact = prepare_us.and_then(|us| us.checked_add(costs.restore_us));
        use crate::kv::KvMiss;
        let (choice, skip_reason) = if !resident && !self.disk_enabled {
            (Cold, None)
        } else if peak.is_some_and(|n| n > self.reclaimable_limit_bytes) {
            (Cold, Some(KvMiss::Budget))
        } else if costs.restore_us >= costs.cold_prefill_us {
            (Cold, Some(KvMiss::PredictedCost))
        } else if status == PrewarmStatus::Eligible
            && !resident
            && peak.is_some()
            && prepare_us.is_some_and(|us| us > 0 && us <= lead_us)
        {
            (Prewarm, None)
        } else if prepare_us.is_none() {
            (Probe, None)
        } else if exact.is_none_or(|us| us >= costs.cold_prefill_us) {
            (Cold, Some(KvMiss::PredictedCost))
        } else if peak.is_none() {
            (Probe, None)
        } else {
            (Exact, None)
        };
        ResumePlan {
            choice,
            skip_reason,
            reclaimable_limit_bytes: self.reclaimable_limit_bytes,
            costs,
            resident,
            snapshot_bytes: self.resident.or(self.bytes),
            peak_extra_bytes: peak,
            available_bytes,
            prepare_us,
            exact_on_demand_us: exact,
            lead_us,
            prewarm_status: status,
        }
    }
}
