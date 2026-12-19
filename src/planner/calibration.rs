//! Local shadow comparisons. The host supplies qualified outcomes and owns persistence.
use super::{Costs, ExecutionReport, Outcome};
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use std::{collections::VecDeque, time::Duration};

const WINDOW: usize = 30;
const HISTORY: usize = 2 * WINDOW;
const MAX_PROFILES: usize = 256;

/// Host-defined fingerprints avoid saving prompts, filesystem paths or device IDs.
/// Environment covers device, driver, runtime, backend and native revision.
/// Workload covers task, template and sampling. Variant covers artifact digests,
/// quantization, draft pair, placement and KV layout.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CalibrationKey {
    pub environment: [u8; 32],
    pub workload: [u8; 32],
    pub variant: [u8; 32],
    pub context_tokens: u32,
    pub output_tokens: u32,
    pub warm: bool,
    pub power_saving: bool,
}

/// Disjoint intervals. Setup includes load or restore. The visible interval starts
/// after both setup and queueing. Only count token intervals after first delivery.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CostSample {
    pub setup_us: u64,
    pub queue_us: u64,
    pub first_visible_us: u64,
    pub remaining_decode_us: u64,
    pub decode_intervals: u32,
    pub validation_us: u64,
    pub peak_bytes: u64,
    pub energy_microjoules: Option<u64>,
}

impl CostSample {
    fn visible(&self) -> Option<u64> {
        self.setup_us
            .checked_add(self.queue_us)?
            .checked_add(self.first_visible_us)
    }
    fn duration(&self) -> Option<u64> {
        self.visible()?
            .checked_add(self.remaining_decode_us)?
            .checked_add(self.validation_us)
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Measurement {
    Success(CostSample),
    Failed,
    Cancelled,
}

impl Measurement {
    /// Only for ordinary visible text with one token per delivery. Supplying
    /// task success is required even when the backend reports a normal stop.
    pub fn visible_text(
        report: &ExecutionReport,
        accepted: bool,
        setup_us: u64,
        peak_bytes: u64,
        energy_microjoules: Option<u64>,
    ) -> Option<Self> {
        if matches!(report.outcome, Outcome::Cancelled | Outcome::Dropped) {
            return Some(Self::Cancelled);
        }
        if !accepted || !matches!(report.outcome, Outcome::Stop | Outcome::Length) {
            return Some(Self::Failed);
        }
        if report.first_reasoning_us.is_some()
            || report.first_tool_call_us.is_some()
            || report.text_events != u64::from(report.completion_tokens?)
        {
            return None;
        }
        let queue_us = report.queue_delay_us?;
        let first = report.first_visible_us?;
        let decode_intervals = report.completion_tokens?.checked_sub(1)?;
        Some(Self::Success(CostSample {
            setup_us,
            queue_us,
            first_visible_us: first.checked_sub(queue_us)?,
            remaining_decode_us: report.elapsed_us.checked_sub(first)?,
            decode_intervals,
            validation_us: 0,
            peak_bytes,
            energy_microjoules,
        }))
    }
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub struct Estimate {
    pub costs: Costs,
    pub validation: Duration,
    pub p95_us: u64,
    pub peak_bytes: u64,
    pub successes: usize,
    pub failures: usize,
    pub cancellations: usize,
}

impl Estimate {
    /// Time through usable output, including one terminal validation.
    pub fn expected_duration(&self, tokens: u32) -> Option<Duration> {
        self.costs.completion(tokens, self.validation)
    }
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[non_exhaustive]
pub enum Recommendation {
    Incompatible,
    InsufficientEvidence,
    Unreliable,
    UnmeasuredEnergy,
    KeepControl,
    Candidate,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    key: CalibrationKey,
    observations: VecDeque<Measurement>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Archive {
    version: u8,
    entries: VecDeque<Profile>,
}

/// A bounded, host-owned table. Zero capacity disables collection.
/// It performs no hidden generations and never installs a recommendation.
pub struct Calibration {
    capacity: usize,
    archive: Archive,
}

impl Calibration {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.min(MAX_PROFILES),
            archive: Archive {
                version: 1,
                entries: VecDeque::new(),
            },
        }
    }

    pub fn reset(&mut self) {
        self.archive.entries.clear()
    }

    pub fn record(&mut self, key: CalibrationKey, sample: Measurement) -> Result<()> {
        if self.capacity == 0 {
            return Ok(());
        }
        if key.context_tokens == 0
            || key.output_tokens == 0
            || matches!(sample,Measurement::Success(m) if m.duration().is_none_or(|v|v==0) || m.energy_microjoules==Some(0))
        {
            return Err(Error::InvalidRequest("invalid calibration sample".into()));
        }
        let entries = &mut self.archive.entries;
        let mut profile = if let Some(i) = entries.iter().position(|p| p.key == key) {
            entries.remove(i).expect("known profile")
        } else {
            if entries.len() == self.capacity {
                entries.pop_front();
            }
            Profile {
                key,
                observations: VecDeque::new(),
            }
        };
        if profile.observations.len() == HISTORY {
            profile.observations.pop_front();
        }
        profile.observations.push_back(sample);
        entries.push_back(profile);
        Ok(())
    }

    fn observations(&self, key: CalibrationKey) -> Option<&VecDeque<Measurement>> {
        self.archive
            .entries
            .iter()
            .find(|p| p.key == key)
            .map(|p| &p.observations)
    }

    /// Lower median of successful visible-text lengths in this profile.
    /// Requires at least 30 matched successes. Only use for profiles with
    /// one output token in the first delivery and one per subsequent interval.
    /// The profile's output bucket and the context reservation are unchanged.
    pub fn expected_visible_tokens(&self, key: CalibrationKey) -> Option<u32> {
        let mut lengths = Vec::new();
        for observation in self.observations(key)? {
            if let Measurement::Success(sample) = observation {
                lengths.push(sample.decode_intervals.checked_add(1)?);
            }
        }
        if lengths.len() < WINDOW {
            return None;
        }
        lengths.sort_unstable();
        Some(lengths[(lengths.len() - 1) / 2])
    }

    pub fn estimate(&self, key: CalibrationKey) -> Option<Estimate> {
        let observations = self.observations(key)?;
        let mut samples = Vec::new();
        let mut failures = 0;
        let mut cancellations = 0;
        for m in observations {
            match m {
                Measurement::Success(s) => samples.push(*s),
                Measurement::Failed => failures += 1,
                Measurement::Cancelled => cancellations += 1,
            }
        }
        if samples.is_empty() {
            return None;
        }
        let p95_us = percentile(&samples, |s| s.duration().unwrap(), 95);
        let first_visible =
            Duration::from_micros(percentile(&samples, |s| s.visible().unwrap(), 50));
        let intervals: u128 = samples.iter().map(|s| u128::from(s.decode_intervals)).sum();
        let per_token = if intervals == 0 {
            if key.output_tokens > 1 {
                return None;
            }
            Duration::ZERO
        } else {
            let total: u128 = samples
                .iter()
                .filter(|s| s.decode_intervals > 0)
                .map(|s| u128::from(s.remaining_decode_us))
                .sum();
            Duration::from_micros(total.div_ceil(intervals) as u64)
        };
        Some(Estimate {
            costs: Costs {
                first_visible,
                per_token,
                energy_microjoules: mean_energy(&samples),
            },
            validation: Duration::from_micros(percentile(&samples, |s| s.validation_us, 50)),
            p95_us,
            peak_bytes: samples.iter().map(|s| s.peak_bytes).max()?,
            successes: samples.len(),
            failures,
            cancellations,
        })
    }

    /// A shadow recommendation on two held-out windows. The caller must
    /// independently check quality and availability before promoting a variant.
    pub fn compare(&self, control: CalibrationKey, candidate: CalibrationKey) -> Recommendation {
        use Recommendation::*;
        if control == candidate
            || (CalibrationKey {
                variant: candidate.variant,
                ..control
            }) != candidate
        {
            return Incompatible;
        }
        let (Some(left), Some(right)) = (self.observations(control), self.observations(candidate))
        else {
            return InsufficientEvidence;
        };
        if left.len() != HISTORY || right.len() != HISTORY {
            return InsufficientEvidence;
        }
        let successes = |rows: &VecDeque<Measurement>| {
            rows.iter()
                .filter_map(|m| {
                    if let Measurement::Success(s) = m {
                        Some(*s)
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
        };
        let l = successes(left);
        let r = successes(right);
        if l.len() != HISTORY || r.len() != HISTORY {
            return Unreliable;
        }
        let mut latency = true;
        let mut energy = true;
        for (a, b) in l
            .as_chunks::<WINDOW>()
            .0
            .iter()
            .zip(r.as_chunks::<WINDOW>().0)
        {
            // Both windows have the same length. Compare total energy to
            // avoid changing a promotion decision by rounding either mean.
            let Some((ea, eb)) = total_energy(a).zip(total_energy(b)) else {
                return UnmeasuredEnergy;
            };
            let ta = u128::from(percentile(a, |s| s.duration().unwrap(), 95));
            let tb = u128::from(percentile(b, |s| s.duration().unwrap(), 95));
            let within = |base: u128, new: u128, percent: u128| new * 100 <= base * percent;
            latency &= within(ta, tb, 90) && within(ea, eb, 105);
            energy &= within(ea, eb, 90) && within(ta, tb, 105);
        }
        if latency || energy {
            Candidate
        } else {
            KeepControl
        }
    }

    pub fn export(&self) -> Result<Vec<u8>> {
        serde_json::to_vec(&self.archive).map_err(|e| Error::InvalidRequest(e.to_string()))
    }

    pub fn import(data: &[u8], capacity: usize) -> Result<Self> {
        let mut table = Self::new(capacity);
        let invalid =
            || Error::InvalidRequest("incompatible or oversized calibration table".into());
        if data.len() > 1024 + table.capacity * HISTORY * 512 {
            return Err(invalid());
        }
        let archive: Archive = serde_json::from_slice(data).map_err(|_| invalid())?;
        if archive.version != 1 || archive.entries.len() > table.capacity {
            return Err(invalid());
        }
        for p in archive.entries {
            if p.observations.is_empty()
                || p.observations.len() > HISTORY
                || table.observations(p.key).is_some()
            {
                return Err(invalid());
            }
            for sample in p.observations {
                table.record(p.key, sample)?;
            }
        }
        Ok(table)
    }
}

fn percentile(samples: &[CostSample], project: impl Fn(&CostSample) -> u64, p: usize) -> u64 {
    let mut values: Vec<_> = samples.iter().map(project).collect();
    values.sort_unstable();
    values[(samples.len() * p).div_ceil(100) - 1]
}

fn total_energy(samples: &[CostSample]) -> Option<u128> {
    samples
        .iter()
        .map(|s| s.energy_microjoules.map(u128::from))
        .sum()
}

fn mean_energy(samples: &[CostSample]) -> Option<u64> {
    Some(total_energy(samples)?.div_ceil(samples.len() as u128) as u64)
}

/// Local evidence attached to a two-variant decision. Fingerprints stay private.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct CalibrationReview {
    pub control_id: String,
    pub challenger_id: String,
    pub control: Option<Estimate>,
    pub challenger: Option<Estimate>,
    pub recommendation: Recommendation,
    pub applied: bool,
}

#[derive(Clone)]
pub(crate) struct Pair {
    key: CalibrationKey,
    review: CalibrationReview,
}

impl Pair {
    pub(crate) fn new(
        table: &Calibration,
        (control_id, control): (&str, CalibrationKey),
        (challenger_id, challenger): (&str, CalibrationKey),
    ) -> Self {
        Self {
            key: control,
            review: CalibrationReview {
                control_id: control_id.into(),
                challenger_id: challenger_id.into(),
                control: table.estimate(control),
                challenger: table.estimate(challenger),
                recommendation: table.compare(control, challenger),
                applied: false,
            },
        }
    }

    pub(crate) fn evaluate(&self, plan: &mut super::Explanation) {
        let mut review = self.review.clone();
        let key = self.key;
        let req = &plan.requirements;
        let saving = req.power == super::Power::Saving;
        let eligible = plan
            .candidates
            .iter()
            .filter(|c| c.reasons.is_empty())
            .collect::<Vec<_>>();
        let matches = eligible.len() == 2
            && review.control_id != review.challenger_id
            && plan.selected() == Some(review.control_id.as_str())
            && req.min_quality.is_some()
            && req.expected_output_tokens == Some(key.output_tokens)
            && saving == key.power_saving
            && plan.host.power_saving.is_none_or(|power| power == saving)
            && eligible.iter().all(|a| {
                (a.id == review.control_id || a.id == review.challenger_id)
                    && a.resident == key.warm
                    && a.admission
                        .as_ref()
                        .is_some_and(|p| p.snapshot.memory.context_tokens == key.context_tokens)
            });
        if !matches {
            review.recommendation = Recommendation::Incompatible;
        } else if review.recommendation == Recommendation::Candidate
            && let (Some(left), Some(right)) = (review.control, review.challenger)
        {
            for variant in plan.candidates.iter_mut().filter(|a| a.reasons.is_empty()) {
                let estimate = if variant.id == review.control_id {
                    left
                } else {
                    right
                };
                variant.costs = Some(estimate.costs);
                variant.validation = estimate.validation;
            }
            review.applied = true;
        }
        plan.calibration = Some(review);
    }
}
