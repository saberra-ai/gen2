//! Remaining work at a verified input boundary. No persistent profiles.
use super::{
    HostState, PromptStatus,
    calibration::{HISTORY, WINDOW},
};
use serde::Serialize;
use std::{
    collections::VecDeque,
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};

/// Frozen after rendering, before copying the parent or evaluating the first batch.
/// The decision is advice for this worker. Publication rechecks the live limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct PromptPlan {
    pub status: PromptStatus,
    pub prefix_tokens: usize,
    /// Tokens restored from a checkpoint or kept on the live session.
    pub parent_tokens: usize,
    /// Native positions to discard before resident preparation. Absent for a checkpoint.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rewind_tokens: Option<usize>,
    /// Time left after dispatch, setup and rendering.
    pub remaining_us: u64,
    /// Spare cache capacity with the parent still charged. Zero for resident work.
    pub available_bytes: u64,
    pub observations: usize,
    /// Admitted attempts without a matching successful publication. These
    /// occupy window slots but cannot contribute a timing or byte estimate.
    pub incomplete: usize,
    /// Median remaining work across both qualified windows.
    pub median_us: Option<u64>,
    /// Time through publication in two successive 30-sample windows.
    pub p95_us: Option<[u64; 2]>,
    /// Largest additional payload in the qualified windows.
    pub checkpoint_bytes: Option<u64>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PromptExecution {
    Checkpoint([u8; 32]),
    Resident {
        identity: [u8; 32],
        rewind: usize,
        policy: super::PrefillPolicy,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Shape {
    model: u64,
    residency: u64,
    execution: PromptExecution,
    host: HostState,
    prefix: usize,
    parent: usize,
}

struct Observation {
    at: Instant,
    sample: Arc<OnceLock<Sample>>,
}

struct Sample {
    us: u64,
    bytes: u64,
}

#[derive(Default)]
pub(crate) struct PromptHistory(VecDeque<(Shape, VecDeque<Observation>)>);

const CAPACITY: usize = 32;

struct Decision {
    host: HostState,
    plan: PromptPlan,
    start: Instant,
}

pub(crate) struct PromptDeadline {
    pub(crate) at: Instant,
    model: u64,
    residency: u64,
    decision: OnceLock<Decision>,
    sample: Arc<OnceLock<Sample>>,
}

fn micros(d: Duration) -> u64 {
    u64::try_from(d.as_micros()).unwrap_or(u64::MAX)
}

impl PromptDeadline {
    pub(crate) fn new(at: Instant, model: u64, residency: u64) -> Self {
        Self {
            at,
            model,
            residency,
            decision: OnceLock::new(),
            sample: Arc::default(),
        }
    }

    pub(crate) fn plan(&self) -> Option<PromptPlan> {
        self.decision.get().map(|d| d.plan)
    }

    pub(crate) fn evaluate(
        &self,
        execution: PromptExecution,
        tokens: (usize, usize),
        host: HostState,
        history: &mut PromptHistory,
        available_bytes: u64,
        retention: Duration,
    ) -> Result<(), PromptStatus> {
        let (prefix, parent) = tokens;
        let shape = Shape {
            model: self.model,
            residency: self.residency,
            execution,
            host,
            prefix,
            parent,
        };
        let start = Instant::now();
        let remaining = self.at.saturating_duration_since(start);
        let plan = history.plan(shape, start, retention, remaining, available_bytes);
        self.decision
            .set(Decision { host, start, plan })
            .map_err(|_| PromptStatus::Failed)?;
        match plan.status {
            PromptStatus::Eligible => {
                // Register before restore. An interrupted or failed worker
                // cannot silently disappear from the tail of the distribution.
                history.record(
                    shape,
                    Observation {
                        at: start,
                        sample: self.sample.clone(),
                    },
                );
                Ok(())
            }
            status => Err(status),
        }
    }

    pub(crate) fn measured_us(&self) -> Option<u64> {
        Some(self.sample.get()?.us)
    }

    pub(crate) fn published(&self, host: HostState, bytes: u64, at: Instant) {
        let Some(d) = self.decision.get() else { return };
        if d.plan.status == PromptStatus::Eligible && host == d.host && at < self.at {
            let us = micros(at.saturating_duration_since(d.start));
            let _ = self.sample.set(Sample { us, bytes });
        }
    }
}

impl PromptHistory {
    fn record(&mut self, shape: Shape, observation: Observation) {
        let mut samples = self
            .0
            .iter()
            .position(|(s, _)| *s == shape)
            .and_then(|i| self.0.remove(i))
            .map(|(_, v)| v)
            .unwrap_or_default();
        if samples.len() == HISTORY {
            samples.pop_front();
        }
        samples.push_back(observation);
        if self.0.len() == CAPACITY {
            self.0.pop_front();
        }
        self.0.push_back((shape, samples));
    }

    fn plan(
        &self,
        shape: Shape,
        now: Instant,
        retention: Duration,
        remaining: Duration,
        available_bytes: u64,
    ) -> PromptPlan {
        let mut times = [0u64; HISTORY];
        let mut observations = 0;
        let mut incomplete = 0;
        let mut peak = 0;
        if let Some((_, samples)) = self.0.iter().find(|(s, _)| *s == shape) {
            for sample in samples
                .iter()
                .filter(|s| now.saturating_duration_since(s.at) < retention)
            {
                let Some(sample) = sample.sample.get() else {
                    incomplete += 1;
                    continue;
                };
                times[observations] = sample.us;
                peak = peak.max(sample.bytes);
                observations += 1;
            }
        }
        let p95_us = (observations == HISTORY).then(|| {
            std::array::from_fn(|i| {
                let window = &mut times[i * WINDOW..(i + 1) * WINDOW];
                window.sort_unstable();
                window[(WINDOW * 95).div_ceil(100) - 1]
            })
        });
        let median_us = p95_us.map(|_| {
            times.sort_unstable();
            times[(HISTORY - 1) / 2]
        });
        let checkpoint_bytes = median_us.map(|_| peak);
        let remaining_us = micros(remaining);
        let status = if remaining.is_zero() {
            PromptStatus::DeadlineExceeded
        } else if checkpoint_bytes.is_some_and(|bytes| bytes > available_bytes) {
            PromptStatus::PredictedBudget
        } else if p95_us.is_some_and(|windows: [u64; 2]| {
            windows
                .iter()
                .all(|&us| u128::from(us) * 10 > u128::from(remaining_us) * 11)
        }) {
            PromptStatus::PredictedLate
        } else {
            PromptStatus::Eligible
        };
        PromptPlan {
            status,
            prefix_tokens: shape.prefix,
            parent_tokens: shape.parent,
            rewind_tokens: match shape.execution {
                PromptExecution::Checkpoint(_) => None,
                PromptExecution::Resident { rewind, .. } => Some(rewind),
            },
            remaining_us,
            available_bytes,
            observations,
            incomplete,
            median_us,
            p95_us,
            checkpoint_bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use PromptStatus::*;

    fn shape() -> Shape {
        Shape {
            model: 1,
            residency: 1,
            execution: PromptExecution::Checkpoint([1; 32]),
            host: HostState::default(),
            prefix: 544,
            parent: 288,
        }
    }

    fn sample(at: Instant, us: u64, bytes: u64) -> Observation {
        Observation {
            at,
            sample: Arc::new(OnceLock::from(Sample { us, bytes })),
        }
    }

    #[test]
    fn resident_work_uses_separate_windows_even_at_the_same_token_boundary() {
        let now = Instant::now();
        let ttl = Duration::from_secs(60);
        let mut history = PromptHistory::default();
        let execution = PromptExecution::Resident {
            identity: [1; 32],
            rewind: 7,
            policy: crate::planning::PrefillPolicy::Responsive,
        };
        let resident = Shape {
            execution,
            ..shape()
        };
        for _ in 0..HISTORY {
            history.record(shape(), sample(now, 1, 80));
            history.record(resident, sample(now, 2_000_000, 0));
        }
        let deadline = PromptDeadline::new(now + Duration::from_secs(1), 1, 1);
        assert_eq!(
            deadline.evaluate(
                execution,
                (544, 288),
                HostState::default(),
                &mut history,
                0,
                ttl
            ),
            Err(PredictedLate)
        );
        let plan = deadline.plan().unwrap();
        assert_eq!(plan.rewind_tokens, Some(7));
        assert_eq!(plan.p95_us, Some([2_000_000; 2]));
        assert_eq!(plan.checkpoint_bytes, Some(0));
        assert_eq!(history.plan(shape(), now, ttl, ttl, 80).rewind_tokens, None);
        let retry = history.plan(resident, now, ttl, ttl, 0);
        assert_eq!(retry.status, Eligible);
        assert_eq!(retry.incomplete, 0);
        let interruptible = Shape {
            execution: PromptExecution::Resident {
                identity: [1; 32],
                rewind: 7,
                policy: crate::planning::PrefillPolicy::Interruptible,
            },
            ..resident
        };
        assert_eq!(
            history.plan(interruptible, now, ttl, ttl, 0).observations,
            0
        );
        let changed = Shape {
            execution: PromptExecution::Resident {
                identity: [1; 32],
                rewind: 0,
                policy: crate::planning::PrefillPolicy::Responsive,
            },
            ..resident
        };
        assert_eq!(history.plan(changed, now, ttl, ttl, 0).observations, 0);
    }

    #[test]
    fn veto_requires_a_consistent_tail_and_uses_the_spare_payload_limit() {
        let now = Instant::now();
        let plan = |history: &PromptHistory, us, bytes| {
            history.plan(
                shape(),
                now,
                Duration::from_secs(1),
                Duration::from_micros(us),
                bytes,
            )
        };
        let mut h = PromptHistory::default();
        for i in 0..HISTORY - 1 {
            h.record(
                shape(),
                sample(
                    now,
                    if i == 0 {
                        10000
                    } else if i < WINDOW {
                        110
                    } else {
                        150
                    },
                    if i == 0 { 80 } else { 40 },
                ),
            );
        }
        let incomplete = plan(&h, 1, 1);
        assert_eq!(incomplete.observations, 59);
        assert_eq!(
            (
                incomplete.status,
                incomplete.p95_us,
                incomplete.checkpoint_bytes
            ),
            (Eligible, None, None)
        );
        h.record(shape(), sample(now, 150, 40));
        let at_limit = plan(&h, 100, 80);
        assert_eq!(at_limit.p95_us, Some([110, 150]));
        assert_eq!(at_limit.median_us, Some(150));
        assert_eq!(at_limit.status, Eligible);
        assert_eq!(plan(&h, 99, 80).status, PredictedLate);
        assert_eq!(plan(&h, 100, 79).status, PredictedBudget);
        assert_eq!(plan(&h, 0, 0).status, DeadlineExceeded);
        assert_eq!(plan(&h, u64::MAX, 80).status, Eligible);
        h.record(shape(), sample(now, 150, 40));
        assert_eq!(plan(&h, 100, 40).status, Eligible);
        assert_eq!(plan(&h, 100, 40).observations, HISTORY);
    }

    #[test]
    fn timing_windows_expire_and_isolate_work_and_power_changes() {
        let now = Instant::now();
        let ttl = Duration::from_secs(4);
        let mut h = PromptHistory::default();
        for _ in 0..HISTORY {
            h.record(shape(), sample(now, 300, 80));
        }
        let check = |s, t| {
            h.plan(s, t, ttl, Duration::from_micros(100), 80)
                .observations
        };
        assert_eq!(check(shape(), now), 60);
        assert_eq!(check(shape(), now + ttl), 0);
        for s in [
            Shape {
                model: 2,
                ..shape()
            },
            Shape {
                residency: 2,
                ..shape()
            },
            Shape {
                execution: PromptExecution::Checkpoint([2; 32]),
                ..shape()
            },
            Shape {
                parent: 0,
                ..shape()
            },
            Shape {
                prefix: 576,
                ..shape()
            },
            Shape {
                host: HostState {
                    power_saving: Some(false),
                    ..Default::default()
                },
                ..shape()
            },
        ] {
            assert_eq!(check(s, now), 0);
        }
        for i in 0..CAPACITY {
            h.record(
                Shape {
                    model: 2 + i as u64,
                    ..shape()
                },
                sample(now, 300, 80),
            );
        }
        assert_eq!(h.plan(shape(), now, ttl, ttl, 80).observations, 0);
    }

    #[test]
    fn only_a_matching_on_time_publication_trains_once() {
        let mut h = PromptHistory::default();
        let end = Instant::now() + Duration::from_secs(60);
        let d = PromptDeadline::new(end, 1, 1);
        d.evaluate(
            shape().execution,
            (544, 288),
            HostState::default(),
            &mut h,
            80,
            Duration::from_secs(60),
        )
        .unwrap();
        let frozen = d.plan().unwrap();
        let host = HostState::default();
        d.published(host, 40, end);
        d.published(
            HostState {
                foreground: Some(true),
                ..host
            },
            40,
            Instant::now(),
        );
        assert_eq!(d.measured_us(), None);
        d.published(host, 40, Instant::now());
        d.published(host, 40, Instant::now());
        assert_eq!(d.plan(), Some(frozen));
        assert_eq!(frozen.observations, 0);
        assert_eq!(
            h.plan(
                shape(),
                Instant::now(),
                Duration::from_secs(60),
                Duration::from_millis(50),
                80
            )
            .observations,
            1
        );
    }

    #[test]
    fn deadline_veto_is_not_a_sample_and_incomplete_work_invalidates_the_window() {
        let now = Instant::now();
        let mut h = PromptHistory::default();
        let ttl = Duration::from_secs(120);
        for _ in 0..HISTORY {
            h.record(shape(), sample(now, 2_000_000, 80));
        }
        let rejected = PromptDeadline::new(now + Duration::from_secs(1), 1, 1);
        assert_eq!(
            rejected.evaluate(
                shape().execution,
                (544, 288),
                HostState::default(),
                &mut h,
                80,
                ttl
            ),
            Err(PredictedLate)
        );
        let before = h.plan(shape(), now, ttl, ttl, 80);
        assert_eq!((before.observations, before.incomplete), (HISTORY, 0));
        let interrupted = PromptDeadline::new(now + ttl, 1, 1);
        interrupted
            .evaluate(
                shape().execution,
                (544, 288),
                HostState::default(),
                &mut h,
                80,
                ttl,
            )
            .unwrap();
        for i in 0..HISTORY {
            let decision = h.plan(shape(), now, ttl, ttl, 80);
            assert_eq!(
                (decision.observations, decision.incomplete),
                (HISTORY - 1, 1)
            );
            assert!(decision.p95_us.is_none());
            assert_eq!(decision.status, Eligible);
            h.record(shape(), sample(now, 1 + i as u64, 80));
        }
        let clean = h.plan(shape(), now, ttl, ttl, 80);
        assert_eq!((clean.observations, clean.incomplete), (HISTORY, 0));
        assert_eq!(clean.p95_us, Some([29, 59]));
    }
}
