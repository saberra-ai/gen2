use serde::Serialize;
use std::{
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

/// Lifetime totals for the optional shared GPU permit, across this runtime's controllers.
/// Waits start at the first denied poll. Hold times cover completed permits only.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[non_exhaustive]
pub struct GpuPermitStats {
    pub busy: bool,
    pub waiters: usize,
    pub peak_waiters: usize,
    pub grants: u64,
    pub contended_grants: u64,
    /// Sum of waits that ended in a grant.
    pub wait_us: u64,
    pub max_wait_us: u64,
    pub withdrawals: u64,
    /// Sum of waits that ended without taking the permit.
    pub withdrawn_wait_us: u64,
    pub held_us: u64,
    pub max_held_us: u64,
}

/// A fresh view of controller work for a retained report. All offsets use
/// the report's dispatch origin. The receiver may finish before teardown.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
pub struct ControllerTiming {
    pub started_us: Option<u64>,
    pub cooperative_steps: u64,
    pub cooperative_prefill_us: u64,
    pub slot_released_us: Option<u64>,
    pub cancel_to_release_us: Option<u64>,
}

#[derive(Default, Debug)]
#[doc(hidden)]
pub struct ControllerClock {
    pub(crate) priority: OnceLock<super::PriorityHandle>,
    pub(crate) refused_start: OnceLock<()>,
    pub(crate) resume: OnceLock<Box<super::ResumeRequest>>,
    pub(crate) dispatch: OnceLock<Instant>,
    pub(crate) queue_delay: OnceLock<u64>,
    pub(crate) cancel: OnceLock<Instant>,
    pub(crate) schedule: OnceLock<super::SchedulePlan>,
    pub(crate) prefill: OnceLock<Box<super::PrefillStats>>,
    started: OnceLock<Instant>,
    steps: AtomicU64,
    prefill_us: AtomicU64,
    released: OnceLock<Instant>,
}

fn micros(start: Instant, end: Instant) -> Option<u64> {
    end.checked_duration_since(start)?
        .as_micros()
        .try_into()
        .ok()
}

impl ControllerClock {
    pub(crate) fn acquire(self: Arc<Self>) -> Option<Slot> {
        if self.dispatch.get().is_none()
            && self.resume.get().is_none()
            && self.priority.get().is_none()
        {
            return None;
        }
        self.started.get_or_init(Instant::now);
        Some(Slot(self, Default::default()))
    }

    pub(crate) fn snapshot(&self) -> ControllerTiming {
        let offset = |at: &OnceLock<Instant>| micros(*self.dispatch.get()?, *at.get()?);
        let released = self.released.get();
        ControllerTiming {
            started_us: offset(&self.started),
            cooperative_steps: self.steps.load(Ordering::Relaxed),
            cooperative_prefill_us: self.prefill_us.load(Ordering::Relaxed),
            slot_released_us: offset(&self.released),
            cancel_to_release_us: self
                .cancel
                .get()
                .zip(released)
                .and_then(|(&start, &end)| micros(start, end)),
        }
    }
}

#[derive(Debug)]
pub(crate) struct Slot(Arc<ControllerClock>, super::PrefillStats);

impl Slot {
    pub(crate) fn observed(&self) -> bool {
        self.0.dispatch.get().is_some()
    }

    pub(crate) fn priority(&self) -> Option<crate::Priority> {
        self.0.priority.get().map(super::PriorityHandle::get)
    }

    pub(crate) fn resume(&self) -> Option<&super::ResumeRequest> {
        self.0.resume.get().map(Box::as_ref)
    }

    pub(crate) fn step(
        &mut self,
        start: Instant,
        plan: super::SchedulePlan,
        tokens: Option<usize>,
    ) {
        let elapsed = micros(start, Instant::now()).unwrap_or(0);
        self.1.observe(plan, elapsed, tokens);
        self.0.prefill_us.fetch_add(elapsed, Ordering::Relaxed);
        self.0.steps.fetch_add(1, Ordering::Relaxed);
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        let released = Instant::now();
        if self.1.steps != 0 {
            let _ = self.0.prefill.set(Box::new(self.1));
        }
        let _ = self.0.released.set(released);
    }
}
