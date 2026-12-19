use super::{Error, Result, Runtime};
use crate::memory::MemoryGovernor;
pub use crate::memory::MemoryPressureLevel as Pressure;
use serde::Serialize;
use std::{
    sync::Mutex,
    time::{Duration, Instant},
};

const MAX_SAMPLE_AGE: Duration = Duration::from_secs(30);
const RECOVERY_DELAY: Duration = Duration::from_secs(5);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize)]
pub enum Thermal {
    Nominal,
    Fair,
    Serious,
    Critical,
}

/// One complete host observation. Omitted fields are unknown.
#[derive(Clone, Copy, Debug)]
pub struct HostSignals {
    pub observed_at: Instant,
    pub pressure: Option<Pressure>,
    pub thermal: Option<Thermal>,
    pub power_saving: Option<bool>,
    pub foreground: Option<bool>,
    pub paused: bool,
}

impl HostSignals {
    pub fn at(observed_at: Instant) -> Self {
        Self {
            observed_at,
            pressure: None,
            thermal: None,
            power_saving: None,
            foreground: None,
            paused: false,
        }
    }

    fn recent(&self, now: Instant) -> bool {
        now.checked_duration_since(self.observed_at)
            .is_some_and(|age| age <= MAX_SAMPLE_AGE)
    }
}

#[derive(Default, Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct HostState {
    pub pressure: Option<Pressure>,
    pub thermal: Option<Thermal>,
    pub power_saving: Option<bool>,
    pub foreground: Option<bool>,
    pub paused: bool,
    pub cooling_down: bool,
}

impl HostState {
    pub fn allows_background(self) -> bool {
        !self.paused
            && self.foreground != Some(false)
            && self.power_saving != Some(true)
            && self.thermal < Some(Thermal::Serious)
            && self.pressure < Some(Pressure::Constrained)
    }
}

#[derive(Default, Debug)]
pub(crate) struct Signals(Mutex<Option<Observation>>);

#[derive(Clone, Copy, Debug)]
struct Observation {
    sample: HostSignals,
    hold: Option<(Pressure, Instant)>,
}

impl Observation {
    fn state(self, now: Instant) -> HostState {
        let s = self.sample;
        if !s.recent(now) {
            return HostState::default();
        }
        let held = self
            .hold
            .filter(|(_, until)| *until > now)
            .map(|(level, _)| level);
        HostState {
            pressure: s.pressure.max(held),
            thermal: s.thermal,
            power_saving: s.power_saving,
            foreground: s.foreground,
            paused: s.paused,
            cooling_down: held > s.pressure,
        }
    }
}

impl Signals {
    pub(crate) fn schedule(&self) -> crate::planning::SchedulePlan {
        self.state(Instant::now()).schedule()
    }

    fn update(&self, sample: HostSignals, now: Instant) -> bool {
        let Ok(mut latest) = self.0.try_lock() else {
            return false;
        };
        if !sample.recent(now)
            || latest.is_some_and(|prev| prev.sample.observed_at >= sample.observed_at)
        {
            return false;
        }
        let mut hold = latest
            .and_then(|prev| prev.hold)
            .filter(|(_, until)| *until > now);
        if let Some(level) = sample.pressure.filter(|p| *p >= Pressure::Constrained)
            && hold.is_none_or(|(prior, _)| level >= prior)
        {
            hold = Some((level, now + RECOVERY_DELAY));
        }
        *latest = Some(Observation { sample, hold });
        true
    }

    fn state(&self, now: Instant) -> HostState {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .map(|o| o.state(now))
            .unwrap_or_default()
    }
}

#[cfg(test)]
pub(crate) fn publish_host_sample(runtime: &super::Runtime, sample: HostSignals) {
    let deadline = Instant::now() + Duration::from_secs(1);
    while !runtime.update_host_signals(sample) {
        assert!(Instant::now() < deadline, "host sample never accepted");
        std::thread::yield_now();
    }
}

impl super::RuntimeInner {
    pub(super) fn governor(&self) -> MemoryGovernor {
        self.config
            .memory_governor()
            .with_host_pressure(self.scheduler.signals.state(Instant::now()).pressure)
    }
}

impl Runtime {
    /// Nonblocking last-value update. Returns false for contention or an out-of-date sample.
    pub fn update_host_signals(&self, sample: HostSignals) -> bool {
        let now = Instant::now();
        let accepted = self.inner.scheduler.signals.update(sample, now);
        if accepted
            && !(Observation { sample, hold: None })
                .state(now)
                .schedule()
                .prewarm_allowed
        {
            self.inner.kv_cache.interrupt_prewarm();
        }
        accepted
    }

    pub fn host_state(&self) -> HostState {
        self.inner.scheduler.signals.state(Instant::now())
    }

    /// Release idle weights on a worker thread after a severe host memory notification.
    pub fn trim_idle(&self) -> Result<usize> {
        let _lock = self
            .inner
            .admission
            .lock()
            .map_err(|_| Error::Load("admission lock poisoned".into()))?;
        if self.inner.governor().pressure() < Pressure::Severe {
            return Ok(0);
        }
        let mut count = 0;
        while let Some(victim) = self.least_recently_used(None) {
            victim.unload()?;
            self.inner
                .evictions
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            count += 1;
        }
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_normal_samples_do_not_extend_cooldown() {
        let signals = Signals::default();
        let t = Instant::now();
        let mut sample = HostSignals::at(t);
        sample.pressure = Some(Pressure::Severe);
        assert!(signals.update(sample, t));
        for seconds in 1..=6 {
            sample.observed_at = t + Duration::from_secs(seconds);
            sample.pressure = Some(Pressure::Normal);
            assert!(signals.update(sample, sample.observed_at));
            let state = signals.state(sample.observed_at);
            assert_eq!(state.cooling_down, seconds < 5);
            assert_eq!(state.allows_background(), seconds >= 5);
        }
        assert_eq!(
            signals.state(t + Duration::from_secs(37)),
            HostState::default()
        );
    }

    #[test]
    fn thermal_schedule_changes_expire_and_never_admit_stale_work() {
        let signals = Signals::default();
        let now = Instant::now();
        let default = signals.state(now).schedule();
        assert!(default.background_allowed && default.prewarm_allowed);
        assert_eq!(default.adaptive_prefill_limit, None);
        let mut sample = HostSignals::at(now);
        sample.thermal = Some(Thermal::Fair);
        assert!(signals.update(sample, now));
        let fair = signals.state(now).schedule();
        assert!(fair.background_allowed && !fair.prewarm_allowed);
        assert_eq!(fair.adaptive_prefill_limit.unwrap().get(), 8);
        let later = now + Duration::from_secs(1);
        sample.observed_at = later;
        sample.thermal = Some(Thermal::Serious);
        assert!(signals.update(sample, later));
        assert!(!signals.update(HostSignals::at(now), later));
        let serious = signals.state(later).schedule();
        assert!(!serious.background_allowed && !serious.prewarm_allowed);
        assert_eq!(serious.adaptive_prefill_limit, fair.adaptive_prefill_limit);
        assert_eq!(
            signals.state(later + Duration::from_secs(31)).schedule(),
            default
        );
    }
}
