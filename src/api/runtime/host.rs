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
    /// Whether host pressure permits starting foreground work on a local model.
    /// Loading weights and reserving memory still require admission.
    pub fn allows_local_start(self) -> bool {
        self.pressure != Some(Pressure::Emergency)
    }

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
    pub(crate) fn allows_local_start(&self) -> bool {
        self.state(Instant::now()).allows_local_start()
    }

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
    publish_until_accepted(|| runtime.update_host_signals(sample));
}

#[cfg(test)]
fn publish_until_accepted(mut update: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(1);
    while !update() {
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

    /// Re-admit a suspended snapshot cache without evicting models. Returns false
    /// if already active, disabled, still draining or deferred by host pressure.
    pub fn resume_kv_cache(&self) -> Result<bool> {
        let _lock = self
            .inner
            .admission
            .lock()
            .map_err(|_| Error::Load("admission lock poisoned".into()))?;
        let Some(requested_mb) = self.inner.kv_cache.resume_charge_mb() else {
            return Ok(false);
        };
        let governor = self.inner.governor();
        if governor.pressure() >= Pressure::Constrained
            || !self.host_state().schedule().prewarm_allowed
        {
            return Ok(false);
        }
        if !Self::check_admission(&self.admission_ledger()?, requested_mb, &governor).allows() {
            return Err(Error::ResourceLimit { requested_mb });
        }
        Ok(self.inner.kv_cache.resume())
    }

    /// Suspend scoped snapshots under constrained pressure. Under severe pressure
    /// also unload idle models. Call from a worker. Returns the model count.
    pub fn trim_idle(&self) -> Result<usize> {
        let _lock = self
            .inner
            .admission
            .lock()
            .map_err(|_| Error::Load("admission lock poisoned".into()))?;
        let pressure = self.inner.governor().pressure();
        if pressure >= Pressure::Constrained {
            self.inner.kv_cache.suspend();
        }
        if pressure < Pressure::Severe {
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
    fn pressure_blocks_preload_after_controller_idle_unload() {
        let rt = Runtime::new().unwrap();
        let model = rt.scripted_in(crate::test_support::Script::new(), 512);
        let mut sample = HostSignals::at(Instant::now());
        sample.pressure = Some(Pressure::Constrained);
        publish_host_sample(&rt, sample);
        rt.preload(&model).unwrap();
        model.loaded().engine.unload_model().unwrap();
        assert!(matches!(rt.preload(&model), Err(Error::Busy)));
        assert!(!model.loaded().engine.is_model_loaded());
        assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(0));
        rt.restore(model.id(), model.loaded()).unwrap();
        assert!(model.loaded().engine.is_model_loaded());
        assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(512));
    }

    #[test]
    fn pressure_blocks_snapshot_writes_before_worker_trim() {
        let dir = tempfile::tempdir().unwrap();
        let rt = Runtime::builder()
            .kv_cache(
                crate::kv::KvCachePolicy::memory("scope", 1 << 20)
                    .with_shared_prompts()
                    .with_disk(dir.path(), 1 << 20),
            )
            .build()
            .unwrap();
        let cache = rt.inner.kv_cache.for_model();
        let generation = cache.generation().unwrap();
        let model = [1; 32];
        let then = Instant::now() - RECOVERY_DELAY - Duration::from_secs(1);
        let mut sample = HostSignals::at(then);
        sample.pressure = Some(Pressure::Constrained);
        cache.save(model, "a", generation, 64, |_| {
            publish_until_accepted(|| rt.inner.scheduler.signals.update(sample, then));
            Some(bytes::Bytes::from_static(b"discard me"))
        });
        assert_eq!(rt.kv_cache_stats().saves, 0);
        assert_eq!(dir.path().read_dir().unwrap().count(), 0);
        cache.save(model, "b", generation, 64, |_| {
            panic!("copied under pressure")
        });
        #[cfg(feature = "backend-llamacpp")]
        cache
            .prompts(model)
            .unwrap()
            .capture([3; 32], 64, Duration::from_secs(1), |_| {
                panic!("copied shared prompt")
            });
        let stats = rt.kv_cache_stats();
        assert_eq!(stats.memory_bytes, 0);
        assert_eq!(stats.misses, 0);
        assert_eq!(
            stats.skipped_saves,
            2 + u64::from(cfg!(feature = "backend-llamacpp"))
        );
        assert!(stats.enabled && !stats.suspended);
        sample.pressure = Some(Pressure::Normal);
        sample.observed_at = Instant::now();
        publish_host_sample(&rt, sample);
        cache.save(model, "a", generation, 64, |_| {
            Some(bytes::Bytes::from_static(b"keep me"))
        });
        assert_eq!(rt.kv_cache_stats().saves, 1);
    }

    #[test]
    fn pressure_trim_preserves_idle_models_until_severe_and_never_evicts_to_resume() {
        let rt = Runtime::builder()
            .kv_cache(crate::kv::KvCachePolicy::memory("scope", 8 << 20))
            .resident_memory_budget_mb(512)
            .build()
            .unwrap();
        let script = crate::test_support::Script::new();
        let _model = rt.scripted_in(script.clone(), 504);
        let signals = &rt.inner.scheduler.signals;
        let then = Instant::now() - Duration::from_secs(10);
        let mut sample = HostSignals::at(then);
        sample.pressure = Some(Pressure::Constrained);
        publish_until_accepted(|| signals.update(sample, then));
        assert_eq!(rt.trim_idle().unwrap(), 0);
        assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(504));
        let work = rt.reserve_working_memory(1).unwrap();
        sample.observed_at = Instant::now();
        sample.pressure = Some(Pressure::Normal);
        publish_host_sample(&rt, sample);
        assert!(matches!(
            rt.resume_kv_cache(),
            Err(Error::ResourceLimit { requested_mb: 8 })
        ));
        assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(505));
        assert!(rt.kv_cache_stats().suspended);
        assert_eq!(script.count("unload_model"), 0);
        drop(work);
        assert!(rt.resume_kv_cache().unwrap());
        assert!(!rt.resume_kv_cache().unwrap());
        assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(512));
        sample.observed_at = Instant::now();
        sample.pressure = Some(Pressure::Severe);
        publish_host_sample(&rt, sample);
        assert_eq!(rt.trim_idle().unwrap(), 1);
        assert_eq!(rt.trim_idle().unwrap(), 0);
        assert_eq!(script.count("unload_model"), 1);
        assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(0));
    }

    #[test]
    fn cache_suspension_readmission_and_host_reservation_cannot_both_spend_the_same_capacity() {
        use std::sync::Barrier;
        let rt = Runtime::builder()
            .kv_cache(crate::kv::KvCachePolicy::memory("scope", 8 << 20))
            .resident_memory_budget_mb(8)
            .build()
            .unwrap();
        for _ in 0..16 {
            rt.inner.kv_cache.suspend();
            let start = Barrier::new(2);
            std::thread::scope(|scope| {
                let worker = scope.spawn(|| {
                    start.wait();
                    rt.reserve_working_memory(8)
                });
                start.wait();
                let result = rt.resume_kv_cache();
                let work = worker.join().unwrap();
                assert!(matches!(
                    (&result, &work),
                    (Ok(true), Err(Error::ResourceLimit { .. }))
                        | (Err(Error::ResourceLimit { .. }), Ok(_))
                ));
                assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(8));
            });
        }
        rt.disable_kv_cache();
        assert!(!rt.resume_kv_cache().unwrap());
        assert_eq!(rt.admission_ledger().unwrap().total_mb, Some(0));
    }

    #[test]
    fn emergency_blocks_local_starts_through_cooldown() {
        let signals = Signals::default();
        let now = Instant::now();
        assert!(signals.state(now).allows_local_start());
        let mut emergency = HostSignals::at(now);
        emergency.pressure = Some(Pressure::Emergency);
        assert!(signals.update(emergency, now));
        assert!(!signals.state(now).allows_local_start());
        assert!(
            signals
                .state(now + MAX_SAMPLE_AGE + Duration::from_millis(1))
                .allows_local_start()
        );
        let later = now + Duration::from_secs(1);
        let mut severe = HostSignals::at(later);
        severe.pressure = Some(Pressure::Severe);
        assert!(signals.update(severe, later));
        assert!(!signals.state(later).allows_local_start());
        let recovered = signals.state(now + RECOVERY_DELAY);
        assert_eq!(recovered.pressure, Some(Pressure::Severe));
        assert!(recovered.allows_local_start());
        assert!(!recovered.allows_background());
    }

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
