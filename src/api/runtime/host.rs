mod device;
use super::{Error, Result, Runtime};
use crate::memory::MemoryGovernor;
pub use crate::memory::MemoryPressureLevel as Pressure;
pub use device::{DeviceMonitor, DeviceStatus};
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
pub(crate) struct Signals(Mutex<Inputs>);

#[derive(Default, Debug)]
struct Inputs {
    device: Option<Observation>,
    latest: Option<Observation>,
    deferrals: Deferrals,
}

#[derive(Copy, Clone, Debug)]
struct Span {
    start: Instant,
    end: Instant,
}

#[derive(Default, Copy, Clone, Debug)]
struct Deferrals {
    previous: Duration,
    active: Option<Span>,
    pending: Option<Span>,
}

impl Deferrals {
    fn advance(&mut self, now: Instant) {
        if let Some(span) = self.active.filter(|s| s.end <= now) {
            self.previous += span.end - span.start;
            self.active = None;
        }
        if let Some(span) = self.pending.filter(|s| s.start <= now) {
            self.pending = None;
            if span.end <= now {
                self.previous += span.end - span.start;
            } else {
                self.active = Some(span);
            }
        }
    }

    fn insert(&mut self, now: Instant, mut span: Span) -> bool {
        span.start = span.start.max(now);
        if span.end <= span.start || span.end - now > MAX_SAMPLE_AGE {
            return false;
        }
        self.advance(now);
        if let Some(active) = self.active.filter(|s| span.start <= s.end) {
            span.start = active.start;
            span.end = span.end.max(active.end);
        }
        if let Some(pending) = self.pending {
            if span.end >= pending.start && span.start <= pending.end {
                span.start = span.start.min(pending.start);
                span.end = span.end.max(pending.end);
                self.pending = None;
            } else if span.start > now {
                return false;
            }
        }
        if span.start <= now {
            self.active = Some(span);
        } else {
            self.pending = Some(span);
        }
        true
    }

    fn elapsed(mut self, now: Instant) -> Duration {
        self.advance(now);
        self.previous + self.active.map_or(Duration::ZERO, |s| now - s.start)
    }
}

#[derive(Clone, Copy, Debug)]
struct Observation {
    sample: HostSignals,
    hold: Option<(Pressure, Instant)>,
    device_hot_at: Option<Instant>,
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
        // A monitored device needs a quiet interval before restarting
        // background work, then a second interval before prewarming.
        let thermal_floor = self.device_hot_at.and_then(|hot| {
            let elapsed = now.saturating_duration_since(hot);
            if elapsed < RECOVERY_DELAY {
                Some(Thermal::Serious)
            } else if elapsed < RECOVERY_DELAY * 2 {
                Some(Thermal::Fair)
            } else {
                None
            }
        });
        HostState {
            pressure: s.pressure.max(held),
            thermal: s.thermal.max(thermal_floor),
            power_saving: s.power_saving,
            foreground: s.foreground,
            paused: s.paused,
            cooling_down: held > s.pressure || thermal_floor > s.thermal,
        }
    }
}

impl Inputs {
    fn observed(&self, now: Instant) -> HostState {
        let mut state = self.latest.map(|o| o.state(now)).unwrap_or_default();
        if let Some(device) = self.device {
            let observed = device.state(now);
            state.pressure = state.pressure.max(observed.pressure);
            state.thermal = state.thermal.max(observed.thermal);
            state.power_saving = state.power_saving.max(observed.power_saving);
            state.cooling_down |= observed.cooling_down;
        }
        state
    }
}

impl Signals {
    #[cfg(feature = "backend-llamacpp")]
    pub(crate) fn allows_resident_reuse(&self) -> bool {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .observed(Instant::now())
            .schedule()
            .prewarm_allowed
    }

    pub(crate) fn allows_local_start(&self) -> bool {
        self.state(Instant::now()).allows_local_start()
    }

    pub(crate) fn schedule(&self) -> crate::planning::SchedulePlan {
        self.schedule_at(Instant::now()).0
    }

    pub(crate) fn schedule_at(
        &self,
        now: Instant,
    ) -> (crate::planning::SchedulePlan, Option<Instant>) {
        let (state, deferrals, now) = self.snapshot(now);
        let mut plan = state.schedule();
        if let Some(active) = deferrals.active {
            plan.background_deferred = true;
            return (plan, Some(active.end));
        }
        if let Some(pending) = deferrals.pending {
            let available = (pending.start - now).as_micros() as u64;
            plan.next_deferral = Some(pending.start);
            plan.background_window_us = Some(available);
            plan.prewarm_allowed &= available >= crate::planning::PREFILL_TARGET_US;
        }
        (plan, plan.next_deferral)
    }

    fn defer(&self, until: Instant, clock: impl FnOnce() -> Instant) -> bool {
        self.defer_between(None, until, clock)
    }

    fn defer_between(
        &self,
        start: Option<Instant>,
        end: Instant,
        clock: impl FnOnce() -> Instant,
    ) -> bool {
        let Ok(mut inputs) = self.0.try_lock() else {
            return false;
        };
        let now = clock();
        inputs.deferrals.insert(
            now,
            Span {
                start: start.unwrap_or(now),
                end,
            },
        )
    }

    fn deferred_time(&self) -> Duration {
        let inputs = self.0.lock().unwrap_or_else(|p| p.into_inner());
        inputs.deferrals.elapsed(Instant::now())
    }

    pub(crate) fn measure_overlap<T>(&self, track: bool, work: impl FnOnce() -> T) -> (T, u64) {
        if !track {
            return (work(), 0);
        }
        let before = self.deferred_time();
        let result = work();
        let overlap = self.deferred_time().saturating_sub(before);
        (result, overlap.as_micros().try_into().unwrap_or(u64::MAX))
    }

    fn update(&self, sample: HostSignals, now: Instant) -> bool {
        let Ok(mut inputs) = self.0.try_lock() else {
            return false;
        };
        Self::record(&mut inputs.latest, sample, now)
    }

    fn record(latest: &mut Option<Observation>, sample: HostSignals, now: Instant) -> bool {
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
        *latest = Some(Observation {
            sample,
            hold,
            device_hot_at: None,
        });
        true
    }

    fn state(&self, now: Instant) -> HostState {
        self.snapshot(now).0
    }

    fn snapshot(&self, now: Instant) -> (HostState, Deferrals, Instant) {
        let inputs = self.0.lock().unwrap_or_else(|p| p.into_inner());
        let now = now.max(Instant::now());
        let mut state = inputs.observed(now);
        let mut deferrals = inputs.deferrals;
        deferrals.advance(now);
        state.paused |= deferrals.active.is_some();
        (state, deferrals, now)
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
            && !(Observation {
                sample,
                hold: None,
                device_hot_at: None,
            })
            .state(now)
            .schedule()
            .prewarm_allowed
        {
            self.inner.kv_cache.interrupt_prewarm();
        }
        accepted
    }

    /// Defer background work and optional preparation at cooperative boundaries.
    /// The latest deadline wins. This never clears an explicit host pause.
    /// Returns false on contention or for deadlines outside the next 30 seconds.
    /// Foreground work and in-flight native calls may still run.
    pub fn defer_background_until(&self, deadline: Instant) -> bool {
        if !self.inner.scheduler.signals.defer(deadline, Instant::now) {
            return false;
        }
        self.inner.kv_cache.defer_prewarm();
        true
    }

    /// Defer background work at cooperative boundaries from `start` up to,
    /// but excluding, `end`. A past start takes effect on publication.
    /// Touching or overlapping spans merge. One future span can be pending.
    /// Returns false on contention, for a second disjoint future span, for
    /// empty or elapsed spans, or when the end is more than 30 seconds away.
    /// Foreground work and in-flight native calls may still run.
    pub fn defer_background_between(&self, start: Instant, end: Instant) -> bool {
        if !self
            .inner
            .scheduler
            .signals
            .defer_between(Some(start), end, Instant::now)
        {
            return false;
        }
        if start.saturating_duration_since(Instant::now())
            < Duration::from_micros(crate::planning::PREFILL_TARGET_US)
        {
            self.inner.kv_cache.defer_prewarm();
        }
        true
    }

    pub(crate) fn host_schedule(&self) -> crate::planning::SchedulePlan {
        self.inner.scheduler.signals.schedule()
    }

    /// Effective host state. A timed background deferral also sets `paused`.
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
        if governor.pressure() >= Pressure::Constrained || !self.host_schedule().prewarm_allowed {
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

    #[cfg(feature = "backend-llamacpp")]
    #[test]
    fn restrictive_sample_invalidates_a_ready_message_even_during_a_timed_pause() {
        let rt = Runtime::builder().build().unwrap();
        let ready = rt
            .inner
            .kv_cache
            .new_prompt_request(Some(Default::default()));
        ready.stage(20, vec![1, 2]);
        ready.publish_resident();
        assert!(rt.defer_background_until(Instant::now() + Duration::from_secs(10)));
        assert!(ready.owns_suffix());
        let mut pressure = HostSignals::at(Instant::now());
        pressure.pressure = Some(Pressure::Constrained);
        publish_host_sample(&rt, pressure);
        assert_eq!(ready.status(), crate::kv::PromptStatus::Revoked);
        assert_eq!(ready.take_suffix(), None);
    }

    #[test]
    fn upcoming_span_preserves_foreground_sizing_and_wakes_at_both_edges() {
        let signals = Signals::default();
        let now = Instant::now() + Duration::from_secs(60);
        let start = now + Duration::from_millis(16);
        let end = start + Duration::from_millis(4);
        assert!(signals.defer_between(Some(start), end, || now));
        assert!(signals.update(HostSignals::at(now), now));
        let (plan, wake) = signals.schedule_at(now);
        assert_eq!(wake, Some(start));
        assert_eq!(plan.next_deferral, wake);
        assert_eq!(plan.background_window_us, Some(16_000));
        assert!(plan.prewarm_allowed);
        let (near, _) = signals.schedule_at(start - Duration::from_nanos(1));
        assert_eq!(near.background_window_us, Some(0));
        assert!(near.background_allowed && !near.host.paused);
        assert!(!near.prewarm_allowed && !near.background_deferred);
        assert_eq!(near.adaptive_prefill_limit, plan.adaptive_prefill_limit);
        let (during, wake) = signals.schedule_at(start);
        assert_eq!(wake, Some(end));
        assert!(during.background_deferred && during.host.paused);
        assert!(!during.prewarm_allowed && !during.background_allowed);
        assert_eq!(during.background_window_us, None);
        assert_eq!(during.next_deferral, None);
        assert_eq!(
            signals.schedule_at(end),
            (HostState::default().schedule(), None)
        );
    }

    #[test]
    fn elapsed_time_excludes_gaps_and_unpublished_history() {
        let signals = Signals::default();
        let now = Instant::now() + Duration::from_secs(60);
        let at = |ms| now + Duration::from_millis(ms);
        let publish = |ms, start, end| signals.defer_between(Some(at(start)), at(end), || at(ms));
        let elapsed = |ms| {
            signals
                .0
                .lock()
                .unwrap()
                .deferrals
                .elapsed(at(ms))
                .as_millis()
        };
        assert!(!publish(2, 0, 2));
        assert!(!publish(2, 4, 3));
        assert!(!publish(2, 4, 30_003));
        assert!(publish(2, 12, 15));
        assert!(publish(2, 10, 12));
        assert!(!publish(2, 16, 18));
        assert!(publish(2, 0, 5));
        assert!(signals.defer(at(6), || at(3)));
        assert_eq!(elapsed(3), 1);
        assert_eq!(signals.schedule_at(at(3)).1, Some(at(6)));
        assert_eq!(elapsed(8), 4);
        assert_eq!(signals.schedule_at(at(8)).1, Some(at(10)));
        assert!(publish(11, 20, 24));
        assert_eq!(elapsed(11), 5);
        assert!(publish(12, 15, 20));
        assert_eq!(signals.schedule_at(at(12)).1, Some(at(24)));
        assert_eq!(elapsed(12), 6);
        assert_eq!(elapsed(25), 18);
        let _held = signals.0.lock().unwrap();
        assert!(!publish(25, 26, 28));
    }

    #[test]
    fn timed_deferral_counts_the_union_even_between_samples() {
        let signals = Signals::default();
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        assert!(signals.defer(at(8), || start));
        assert!(signals.defer(at(10), || at(5)));
        assert!(signals.defer(at(7), || at(6)));
        assert!(signals.defer(at(28), || at(20)));
        let latest = signals.0.lock().unwrap().deferrals;
        assert_eq!(latest.elapsed(at(20)), Duration::from_millis(10));
        assert_eq!(latest.elapsed(at(22)), Duration::from_millis(12));
        assert_eq!(latest.elapsed(at(30)), Duration::from_millis(18));
    }

    #[test]
    fn timed_deferral_extends_without_replacing_observations() {
        let signals = Signals::default();
        let now = Instant::now() + Duration::from_secs(60);
        let first = now + Duration::from_millis(8);
        let last = now + Duration::from_millis(16);
        assert!(!signals.defer(now, || now));
        assert!(!signals.defer(now + MAX_SAMPLE_AGE + Duration::from_nanos(1), || now));
        assert!(signals.defer(first, || now));
        assert!(signals.defer(last, || now));
        assert!(signals.defer(first, || now));

        let mut sample = HostSignals::at(first);
        sample.pressure = Some(Pressure::Severe);
        assert!(signals.update(sample, first));
        let (plan, wake) = signals.schedule_at(first);
        assert_eq!(wake, Some(last));
        assert!(plan.host.paused && plan.background_deferred);
        assert!(!plan.background_allowed && !plan.prewarm_allowed);
        assert_eq!(plan.host.pressure, sample.pressure);
        assert_eq!(signals.state(first), plan.host);

        let mut recovered = HostSignals::at(last);
        recovered.pressure = Some(Pressure::Normal);
        assert!(signals.update(recovered, last));
        let (plan, wake) = signals.schedule_at(last);
        assert_eq!(wake, None);
        assert!(!plan.host.paused && !plan.background_deferred);
        assert!(plan.host.cooling_down);
        assert!(!plan.background_allowed);
        assert!(signals.state(first + RECOVERY_DELAY).allows_background());
    }

    #[test]
    fn timed_deferral_is_independent_of_pause_and_sample_expiry() {
        let signals = Signals::default();
        let now = Instant::now();
        let later = now + Duration::from_secs(1);
        let mut sample = HostSignals::at(now);
        sample.paused = true;
        assert!(signals.update(sample, now));
        assert!(signals.defer(later, || now));
        assert!(signals.state(later).paused);
        let until = later + MAX_SAMPLE_AGE;
        assert!(signals.defer(until, || later));
        assert!(signals.state(until - Duration::from_nanos(1)).paused);
        assert_eq!(signals.state(until), HostState::default());
        let _held = signals.0.lock().unwrap();
        assert!(!signals.defer(later, || now));
    }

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
        rt.restore(&model).unwrap();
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
