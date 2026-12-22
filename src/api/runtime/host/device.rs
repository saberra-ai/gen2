use super::{HostSignals, Observation, Pressure, Runtime, Signals, Thermal};
use serde::Serialize;
use std::{
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};

/// A device observation. Unsupported sensors return None.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct DeviceStatus {
    pub thermal: Option<Thermal>,
    pub low_power: Option<bool>,
    pub on_battery: Option<bool>,
    pub pressure: Option<Pressure>,
}

impl DeviceStatus {
    /// Poll native sensors without initializing an inference backend.
    pub fn read() -> Self {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            unsafe extern "C" {
                fn gen2_read_power(
                    thermal: *mut i32,
                    saving: *mut i32,
                    battery: *mut i32,
                    pressure: *mut i32,
                );
            }
            let (mut thermal, mut saving, mut battery, mut pressure) = (-1, -1, -1, -1);
            // SAFETY: The linked helper only writes the four caller-owned integers during this call.
            unsafe { gen2_read_power(&mut thermal, &mut saving, &mut battery, &mut pressure) };
            Self {
                thermal: match thermal {
                    0 => Some(Thermal::Nominal),
                    1 => Some(Thermal::Fair),
                    2 => Some(Thermal::Serious),
                    3 => Some(Thermal::Critical),
                    _ => None,
                },
                low_power: (saving >= 0).then_some(saving != 0),
                on_battery: (battery >= 0).then_some(battery != 0),
                pressure: match pressure {
                    1 => Some(Pressure::Normal),
                    2 => Some(Pressure::Constrained),
                    4 => Some(Pressure::Severe),
                    _ => None,
                },
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        Self::default()
    }

    fn signals(self, conserve_battery: bool) -> HostSignals {
        let mut sample = HostSignals::at(Instant::now());
        sample.thermal = self.thermal;
        sample.pressure = self.pressure;
        sample.power_saving = self
            .low_power
            .max(self.on_battery.filter(|_| conserve_battery));
        sample
    }
}

fn record_device(latest: &mut Option<Observation>, sample: HostSignals, now: Instant) {
    let previous = latest.and_then(|s| s.device_hot_at);
    if Signals::record(latest, sample, now)
        && let Some(observation) = latest
    {
        observation.device_hot_at = if sample.thermal >= Some(Thermal::Serious) {
            Some(sample.observed_at)
        } else {
            previous
        };
    }
}

/// Keeps automatic device monitoring active. Drop on a worker to stop and join the monitor.
#[must_use]
pub struct DeviceMonitor {
    signals: Arc<Signals>,
    stop: mpsc::Sender<()>,
    worker: Option<thread::JoinHandle<()>>,
}

impl Drop for DeviceMonitor {
    fn drop(&mut self) {
        let _ = self.stop.send(());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        self.signals
            .0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .device = None;
    }
}

impl Runtime {
    /// Follow device pressure and Apple thermal and power signals on a worker.
    /// Set conserve_battery to suspend opportunistic work whenever macOS reports battery power.
    /// Application signals stay independent. The more restrictive value wins.
    pub fn monitor_device(&self, conserve_battery: bool) -> crate::Result<DeviceMonitor> {
        let signals = self.inner.scheduler.signals.clone();
        let sample = DeviceStatus::read().signals(conserve_battery);
        {
            let mut inputs = signals.0.lock().unwrap_or_else(|p| p.into_inner());
            if inputs.device.is_some() {
                return Err(crate::Error::Busy);
            }
            record_device(&mut inputs.device, sample, Instant::now());
        }
        let weak = Arc::downgrade(&self.inner);
        let (stop, rx) = mpsc::channel();
        let mut guard = DeviceMonitor {
            signals,
            stop,
            worker: None,
        };
        guard.worker = Some(
            thread::Builder::new()
                .name("gen2-device".into())
                .spawn(move || {
                    let mut trimmed = false;
                    loop {
                        let Some(inner) = weak.upgrade() else { break };
                        let rt = Runtime { inner };
                        let mut status = DeviceStatus::read();
                        status.pressure = status
                            .pressure
                            .max(Some(rt.inner.config.memory_governor().pressure()));
                        let sample = status.signals(conserve_battery);
                        let signals = &rt.inner.scheduler.signals;
                        {
                            let mut inputs = signals.0.lock().unwrap_or_else(|p| p.into_inner());
                            record_device(&mut inputs.device, sample, Instant::now());
                        }
                        let host = rt.host_state();
                        if !host.schedule().prewarm_allowed {
                            rt.inner.kv_cache.interrupt_prewarm();
                        }
                        if host.pressure >= Some(Pressure::Constrained) {
                            trimmed |= rt.trim_idle().is_ok();
                        } else if trimmed
                            && host.schedule().prewarm_allowed
                            && rt.resume_kv_cache().unwrap_or(false)
                        {
                            trimmed = false;
                        }
                        drop(rt);
                        if !matches!(
                            rx.recv_timeout(Duration::from_secs(2)),
                            Err(mpsc::RecvTimeoutError::Timeout)
                        ) {
                            break;
                        }
                    }
                })
                .map_err(|e| crate::Error::Load(format!("device monitor: {e}")))?,
        );
        Ok(guard)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sustained_heat_restarts_background_before_prewarming() {
        let start = Instant::now();
        let mut latest = None;
        for (seconds, level) in [
            (0, Thermal::Serious),
            (4, Thermal::Critical),
            (6, Thermal::Nominal),
            (8, Thermal::Nominal),
        ] {
            let now = start + Duration::from_secs(seconds);
            let mut sample = HostSignals::at(now);
            sample.thermal = Some(level);
            record_device(&mut latest, sample, now);
        }
        let state = |secs| latest.unwrap().state(start + Duration::from_secs(secs));
        assert!(state(8).cooling_down);
        assert!(!state(8).allows_background());
        assert!(state(9).allows_background());
        assert!(!state(9).schedule().prewarm_allowed);
        assert!(state(14).schedule().prewarm_allowed);
        assert!(!state(14).cooling_down);
    }

    #[test]
    fn battery_saver_is_optional_and_cannot_cancel_low_power_mode() {
        let mut status = DeviceStatus {
            on_battery: Some(true),
            ..Default::default()
        };
        assert_eq!(status.signals(false).power_saving, None);
        assert_eq!(status.signals(true).power_saving, Some(true));
        status.low_power = Some(true);
        status.on_battery = Some(false);
        assert_eq!(status.signals(true).power_saving, Some(true));
    }

    #[test]
    fn monitor_lifetime_preserves_app_pause_and_stops_on_drop() {
        let rt = Runtime::builder().build().unwrap();
        let mut host = HostSignals::at(Instant::now());
        host.paused = true;
        host.thermal = Some(Thermal::Critical);
        assert!(rt.update_host_signals(host));
        let monitor = rt.monitor_device(false).unwrap();
        assert!(matches!(rt.monitor_device(false), Err(crate::Error::Busy)));
        assert!(rt.host_state().paused);
        assert_eq!(rt.host_state().thermal, Some(Thermal::Critical));
        drop(monitor);
        assert!(rt.host_state().paused);
        drop(rt.monitor_device(false).unwrap());
    }
}

/// Process energy sampled around a workload. Includes other threads in the
/// host application. Unsupported systems and unavailable counters return None.
#[derive(Debug, Clone, Copy)]
pub struct ProcessEnergy(u64);

impl ProcessEnergy {
    pub fn sample() -> Option<Self> {
        #[cfg(target_os = "macos")]
        {
            unsafe extern "C" {
                fn gen2_process_energy_nj() -> u64;
            }
            // SAFETY: the shim takes no inputs and owns its rusage buffer.
            let reading = unsafe { gen2_process_energy_nj() };
            (reading != 0).then_some(Self(reading))
        }
        #[cfg(not(target_os = "macos"))]
        None
    }

    pub fn elapsed_microjoules(self) -> Option<u64> {
        let delta = Self::sample()?.0.checked_sub(self.0)?;
        (delta > 0).then(|| delta.div_ceil(1000))
    }

    pub fn microjoules_per_token(self, generated: u32) -> Option<f64> {
        let count = std::num::NonZeroU32::new(generated)?;
        Some(self.elapsed_microjoules()? as f64 / f64::from(count.get()))
    }
}
