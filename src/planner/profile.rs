use super::{
    Calibration, CalibrationKey, CalibrationScope, CalibrationTrial, Estimate, LoadPlan,
    MemoryPeaks, Request, TrialOutcome,
};
use crate::{Error, Result};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
};

const CAPACITY: usize = 128;
const LIMIT: u64 = 1024 + CAPACITY as u64 * 60 * 512;

/// One writer per device and build. Store the directory in private application data.
/// Files contain timing samples and fingerprints, never prompts or generated text.
pub struct DeviceProfile {
    device: String,
    path: PathBuf,
    table: Calibration,
    recovered: bool,
    _lock: File,
}

fn storage(error: std::io::Error) -> Error {
    Error::Load(format!("device profile: {}", error.kind()))
}

impl DeviceProfile {
    /// Include the host release and accelerator driver in driver_build. Change it
    /// when either changes. The runtime adds OS, architecture and hardware identity.
    pub fn open(directory: impl AsRef<Path>, driver_build: &str) -> Result<Self> {
        if driver_build.trim().is_empty() {
            return Err(Error::InvalidRequest(
                "expected an application and driver build".into(),
            ));
        }
        let identity = serde_json::to_vec(&(
            "gen2.device.v1",
            std::env::consts::OS,
            std::env::consts::ARCH,
            crate::hardware::HardwareProfile::cached(),
            env!("CARGO_PKG_VERSION"),
            option_env!("GEN2_LLAMA_REVISION"),
            driver_build,
        ))
        .map_err(|_| Error::InvalidRequest("invalid device identity".into()))?;
        let device = hex::encode(Sha256::digest(&identity));
        let dir = directory.as_ref();
        fs::create_dir_all(dir).map_err(storage)?;
        let path = dir.join(format!("{device}.profile"));
        let lock = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path.with_extension("lock"))
            .map_err(storage)?;
        lock.try_lock().map_err(|error| match error {
            std::fs::TryLockError::WouldBlock => Error::Busy,
            std::fs::TryLockError::Error(e) => storage(e),
        })?;
        let mut recovered = false;
        let table = match File::open(&path) {
            Ok(file) => {
                let mut bytes = vec![];
                file.take(LIMIT + 33)
                    .read_to_end(&mut bytes)
                    .map_err(storage)?;
                let restored = bytes.split_at_checked(32).and_then(|(hash, payload)| {
                    if payload.len() as u64 > LIMIT || Sha256::digest(payload).as_slice() != hash {
                        return None;
                    }
                    Calibration::import(payload, CAPACITY).ok()
                });
                restored.unwrap_or_else(|| {
                    recovered = true;
                    Calibration::new(CAPACITY)
                })
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Calibration::new(CAPACITY),
            Err(e) => return Err(storage(e)),
        };
        Ok(Self {
            device,
            path,
            table,
            recovered,
            _lock: lock,
        })
    }

    /// True if a damaged or incompatible archive was ignored on open.
    pub fn recovered(&self) -> bool {
        self.recovered
    }

    pub fn scope<'a>(&'a self, workload: &'a str) -> CalibrationScope<'a> {
        CalibrationScope {
            device: &self.device,
            workload,
        }
    }

    pub fn measurements(&self) -> &Calibration {
        &self.table
    }

    /// Start a verified trial for actual application work. No synthetic turn is scheduled.
    pub fn trial(&self, request: &Request, workload: &str) -> Result<CalibrationTrial> {
        request.calibration_trial(self.scope(workload))
    }

    /// Commit only terminal observations. Pending trials can be polled again.
    /// If persistence fails the sample stays in memory. Retry with save().
    pub fn record(
        &mut self,
        trial: &mut CalibrationTrial,
        accepted: bool,
        energy_microjoules: Option<u64>,
        peaks: MemoryPeaks,
    ) -> Result<TrialOutcome> {
        let outcome = trial.record(&mut self.table, accepted, energy_microjoules, peaks)?;
        if matches!(outcome, TrialOutcome::Recorded(_)) {
            self.save()?;
        }
        Ok(outcome)
    }

    /// Expose failures and tail latency alongside the forecast. A missing key
    /// or unreliable sample window never supplies a reply-length prediction.
    pub fn forecast(&self, key: CalibrationKey) -> Option<(Estimate, Option<u32>)> {
        let estimate = self.table.estimate(key)?;
        let length = if estimate.failures == 0 && estimate.cancellations == 0 {
            self.table.expected_visible_tokens(key)
        } else {
            None
        };
        Some((estimate, length))
    }

    /// Compare complete replies and require an independent holdout before promotion.
    pub fn plan(
        &self,
        request: &Request,
        workload: &str,
        holdout: &str,
        max_tokens: usize,
    ) -> Result<LoadPlan> {
        request.plan_qualified_replies(&self.table, self.scope(workload), holdout, max_tokens)
    }

    /// Atomically replace the last valid snapshot. Run on a worker after delivery.
    pub fn save(&self) -> Result<()> {
        let bytes = self.table.export()?;
        let directory = self.path.parent().expect("profile has parent");
        let mut temp = tempfile::NamedTempFile::new_in(directory).map_err(storage)?;
        temp.write_all(&Sha256::digest(&bytes)).map_err(storage)?;
        temp.write_all(&bytes).map_err(storage)?;
        temp.as_file().sync_all().map_err(storage)?;
        temp.persist(&self.path).map_err(|e| storage(e.error))?;
        #[cfg(unix)]
        File::open(directory)
            .and_then(|d| d.sync_all())
            .map_err(storage)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planning::{CostSample, Measurement};

    #[test]
    fn matched_forecast_survives_restart_but_never_crosses_driver_or_model_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        let open = |version| DeviceProfile::open(dir.path(), version);
        let mut profile = open("driver-a").unwrap();
        assert!(matches!(open("driver-a"), Err(Error::Busy)));
        let key = CalibrationKey {
            environment: [1; 32],
            variant: [2; 32],
            workload: [3; 32],
            context_tokens: 2048,
            output_tokens: 64,
            warm: false,
            power_saving: false,
        };
        let sample = Measurement::Success(CostSample {
            setup_us: 100,
            queue_us: 10,
            first_visible_us: 4000,
            remaining_decode_us: 3000,
            decode_intervals: 3,
            validation_us: 0,
            peak_bytes: 0,
            energy_microjoules: None,
        });
        for _ in 0..30 {
            profile.table.record(key, sample).unwrap();
        }
        profile.save().unwrap();
        drop(profile);
        let mut profile = open("driver-a").unwrap();
        assert_eq!(profile.forecast(key).unwrap().1, Some(4));
        assert!(
            profile
                .forecast(CalibrationKey {
                    variant: [9; 32],
                    ..key
                })
                .is_none()
        );
        assert!(open("driver-b").unwrap().forecast(key).is_none());
        profile.table.record(key, Measurement::Failed).unwrap();
        assert!(profile.forecast(key).is_none_or(|e| e.1.is_none()));
        fs::write(&profile.path, b"broken").unwrap();
        drop(profile);
        let clean = open("driver-a").unwrap();
        assert!(clean.recovered());
        assert!(clean.forecast(key).is_none());
    }
}
