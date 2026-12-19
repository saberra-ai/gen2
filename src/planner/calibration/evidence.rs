use super::{CostSample, Recommendation, WINDOW, percentile, total_energy};
use serde::Serialize;
use std::fmt;

const GAIN: u8 = 10;
const LIMIT: u8 = 5;

/// Change from the control to the challenger for one lower-is-better metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum CostChange {
    MeetsGain,
    WithinLimit,
    ExceedsLimit,
}

impl CostChange {
    fn between(base: u128, new: u128) -> Self {
        // At most WINDOW u64 readings, including the energy sum.
        if new * 100 <= base * u128::from(100 - GAIN) {
            Self::MeetsGain
        } else if new * 100 <= base * u128::from(100 + LIMIT) {
            Self::WithinLimit
        } else {
            Self::ExceedsLimit
        }
    }
}

/// Aggregates of one variant's successful turns in a comparison window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct WindowCosts {
    pub completion_p95_us: u64,
    /// Serialized as a decimal string so the exact sum survives JSON transport.
    #[serde(serialize_with = "decimal")]
    pub total_energy_microjoules: u128,
}

fn decimal<S: serde::Serializer>(value: &u128, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_str(value)
}

impl WindowCosts {
    fn measure(rows: &[CostSample]) -> Option<Self> {
        Some(Self {
            total_energy_microjoules: total_energy(rows)?,
            completion_p95_us: percentile(rows, |s| s.duration().unwrap(), 95),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct CalibrationWindow {
    pub control: WindowCosts,
    pub challenger: WindowCosts,
    pub latency: CostChange,
    pub energy: CostChange,
}

impl CalibrationWindow {
    pub(super) fn measure(
        left: &[CostSample],
        right: &[CostSample],
    ) -> Result<Self, Recommendation> {
        let (control, challenger) = WindowCosts::measure(left)
            .zip(WindowCosts::measure(right))
            .ok_or(Recommendation::UnmeasuredEnergy)?;
        Ok(Self {
            control,
            challenger,
            latency: CostChange::between(
                control.completion_p95_us.into(),
                challenger.completion_p95_us.into(),
            ),
            energy: CostChange::between(
                control.total_energy_microjoules,
                challenger.total_energy_microjoules,
            ),
        })
    }
}

/// Exact inputs to the cost gate, oldest window first. Contains no device or model keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct CalibrationEvidence {
    pub samples_per_window: usize,
    pub required_gain_percent: u8,
    pub maximum_regression_percent: u8,
    pub windows: [CalibrationWindow; 2],
}

impl CalibrationEvidence {
    pub(super) fn new(windows: [CalibrationWindow; 2]) -> Self {
        Self {
            samples_per_window: WINDOW,
            required_gain_percent: GAIN,
            maximum_regression_percent: LIMIT,
            windows,
        }
    }

    /// The cost gate alone. Request eligibility and ranking still apply.
    pub fn recommendation(&self) -> Recommendation {
        use CostChange::*;
        let latency = self
            .windows
            .iter()
            .all(|w| w.latency == MeetsGain && w.energy != ExceedsLimit);
        let energy = self
            .windows
            .iter()
            .all(|w| w.energy == MeetsGain && w.latency != ExceedsLimit);
        if latency || energy {
            Recommendation::Candidate
        } else {
            Recommendation::KeepControl
        }
    }
}

impl fmt::Display for CalibrationEvidence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Both windows ({} turns per variant) require at least {}% gain on the same metric and at most {}% regression on the other",
            self.samples_per_window, self.required_gain_percent, self.maximum_regression_percent
        )?;
        for (index, w) in self.windows.iter().enumerate() {
            writeln!(
                f,
                "Window {} (control -> challenger)   completion p95 {} -> {} µs ({:?})   total energy {} -> {} µJ ({:?})",
                index + 1,
                w.control.completion_p95_us,
                w.challenger.completion_p95_us,
                w.latency,
                w.control.total_energy_microjoules,
                w.challenger.total_energy_microjoules,
                w.energy
            )?;
        }
        Ok(())
    }
}
