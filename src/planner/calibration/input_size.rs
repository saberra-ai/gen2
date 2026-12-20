use super::{Calibration, CalibrationKey, HISTORY, Record, WINDOW, ranked};
use serde::{Deserialize, Deserializer, Serialize};
use std::{num::NonZeroU32, time::Duration};

/// Completion time including setup, based on nearby user text lengths.
/// Errors are leave-one-out median absolute percentage errors in basis
/// points, ordered from the older window of 30 replies to the newer one.
#[derive(Clone, Copy, Debug, Serialize, Eq, PartialEq)]
#[non_exhaustive]
pub struct InputSizeEstimate {
    pub completion: Duration,
    /// Number of observations contributing to the local median, including ties.
    pub samples: usize,
    pub baseline_error_bps: [u64; 2],
    pub local_error_bps: [u64; 2],
    /// Median error in basis points when the older window predicts the newer
    /// one, or None if the older window cannot cover every newer input.
    pub forward_error_bps: Option<u64>,
    /// Both windows improved at least 10% and the forward error was below 15%.
    pub applied: bool,
}

impl InputSizeEstimate {
    pub(crate) fn bucket(bytes: usize) -> Option<NonZeroU32> {
        NonZeroU32::new(bytes.div_ceil(16).try_into().ok()?)
    }
}

pub(super) fn deserialize_present_bucket<'de, D: Deserializer<'de>>(
    d: D,
) -> Result<Option<NonZeroU32>, D::Error> {
    NonZeroU32::deserialize(d).map(Some)
}

#[derive(Clone, Copy, Default)]
struct Row {
    bucket: u32,
    us: u64,
}

impl Calibration {
    pub(super) fn input_size_estimate(
        &self,
        key: CalibrationKey,
        bucket: NonZeroU32,
    ) -> Option<InputSizeEstimate> {
        let observations = self.observations(key)?;
        if observations.len() != HISTORY {
            return None;
        }
        let mut rows = [Row::default(); HISTORY];
        for (row, record) in rows.iter_mut().zip(observations) {
            let Record::Reply {
                reply,
                input_bucket: Some(size),
                ..
            } = record
            else {
                return None;
            };
            row.bucket = size.get();
            row.us = reply.duration()?;
        }
        let (older, newer) = rows.split_at_mut(WINDOW);
        let (b0, l0) = score(older)?;
        let (b1, l1) = score(newer)?;
        let forward_error_bps = forward_error(older, newer);
        rows.sort_unstable_by_key(|r| r.us);
        let (us, samples) = local(rows.iter(), bucket.get())?;
        Some(InputSizeEstimate {
            completion: Duration::from_micros(us),
            samples,
            baseline_error_bps: [b0, b1],
            local_error_bps: [l0, l1],
            forward_error_bps,
            applied: improves(b0, l0)
                && improves(b1, l1)
                && forward_error_bps.is_some_and(|error| error < 1500),
        })
    }
}

fn improves(baseline: u64, local: u64) -> bool {
    baseline > 0 && u128::from(local) * 10 <= u128::from(baseline) * 9
}

fn local<'a>(
    by_duration: impl Iterator<Item = &'a Row> + Clone,
    bucket: u32,
) -> Option<(u64, usize)> {
    for radius in [0, 1] {
        let mut nearby = by_duration
            .clone()
            .filter(|r| r.bucket.abs_diff(bucket) <= radius);
        let count = nearby.clone().count();
        if count >= 10 {
            return Some((nearby.nth((count - 1) / 2)?.us, count));
        }
    }
    None
}

fn error_bps(predicted: u64, actual: u64) -> u64 {
    let error = u128::from(predicted.abs_diff(actual)) * 10_000 / u128::from(actual);
    error.try_into().unwrap_or(u64::MAX)
}

fn forward_error(older: &[Row], newer: &[Row]) -> Option<u64> {
    let mut errors = [0; WINDOW];
    for (error, row) in errors.iter_mut().zip(newer) {
        let (prediction, _) = local(older.iter(), row.bucket)?;
        *error = error_bps(prediction, row.us);
    }
    errors.sort_unstable();
    let middle = WINDOW / 2;
    let sum = u128::from(errors[middle - 1]) + u128::from(errors[middle]);
    Some(sum.div_ceil(2) as u64)
}

fn score(window: &mut [Row]) -> Option<(u64, u64)> {
    window.sort_unstable_by_key(|r| r.us);
    let mut baseline = [0; WINDOW];
    let mut nearby = [0; WINDOW];
    for (i, row) in window.iter().enumerate() {
        let mut others = window[..i].iter().chain(&window[i + 1..]);
        let (prediction, _) = local(others.clone(), row.bucket)?;
        baseline[i] = error_bps(others.nth((WINDOW - 2) / 2)?.us, row.us);
        nearby[i] = error_bps(prediction, row.us);
    }
    baseline.sort_unstable();
    nearby.sort_unstable();
    Some((ranked(&baseline, 50), ranked(&nearby, 50)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planning::{CostSample, Measurement, MemoryPeaks};
    use serde_json::json;

    const KEY: CalibrationKey = CalibrationKey {
        environment: [1; 32],
        workload: [2; 32],
        variant: [3; 32],
        context_tokens: 128,
        output_tokens: 8,
        warm: true,
        power_saving: false,
    };

    fn cost(setup_us: u64) -> CostSample {
        CostSample {
            setup_us,
            queue_us: 0,
            first_visible_us: 0,
            remaining_decode_us: 0,
            decode_intervals: 0,
            validation_us: 0,
            peak_bytes: 0,
            energy_microjoules: None,
        }
    }

    fn training(newer_high: u64) -> Calibration {
        let mut table = Calibration::new(1);
        for high in [200, newer_high] {
            for (size, us) in [(1, 100), (3, high)] {
                for _ in 0..WINDOW / 2 {
                    table
                        .record_reply(KEY, cost(us), MemoryPeaks::default(), NonZeroU32::new(size))
                        .unwrap();
                }
            }
        }
        table
    }

    #[test]
    fn size_boundaries_and_integer_scoring() {
        let bucket = |bytes| InputSizeEstimate::bucket(bytes).map(NonZeroU32::get);
        assert_eq!(bucket(0), None);
        assert_eq!(bucket("é".repeat(8).len()), Some(1));
        assert_eq!(bucket(17), Some(2));
        #[cfg(target_pointer_width = "64")]
        assert_eq!(bucket(usize::MAX), None);
        assert_eq!(error_bps(u64::MAX, 1), u64::MAX);
        assert_eq!(error_bps(1, u64::MAX), 9999);
        assert!(improves(10, 9));
        assert!(!improves(0, 0));
        assert!(!improves(u64::MAX, u64::MAX));
        assert!(
            Calibration::new(1)
                .record_reply(KEY, cost(0), MemoryPeaks::default(), NonZeroU32::new(1))
                .is_err()
        );
    }

    #[test]
    fn both_windows_must_improve_and_all_boundary_ties_count() {
        let table = training(200);
        let estimate = |n| table.input_size_estimate(KEY, NonZeroU32::new(n).unwrap());
        let high = estimate(3).unwrap();
        assert_eq!(high.samples, 30);
        assert_eq!(high.completion, Duration::from_micros(200));
        assert_eq!(high.baseline_error_bps, [5000, 5000]);
        assert_eq!(high.local_error_bps, [0, 0]);
        assert!(high.applied);
        let between = estimate(2).unwrap();
        assert_eq!(between.samples, 60);
        assert_eq!(between.completion, Duration::from_micros(100));
        assert!(estimate(5).is_none());
        let flat = training(100)
            .input_size_estimate(KEY, NonZeroU32::MIN)
            .unwrap();
        assert_eq!(flat.baseline_error_bps, [5000, 0]);
        assert!(!flat.applied);
    }

    #[test]
    fn later_slowdown_can_veto_two_locally_accurate_windows() {
        let estimate = training(400)
            .input_size_estimate(KEY, NonZeroU32::MIN)
            .unwrap();
        assert_eq!(estimate.local_error_bps, [0, 0]);
        assert_eq!(estimate.forward_error_bps, Some(2500));
        assert!(!estimate.applied);
        let older = [Row { bucket: 1, us: 85 }; WINDOW];
        let mut newer = [Row { bucket: 2, us: 100 }; WINDOW];
        assert_eq!(forward_error(&older, &newer), Some(1500));
        newer[0].bucket = 3;
        assert_eq!(forward_error(&older, &newer), None);
    }

    #[test]
    fn completion_advice_preserves_the_original_forecast() {
        use crate::planning::{ForecastMiss, GenerationForecast};
        let table = training(200);
        let original = table.reply_forecast(KEY).unwrap();
        let mut preview = GenerationForecast {
            version: 1,
            verified_load: false,
            expected_context: None,
            max_tokens: Some(8),
            outcome: Ok(original),
            size_estimate: None,
        };
        assert!(
            serde_json::to_value(preview)
                .unwrap()
                .get("size_estimate")
                .is_none()
        );
        assert_eq!(
            preview.estimated_completion(),
            Some(original.completion_p50)
        );
        preview.size_estimate = table.input_size_estimate(KEY, NonZeroU32::new(3).unwrap());
        assert_eq!(
            preview.estimated_completion(),
            Some(Duration::from_micros(200))
        );
        assert!(
            !serde_json::to_string(&preview)
                .unwrap()
                .contains("input_bucket")
        );
        assert!(preview.to_string().contains("Input size estimate"));
        preview.size_estimate.as_mut().unwrap().applied = false;
        assert_eq!(
            preview.estimated_completion(),
            Some(Duration::from_micros(100))
        );
        assert_eq!(preview.outcome, Ok(original));
        preview.outcome = Err(ForecastMiss::OutputLimit);
        assert_eq!(preview.estimated_completion(), None);
    }

    #[test]
    fn one_unpredictable_row_or_incomplete_history_blocks_advice() {
        let mut sparse = [Row { bucket: 1, us: 10 }; WINDOW];
        for row in &mut sparse[..10] {
            row.bucket = 4;
        }
        assert_eq!(score(&mut sparse), None);
        sparse.iter_mut().find(|r| r.bucket == 1).unwrap().bucket = 4;
        assert_eq!(score(&mut sparse), Some((0, 0)));
        for m in [
            Measurement::Failed,
            Measurement::Cancelled,
            Measurement::Success(cost(100)),
        ] {
            let mut table = training(200);
            table.record(KEY, m).unwrap();
            assert_eq!(table.input_size_estimate(KEY, NonZeroU32::MIN), None);
            assert!(table.reply_forecast(KEY).is_some());
        }
        let mut table = training(200);
        table
            .record_reply(KEY, cost(100), MemoryPeaks::default(), None)
            .unwrap();
        assert_eq!(table.input_size_estimate(KEY, NonZeroU32::MIN), None);
        table.entries[0].observations.pop_back();
        assert_eq!(table.input_size_estimate(KEY, NonZeroU32::MIN), None);
    }

    #[test]
    fn version_four_requires_valid_bucketed_replies() {
        let mut table = training(200);
        let bytes = table.export().unwrap();
        let loaded = Calibration::import(&bytes, 1).unwrap();
        assert_eq!(loaded.export().unwrap(), bytes);
        let mut archive: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(archive["version"], 4);
        for invalid in [
            json!(0),
            json!(-1),
            json!(1.5),
            json!(null),
            json!(u64::MAX),
        ] {
            archive["entries"][0]["observations"][0]["input_bucket"] = invalid;
            assert!(Calibration::import(&serde_json::to_vec(&archive).unwrap(), 1).is_err());
        }
        archive["entries"][0]["observations"][0]["input_bucket"] = json!(1);
        archive["version"] = json!(3);
        assert!(Calibration::import(&serde_json::to_vec(&archive).unwrap(), 1).is_err());

        for _ in 0..HISTORY {
            table
                .record_reply(KEY, cost(100), MemoryPeaks::default(), None)
                .unwrap();
        }
        let legacy = table.export().unwrap();
        assert_eq!(table.archive_version(), 3);
        assert!(
            !std::str::from_utf8(&legacy)
                .unwrap()
                .contains("input_bucket")
        );
        assert_eq!(
            Calibration::import(&legacy, 1).unwrap().export().unwrap(),
            legacy
        );
        let mut archive: serde_json::Value = serde_json::from_slice(&legacy).unwrap();
        archive["version"] = json!(4);
        assert!(Calibration::import(&serde_json::to_vec(&archive).unwrap(), 1).is_err());
    }
}
