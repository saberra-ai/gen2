use gen2::planning::{Calibration, CalibrationKey, CostSample, Measurement, Recommendation};

fn key(id: u8) -> CalibrationKey {
    CalibrationKey {
        environment: [1; 32],
        workload: [2; 32],
        variant: [id; 32],
        context_tokens: 4096,
        output_tokens: 128,
        warm: true,
        power_saving: false,
    }
}

fn sample(us: u64, energy: Option<u64>) -> Measurement {
    Measurement::Success(CostSample {
        setup_us: 1000,
        queue_us: 300,
        first_visible_us: 10000,
        remaining_decode_us: us - 11300,
        decode_intervals: 127,
        validation_us: 0,
        peak_bytes: 1024,
        energy_microjoules: energy,
    })
}

#[test]
fn calibration_is_bounded_versioned_and_requires_two_good_windows() {
    let mut table = Calibration::new(2);
    for _ in 0..59 {
        table.record(key(0), sample(100000, Some(100))).unwrap();
        table.record(key(1), sample(85000, Some(105))).unwrap();
    }
    assert_eq!(
        table.compare(key(0), key(1)),
        Recommendation::InsufficientEvidence
    );
    table.record(key(0), sample(100000, Some(100))).unwrap();
    table.record(key(1), sample(85000, Some(105))).unwrap();
    assert_eq!(table.compare(key(0), key(1)), Recommendation::Candidate);
    let costs = table.estimate(key(1)).unwrap();
    assert_eq!(costs.p95_us, 85000);
    assert_eq!(costs.costs.first_visible.as_micros(), 11300);
    assert_eq!(costs.successes, 60);
    let mut changed = key(1);
    changed.environment = [4; 32];
    assert!(table.estimate(changed).is_none());
    assert_eq!(table.compare(key(0), changed), Recommendation::Incompatible);
    let data = table.export().unwrap();
    let mut restored = Calibration::import(&data, 2).unwrap();
    assert_eq!(restored.estimate(key(1)), Some(costs));
    assert!(Calibration::import(br#"{"version":2,"entries":[]}"#, 2).is_err());
    restored.record(key(2), Measurement::Failed).unwrap();
    assert!(restored.estimate(key(0)).is_none());
    restored.reset();
    assert!(restored.estimate(key(1)).is_none());
}

#[test]
fn missed_tasks_and_cost_regressions_veto_switches() {
    for (energy, expected) in [
        (None, Recommendation::UnmeasuredEnergy),
        (Some(106), Recommendation::KeepControl),
    ] {
        let mut table = Calibration::new(2);
        for _ in 0..60 {
            table.record(key(0), sample(100000, Some(100))).unwrap();
            table.record(key(1), sample(85000, energy)).unwrap();
        }
        assert_eq!(table.compare(key(0), key(1)), expected);
        table.record(key(1), Measurement::Failed).unwrap();
        table.record(key(1), Measurement::Cancelled).unwrap();
        assert_eq!(table.compare(key(0), key(1)), Recommendation::Unreliable);
        let estimate = table.estimate(key(1)).unwrap();
        assert_eq!((estimate.failures, estimate.cancellations), (1, 1));
    }
}
