use gen2::planning::{
    Calibration, CalibrationKey, CostChange, CostSample, Measurement, Recommendation,
};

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

#[test]
fn validation_is_charged_once_to_completion_and_never_to_first_visible() {
    let mut table = Calibration::new(1);
    let Measurement::Success(mut observation) = sample(11300 + 127 * 300, None) else {
        unreachable!()
    };
    observation.validation_us = 7_500;
    table
        .record(key(0), Measurement::Success(observation))
        .unwrap();
    let estimate = table.estimate(key(0)).unwrap();
    assert_eq!(estimate.costs.first_visible.as_micros(), 11_300);
    assert_eq!(estimate.expected_duration(128).unwrap().as_micros(), 56_900);
    assert_eq!(estimate.expected_duration(1).unwrap().as_micros(), 18_800);
    assert_eq!(estimate.p95_us, 56_900);
}

#[test]
fn decode_forecast_is_frozen_before_the_last_measured_launch() {
    for (index, data) in [
        include_str!("../benches/results/embedded/qwen-series.json"),
        include_str!("../benches/results/embedded/llama-series.json"),
    ]
    .into_iter()
    .enumerate()
    {
        let run: serde_json::Value = serde_json::from_str(data).unwrap();
        let launches = run["launches"].as_array().unwrap();
        let (last, training) = launches.split_last().unwrap();
        let mut table = Calibration::new(1);
        let mut profile = key(index as u8);
        profile.context_tokens = 2048;
        hex::decode_to_slice(run["artifact"].as_str().unwrap(), &mut profile.variant).unwrap();
        let decode = |m: &serde_json::Value| {
            assert_eq!(m["decode_intervals"], 127);
            m["embedded_us"].as_u64().filter(|n| *n > 0).unwrap()
        };
        for launch in training {
            for row in launch.as_array().unwrap() {
                table
                    .record(
                        profile,
                        Measurement::Success(CostSample {
                            setup_us: 0,
                            queue_us: 0,
                            first_visible_us: 0,
                            remaining_decode_us: decode(row),
                            decode_intervals: 127,
                            validation_us: 0,
                            peak_bytes: 0,
                            energy_microjoules: None,
                        }),
                    )
                    .unwrap();
            }
        }
        let estimate = table.estimate(profile).unwrap();
        assert_eq!(estimate.successes, 60);
        let predicted = estimate.expected_duration(128).unwrap().as_micros() as u64;
        let mut errors: Vec<f64> = last
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                let actual = decode(row);
                100.0 * actual.abs_diff(predicted) as f64 / actual as f64
            })
            .collect();
        errors.sort_by(f64::total_cmp);
        assert_eq!(errors.len(), 34);
        let median = (errors[16] + errors[17]) / 2.0;
        let (expected, error) = [(475234, 7.23), (1790827, 9.10)][index];
        assert_eq!(predicted, expected);
        assert!((median - error).abs() < 0.005);
        println!(
            "{} predicted {predicted} us, median absolute percentage error {median:.2}% (34/34)",
            run["artifact"]
        );
    }
}

#[test]
fn energy_thresholds_use_exact_window_totals_before_rounding_for_display() {
    // Equal-sized windows let us compare totals without losing a microjoule.
    let compare = |control: u64, candidate: u64, duration| {
        let mut table = Calibration::new(2);
        for i in 0..60 {
            for (variant, time, total) in [(0, 100_000, control), (1, duration, candidate)] {
                let energy = total / 30 + u64::from(i % 30 < total % 30);
                table
                    .record(key(variant), sample(time, Some(energy)))
                    .unwrap();
            }
        }
        let evidence = table.placement_evidence(key(0), key(1)).unwrap();
        assert_eq!(evidence.samples_per_window, 30);
        assert_eq!(evidence.required_gain_percent, 10);
        assert_eq!(evidence.maximum_regression_percent, 5);
        for w in evidence.windows {
            assert_eq!(w.control.total_energy_microjoules, u128::from(control));
            assert_eq!(w.challenger.total_energy_microjoules, u128::from(candidate));
            assert_eq!(w.challenger.completion_p95_us, duration);
        }
        assert_eq!(evidence.recommendation(), table.compare(key(0), key(1)));
        evidence.recommendation()
    };
    // A fast variant may spend at most 5% more energy.
    assert_eq!(compare(3001, 3152, 85_000), Recommendation::KeepControl);
    assert_eq!(compare(3000, 3150, 85_000), Recommendation::Candidate);
    assert_eq!(compare(3000, 3151, 85_000), Recommendation::KeepControl);
    // At identical latency the saving must be at least 10%.
    assert_eq!(compare(3299, 2970, 100_000), Recommendation::KeepControl);
    assert_eq!(compare(3300, 2970, 100_000), Recommendation::Candidate);

    let mut table = Calibration::new(2);
    for _ in 0..60 {
        table
            .record(key(0), sample(100_000, Some(u64::MAX)))
            .unwrap();
        table
            .record(key(1), sample(90_000, Some(u64::MAX)))
            .unwrap();
    }
    assert_eq!(table.compare(key(0), key(1)), Recommendation::Candidate);
    let evidence = table.placement_evidence(key(0), key(1)).unwrap();
    let value = serde_json::to_value(evidence).unwrap();
    assert_eq!(
        value["windows"][0]["control"]["total_energy_microjoules"],
        (u128::from(u64::MAX) * 30).to_string()
    );
    assert_eq!(
        table.estimate(key(1)).unwrap().costs.energy_microjoules,
        Some(u64::MAX)
    );
}

#[test]
fn visible_length_requires_matched_successes_and_ignores_the_ceiling() {
    let mut table = Calibration::new(1);
    let profile = key(1);
    let Measurement::Success(mut row) = sample(90_000, None) else {
        unreachable!()
    };
    for i in 0..29 {
        row.decode_intervals = if i < 15 { 13 } else { 63 };
        table.record(profile, Measurement::Success(row)).unwrap();
    }
    table.record(profile, Measurement::Failed).unwrap();
    table.record(profile, Measurement::Cancelled).unwrap();
    assert_eq!(table.expected_visible_tokens(profile), None);
    table.record(profile, Measurement::Success(row)).unwrap();
    assert_eq!(table.expected_visible_tokens(profile), Some(14));
    assert_eq!(table.expected_visible_tokens(key(2)), None);
    let restored = Calibration::import(&table.export().unwrap(), 1).unwrap();
    assert_eq!(restored.expected_visible_tokens(profile), Some(14));
    row.decode_intervals = u32::MAX;
    table.record(profile, Measurement::Success(row)).unwrap();
    assert_eq!(table.expected_visible_tokens(profile), None);
}

#[test]
fn scoped_memory_follows_the_profile_window_and_legacy_peaks_remain_unscoped() {
    use gen2::planning::MemoryPeaks;
    let mut table = Calibration::new(1);
    let profile = key(1);
    let Measurement::Success(cost) = sample(90_000, Some(50)) else {
        unreachable!()
    };
    table.record(profile, Measurement::Success(cost)).unwrap();
    let legacy = table.export().unwrap();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&legacy).unwrap()["version"],
        1
    );
    let mut table = Calibration::import(&legacy, 1).unwrap();
    assert_eq!(table.memory_peaks(profile), None);
    let managed = MemoryPeaks {
        managed_bytes: Some(2_000),
        process_bytes: None,
    };
    let process = MemoryPeaks {
        managed_bytes: None,
        process_bytes: Some(5_000),
    };
    table.record_with_memory(profile, cost, managed).unwrap();
    table.record_with_memory(profile, cost, process).unwrap();
    let data = table.export().unwrap();
    let mut encoded: serde_json::Value = serde_json::from_slice(&data).unwrap();
    assert_eq!(encoded["version"], 2);
    encoded["version"] = 1.into();
    assert!(Calibration::import(&serde_json::to_vec(&encoded).unwrap(), 1).is_err());
    let mut table = Calibration::import(&data, 1).unwrap();
    assert_eq!(
        table.memory_peaks(profile),
        Some(MemoryPeaks {
            managed_bytes: managed.managed_bytes,
            process_bytes: process.process_bytes
        })
    );
    assert_eq!(table.estimate(profile).unwrap().successes, 3);
    for _ in 0..59 {
        table.record(profile, Measurement::Cancelled).unwrap();
    }
    assert_eq!(table.memory_peaks(profile), Some(process));
    table.record(profile, Measurement::Failed).unwrap();
    assert_eq!(table.memory_peaks(profile), None);
    let expired = table.export().unwrap();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&expired).unwrap()["version"],
        1
    );
    assert!(
        table
            .record_with_memory(profile, cost, MemoryPeaks::default())
            .is_err()
    );
    assert_eq!(table.export().unwrap(), expired);
    let restored = Calibration::import(&expired, 1).unwrap();
    assert_eq!(restored.export().unwrap(), expired);
    table.reset();
    assert_eq!(
        table.export().unwrap(),
        Calibration::new(1).export().unwrap()
    );
}

#[test]
fn sampling_tracks_managed_high_water_across_reservation_release() {
    let runtime = gen2::Runtime::builder()
        .resident_memory_budget_mb(4096)
        .build()
        .unwrap();
    let mut peaks = gen2::planning::MemoryPeaks::default();
    peaks.sample(&runtime).unwrap();
    assert_eq!(peaks.managed_bytes, Some(0));
    let first = runtime.reserve_working_memory(1).unwrap();
    let second = runtime.reserve_working_memory(2).unwrap();
    assert!(runtime.reserve_working_memory(4096).is_err());
    peaks.sample(&runtime).unwrap();
    let high = peaks;
    assert_eq!(high.managed_bytes, Some(3 * 1024 * 1024));
    drop((first, second));
    peaks.sample(&runtime).unwrap();
    assert_eq!(runtime.admission_ledger().unwrap().total_mb, Some(0));
    assert_eq!(peaks.managed_bytes, high.managed_bytes);
    assert!(peaks.process_bytes >= high.process_bytes);
}

#[test]
fn prepared_writing_keeps_the_wait_after_first_text() {
    #[derive(serde::Deserialize)]
    struct Row {
        prepared: bool,
        pair: usize,
        cost: CostSample,
    }

    for (model, median, p95) in [("qwen", 56_082, 71_287), ("llama", 170_952, 228_915)] {
        let mut table = Calibration::new(1);
        let key = CalibrationKey {
            output_tokens: 16,
            ..key(5)
        };
        for launch in 1..=2 {
            let file = format!(
                "benches/results/embedded/latency/resident/message/forecast/{model}-{launch}.jsonl"
            );
            for record in std::fs::read_to_string(file).unwrap().lines() {
                let row: Row = serde_json::from_str(record).unwrap();
                if row.prepared && row.pair >= 30 {
                    assert_eq!(row.cost.decode_intervals, 15);
                    table.record(key, Measurement::Success(row.cost)).unwrap();
                }
            }
        }
        let measured = table.turn_forecast(key).unwrap();
        assert_eq!(measured.successes, 30);
        assert_eq!(measured.after_first_p50.as_micros(), median);
        assert_eq!(measured.after_first_p95.as_micros(), p95);
        let counts = table
            .deadline_report(
                key,
                std::time::Duration::from_millis(10),
                std::time::Duration::from_millis(100),
            )
            .unwrap();
        let completed = if model == "qwen" { 30 } else { 0 };
        assert_eq!(counts.from_dispatch.first_visible, 30);
        assert_eq!(counts.from_dispatch.completion, completed);
        assert_eq!(counts.from_dispatch.both, completed);
        assert_eq!(counts.after_first_over_budget, 30 - completed);
        let json = serde_json::to_value(measured).unwrap();
        assert_eq!(json["after_first_p95"]["nanos"], (p95 * 1000) as u64);
    }
}

#[test]
fn empirical_completion_keeps_each_reply_together_even_without_a_second_token() {
    let key = CalibrationKey {
        output_tokens: 1,
        ..key(5)
    };
    let mut table = Calibration::new(1);
    table.record(key, Measurement::Failed).unwrap();
    table.record(key, Measurement::Cancelled).unwrap();
    for i in 0..30 {
        assert!(table.reply_forecast(key).is_none());
        // Slow starts and slow stops occur on different turns. Summing
        // percentiles of stages would invent a turn that never occurred.
        let (first_visible_us, remaining_decode_us) = if i < 3 { (80, 10) } else { (20, 50) };
        table
            .record(
                key,
                Measurement::Success(CostSample {
                    setup_us: 3,
                    queue_us: 7,
                    first_visible_us,
                    remaining_decode_us,
                    decode_intervals: 0,
                    validation_us: 12,
                    peak_bytes: 0,
                    energy_microjoules: None,
                }),
            )
            .unwrap();
    }
    let timing = table.reply_forecast(key).unwrap();
    assert_eq!(
        (timing.successes, timing.failures, timing.cancellations),
        (30, 1, 1)
    );
    assert_eq!(timing.first_visible_p50.as_micros(), 30);
    assert_eq!(timing.first_visible_p95.as_micros(), 90);
    assert_eq!(timing.after_first_p50.as_micros(), 62);
    assert_eq!(timing.after_first_p95.as_micros(), 62);
    assert_eq!(timing.completion_p50.as_micros(), 92);
    assert_eq!(timing.completion_p95.as_micros(), 112);
    assert_eq!(table.estimate(key).unwrap().p95_us, 112);
    assert_eq!(
        Calibration::import(&table.export().unwrap(), 1)
            .unwrap()
            .reply_forecast(key),
        Some(timing)
    );
    assert!(
        table
            .reply_forecast(CalibrationKey { warm: false, ..key })
            .is_none()
    );
    for _ in 0..31 {
        table.record(key, Measurement::Failed).unwrap();
    }
    assert!(table.reply_forecast(key).is_none());
}

#[test]
fn placement_comparison_needs_the_full_cost_of_each_cold_load() {
    use Recommendation::*;
    let warm = key(1);
    let cold = CalibrationKey {
        warm: false,
        ..key(2)
    };
    let build = |setup, missing| {
        let mut table = Calibration::new(2);
        for i in 0..60 {
            table.record(warm, sample(100_000, Some(100))).unwrap();
            let Measurement::Success(mut row) = sample(60_000, Some(100)) else {
                unreachable!()
            };
            row.setup_us = if missing == Some(i) { 0 } else { setup };
            table.record(cold, Measurement::Success(row)).unwrap();
        }
        table
    };
    let table = build(20_000, None);
    assert_eq!(table.compare(warm, cold), Incompatible);
    assert_eq!(table.compare_placement(warm, cold), Candidate);
    assert_eq!(table.compare_placement(cold, warm), KeepControl);
    assert_eq!(table.estimate(cold).unwrap().p95_us, 79_000);

    let slower = build(70_000, None);
    assert_eq!(slower.compare_placement(warm, cold), KeepControl);
    assert_eq!(slower.compare_placement(cold, warm), Candidate);
    for index in [0, 59] {
        let incomplete = build(20_000, Some(index));
        assert_eq!(
            incomplete.compare_placement(warm, cold),
            InsufficientEvidence
        );
        assert_eq!(
            incomplete.compare_placement(cold, warm),
            InsufficientEvidence
        );
    }
    for incompatible in [
        CalibrationKey {
            variant: warm.variant,
            ..cold
        },
        CalibrationKey {
            context_tokens: 2048,
            ..cold
        },
        CalibrationKey {
            environment: [6; 32],
            ..cold
        },
        CalibrationKey {
            workload: [6; 32],
            ..cold
        },
        CalibrationKey {
            power_saving: true,
            ..cold
        },
        CalibrationKey {
            output_tokens: 32,
            ..cold
        },
    ] {
        assert_eq!(table.compare_placement(warm, incompatible), Incompatible);
    }
    let mut failed = table;
    failed.record(cold, Measurement::Failed).unwrap();
    assert_eq!(failed.compare_placement(warm, cold), Unreliable);
}

#[test]
fn gains_on_different_metrics_do_not_qualify_the_pair() {
    let mut table = Calibration::new(2);
    for (time, energy) in [(90_000, 105), (105_000, 90)] {
        for _ in 0..30 {
            table.record(key(0), sample(100_000, Some(100))).unwrap();
            table.record(key(1), sample(time, Some(energy))).unwrap();
        }
    }
    let evidence = table.placement_evidence(key(0), key(1)).unwrap();
    assert_eq!(
        evidence.windows.map(|w| (w.latency, w.energy)),
        [
            (CostChange::MeetsGain, CostChange::WithinLimit),
            (CostChange::WithinLimit, CostChange::MeetsGain)
        ]
    );
    assert_eq!(evidence.recommendation(), Recommendation::KeepControl);
    table.record(key(0), sample(100_000, None)).unwrap();
    assert_eq!(
        table.placement_evidence(key(0), key(1)),
        Err(Recommendation::UnmeasuredEnergy)
    );
    table.record(key(0), Measurement::Failed).unwrap();
    assert_eq!(
        table.placement_evidence(key(0), key(1)),
        Err(Recommendation::Unreliable)
    );
}

#[test]
fn warm_cache_forecasts_keep_two_windows_per_precision_without_promoting() {
    #[derive(serde::Deserialize)]
    struct Turn {
        trial: u32,
        case: String,
        correct: bool,
        report: Timing,
    }
    #[derive(serde::Deserialize)]
    struct Timing {
        queue_delay_us: u64,
        first_visible_us: u64,
        elapsed_us: u64,
        completion_tokens: u32,
    }

    let keys = [1, 2].map(|id| CalibrationKey {
        output_tokens: 1,
        ..key(id)
    });
    for (model, predictions) in [
        (
            "qwen",
            [
                [27_926, 39_934, 32_139, 49_310],
                [29_137, 39_374, 33_106, 46_369],
            ],
        ),
        (
            "llama",
            [
                [101_976, 134_155, 115_973, 152_336],
                [104_272, 142_618, 118_864, 165_287],
            ],
        ),
    ] {
        let mut table = Calibration::new(2);
        for launch in 1..=2 {
            let path =
                format!("benches/results/embedded/latency/resident/cache/{model}{launch}.jsonl");
            for line in std::fs::read_to_string(path).unwrap().lines() {
                let turn: Turn = serde_json::from_str(line).unwrap();
                if turn.trial == 0 {
                    continue;
                }
                let key = match turn.case.as_str() {
                    "f16" => keys[0],
                    "q8_0" => keys[1],
                    _ => panic!("unexpected cache format"),
                };
                let timing = turn.report;
                assert!(turn.correct);
                assert_eq!(timing.completion_tokens, 1);
                table
                    .record(
                        key,
                        Measurement::Success(CostSample {
                            setup_us: 0,
                            queue_us: timing.queue_delay_us,
                            first_visible_us: timing.first_visible_us - timing.queue_delay_us,
                            remaining_decode_us: timing.elapsed_us - timing.first_visible_us,
                            decode_intervals: 0,
                            validation_us: 0,
                            peak_bytes: 0,
                            energy_microjoules: None,
                        }),
                    )
                    .unwrap();
            }
        }
        for (key, expected) in keys.into_iter().zip(predictions) {
            let cost = table.turn_forecast(key).unwrap();
            assert_eq!(cost.successes, 60);
            assert_eq!(
                [
                    cost.first_visible_p50,
                    cost.first_visible_p95,
                    cost.completion_p50,
                    cost.completion_p95
                ]
                .map(|t| t.as_micros()),
                expected
            );
        }
        assert_eq!(
            table.compare(keys[0], keys[1]),
            Recommendation::UnmeasuredEnergy
        );
    }
}

#[test]
fn deadlines_count_both_targets_on_the_same_reply() {
    use std::time::Duration;
    let mut table = Calibration::new(1);
    let key = key(6);
    let report = |table: &Calibration| {
        table.deadline_report(key, Duration::from_micros(10), Duration::from_micros(100))
    };
    table.record(key, Measurement::Failed).unwrap();
    table.record(key, Measurement::Cancelled).unwrap();
    for i in 0..30 {
        assert!(report(&table).is_none());
        let (first_visible_us, remaining_decode_us) = match i {
            0 => (9, 1),
            1 => (8, 89),
            _ => (8, 88),
        };
        table
            .record(
                key,
                Measurement::Success(CostSample {
                    setup_us: 1,
                    queue_us: 2,
                    first_visible_us,
                    remaining_decode_us,
                    decode_intervals: 1,
                    validation_us: 2,
                    peak_bytes: 0,
                    energy_microjoules: None,
                }),
            )
            .unwrap();
    }
    let result = report(&table).unwrap();
    assert_eq!(
        (result.successes, result.failures, result.cancellations),
        (30, 1, 1)
    );
    let dispatch = result.from_dispatch;
    assert_eq!(
        (dispatch.first_visible, dispatch.completion, dispatch.both),
        (29, 29, 28)
    );
    let setup = result.with_setup;
    assert_eq!(
        (setup.first_visible, setup.completion, setup.both),
        (0, 1, 0)
    );
    assert_eq!(result.after_first_over_budget, 0);
    assert_eq!(
        report(&Calibration::import(&table.export().unwrap(), 1).unwrap()),
        Some(result)
    );
    for _ in 0..31 {
        table.record(key, Measurement::Failed).unwrap();
    }
    assert!(report(&table).is_none());
}
