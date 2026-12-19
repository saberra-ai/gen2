use gen2::planning::{Calibration, CalibrationKey, CostSample, Measurement, Outcome};
use serde::{Deserialize, Serialize};

const TOKENS: u32 = 16;
const LIMIT: u32 = 64;
const TRAIN: [&str; 10] = [
    "a lighthouse",
    "an orchard",
    "a railway station",
    "a hidden door",
    "a river",
    "a market",
    "a library",
    "a festival",
    "a desert",
    "a ship",
];
const UNSEEN: [&str; 10] = [
    "a rainbow",
    "a lost key",
    "a hill",
    "a gallery",
    "a garden",
    "a mirror",
    "a bridge",
    "a clock",
    "a bakery",
    "a cave",
];

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
struct Latency {
    visible_us: u64,
    complete_us: u64,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy)]
struct Reply {
    tokens: u32,
    time: Latency,
}

fn predict(training: &[Latency]) -> Latency {
    let rows = training
        .iter()
        .map(|&time| Reply {
            tokens: TOKENS,
            time,
        })
        .collect::<Vec<_>>();
    predict_replies(&rows).1
}

fn reply_profile(training: &[Reply]) -> (Calibration, CalibrationKey) {
    assert_eq!(training.len(), 30);
    assert!(training.iter().all(|r| (1..=LIMIT).contains(&r.tokens)));
    let key = CalibrationKey {
        environment: [1; 32],
        workload: [2; 32],
        variant: [3; 32],
        context_tokens: 2048,
        output_tokens: LIMIT,
        warm: true,
        power_saving: false,
    };
    let mut table = Calibration::new(1);
    for &Reply {
        time: row,
        tokens: observed,
    } in training
    {
        let sample = CostSample {
            setup_us: 0,
            queue_us: 0,
            first_visible_us: row.visible_us,
            remaining_decode_us: row.complete_us.checked_sub(row.visible_us).unwrap(),
            decode_intervals: observed - 1,
            validation_us: 0,
            peak_bytes: 0,
            energy_microjoules: None,
        };
        table.record(key, Measurement::Success(sample)).unwrap();
    }
    (table, key)
}

fn predict_replies(training: &[Reply]) -> (u32, Latency, Latency) {
    let (table, key) = reply_profile(training);
    let tokens = table.expected_visible_tokens(key).unwrap();
    let estimate = table.estimate(key).unwrap();
    assert_eq!(estimate.successes, 30);
    let forecast = |n| Latency {
        visible_us: estimate.costs.first_visible.as_micros() as u64,
        complete_us: estimate.expected_duration(n).unwrap().as_micros() as u64,
    };
    (tokens, forecast(tokens), forecast(LIMIT))
}

fn errors(prediction: Latency, held_out: &[Latency]) -> (f64, f64) {
    assert_eq!(held_out.len(), UNSEEN.len());
    let median = |metric: fn(Latency) -> u64| {
        let mut errors = held_out
            .iter()
            .map(|row| {
                assert!(row.visible_us > 0 && row.complete_us > row.visible_us);
                let actual = metric(*row);
                100.0 * actual.abs_diff(metric(prediction)) as f64 / actual as f64
            })
            .collect::<Vec<_>>();
        errors.sort_by(f64::total_cmp);
        let mid = errors.len() / 2;
        (errors[mid - 1] + errors[mid]) / 2.0
    };
    (median(|row| row.visible_us), median(|row| row.complete_us))
}

#[test]
fn first_delivery_and_completion_use_disjoint_intervals() {
    assert!(TRAIN.iter().all(|topic| !UNSEEN.contains(topic)));
    let train = Latency {
        visible_us: 100,
        complete_us: 400,
    };
    let prediction = predict(&[train; 30]);
    assert_eq!(train, prediction);
    let test = Latency {
        visible_us: 80,
        complete_us: 500,
    };
    assert_eq!(errors(prediction, &[test; 10]), (25.0, 20.0));
}

#[test]
#[ignore = "requires PIO_TEST_MODEL and a fresh GEN2_FORECAST_OUTPUT path"]
fn live_preview_forecast() {
    capture("GEN2_FORECAST_OUTPUT", TOKENS, Outcome::Length, |measure| {
        let preview = |topic: &str, style: &str| {
            measure(format!(
                "Write a long, detailed {style} about {topic}. Use at least 200 words."
            ))
            .time
        };
        preview("a tower", "story");
        let mut train = Vec::new();
        for style in ["story", "essay", "description"] {
            train.extend(TRAIN.map(|topic| preview(topic, style)));
        }
        let prediction = predict(&train);
        let test = UNSEEN.map(|topic| preview(topic, "letter"));
        println!("median errors {:?}", errors(prediction, &test));
        serde_json::json!({"version": 1, "tokens": TOKENS, "train": train, "prediction": prediction, "test": test})
    });
}

#[test]
#[ignore = "requires PIO_TEST_MODEL and a fresh GEN2_REPLY_OUTPUT path"]
fn live_reply_forecast() {
    capture("GEN2_REPLY_OUTPUT", LIMIT, Outcome::Stop, |measure| {
        let reply = |topic: &str, style: &str| {
            measure(format!(
                "Write one short {style} sentence about {topic}. Return only the sentence."
            ))
        };
        reply("a tower", "cheerful");
        let mut train = Vec::new();
        for style in ["cheerful", "descriptive", "mysterious"] {
            train.extend(TRAIN.map(|topic| reply(topic, style)));
        }
        let (tokens, prediction, ceiling) = predict_replies(&train);
        let test = UNSEEN.map(|topic| reply(topic, "humorous"));
        let times = test.map(|r| r.time);
        println!(
            "median errors {:?}, limit {:?}",
            errors(prediction, &times),
            errors(ceiling, &times)
        );
        serde_json::json!({"version": 2, "limit": LIMIT, "tokens": tokens, "train": train, "prediction": prediction, "ceiling": ceiling, "test": test})
    });
}

fn capture(
    output_var: &str,
    limit: u32,
    finish: Outcome,
    run: impl FnOnce(&dyn Fn(String) -> Reply) -> serde_json::Value,
) {
    use gen2::{Event, Runtime, Session, model::ThinkingMode};
    use sha2::{Digest, Sha256};
    use std::{env, fs::File, io::Read, time::Instant};
    let path = env::var_os("PIO_TEST_MODEL").unwrap();
    let output = env::var_os(output_var).unwrap();
    let mut hash = Sha256::new();
    let mut file = File::open(&path).unwrap();
    let mut buffer = vec![0; 1024 * 1024];
    loop {
        let count = file.read(&mut buffer).unwrap();
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    let runtime = Runtime::builder().execution_history(1).build().unwrap();
    let model = runtime.load_with(&path).context(2048).load().unwrap();
    let measure = |prompt: String| {
        let mut session = Session::new();
        let start = Instant::now();
        let mut stream = model
            .turn(&mut session)
            .user(prompt)
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(limit as usize)
            .stream()
            .unwrap();
        let mut first = None;
        for event in &mut stream {
            if let Event::TextDelta(text) = event.unwrap()
                && !text.is_empty()
                && first.is_none()
            {
                first = Some(start.elapsed());
            }
        }
        let response = stream.finish().unwrap();
        let complete = start.elapsed();
        let report = response.execution_report().unwrap();
        let tokens = report.completion_tokens.unwrap();
        assert_eq!(report.outcome, finish);
        assert!((1..=limit).contains(&tokens));
        if finish == Outcome::Length {
            assert_eq!(tokens, limit);
        }
        assert_eq!(report.text_events, u64::from(tokens));
        assert!(report.first_reasoning_us.is_none() && report.first_tool_call_us.is_none());
        Reply {
            tokens,
            time: Latency {
                visible_us: first.unwrap().as_micros() as u64,
                complete_us: complete.as_micros() as u64,
            },
        }
    };
    let mut record = run(&measure);
    record["artifact"] = hex::encode(hash.finalize()).into();
    record["native"] = include_str!("../vendor/llama-cpp-sys-2/native-revision")
        .trim()
        .into();
    record["offload"] = serde_json::json!(model.info().offload);
    record["context"] = model.info().context_window.into();
    serde_json::to_writer_pretty(File::create_new(output).unwrap(), &record).unwrap();
}

#[test]
fn replay_frozen_preview_forecasts() {
    #[derive(Deserialize)]
    struct Run {
        tokens: u32,
        context: u32,
        train: Vec<Latency>,
        test: Vec<Latency>,
        prediction: Latency,
    }
    for (record, expected) in [
        (
            include_str!("../benches/results/embedded/qwen-preview.json"),
            (5.37, 8.30),
        ),
        (
            include_str!("../benches/results/embedded/llama-preview.json"),
            (3.33, 3.07),
        ),
    ] {
        let run: Run = serde_json::from_str(record).unwrap();
        assert_eq!((run.tokens, run.context), (TOKENS, 2048));
        let forecast = predict(&run.train);
        assert_eq!(forecast, run.prediction);
        let (visible, complete) = errors(forecast, &run.test);
        assert!((visible - expected.0).abs() < 0.005);
        assert!((complete - expected.1).abs() < 0.005);
    }
}

#[test]
fn variable_reply_length_is_estimated_without_using_the_limit_as_a_label() {
    let training = (0..30)
        .map(|i| {
            let tokens = if i < 20 { 5 } else { 21 };
            Reply {
                tokens,
                time: Latency {
                    visible_us: 100,
                    complete_us: 100 + u64::from(tokens - 1) * 20,
                },
            }
        })
        .collect::<Vec<_>>();
    let (tokens, forecast, ceiling) = predict_replies(&training);
    assert_eq!(tokens, 5);
    assert_eq!(
        forecast,
        Latency {
            visible_us: 100,
            complete_us: 180
        }
    );
    assert_eq!(
        ceiling,
        Latency {
            visible_us: 100,
            complete_us: 1360
        }
    );
}

#[test]
fn replay_frozen_reply_forecasts() {
    #[derive(Deserialize)]
    struct Run {
        version: u32,
        context: u32,
        limit: u32,
        train: Vec<Reply>,
        test: [Reply; 10],
        tokens: u32,
        prediction: Latency,
        ceiling: Latency,
    }
    for (record, expected, measured) in [
        (
            include_str!("../benches/results/embedded/qwen-replies-1.json"),
            (18, 2.82, 12.47, 144.70),
            (128909, 184143, 10, 10.19),
        ),
        (
            include_str!("../benches/results/embedded/qwen-replies-2.json"),
            (18, 1.66, 9.37, 131.55),
            (123004, 146992, 9, 9.80),
        ),
        (
            include_str!("../benches/results/embedded/llama-replies-1.json"),
            (24, 0.93, 7.01, 109.54),
            (476918, 584215, 10, 7.00),
        ),
        (
            include_str!("../benches/results/embedded/llama-replies-2.json"),
            (24, 1.07, 11.94, 115.19),
            (466356, 569932, 10, 11.94),
        ),
    ] {
        let run: Run = serde_json::from_str(record).unwrap();
        assert_eq!((run.version, run.context, run.limit), (2, 2048, LIMIT));
        let (tokens, prediction, ceiling) = predict_replies(&run.train);
        assert_eq!(
            (tokens, prediction, ceiling),
            (run.tokens, run.prediction, run.ceiling)
        );
        assert_eq!(tokens, expected.0);
        assert!(run.test.iter().all(|r| (1..LIMIT).contains(&r.tokens)));
        let times = run.test.map(|r| r.time);
        let (visible, complete) = errors(prediction, &times);
        let (_, baseline) = errors(ceiling, &times);
        assert!((visible - expected.1).abs() < 0.005);
        assert!((complete - expected.2).abs() < 0.005);
        assert!((baseline - expected.3).abs() < 0.005);
        let (table, key) = reply_profile(&run.train);
        let empirical = table.reply_forecast(key).unwrap();
        let p50 = empirical.completion_p50.as_micros() as u64;
        let p95 = empirical.completion_p95.as_micros() as u64;
        let covered = times.iter().filter(|t| t.complete_us <= p95).count();
        let (_, error) = errors(
            Latency {
                visible_us: empirical.first_visible_p50.as_micros() as u64,
                complete_us: p50,
            },
            &times,
        );
        assert_eq!((p50, p95, covered), (measured.0, measured.1, measured.2));
        assert!((error - measured.3).abs() < 0.005);
    }
}

#[test]
#[ignore = "requires PIO_TEST_MODEL and live process memory support"]
fn native_sampled_memory_round_trip() {
    use gen2::{Event, Runtime, Session, model::ThinkingMode, planning::MemoryPeaks};
    let runtime = Runtime::builder().execution_history(1).build().unwrap();
    let model = runtime
        .load_with(std::env::var_os("PIO_TEST_MODEL").unwrap())
        .context(2048)
        .load()
        .unwrap();
    let mut peaks = MemoryPeaks::default();
    peaks.sample(&runtime).unwrap();
    let loaded = peaks;
    assert!(loaded.managed_bytes.unwrap() > 0);
    assert!(loaded.process_bytes.unwrap() > 0);
    let mut session = Session::new();
    let mut stream = model
        .turn(&mut session)
        .user("Write a long, detailed story about a tower. Use at least 200 words.")
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(TOKENS as usize)
        .stream()
        .unwrap();
    let mut first = None;
    for event in &mut stream {
        if let Event::TextDelta(text) = event.unwrap()
            && !text.is_empty()
            && first.is_none()
        {
            peaks.sample(&runtime).unwrap();
            first = Some(peaks);
        }
    }
    let response = stream.finish().unwrap();
    peaks.sample(&runtime).unwrap();
    let report = response.execution_report().unwrap();
    assert_eq!(report.completion_tokens, Some(TOKENS));
    let accepted = report.outcome == Outcome::Length && !response.text().is_empty();
    let Some(Measurement::Success(cost)) = Measurement::visible_text(report, accepted, 0, 0, None)
    else {
        panic!("expected one visible delivery per token");
    };
    let key = CalibrationKey {
        environment: [1; 32],
        workload: [2; 32],
        variant: [3; 32],
        context_tokens: 2048,
        output_tokens: TOKENS,
        warm: true,
        power_saving: false,
    };
    let mut table = Calibration::new(1);
    table.record_with_memory(key, cost, peaks).unwrap();
    let restored = Calibration::import(&table.export().unwrap(), 1).unwrap();
    assert_eq!(restored.memory_peaks(key), Some(peaks));
    assert_eq!(restored.estimate(key).unwrap().successes, 1);
    println!(
        "sampled_memory={}",
        serde_json::json!({
            "loaded": loaded, "through_first": first.unwrap(), "through_finish": peaks,
            "offload": model.info().offload, "tokens": report.completion_tokens
        })
    );
}
