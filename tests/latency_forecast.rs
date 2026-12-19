use gen2::planning::{Calibration, CalibrationKey, CostSample, Measurement};
use serde::{Deserialize, Serialize};

const TOKENS: u32 = 16;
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

fn predict(training: &[Latency]) -> Latency {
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
    for row in training {
        let sample = CostSample {
            setup_us: 0,
            queue_us: 0,
            first_visible_us: row.visible_us,
            remaining_decode_us: row.complete_us.checked_sub(row.visible_us).unwrap(),
            decode_intervals: TOKENS - 1,
            validation_us: 0,
            peak_bytes: 0,
            energy_microjoules: None,
        };
        table.record(key, Measurement::Success(sample)).unwrap();
    }
    let estimate = table.estimate(key).unwrap();
    assert_eq!(estimate.successes, 30);
    Latency {
        visible_us: estimate.costs.first_visible.as_micros() as u64,
        complete_us: estimate.expected_duration(TOKENS).unwrap().as_micros() as u64,
    }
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
    use gen2::{Event, Runtime, Session, model::ThinkingMode, planning::Outcome};
    use sha2::{Digest, Sha256};
    use std::{env, fs::File, io::Read, time::Instant};
    let path = env::var_os("PIO_TEST_MODEL").unwrap();
    let output = env::var_os("GEN2_FORECAST_OUTPUT").unwrap();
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
    let measure = |topic: &str, style: &str| {
        let prompt =
            format!("Write a long, detailed {style} about {topic}. Use at least 200 words.");
        let mut session = Session::new();
        let start = Instant::now();
        let mut stream = model
            .turn(&mut session)
            .user(prompt)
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
                first = Some(start.elapsed());
            }
        }
        let response = stream.finish().unwrap();
        let complete = start.elapsed();
        let report = response.execution_report().unwrap();
        assert_eq!(report.outcome, Outcome::Length);
        assert_eq!(report.completion_tokens, Some(TOKENS));
        assert_eq!(report.text_events, u64::from(TOKENS));
        assert!(report.first_reasoning_us.is_none() && report.first_tool_call_us.is_none());
        Latency {
            visible_us: first.unwrap().as_micros() as u64,
            complete_us: complete.as_micros() as u64,
        }
    };
    measure("a tower", "story");
    let mut train = Vec::new();
    for style in ["story", "essay", "description"] {
        train.extend(TRAIN.map(|topic| measure(topic, style)));
    }
    let prediction = predict(&train);
    let test = UNSEEN.map(|topic| measure(topic, "letter"));
    let record = serde_json::json!({
        "version": 1, "artifact": hex::encode(hash.finalize()),
        "native": include_str!("../vendor/llama-cpp-sys-2/native-revision").trim(),
        "offload": model.info().offload, "context": model.info().context_window,
        "tokens": TOKENS, "train": train, "prediction": prediction, "test": test,
    });
    serde_json::to_writer_pretty(File::create_new(output).unwrap(), &record).unwrap();
    println!("median errors {:?}", errors(prediction, &test));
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
