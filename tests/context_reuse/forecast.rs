use super::{phase_us, prompt};
use gen2::{
    Runtime,
    advanced::runtime::KvReuse,
    model::ThinkingMode,
    planning::{
        Calibration, CalibrationKey, CalibrationScope, Candidate, ContextPolicy, CostSample,
        GenerationContext, HostSignals, Measurement, MemoryPeaks, NativePhase, Outcome,
        PrefillPolicy, Task, Thermal, TrialOutcome,
    },
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{env, fs::File, time::Instant};

const TRAIN: usize = 30;
const HOLDOUT: usize = 15;
const CAP: u32 = 4;

fn word(pair: usize) -> &'static str {
    let words = if pair < TRAIN {
        ["apple", "green", "blue"]
    } else {
        ["red", "white", "black"]
    };
    words[pair % words.len()]
}

fn context(hit: bool) -> GenerationContext {
    if hit {
        GenerationContext::Reused
    } else {
        GenerationContext::Created
    }
}

pub(super) fn discard_spare(rt: &Runtime) {
    for thermal in [Some(Thermal::Fair), None] {
        let start = Instant::now();
        loop {
            let mut signal = HostSignals::at(Instant::now());
            signal.thermal = thermal;
            if rt.update_host_signals(signal) {
                break;
            }
            assert!(start.elapsed().as_secs() < 1);
            std::thread::yield_now();
        }
    }
}

fn late_revocation(pair: usize, reused: bool) -> bool {
    !reused && pair >= TRAIN && (pair - TRAIN).is_multiple_of(5)
}

#[derive(Serialize, Deserialize)]
struct Preview {
    expected_reuse: bool,
    prediction_us: [u64; 2],
}

#[derive(Serialize, Deserialize)]
struct Sample {
    pair: usize,
    reused: bool,
    prompt_tokens: u32,
    output_sha256: String,
    cost: CostSample,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    preview: Option<Preview>,
}

#[derive(Serialize, Deserialize)]
struct Capture {
    model: String,
    sha256: String,
    native: String,
    offload: String,
    base: CalibrationKey,
    predictions_us: [[u64; 2]; 3],
    samples: Vec<Sample>,
}

fn predict(table: &Calibration, pooled: &Calibration, base: CalibrationKey) -> [[u64; 2]; 3] {
    assert!(table.estimate(base).is_none());
    [Some(false), Some(true), None].map(|hit| {
        let forecast = match hit {
            Some(hit) => table.reply_forecast(
                base.for_generation_delivery(context(hit), gen2::planning::Delivery::Complete),
            ),
            None => pooled.reply_forecast(base),
        }
        .unwrap();
        assert_eq!(
            forecast.successes,
            if hit.is_some() { TRAIN } else { 2 * TRAIN }
        );
        assert_eq!((forecast.cancellations, forecast.failures), (0, 0));
        [forecast.first_visible_p50, forecast.completion_p50].map(|d| d.as_micros() as u64)
    })
}

#[test]
#[ignore = "requires pinned Metal GGUF, GEN2_TRIAL_DEVICE and fresh GEN2_TRIAL_OUTPUT"]
fn live_generation_forecast() {
    if cfg!(debug_assertions) {
        panic!("Run the live forecast with --release");
    }
    let model = env::var("GEN2_FIRST_TEXT_MODEL").unwrap();
    let pins: serde_json::Value =
        serde_json::from_str(include_str!("../../benches/fixtures/embedded/models.json")).unwrap();
    let sha256 = pins[&model]["sha256"].as_str().unwrap().to_owned();
    let candidate = Candidate::verified_local(
        &model,
        env::var_os("PIO_TEST_MODEL").unwrap(),
        hex::decode(&sha256).unwrap().try_into().unwrap(),
    )
    .unwrap();
    let rt = Runtime::builder()
        .catalog([candidate])
        .execution_history(4)
        .max_active_sessions(1)
        .resident_memory_budget_mb(4096)
        .include_meta(false)
        .prefill_policy(PrefillPolicy::FirstText)
        .reuse_one_shot_contexts(true)
        .build()
        .unwrap();
    let request = || {
        rt.auto()
            .task(Task::Assistant)
            .expected_output_tokens(CAP)
            .context(4096)
    };
    let scope = CalibrationScope {
        device: &env::var("GEN2_TRIAL_DEVICE").unwrap(),
        workload: "repeat 16 words, greedy, no thinking, first text, cap 4, spare enabled",
    };
    let warm = request().load().unwrap();
    let device = warm.info().offload.unwrap();
    assert!(device.layers > 0 && device.backend.as_deref() == Some("MTL"));
    let warmup = warm
        .generate(prompt("yellow"))
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(4)
        .run()
        .unwrap();
    assert_eq!(warmup.text(), ["yellow"; 4].join(" "));
    assert_eq!(rt.stats().active_sessions, 0);
    let base = request().calibration_key(scope, &model).unwrap();
    assert!(base.warm);
    let mut table = Calibration::new(2);
    let mut pooled = Calibration::new(1);
    let mut samples = Vec::new();
    let mut predictions = None;
    for pair in 0..TRAIN + HOLDOUT {
        if pair == TRAIN {
            predictions = Some(predict(&table, &pooled, base));
        }
        for reused in [pair % 2 == 1, pair % 2 == 0] {
            let revoke = late_revocation(pair, reused);
            if !reused && !revoke {
                discard_spare(&rt);
            }
            let mut trial = request().calibration_trial(scope).unwrap();
            assert_eq!(trial.key(), base);
            let generation = trial
                .generate(prompt(word(pair)))
                .unwrap()
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(CAP as usize);
            let preview = generation.explain_blocking_schedule();
            assert_eq!(preview.context_policy, Some(ContextPolicy::TryReuse));
            let forecast = preview.generation_forecast(&table, base);
            let prediction = (pair >= TRAIN).then(|| {
                let f = forecast.unwrap();
                assert_eq!(f.successes, TRAIN);
                Preview {
                    expected_reuse: preview.expected_context == Some(GenerationContext::Reused),
                    prediction_us: [f.first_visible_p50, f.completion_p50]
                        .map(|d| d.as_micros() as u64),
                }
            });
            if revoke {
                discard_spare(&rt);
            }
            let dispatch = generation.explain_blocking_schedule();
            assert_eq!(dispatch.context_policy, Some(ContextPolicy::TryReuse));
            assert_eq!(dispatch.expected_context, Some(context(reused)));
            assert_eq!(preview.expected_context, Some(context(reused || revoke)));
            let answer = generation.run().unwrap();
            assert_eq!(answer.text(), [word(pair); CAP as usize].join(" "));
            assert_eq!(rt.stats().active_sessions, 0);
            let report = answer.execution_report().unwrap();
            assert_eq!(report.kv_reuse, Some(KvReuse::Cold));
            assert_eq!(report.outcome, Outcome::Length);
            assert_eq!(report.completion_tokens, Some(CAP));
            let analysis = rt.explain_analyze(report.request_id).unwrap();
            assert_eq!(analysis.schedule, Some(dispatch));
            assert_eq!(analysis.generation_context(), Some(context(reused)));
            phase_us(&analysis.native, NativePhase::ContextCreate, !reused);
            phase_us(&analysis.native, NativePhase::ContextReuse, reused);
            phase_us(&analysis.native, NativePhase::ContextReset, true);
            let mut held_out = Calibration::new(1);
            let destination = if pair < TRAIN {
                &mut table
            } else {
                &mut held_out
            };
            let outcome = trial
                .record(destination, true, None, MemoryPeaks::default())
                .unwrap();
            let TrialOutcome::Recorded(Measurement::Success(cost)) = outcome else {
                panic!("pair {pair}, reused {reused}: {outcome:?}");
            };
            assert_eq!(
                trial.recorded_key(),
                Some(
                    base.for_generation_delivery(
                        context(reused),
                        gen2::planning::Delivery::Complete
                    )
                )
            );
            assert_eq!(cost.setup_us, analysis.load.unwrap().commits[0].elapsed_us);
            assert_eq!(
                cost.first_visible_us + cost.queue_us,
                report.first_visible_us.unwrap()
            );
            assert_eq!(
                cost.first_visible_us + cost.queue_us + cost.remaining_decode_us,
                report.elapsed_us
            );
            if pair < TRAIN {
                pooled.record(base, Measurement::Success(cost)).unwrap();
            }
            samples.push(Sample {
                pair,
                reused,
                prompt_tokens: report.prompt_tokens.unwrap(),
                output_sha256: hex::encode(Sha256::digest(answer.text().as_bytes())),
                cost,
                preview: prediction,
            });
        }
    }
    let predictions_us = predictions.unwrap();
    assert_eq!(predict(&table, &pooled, base), predictions_us);
    let capture = Capture {
        model,
        sha256,
        native: env!("GEN2_LLAMA_REVISION").into(),
        offload: format!("{device:?}"),
        base,
        predictions_us,
        samples,
    };
    let file = File::create_new(env::var_os("GEN2_TRIAL_OUTPUT").unwrap()).unwrap();
    serde_json::to_writer(file, &capture).unwrap();
}

fn errors(run: &Capture, predispatch: bool) -> [[f64; 2]; 2] {
    let mut split = Calibration::new(2);
    let mut mixed = Calibration::new(1);
    assert_eq!(run.samples.len(), 2 * (TRAIN + HOLDOUT));
    let mut errors = [[Vec::new(), Vec::new()], [Vec::new(), Vec::new()]];
    for (i, sample) in run.samples.iter().enumerate() {
        let pair = i / 2;
        assert_eq!(sample.pair, pair);
        assert_eq!(sample.reused, (i + pair) % 2 == 1);
        assert_eq!(sample.prompt_tokens, run.samples[0].prompt_tokens);
        assert!(sample.prompt_tokens > 0);
        let expected = [word(pair); CAP as usize].join(" ");
        assert_eq!(
            sample.output_sha256,
            hex::encode(Sha256::digest(expected.as_bytes()))
        );
        let c = sample.cost;
        assert_eq!(c.decode_intervals, CAP - 1);
        assert!(c.first_visible_us > 0 && c.remaining_decode_us > 0);
        assert_eq!(c.validation_us, 0);
        if pair < TRAIN {
            assert!(sample.preview.is_none());
            let key = run.base.for_generation_delivery(
                context(sample.reused),
                gen2::planning::Delivery::Complete,
            );
            split.record(key, Measurement::Success(c)).unwrap();
            mixed.record(run.base, Measurement::Success(c)).unwrap();
            continue;
        }
        if i == 2 * TRAIN {
            let table = Calibration::import(&split.export().unwrap(), 2).unwrap();
            assert_eq!(predict(&table, &mixed, run.base), run.predictions_us);
        }
        let prediction = if predispatch {
            let preview = sample.preview.as_ref().unwrap();
            let expected_hit = sample.reused || late_revocation(pair, sample.reused);
            assert_eq!(preview.expected_reuse, expected_hit);
            assert_eq!(
                preview.prediction_us,
                run.predictions_us[usize::from(expected_hit)]
            );
            preview.prediction_us
        } else {
            assert!(sample.preview.is_none());
            run.predictions_us[usize::from(sample.reused)]
        };
        let first = c.setup_us + c.queue_us + c.first_visible_us;
        for (metric, actual) in [first, first + c.remaining_decode_us]
            .into_iter()
            .enumerate()
        {
            for (column, profile) in [run.predictions_us[2], prediction].into_iter().enumerate() {
                let prediction = profile[metric];
                errors[metric][column]
                    .push(100. * prediction.abs_diff(actual) as f64 / actual as f64);
            }
        }
    }
    errors.map(|metric| {
        metric.map(|mut values| {
            values.sort_by(f64::total_cmp);
            (values[HOLDOUT - 1] + values[HOLDOUT]) / 2.
        })
    })
}

#[test]
fn replay_generation_forecasts() {
    replay(false);
}

#[test]
fn replay_predispatch_forecasts() {
    replay(true);
}

fn latency(model: &str, holdout: &[Sample]) {
    for reused in [false, true] {
        let mut first = Vec::new();
        let mut complete = Vec::new();
        for sample in holdout.iter().filter(|s| s.reused == reused) {
            let c = sample.cost;
            let visible = c.setup_us + c.queue_us + c.first_visible_us;
            first.push(visible);
            complete.push(visible + c.remaining_decode_us);
        }
        for (clock, mut times) in [("first", first), ("complete", complete)] {
            times.sort_unstable();
            let n = times.len();
            assert_eq!(n, 5 * HOLDOUT);
            let p50 = times[n / 2];
            let p95 = times[(95 * n).div_ceil(100) - 1];
            let under = times.partition_point(|&us| us < 100_000);
            eprintln!("{model} reused={reused} {clock} p50={p50}us p95={p95}us <100ms={under}/{n}");
        }
    }
}

fn replay(predispatch: bool) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("benches/results/embedded/generation");
    let root = if predispatch {
        root.join("predispatch")
    } else {
        root
    };
    let pins: serde_json::Value =
        serde_json::from_str(include_str!("../../benches/fixtures/embedded/models.json")).unwrap();
    for (file, model) in [("qwen", "qwen3-0.6b"), ("llama", "llama-3.2-3b-instruct")] {
        let mut base = None;
        let mut holdout = Vec::new();
        for launch in 1..=5 {
            let path = root.join(format!("{file}-{launch}.json"));
            let run: Capture = serde_json::from_reader(File::open(path).unwrap()).unwrap();
            assert_eq!(run.model, model);
            assert_eq!(run.sha256, pins[model]["sha256"]);
            assert_eq!(run.native, "8642541b255bfb5dc39cd351a178be09013a55d6");
            assert!(run.offload.contains("MTL") && run.offload.contains("Apple M4 Pro"));
            assert!(run.base.warm && !run.base.power_saving);
            assert_eq!(run.base.output_tokens, CAP);
            assert_eq!(run.base.context_tokens, 4096);
            assert_eq!(run.base, *base.get_or_insert(run.base));
            let [first, complete] = errors(&run, predispatch);
            eprintln!("{file} {launch} first {first:.2?} complete {complete:.2?}");
            if predispatch {
                holdout.extend(run.samples.into_iter().skip(2 * TRAIN));
            }
        }
        if predispatch {
            latency(file, &holdout);
        }
    }
}
