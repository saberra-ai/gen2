use super::{IDS, Run, archive, routed::ITEMS};
use crate::meter::Reading;
use serde::{Deserialize, Serialize};
use std::time::Duration;

const TARGETS_MS: [u64; 2] = [1500, 600];
const POLICY_SCORES: [u8; 2] = [90, 89];

#[derive(Serialize, Deserialize)]
struct Turn {
    target_ms: u64,
    selected: String,
    predicted_us: u64,
    answer: String,
    reading: Reading,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "release, pinned CPU models and GEN2_PLACEMENT_SOURCE and GEN2_ENERGY_OUTPUT"]
fn execute_completion_targets() {
    use crate::{Task, ThinkingMode, choices, fixtures, meter::Meter};
    use gen2::{
        Session,
        model::RequestCapabilities as Caps,
        planning::{Calibration, CompletionEstimate},
    };
    use std::{env, fs::File};
    let source = Run::from_path(env::var_os("GEN2_PLACEMENT_SOURCE").unwrap());
    let output = File::create_new(env::var_os("GEN2_ENERGY_OUTPUT").unwrap()).unwrap();
    assert_eq!(source.ids, IDS);
    assert_eq!(source.scores, [100, 100]);
    assert_eq!(source.native, env!("GEN2_LLAMA_REVISION"));
    assert!(!source.debug_assertions && !cfg!(debug_assertions));
    let scope = source.template.scope(false);
    let table = Calibration::import(&source.training_table().export().unwrap(), 2).unwrap();
    let (rt, candidates) = fixtures();
    let catalog = [0, 1].map(|i| {
        candidates[i]
            .clone()
            .quality(Task::Extraction, POLICY_SCORES[i])
    });
    let request = || {
        rt.auto()
            .context(2048)
            .gpu_layers(0)
            .task(Task::Extraction)
            .expected_output_tokens(10)
            .require(Caps::REQUEST_SCHEMA | Caps::EXACT_CONTEXT)
            .min_quality(80)
    };
    let models = catalog
        .clone()
        .map(|c| request().candidates([c]).load().unwrap());
    let both = || request().candidates(catalog.clone());
    assert_eq!(
        IDS.map(|id| both().calibration_key(scope, id).unwrap()),
        source.keys
    );
    assert_eq!(both().explain().unwrap().selected(), Some(IDS[0]));
    for model in &models {
        assert_eq!(model.info().offload.unwrap().layers, 0);
        model
            .turn(&mut Session::new())
            .user(source.template.prompt()(crate::UNSEEN[0]))
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(64)
            .validated_request(&choices(&crate::UNSEEN))
            .unwrap();
    }
    let first = IDS.iter().position(|id| *id == source.first).unwrap();
    let meter = Meter::open();
    let mut pairs = Vec::new();
    for group in ITEMS {
        let schema = choices(&group);
        for item in group {
            let prompt = super::packing_prompt(item);
            let offset = (first + pairs.len()) % 2;
            let pair = [offset, 1 - offset].map(|arm| {
                let target_ms = TARGETS_MS[arm];
                let target = Duration::from_millis(target_ms);
                let mut session = Session::new();
                let start = meter.start();
                let plan = both()
                    .completion_target(target)
                    .calibrate_verified_pair(&table, scope, IDS[0], IDS[1])
                    .unwrap()
                    .plan()
                    .unwrap();
                let model = plan.load().unwrap();
                let response = model
                    .turn(&mut session)
                    .user(&prompt)
                    .greedy()
                    .reasoning(ThinkingMode::Off)
                    .max_tokens(64)
                    .prepare_request(&schema)
                    .unwrap()
                    .run()
                    .unwrap();
                let (answer, reply) = response.into_parts();
                assert_eq!(answer.value, item);
                let reading = start.finish();
                let selected = IDS[models.iter().position(|m| m.id() == model.id()).unwrap()];
                let detail = plan.explain_detailed();
                assert_eq!(detail.plan.selected(), Some(selected));
                let report = reply.execution_report().unwrap();
                assert_eq!(report.outcome, gen2::planning::Outcome::Stop);
                let analysis = rt.explain_analyze(report.request_id).unwrap();
                assert_eq!(
                    analysis.load.unwrap().commits[0].completion,
                    detail.completion
                );
                let goal = detail.completion.unwrap();
                assert_eq!(goal.target, target);
                let CompletionEstimate::MeasuredP95(time) = goal.estimates[selected] else {
                    panic!("expected a qualified comparison")
                };
                Turn {
                    target_ms,
                    selected: selected.into(),
                    predicted_us: time.as_micros().try_into().unwrap(),
                    answer: reply.text(),
                    reading,
                }
            });
            pairs.push(pair);
        }
    }
    serde_json::to_writer(output, &pairs).unwrap();
}

#[test]
fn replay_completion_targets() {
    for (first, id) in IDS.into_iter().enumerate() {
        let generic = check_targets(first, id, "deadlines");
        let matched = check_targets(first, id, "deadlines/packing");
        for (a, b) in generic.into_iter().zip(matched) {
            assert_ne!(a.workload, b.workload);
            assert_eq!(
                super::CalibrationKey {
                    workload: b.workload,
                    ..a
                },
                b
            );
        }
    }
}

fn check_targets(first: usize, id: &str, series: &str) -> [super::CalibrationKey; 2] {
    use gen2::planning::Recommendation;
    let dir = archive(series);
    let source = Run::from_path(dir.join(format!("{id}-first.json")));
    assert_eq!(source.first, id);
    assert_eq!(source.ids, IDS);
    let table = source.training_table();
    let [a, b] = source.keys;
    assert_eq!(source.scores, [100, 100]);
    assert_eq!(table.compare(a, b), Recommendation::Candidate);
    let forecasts = source.keys.map(|key| table.estimate(key).unwrap().p95_us);
    let pairs: Vec<[Turn; 2]> = serde_json::from_reader(
        std::fs::File::open(dir.join(format!("requests-{id}.json"))).unwrap(),
    )
    .unwrap();
    assert_eq!(pairs.len(), 30);
    let schemas = ITEMS.map(|group| {
        let schema = crate::choices(&group);
        jsonschema::validator_for(schema.as_json()).unwrap()
    });
    let mut single_field = 0;
    for (i, (pair, item)) in pairs.iter().zip(ITEMS.into_iter().flatten()).enumerate() {
        for (j, turn) in pair.iter().enumerate() {
            let target = TARGETS_MS[(first + i + j) % 2];
            let winner = (0..2)
                .min_by_key(|&k| {
                    (
                        forecasts[k].saturating_sub(target * 1000),
                        std::cmp::Reverse(POLICY_SCORES[k]),
                        forecasts[k],
                    )
                })
                .unwrap();
            assert_eq!(turn.target_ms, target);
            assert_eq!(turn.selected, IDS[winner]);
            assert_eq!(turn.predicted_us, forecasts[winner]);
            let answer: serde_json::Value = serde_json::from_str(&turn.answer).unwrap();
            assert!(schemas[i / 10].is_valid(&answer));
            assert_eq!(answer["value"], item);
            if answer == serde_json::json!({"value": item}) {
                single_field += 1;
            } else {
                assert_eq!(turn.selected, "llama");
                assert_eq!(answer.as_object().unwrap().len(), 2);
                assert!(answer["count"] == 3 || answer["quantity"] == 3);
            }
            assert!(turn.reading.elapsed_us > 0 && turn.reading.microjoules().is_some());
        }
    }
    println!("{series} {id} first, {single_field}/60 answers with only the requested value");
    source.keys
}

#[derive(Deserialize, gen2::schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct Product {
    value: String,
}

fn product_schema(items: &[&str]) -> gen2::RequestSchema<Product> {
    gen2::RequestSchema::<Product>::new()
        .unwrap()
        .string_enum_at("/properties/value", items.iter().copied())
        .unwrap()
}

#[derive(Deserialize, Serialize)]
struct SchemaTurn {
    closed: bool,
    tokens: u32,
    answer: String,
    reading: Reading,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "release, pinned CPU Llama, GEN2_SCHEMA_FIRST and a fresh GEN2_ENERGY_OUTPUT"]
fn compare_product_schemas() {
    use crate::{Task, ThinkingMode, meter::Meter};
    use gen2::{Session, model::RequestCapabilities as Caps};
    use std::env;
    let first = match env::var("GEN2_SCHEMA_FIRST").unwrap().as_str() {
        "closed" => true,
        "open" => false,
        _ => panic!("expected open or closed"),
    };
    let out = std::fs::File::create_new(env::var_os("GEN2_ENERGY_OUTPUT").unwrap()).unwrap();
    let (rt, [llama, _]) = crate::fixtures();
    let model = rt
        .auto()
        .gpu_layers(0)
        .context(2048)
        .task(Task::Extraction)
        .require(Caps::REQUEST_SCHEMA | Caps::EXACT_CONTEXT)
        .candidates([llama])
        .load()
        .unwrap();
    assert_eq!(model.info().offload.unwrap().layers, 0);
    let meter = Meter::open();
    let mut pairs = Vec::new();
    for group in [crate::UNSEEN].into_iter().chain(ITEMS) {
        let open = crate::choices(&group);
        let closed = product_schema(&group);
        let warmup = group == crate::UNSEEN;
        for item in group {
            let prompt = super::packing_prompt(item);
            let start_closed = first ^ (pairs.len() % 2 == 1);
            let pair = [start_closed, !start_closed].map(|strict| {
                let mut session = Session::new();
                let start = meter.start();
                let turn = model
                    .turn(&mut session)
                    .user(&prompt)
                    .greedy()
                    .reasoning(ThinkingMode::Off)
                    .max_tokens(64);
                let (value, reply) = if strict {
                    let (v, r) = turn
                        .prepare_request(&closed)
                        .unwrap()
                        .run()
                        .unwrap()
                        .into_parts();
                    (v.value, r)
                } else {
                    let (v, r) = turn
                        .prepare_request(&open)
                        .unwrap()
                        .run()
                        .unwrap()
                        .into_parts();
                    (v.value, r)
                };
                assert_eq!(value, item);
                let reading = start.finish();
                let report = reply.execution_report().unwrap();
                assert_eq!(report.outcome, gen2::planning::Outcome::Stop);
                SchemaTurn {
                    closed: strict,
                    tokens: report.completion_tokens.unwrap(),
                    answer: reply.text(),
                    reading,
                }
            });
            if warmup {
                break;
            }
            pairs.push(pair);
        }
    }
    serde_json::to_writer(out, &pairs).unwrap();
}

#[test]
fn replay_product_schemas() {
    for (first, name) in [(true, "closed"), (false, "open")] {
        let file = archive("deadlines").join(format!("schema-{name}.json"));
        let pairs: Vec<[SchemaTurn; 2]> =
            serde_json::from_reader(std::fs::File::open(file).unwrap()).unwrap();
        assert_eq!(pairs.len(), 30);
        for (i, group) in ITEMS.iter().enumerate() {
            let open = jsonschema::validator_for(crate::choices(group).as_json()).unwrap();
            let closed = jsonschema::validator_for(product_schema(group).as_json()).unwrap();
            let extra = serde_json::json!({"value":group[0],"count":3});
            assert!(open.is_valid(&extra) && !closed.is_valid(&extra));
            for (j, expected) in group.iter().enumerate() {
                for (k, row) in pairs[10 * i + j].iter().enumerate() {
                    assert_eq!(row.closed, first ^ ((j + k) % 2 == 1));
                    let answer: serde_json::Value = serde_json::from_str(&row.answer).unwrap();
                    assert_eq!(answer["value"], *expected);
                    assert!(open.is_valid(&answer));
                    if row.closed {
                        assert!(closed.is_valid(&answer));
                        let item: Product = serde_json::from_str(&row.answer).unwrap();
                        assert_eq!(item.value, *expected);
                    }
                    assert!(
                        row.tokens > 0
                            && row.reading.elapsed_us > 0
                            && row.reading.microjoules().is_some()
                    );
                }
            }
        }
    }
}
