use super::super::meter::Reading;
use super::{PLACEMENTS, Run};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Serialize, Deserialize)]
struct RoutedRun {
    source: String,
    profile_sha256: String,
    native: String,
    executable: String,
    pairs: Vec<[Turn; 2]>,
}

pub(super) const ITEMS: [[&str; 10]; 3] = [
    [
        "garden hose",
        "winter boots",
        "desk fan",
        "lemon cake",
        "lunch box",
        "brown rice",
        "water bottle",
        "tea cup",
        "fishing rod",
        "coffee beans",
    ],
    [
        "yellow hat",
        "gold ring",
        "kitchen towel",
        "milk carton",
        "pencil case",
        "dinner plate",
        "coffee table",
        "sleeping bag",
        "plastic fork",
        "pocket watch",
    ],
    [
        "hand soap",
        "travel mug",
        "baking sheet",
        "flour bag",
        "orange juice",
        "glass bottle",
        "tennis ball",
        "blue pen",
        "phone charger",
        "baseball cap",
    ],
];

#[derive(Serialize, Deserialize)]
struct Turn {
    calibrated: bool,
    selected: String,
    layers: u32,
    rank_us: Option<u64>,
    tokens: u32,
    answer: String,
    reading: Reading,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "release on the capture host, pinned Qwen, GEN2_PLACEMENT_SOURCE, GEN2_ENERGY_FIRST and GEN2_ENERGY_OUTPUT"]
fn execute_restored_placement() {
    use super::super::{FILES, Task, ThinkingMode, choices, meter::Meter, pinned_fixtures};
    use gen2::{
        Session,
        model::RequestCapabilities as Caps,
        planning::{Calibration, KvType},
    };
    use std::{env, fs::File};
    let first = env::var("GEN2_ENERGY_FIRST").unwrap();
    let offset = PLACEMENTS.iter().position(|id| *id == first).unwrap();
    let file = File::create_new(env::var_os("GEN2_ENERGY_OUTPUT").unwrap()).unwrap();
    let meter = Meter::open();
    let source = Run::from_path(env::var_os("GEN2_PLACEMENT_SOURCE").unwrap());
    assert_eq!(source.first, first);
    assert_eq!(source.ids, PLACEMENTS);
    assert_eq!(source.native, env!("GEN2_LLAMA_REVISION"));
    assert!(!source.debug_assertions);
    assert_eq!(source.artifacts, [FILES[1].1; 2]);
    let archive = source.training_table().export().unwrap();
    let table = Calibration::import(&archive, 2).unwrap();
    let profile_sha256 = hex::encode(Sha256::digest(&archive));
    let scope = super::energy_scope(true);
    let (rt, [cpu, metal]) = pinned_fixtures(PLACEMENTS, [FILES[1]; 2]);
    let candidates = [
        cpu.gpu_layers(0)
            .quality(Task::Extraction, source.scores[0]),
        metal
            .gpu_layers(29)
            .quality(Task::Extraction, source.scores[1]),
    ];
    let request = || {
        rt.auto()
            .context(2048)
            .kv_type(KvType::F16)
            .task(Task::Extraction)
            .expected_output_tokens(10)
            .require(Caps::REQUEST_SCHEMA | Caps::EXACT_CONTEXT)
            .min_quality(80)
    };
    let models = candidates
        .clone()
        .map(|c| request().candidates([c]).load().unwrap());
    let catalog = || request().candidates(candidates.clone());
    assert_eq!(
        source.keys,
        PLACEMENTS.map(|id| catalog().calibration_key(scope, id).unwrap())
    );
    let layers = models.each_ref().map(|m| m.info().offload.unwrap().layers);
    assert_eq!(layers, [0, 29]);
    let control = catalog().explain().unwrap();
    let baseline = control.selected().unwrap();
    let challenger = PLACEMENTS.iter().find(|&&id| id != baseline).unwrap();
    let schema = choices(&super::super::UNSEEN);
    for model in &models {
        model
            .turn(&mut Session::new())
            .user(super::super::copy_prompt(super::super::UNSEEN[0]))
            .reasoning(ThinkingMode::Off)
            .greedy()
            .max_tokens(64)
            .validated_request(&schema)
            .unwrap();
    }
    let mut pairs = Vec::new();
    for group in ITEMS {
        let schema = choices(&group);
        for item in group {
            let prompt = format!(
                "Packing list\nProduct: {item}\nCount: 3\nReturn the product name as the JSON field value."
            );
            let first_calibrated = (offset + pairs.len()) % 2 == 1;
            let pair = [first_calibrated, !first_calibrated].map(|calibrated| {
                let mut session = Session::new();
                let start = meter.start();
                let mut req = catalog();
                if calibrated {
                    req = req
                        .calibrate_verified_pair(&table, scope, baseline, challenger)
                        .unwrap();
                }
                let plan = req.plan().unwrap();
                let model = plan.load().unwrap();
                let response = model
                    .turn(&mut session)
                    .user(&prompt)
                    .reasoning(ThinkingMode::Off)
                    .greedy()
                    .max_tokens(64)
                    .prepare_request(&schema)
                    .unwrap()
                    .run()
                    .unwrap();
                let (answer, reply) = response.into_parts();
                assert_eq!(answer.value, item);
                let reading = start.finish();
                let report = reply.execution_report().unwrap();
                assert_eq!(report.outcome, gen2::planning::Outcome::Stop);
                let index = models.iter().position(|m| m.id() == model.id()).unwrap();
                let selected = PLACEMENTS[index];
                assert_eq!(plan.explanation().selected(), Some(selected));
                Turn {
                    calibrated,
                    selected: selected.into(),
                    layers: layers[index],
                    rank_us: plan
                        .explanation()
                        .ranked_completion_p95(selected)
                        .map(|d| d.as_micros() as u64),
                    tokens: report.completion_tokens.unwrap(),
                    answer: reply.text(),
                    reading,
                }
            });
            pairs.push(pair);
        }
    }
    let executable = hex::encode(Sha256::digest(
        std::fs::read(env::current_exe().unwrap()).unwrap(),
    ));
    serde_json::to_writer(
        file,
        &RoutedRun {
            source: first,
            profile_sha256,
            native: env!("GEN2_LLAMA_REVISION").into(),
            executable,
            pairs,
        },
    )
    .unwrap();
}

#[test]
fn replay_routed_placements() {
    check_series("");
    check_series("repeat");
}

fn check_series(series: &str) {
    let dir = super::archive(series);
    let mut executable = None;
    for (offset, first) in PLACEMENTS.iter().enumerate() {
        let source = Run::from_path(dir.join(format!("{first}-first.json")));
        let path = dir.join(format!("routed-{first}.json"));
        let run: RoutedRun = serde_json::from_reader(std::fs::File::open(path).unwrap()).unwrap();
        assert_eq!(run.source, *first);
        assert_eq!(run.native, source.native);
        assert_eq!(hex::decode(&run.executable).unwrap().len(), 32);
        assert_eq!(
            executable.get_or_insert(run.executable.clone()),
            &run.executable
        );
        let table = source.training_table();
        assert_eq!(
            run.profile_sha256,
            hex::encode(Sha256::digest(table.export().unwrap()))
        );
        assert_eq!(run.pairs.len(), ITEMS.iter().flatten().count());
        let mut measurements = [Vec::new(), Vec::new()];
        let mut identical = Vec::new();
        for (i, (pair, item)) in run.pairs.iter().zip(ITEMS.iter().flatten()).enumerate() {
            if pair[0].answer == pair[1].answer {
                assert_eq!(pair[0].tokens, pair[1].tokens);
                let static_index = (offset + i) % 2;
                identical.push(
                    i128::from(pair[static_index].reading.elapsed_us)
                        - i128::from(pair[1 - static_index].reading.elapsed_us),
                );
            }
            for (j, turn) in pair.iter().enumerate() {
                let policy = (offset + i + j) % 2;
                assert_eq!(turn.calibrated, policy == 1);
                let expected = if turn.calibrated {
                    &source.learned
                } else {
                    &source.baseline
                };
                assert_eq!(&turn.selected, expected);
                let index = PLACEMENTS
                    .iter()
                    .position(|&id| id == turn.selected)
                    .unwrap();
                assert_eq!(turn.layers, [0, 29][index]);
                assert_eq!(
                    turn.rank_us,
                    turn.calibrated
                        .then(|| table.estimate(source.keys[index]).unwrap().p95_us)
                );
                assert!((1..=64).contains(&turn.tokens));
                let answer: serde_json::Value = serde_json::from_str(&turn.answer).unwrap();
                assert_eq!(answer, serde_json::json!({"value":item}));
                assert!(turn.reading.elapsed_us > 0 && turn.reading.microjoules().is_some());
                measurements[policy].push(turn.reading);
            }
        }
        identical.sort_unstable();
        assert_eq!(identical.len(), 23);
        println!(
            "{first} first, {} byte-identical pairs, median saving {} us",
            identical.len(),
            identical[identical.len() / 2]
        );
        for (policy, mut samples) in ["static", "calibrated"].into_iter().zip(measurements) {
            samples.sort_by_key(|r| r.elapsed_us);
            let p95 = samples[(95 * samples.len()).div_ceil(100) - 1].elapsed_us;
            let total: u64 = samples.iter().map(|r| r.energy_nj.unwrap()).sum();
            let fast = samples.iter().filter(|r| r.elapsed_us < 100_000).count();
            println!(
                "{series} {first} first, {policy}, p95 {p95} us, {fast} under 100 ms, {} nJ per correct answer",
                total / samples.len() as u64
            );
        }
    }
}
