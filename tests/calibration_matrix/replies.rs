use super::{
    Calibration, CalibrationScope, IDS, MemoryPeaks, Outcome, Task, ThinkingMode, fixtures,
    meter::Meter,
};
use gen2::{
    Model, Runtime, Session,
    planning::{
        CalibrationKey, Delivery, KvType, NativePhase, PrefillPolicy, Request, RequestId,
        TrialOutcome,
    },
};
use serde_json::json;
use std::{
    env,
    fs::File,
    io::Write,
    time::{Duration, Instant},
};

const CAP: usize = 32;
const SCOPE: CalibrationScope<'static> = CalibrationScope {
    device: "local macOS arm64 CPU four threads",
    workload: "exact bicycle sentence, fresh chat, greedy, reasoning off, v1",
};

fn sentence(i: usize, color: &str) -> String {
    let long = i.is_multiple_of(2);
    let suffix = if long {
        " at the end of the garden"
    } else {
        ""
    };
    format!("The {color} bicycle is parked beside the wooden gate{suffix}.")
}

fn measure(
    rt: &Runtime,
    meter: &Meter,
    expected: &str,
    target: &mut Calibration,
    request: impl FnOnce() -> Request,
) -> (CalibrationKey, serde_json::Value) {
    let prompt = format!("Repeat exactly this sentence and nothing else: {expected}");
    let (key, row, _) = measure_case(rt, meter, (SCOPE, prompt, expected), target, request);
    (key, row)
}

fn measure_case(
    rt: &Runtime,
    meter: &Meter,
    (scope, prompt, expected): (CalibrationScope<'_>, String, &str),
    target: &mut Calibration,
    request: impl FnOnce() -> Request,
) -> (CalibrationKey, serde_json::Value, RequestId) {
    let mut session = Session::new();
    let mut peaks = MemoryPeaks::default();
    peaks.sample(rt).unwrap();
    let window = meter.start();
    let request = request();
    let mut trial = request.calibration_trial(scope).unwrap();
    let reply = trial
        .reply_turn(&mut session)
        .unwrap()
        .user(prompt)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(CAP)
        .run()
        .unwrap();
    let report = reply.execution_report().unwrap();
    let correct = report.outcome == Outcome::Stop && reply.text().trim() == expected;
    let reading = window.finish();
    peaks.sample(rt).unwrap();
    let preview = request.explain_detailed().unwrap();
    let load = rt.explain_analyze(report.request_id).unwrap().load.unwrap();
    assert_eq!(load.attempts[0].explanation, preview.plan);
    assert_eq!(load.commits[0].completion, preview.completion);
    assert_eq!(
        load.commits[0].calibration_evidence,
        preview.calibration_evidence
    );
    let id = preview.plan.selected().unwrap();

    let deadline = Instant::now() + Duration::from_secs(2);
    let measurement = loop {
        match trial
            .record(target, correct, reading.microjoules(), peaks)
            .unwrap()
        {
            TrialOutcome::Recorded(m) => break m,
            TrialOutcome::Pending if Instant::now() < deadline => std::thread::yield_now(),
            other => panic!("missing trial for {id}: {other:?}"),
        }
    };
    let key = trial.recorded_key().unwrap();
    let row = json!({"model":id, "tokens":report.completion_tokens, "correct":correct,
        "reading":reading, "measurement":measurement, "peaks":peaks});
    (key, row, report.request_id)
}

#[test]
#[ignore = "requires both pinned GGUFs on Apple silicon and a new GEN2_REPLY_MATRIX file"]
fn rank_whole_replies() {
    let mut out = File::create_new(env::var_os("GEN2_REPLY_MATRIX").unwrap()).unwrap();
    let meter = Meter::open();
    let (rt, [a, b]) = fixtures();
    let catalog = [
        a.quality(Task::Assistant, 100),
        b.quality(Task::Assistant, 90),
    ];
    let request = || {
        rt.auto()
            .context(2048)
            .gpu_layers(0)
            .task(Task::Assistant)
            .min_quality(90)
            .expected_output_tokens(12)
            .completion_target(Duration::from_millis(100))
    };
    let single = |i: usize| request().candidates([catalog[i].clone()]);
    let both = || request().candidates(catalog.clone());
    let models = [0, 1].map(|i| single(i).load().unwrap());
    for model in &models {
        assert_eq!(model.info().offload.unwrap().layers, 0);
    }
    assert_eq!(both().explain().unwrap().selected(), Some(IDS[0]));
    let keys = [0, 1].map(|i| {
        single(i)
            .calibration_key(SCOPE, IDS[i])
            .unwrap()
            .for_reply(CAP)
    });
    assert!(keys.iter().all(|k| k.warm));
    let mut table = Calibration::new(2);
    let first = match env::var("GEN2_ENERGY_FIRST").unwrap().as_str() {
        "llama" => 0,
        "qwen" => 1,
        _ => panic!("choose llama or qwen"),
    };
    let calibrated = |data: &Calibration| {
        both()
            .calibrate_verified_replies(data, SCOPE, IDS[0], IDS[1], CAP)
            .unwrap()
    };
    let mut all_correct = true;
    let mut pair =
        |i: usize, color: &str, target: &mut Calibration, frozen: Option<&Calibration>| {
            let expected = sentence(i, color);
            let start = (first + i / 2) % 2;
            for arm in [start, 1 - start] {
                let (key, mut row) = measure(&rt, &meter, &expected, target, || match frozen {
                    None => single(arm),
                    Some(data) if arm == 1 => calibrated(data),
                    Some(_) => both(),
                });
                let id = row["model"].as_str().unwrap();
                let j = IDS.iter().position(|&name| name == id).unwrap();
                assert_eq!(key, keys[j]);
                all_correct &= row["correct"] == true;
                row["pair"] = json!(i);
                row["arm"] = json!(arm);
                row["color"] = json!(color);
                row["long"] = json!(i.is_multiple_of(2));
                writeln!(out, "{row}").unwrap();
            }
        };
    pair(0, "red", &mut Calibration::new(2), None);
    for i in 1..=60 {
        pair(i, ["red", "blue", "green"][(i - 1) % 3], &mut table, None);
    }
    let table = Calibration::import(&table.export().unwrap(), 2).unwrap();
    for key in keys {
        assert!(table.estimate(key).is_none());
        assert!(table.expected_visible_tokens(key).is_none());
    }
    let ordinary = both()
        .calibrate_verified_pair(&table, SCOPE, IDS[0], IDS[1])
        .unwrap()
        .explain()
        .unwrap();
    assert!(!ordinary.calibration.as_ref().unwrap().applied);
    let decision = calibrated(&table).explain_detailed().unwrap();
    let changed = both()
        .calibrate_verified_replies(&table, SCOPE, IDS[0], IDS[1], CAP - 1)
        .unwrap()
        .explain()
        .unwrap();
    assert_eq!(changed.selected(), Some(IDS[0]));
    assert!(!changed.calibration.unwrap().applied);
    let mut discard = Calibration::new(2);
    for i in 61..=94 {
        pair(
            i,
            ["black", "white", "yellow"][(i - 1) % 3],
            &mut discard,
            Some(&table),
        );
    }
    println!("{decision}");
    let metadata = json!({"native":env!("GEN2_LLAMA_REVISION"),"files":super::FILES.map(|(_,sha)|sha),
        "decision":decision,"control":ordinary.selected(),"cap":CAP,"first":IDS[first]});
    writeln!(out, "{metadata}").unwrap();
    assert!(all_correct);
    assert!(decision.plan.calibration.as_ref().unwrap().applied);
    assert_eq!(decision.plan.selected(), Some(IDS[1]));
}

const CATALOG: [&str; 3] = [IDS[0], IDS[1], "qwen-q8"];

fn catalog_variants() -> (Runtime, [super::Candidate; 3]) {
    let (rt, pair) = fixtures();
    (rt, reply_catalog(pair))
}

fn reply_catalog([a, b]: [super::Candidate; 2]) -> [super::Candidate; 3] {
    let (var, digest) = super::FILES[1];
    let q8 = super::Candidate::verified_local(
        CATALOG[2],
        env::var_os(var).unwrap(),
        hex::decode(digest).unwrap().try_into().unwrap(),
    )
    .unwrap();
    [
        a.quality(Task::Assistant, 100).kv_type(KvType::F16),
        b.quality(Task::Assistant, 90).kv_type(KvType::F16),
        q8.quality(Task::Assistant, 90).kv_type(KvType::Q8),
    ]
}

fn catalog_request(rt: &Runtime) -> Request {
    rt.auto()
        .context(2048)
        .gpu_layers(0)
        .task(Task::Assistant)
        .min_quality(90)
        .expected_output_tokens(12)
        .completion_target(Duration::from_millis(100))
}

#[test]
#[ignore = "requires both pinned GGUFs on Apple silicon and a fresh GEN2_CATALOG_MATRIX path"]
fn review_catalog_replies() {
    let mut out = File::create_new(env::var_os("GEN2_CATALOG_MATRIX").unwrap()).unwrap();
    let meter = Meter::open();
    let (rt, catalog) = catalog_variants();
    let ids = CATALOG;
    let request = || catalog_request(&rt);
    let single = |i: usize| request().candidates([catalog[i].clone()]);
    let models = [0, 1, 2].map(|i| single(i).load().unwrap());
    for (i, m) in models.iter().enumerate() {
        assert_eq!(m.info().offload.unwrap().layers, 0);
        assert!(models[..i].iter().all(|prior| prior.id() != m.id()));
    }
    let keys = [0, 1, 2].map(|i| {
        single(i)
            .calibration_key(SCOPE, ids[i])
            .unwrap()
            .for_reply(CAP)
    });
    assert!(keys.iter().all(|k| k.warm));
    assert_ne!(keys[1], keys[2]);
    let reverse = match env::var("GEN2_CATALOG_ORDER").as_deref() {
        Ok("forward") => false,
        Ok("reverse") => true,
        _ => panic!("set GEN2_CATALOG_ORDER to forward or reverse"),
    };
    let mut table = Calibration::new(3);
    let mut observe = |i: usize, color: &str, target: &mut Calibration| {
        let expected = sentence(i, color);
        let mut order = [0, 1, 2];
        order.rotate_left(i / 2 % 3);
        if i.is_multiple_of(2) != reverse {
            order.reverse();
        }
        for arm in order {
            let (key, mut row) = measure(&rt, &meter, &expected, target, || single(arm));
            assert_eq!(key, keys[arm]);
            assert_eq!(row["model"], ids[arm]);
            row["round"] = json!(i);
            row["color"] = json!(color);
            row["long"] = json!(i.is_multiple_of(2));
            writeln!(out, "{row}").unwrap();
            assert_eq!(row["correct"], true);
        }
    };
    observe(0, "red", &mut Calibration::new(3));
    for i in 1..=60 {
        observe(i, ["red", "blue", "green"][(i - 1) % 3], &mut table);
    }
    let table = Calibration::import(&table.export().unwrap(), 3).unwrap();
    let review = request().candidates(catalog.clone());
    let baseline = review.explain_detailed().unwrap();
    assert_eq!(baseline.plan.selected(), Some(ids[0]));
    let decision = review.review_verified_replies(&table, SCOPE, CAP).unwrap();
    assert_eq!(decision.baseline, baseline);
    assert_eq!(decision.comparisons.len(), 2);
    for (i, comparison) in (1..=2).zip(&decision.comparisons) {
        let separate = request()
            .candidates([catalog[0].clone(), catalog[i].clone()])
            .calibrate_verified_replies(&table, SCOPE, ids[0], ids[i], CAP)
            .unwrap()
            .explain_detailed()
            .unwrap();
        assert_eq!(comparison.selected.as_deref(), separate.plan.selected());
        assert_eq!(Some(&comparison.review), separate.plan.calibration.as_ref());
        assert_eq!(
            comparison.evidence.as_ref(),
            separate.calibration_evidence.as_deref()
        );
    }
    let mut review_ns = Vec::new();
    for _ in 0..100 {
        let start = Instant::now();
        let next = review.review_verified_replies(&table, SCOPE, CAP).unwrap();
        review_ns.push(start.elapsed().as_nanos() as u64);
        assert_eq!(next, decision);
    }
    assert_eq!(review.explain_detailed().unwrap(), baseline);
    assert_eq!(review.plan().unwrap().explain_detailed(), baseline);
    assert!(
        review
            .review_verified_replies(&table, SCOPE, CAP - 1)
            .unwrap()
            .suggested_challenger
            .is_none()
    );
    let mut discard = Calibration::new(3);
    for i in 61..=78 {
        observe(i, ["black", "white", "yellow"][(i - 1) % 3], &mut discard);
    }
    writeln!(
        out,
        "{}",
        json!({"native":env!("GEN2_LLAMA_REVISION"),"files":super::FILES.map(|(_,sha)|sha),
        "cap":CAP, "reverse":reverse, "review_ns":review_ns, "decision":decision})
    )
    .unwrap();
}

const HOLDOUT: CalibrationScope<'static> = CalibrationScope {
    workload: "extract status field from a shipping record, fresh chat, greedy, reasoning off, v1",
    ..SCOPE
};

#[derive(Clone, Copy)]
enum Qualification {
    Cpu,
    JointCpu,
    Metal(PrefillPolicy),
}

impl Qualification {
    const LAYERS: u32 = 29;

    fn from_env() -> Self {
        let joint = env::var_os("GEN2_JOINT_DEADLINES");
        let policy = match env::var("GEN2_QUALIFICATION_METAL").as_deref() {
            Err(env::VarError::NotPresent) => {
                return if joint.is_some() {
                    Self::JointCpu
                } else {
                    Self::Cpu
                };
            }
            Ok("Responsive") => PrefillPolicy::Responsive,
            Ok("FirstText") => PrefillPolicy::FirstText,
            _ => panic!("set GEN2_QUALIFICATION_METAL to Responsive or FirstText"),
        };
        assert_eq!(
            joint.as_deref(),
            Some(std::ffi::OsStr::new("1")),
            "Metal requires GEN2_JOINT_DEADLINES=1"
        );
        Self::Metal(policy)
    }

    fn catalog(self) -> (Runtime, [super::Candidate; 3]) {
        let Self::Metal(policy) = self else {
            return catalog_variants();
        };
        let (rt, pair) = super::matrix_with_policy(IDS, super::FILES, false, Some(policy));
        (
            rt,
            reply_catalog(pair).map(|variant| variant.gpu_layers(Self::LAYERS)),
        )
    }

    fn scope(self, mut scope: CalibrationScope<'_>) -> CalibrationScope<'_> {
        if let Self::Metal(_) = self {
            scope.device = "local macOS arm64 Apple M4 Pro Metal, full offload";
        }
        scope
    }

    fn request(self, rt: &Runtime) -> Request {
        let request = catalog_request(rt);
        let request = match self {
            Self::Cpu => return request,
            Self::JointCpu => request,
            Self::Metal(_) => request.gpu_layers(Self::LAYERS),
        };
        request.first_visible_target(Duration::from_millis(80))
    }

    fn check_row(self, rt: &Runtime, id: RequestId, model: &Model, row: &mut serde_json::Value) {
        use gen2::advanced::runtime::KvReuse;
        let offload = model.info().offload.unwrap();
        let Self::Metal(policy) = self else {
            assert_eq!(offload.layers, 0);
            return;
        };
        assert_eq!(offload.backend.as_deref(), Some("MTL"));
        assert_eq!(offload.device.as_deref(), Some("Apple M4 Pro"));
        assert_eq!(
            (offload.layers, offload.total),
            (Self::LAYERS, Self::LAYERS)
        );
        let analysis = after_release(rt, id);
        let report = &analysis.report;
        assert_eq!(json!(report.plan.model_id), json!(model.id()));
        assert_eq!(report.kv_reuse, Some(KvReuse::Cold));
        let actual = analysis.schedule.unwrap().prefill_policy;
        assert_eq!(actual, policy);
        let prefill = &analysis.native[&NativePhase::Prefill];
        let tokens = prefill.submitted_tokens.unwrap();
        assert!(prefill.calls > 0 && tokens > 0);
        assert_eq!(tokens, u64::from(report.prompt_tokens.unwrap()));
        row["offload"] = json!(offload);
        row["policy"] = json!(actual);
        row["prefill_calls"] = json!(prefill.calls);
        row["prompt_tokens"] = json!(tokens);
    }
}

fn qualification_dir() -> std::path::PathBuf {
    env::var_os("GEN2_QUALIFICATION_DIR").unwrap().into()
}

fn shipping_record(i: usize) -> (String, String) {
    let cargo = ["Paper", "Tea", "Coffee", "Silk", "Rice", "Glass"][i % 6];
    let place = ["north", "south", "east", "west", "front"][i / 6 % 5];
    let expected = format!("{cargo} crates are ready at the {place} desk.");
    let prompt = format!(
        "Extract only the Status value from this record. Keep the punctuation and omit the label.\nOrder: {}\nStatus: {expected}\nPriority: normal",
        1000 + i
    );
    (prompt, expected)
}

#[test]
#[ignore = "collect two fresh processes using GEN2_QUALIFICATION_DIR and GEN2_WINDOW=1 then 2"]
fn collect_reply_window() {
    let settings = Qualification::from_env();
    let dir = qualification_dir();
    let window: usize = env::var("GEN2_WINDOW").unwrap().parse().unwrap();
    assert!((1..=2).contains(&window));
    let mut out = File::create_new(dir.join(format!("window-{window}.jsonl"))).unwrap();
    let meter = Meter::open();
    let (rt, catalog) = settings.catalog();
    let single = |i: usize| {
        let request = match settings {
            Qualification::Metal(_) => settings.request(&rt),
            _ => catalog_request(&rt),
        };
        request.candidates([catalog[i].clone()])
    };
    let models = [0, 1, 2].map(|i| single(i).load().unwrap());
    let mut table = if window == 1 {
        Calibration::new(6)
    } else {
        Calibration::import(&std::fs::read(dir.join("window-1.table")).unwrap(), 6).unwrap()
    };
    for round in 0..=30 {
        let i = (window - 1) * 30 + round;
        let mut order = [0, 1, 2];
        order.rotate_left(i / 2 % 3);
        if i.is_multiple_of(2) != (window == 1) {
            order.reverse();
        }
        for arm in order {
            let copy = sentence(i, ["red", "blue", "green"][i % 3]);
            let (prompt, status) = shipping_record(i);
            let mut cases = [
                (
                    settings.scope(SCOPE),
                    format!("Repeat exactly this sentence and nothing else: {copy}"),
                    copy,
                ),
                (settings.scope(HOLDOUT), prompt, status),
            ];
            if i.is_multiple_of(2) {
                cases.reverse();
            }
            for (scope, prompt, expected) in cases {
                let mut discard = Calibration::new(1);
                let target = if round == 0 { &mut discard } else { &mut table };
                let (key, mut row, id) =
                    measure_case(&rt, &meter, (scope, prompt, &expected), target, || {
                        single(arm)
                    });
                assert_eq!(
                    key,
                    single(arm)
                        .calibration_key(scope, CATALOG[arm])
                        .unwrap()
                        .for_reply(CAP)
                );
                assert!(key.warm);
                settings.check_row(&rt, id, &models[arm], &mut row);
                assert_eq!(row["model"], CATALOG[arm]);
                row["round"] = json!(round);
                row["window"] = json!(window);
                row["holdout"] = json!(scope.workload == HOLDOUT.workload);
                writeln!(out, "{row}").unwrap();
            }
        }
    }
    File::create_new(dir.join(format!("window-{window}.table")))
        .unwrap()
        .write_all(&table.export().unwrap())
        .unwrap();
}

const COPY: CalibrationScope<'static> = CalibrationScope {
    workload: "exact library sentence, fresh chat, greedy, reasoning off, v1",
    ..SCOPE
};

fn library(i: usize) -> (String, String) {
    let color = ["orange", "purple", "pink", "brown", "gray", "silver"][i % 6];
    let item = [
        "book", "pen", "pencil", "box", "folder", "notebook", "bag", "cup", "key", "map",
    ][i / 6 % 10];
    let place = if i <= 60 { "library" } else { "school" };
    let expected = format!("The {color} {item} is on the table in the {place}.");
    (
        format!("Repeat exactly this sentence and nothing else: {expected}"),
        expected,
    )
}

#[test]
#[ignore = "after window 2, collect the narrower copy task with GEN2_WINDOW=1 then 2"]
fn collect_library_window() {
    let settings = Qualification::from_env();
    let dir = qualification_dir();
    let window: usize = env::var("GEN2_WINDOW").unwrap().parse().unwrap();
    assert!((1..=2).contains(&window));
    let mut out = File::create_new(dir.join(format!("library-{window}.jsonl"))).unwrap();
    let meter = Meter::open();
    let (rt, catalog) = settings.catalog();
    let single = |i: usize| settings.request(&rt).candidates([catalog[i].clone()]);
    let models = [0, 1, 2].map(|i| single(i).load().unwrap());
    let previous = if window == 1 {
        "window-2.table"
    } else {
        "library-1.table"
    };
    let mut table = Calibration::import(&std::fs::read(dir.join(previous)).unwrap(), 8).unwrap();
    let scope = settings.scope(COPY);
    let review = settings
        .request(&rt)
        .candidates(catalog.clone())
        .review_verified_replies(&table, settings.scope(SCOPE), CAP)
        .unwrap();
    let winner = review.suggested_challenger.unwrap();
    let index = CATALOG.iter().position(|&id| id == winner).unwrap();
    for round in 0usize..=30 {
        let mut order = [0, index];
        if round.is_multiple_of(2) != (window == 1) {
            order.reverse();
        }
        for arm in order {
            let (prompt, expected) = library(30 * (window - 1) + round);
            let mut discard = Calibration::new(1);
            let target = if round == 0 { &mut discard } else { &mut table };
            let (key, mut row, id) =
                measure_case(&rt, &meter, (scope, prompt, &expected), target, || {
                    single(arm)
                });
            assert_eq!(
                key,
                single(arm)
                    .calibration_key(scope, CATALOG[arm])
                    .unwrap()
                    .for_reply(CAP)
            );
            assert!(key.warm);
            settings.check_row(&rt, id, &models[arm], &mut row);
            assert_eq!(row["model"], CATALOG[arm]);
            row["round"] = json!(round);
            row["window"] = json!(window);
            writeln!(out, "{row}").unwrap();
        }
    }
    File::create_new(dir.join(format!("library-{window}.table")))
        .unwrap()
        .write_all(&table.export().unwrap())
        .unwrap();
}

#[test]
#[ignore = "run after collect_reply_window in a third process with GEN2_QUALIFICATION_DIR"]
fn apply_reply_qualification() {
    compare_dispatch(
        "window-2.table",
        "decisions.jsonl",
        HOLDOUT,
        shipping_record,
    );
}

#[test]
#[ignore = "run after both collect_library_window launches"]
fn apply_library_qualification() {
    compare_dispatch("library-2.table", "copies.jsonl", COPY, library);
}

fn compare_dispatch(
    profile: &str,
    output: &str,
    scope: CalibrationScope<'_>,
    case: fn(usize) -> (String, String),
) {
    use gen2::planning::ReplyQualificationOutcome::{HoldoutRejected, Qualified};
    let settings = Qualification::from_env();
    let dir = qualification_dir();
    let table = Calibration::import(&std::fs::read(dir.join(profile)).unwrap(), 8).unwrap();
    let mut out = File::create_new(dir.join(output)).unwrap();
    let meter = Meter::open();
    let (rt, catalog) = settings.catalog();
    let single = |i: usize| settings.request(&rt).candidates([catalog[i].clone()]);
    let models = [0, 1, 2].map(|i| single(i).load().unwrap());
    let request = || settings.request(&rt).candidates(catalog.clone());
    let qualify = |r: &Request| {
        r.plan_qualified_replies(&table, settings.scope(SCOPE), scope.workload, CAP)
            .unwrap()
    };
    let frozen = request();
    let review = frozen
        .review_verified_replies(&table, settings.scope(SCOPE), CAP)
        .unwrap();
    let preview = qualify(&frozen).explain_detailed();
    let joint = preview.plan.requirements.first_visible_target.is_some();
    let gate = preview.reply_qualification.as_ref().unwrap();
    if gate.outcome == HoldoutRejected {
        assert_eq!(preview.plan, review.baseline.plan);
        assert_eq!(preview.completion, review.baseline.completion);
    }
    assert_eq!(frozen.explain_detailed().unwrap(), review.baseline);
    assert_eq!(gate.comparisons, review.comparisons);
    assert_eq!(gate.suggested_challenger, review.suggested_challenger);
    assert!(matches!(gate.outcome, Qualified | HoldoutRejected));
    let suggestion = gate.suggested_challenger.as_deref().unwrap();
    let index = CATALOG.iter().position(|&id| id == suggestion).unwrap();
    let times: Vec<_> = (0..100)
        .map(|_| {
            let start = Instant::now();
            let plan = qualify(&frozen);
            let ns = start.elapsed().as_nanos() as u64;
            assert_eq!(plan.explain_detailed(), preview);
            ns
        })
        .collect();
    let info = json!({"native":env!("GEN2_LLAMA_REVISION"),"files":super::FILES.map(|(_,sha)|sha),
        "decision":preview,"cap":CAP,"plan_ns":times});
    writeln!(out, "{info}").unwrap();
    for round in 0..=18 {
        let mut order = ["static", "suggested", "qualified"];
        order.rotate_left(round / 2 % 3);
        if round.is_multiple_of(2) {
            order.reverse();
        }
        for arm in order {
            let (prompt, expected) = case(100 + round);
            let mut session = Session::new();
            let window = meter.start();
            let (plan, expected_index) = match arm {
                "suggested" => (single(index).plan().unwrap(), index),
                "qualified" => (
                    qualify(&request()),
                    if gate.outcome == Qualified { index } else { 0 },
                ),
                _ => (request().plan().unwrap(), 0),
            };
            let load = rt.load_plan_report(&plan);
            let model = load.result.unwrap();
            let reply = model
                .turn(&mut session)
                .user(prompt)
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(CAP)
                .run()
                .unwrap();
            let report = reply.execution_report().unwrap();
            let correct = report.outcome == Outcome::Stop && reply.text().trim() == expected;
            let reading = window.finish();
            let detail = plan.explain_detailed();
            let expected_gate = (arm == "qualified").then_some(gate);
            assert_eq!(detail.reply_qualification.as_ref(), expected_gate);
            assert_eq!(detail.plan.selected(), Some(CATALOG[expected_index]));
            assert_eq!(model.id(), models[expected_index].id());
            let saved = rt.explain_analyze(report.request_id).unwrap().load.unwrap();
            assert_eq!(saved.attempts[0].explanation, detail.plan);
            assert_eq!(saved.commits[0].reply_qualification.as_ref(), expected_gate);
            assert_eq!(saved.commits[0].completion, detail.completion);
            assert_eq!(
                saved.commits[0].calibration_evidence,
                detail.calibration_evidence
            );
            assert_eq!(load.commits[0].reply_qualification.as_ref(), expected_gate);
            let mut row = json!({"arm":arm,"round":round,"model":detail.plan.selected(),
                "correct":correct,"tokens":report.completion_tokens,"reading":reading});
            settings.check_row(&rt, report.request_id, &model, &mut row);
            if joint {
                row["setup_us"] = json!(load.commits[0].elapsed_us);
                row["first_us"] = json!(report.first_visible_us.unwrap());
                row["completion_us"] = json!(report.elapsed_us);
                if arm == "qualified" {
                    let explain = detail.to_string();
                    let analysis = rt.explain_analyze(report.request_id).unwrap();
                    assert!(explain.contains("Reply qualification"));
                    assert!(analysis.to_string().contains("Reply qualification"));
                }
            }
            writeln!(out, "{row}").unwrap();
        }
    }
}

fn withdraw_context(rt: &Runtime) {
    use gen2::planning::{HostSignals, Thermal};
    for thermal in [Some(Thermal::Fair), None] {
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let mut sample = HostSignals::at(Instant::now());
            sample.thermal = thermal;
            if rt.update_host_signals(sample) {
                break;
            }
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
    }
}

#[test]
#[ignore = "needs both pinned GGUFs, GEN2_REPLY_MODEL and a new GEN2_ALLOCATION_FILE"]
fn forecast_independent_replies() {
    run_forecast(ForecastWorkload::Independent);
}

#[test]
#[ignore = "needs both pinned GGUFs, GEN2_REPLY_MODEL and a new GEN2_ALLOCATION_FILE"]
fn forecast_by_input_size() {
    run_forecast(ForecastWorkload::AnimalCopies);
}

#[test]
#[ignore = "needs both pinned GGUFs, GEN2_REPLY_MODEL and a new GEN2_ALLOCATION_FILE"]
fn forecast_titles() {
    run_forecast(ForecastWorkload::Titles);
}

enum ForecastWorkload {
    Independent,
    AnimalCopies,
    Titles,
}

fn title_prompt(round: usize) -> String {
    if round == 0 {
        return "Write a short title for a story about a lonely owl.".into();
    }
    let j = (round - 1) / 2;
    let (adjective, noun) = if j < 30 {
        (
            ["lost", "brave", "sleepy", "golden", "silent"][j % 5],
            ["fox", "sailor", "dragon", "clock", "garden", "robot"][j / 5],
        )
    } else {
        (
            ["shy", "clever", "tiny"][j % 3],
            ["whale", "baker", "bird", "pirate", "wizard"][(j - 30) / 3],
        )
    };
    let suffix = if round.is_multiple_of(2) {
        " The story takes place in a small town by the sea."
    } else {
        ""
    };
    format!("Write a short title for a story about a {adjective} {noun}.{suffix}")
}

fn animal_sentence(round: usize) -> String {
    let i = round.saturating_sub(1) / 2;
    let long = round.is_multiple_of(2);
    if round <= 60 {
        let color = ["red", "blue", "green", "black", "white"][i % 5];
        let animal = ["dog", "cat", "fox", "horse", "bird", "rabbit"][i / 5];
        let suffix = if long {
            " at the other end of the garden"
        } else {
            ""
        };
        format!("The {color} {animal} is waiting near the gate{suffix}.")
    } else {
        let color = ["gray", "pink", "brown"][i % 3];
        let animal = ["cow", "sheep", "bear", "duck", "goat"][(i - 30) / 3];
        let suffix = if long {
            " on the far side of the river"
        } else {
            ""
        };
        format!("A {color} {animal} is standing by the bridge{suffix}.")
    }
}

fn run_forecast(workload: ForecastWorkload) {
    use ForecastWorkload::{AnimalCopies, Independent, Titles};
    use gen2::planning::{
        ForecastMiss,
        GenerationContext::{Created, Reused},
        NativePhase, PrefillPolicy,
    };
    let name = env::var("GEN2_REPLY_MODEL").unwrap();
    let index = IDS.iter().position(|&id| id == name).unwrap();
    let mut file = File::create_new(env::var_os("GEN2_ALLOCATION_FILE").unwrap()).unwrap();
    let meter = Meter::open();
    let (rt, catalog) = super::runtime_for_matrix(IDS, super::FILES, true);
    let candidate = catalog[index]
        .clone()
        .quality(Task::Assistant, 90)
        .kv_type(KvType::F16);
    let metal = env::var("GEN2_REPLY_METAL").as_deref() == Ok("1");
    let request = || {
        catalog_request(&rt)
            .gpu_layers(if metal { 29 } else { 0 })
            .candidates([candidate.clone()])
    };
    let model = request().load().unwrap();
    let offload = model.info().offload.unwrap();
    if metal {
        assert_eq!(offload.backend.as_deref(), Some("MTL"));
        assert_eq!((offload.layers, offload.total), (29, 29));
    } else {
        assert_eq!(offload.layers, 0);
    }
    let sized = matches!(workload, AnimalCopies | Titles);
    let scope = CalibrationScope {
        workload: match workload {
            Independent => "independent sentence copies, greedy, reasoning off, v1",
            AnimalCopies => "animal sentence copies, greedy, reasoning off, v1",
            Titles => "short story titles, greedy, reasoning off, v1",
        },
        device: if metal {
            "local macOS arm64 Metal, full offload"
        } else {
            SCOPE.device
        },
    };
    let base = request().calibration_key(scope, &name).unwrap();
    assert!(base.warm);
    let mut table = Calibration::new(2);
    let mut holdout = Calibration::new(2);
    let mut all_correct = true;
    let generation = || {
        model
            .generate("Preview only")
            .greedy()
            .reasoning(ThinkingMode::Off)
    };
    assert!(generation().max_tokens(CAP).prepare_context().unwrap());
    assert!(matches!(
        generation()
            .explain_for(Delivery::Complete)
            .forecast(&table, base)
            .outcome,
        Err(ForecastMiss::OutputLimit)
    ));
    let mut freeze = None;
    let training = if sized { 60 } else { 30 };
    for round in 0usize..=training + 30 {
        let expected = match workload {
            Independent if round <= training => {
                Some(sentence(round, ["red", "blue", "green"][round % 3]))
            }
            Independent => Some(library(round).1),
            AnimalCopies => Some(animal_sentence(round)),
            Titles => None,
        };
        let prompt = match &expected {
            Some(copy) => format!("Repeat exactly this sentence and nothing else: {copy}"),
            None => title_prompt(round),
        };
        let mut order = [Created, Reused];
        if (round / 2 + index).is_multiple_of(2) {
            order.reverse();
        }
        for context in order {
            if context == Created {
                withdraw_context(&rt);
            }
            let mut peaks = MemoryPeaks::default();
            peaks.sample(&rt).unwrap();
            let window = meter.start();
            let mut trial = request().calibration_trial(scope).unwrap();
            assert_eq!(trial.key(), base);
            let turn = if sized {
                trial.generate_reply_with_input_size(prompt.clone())
            } else {
                trial.generate_reply(prompt.clone())
            }
            .unwrap()
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(CAP);
            let clock = Instant::now();
            let forecast = turn.explain_for(Delivery::Complete).forecast(&table, base);
            let prediction = forecast.estimated_completion();
            let forecast_ns = clock.elapsed().as_nanos() as u64;
            let reply = turn.run().unwrap();
            let report = reply.execution_report().unwrap();
            let text = reply.text();
            let trimmed = text.trim();
            let correct = report.outcome == Outcome::Stop
                && match expected.as_deref() {
                    Some(copy) => trimmed == copy,
                    None => !trimmed.is_empty() && !trimmed.contains(['\r', '\n']),
                };
            let reading = window.finish();
            all_correct &= correct;
            peaks.sample(&rt).unwrap();
            assert!(forecast.verified_load);
            assert_eq!(forecast.expected_context, Some(context));
            assert_eq!(forecast.max_tokens, Some(CAP));
            let key = base
                .for_generation_delivery(context, Delivery::Complete)
                .for_reply(CAP);
            assert_eq!(forecast.outcome.ok(), table.reply_forecast(key));
            let mut discard = Calibration::new(1);
            let target = match round {
                0 => &mut discard,
                n if n <= training => &mut table,
                _ => &mut holdout,
            };
            let deadline = Instant::now() + Duration::from_secs(2);
            let measurement = loop {
                match trial
                    .record(target, correct, reading.microjoules(), peaks)
                    .unwrap()
                {
                    TrialOutcome::Pending if Instant::now() < deadline => std::thread::yield_now(),
                    TrialOutcome::Recorded(m) => break m,
                    other => panic!("missing independent turn {other:?}"),
                }
            };
            assert_eq!(trial.recorded_key(), Some(key));
            assert!(trial.generate("again").is_err());
            let analysis = rt.explain_analyze(report.request_id).unwrap();
            assert_eq!(analysis.generation_context(), Some(context));
            assert_eq!(analysis.schedule.unwrap().expected_context, Some(context));
            let native = &analysis.native;
            let mut row = json!({"round":round,"model":name,"context":context,"correct":correct,
                "tokens":report.completion_tokens,"kv":report.kv_reuse,"reading":reading,"measurement":measurement,
                "peaks":peaks,"forecast":forecast,"create":native.get(&NativePhase::ContextCreate),
                "reuse":native.get(&NativePhase::ContextReuse),"prefill":native.get(&NativePhase::Prefill)});
            if sized {
                row["forecast_ns"] = json!(forecast_ns);
                row["prediction"] = json!(prediction);
                row["input_bucket"] = json!(prompt.len().div_ceil(16));
            } else {
                assert!(forecast.size_estimate.is_none());
            }
            if matches!(workload, Titles) {
                row["prompt"] = json!(prompt);
                row["text"] = json!(text);
                row["outcome"] = json!(report.outcome);
            }
            writeln!(file, "{row}").unwrap();
        }
        if round == training {
            let data = table.export().unwrap();
            table = Calibration::import(&data, 2).unwrap();
            freeze = Some(data);
        }
    }
    assert_eq!(table.export().unwrap(), freeze.unwrap());
    for context in [Created, Reused] {
        if context == Created {
            withdraw_context(&rt);
        } else {
            generation().max_tokens(CAP).prepare_context().unwrap();
        }
        let key = base
            .for_generation_delivery(context, Delivery::Complete)
            .for_reply(CAP);
        let preview = || generation().max_tokens(CAP);
        let distant = preview()
            .explain_for(Delivery::Complete)
            .forecast(&table, base);
        assert!(distant.size_estimate.is_none());
        assert_eq!(
            distant.estimated_completion(),
            distant.outcome.ok().map(|p| p.completion_p50)
        );
        let schedule = preview().explain_blocking_schedule();
        assert_eq!(schedule.expected_context, Some(context));
        assert!(schedule.generation_forecast(&table, base).is_none());
        assert_eq!(
            preview()
                .explain_for(Delivery::Complete)
                .forecast(&table, base)
                .outcome
                .ok(),
            table.reply_forecast(key)
        );
        for changed in [
            generation().max_tokens(CAP - 1),
            preview().prefill_policy(PrefillPolicy::Interruptible),
        ] {
            assert!(matches!(
                changed
                    .explain_for(Delivery::Complete)
                    .forecast(&table, base)
                    .outcome,
                Err(ForecastMiss::InsufficientEvidence { successes: 0, .. })
            ));
        }
        assert!(table.reply_forecast(base.for_reply(CAP)).is_none());
        assert!(table.estimate(key).is_none());
        assert!(table.expected_visible_tokens(key).is_none());
    }
    let mut meta = json!({"native":env!("GEN2_LLAMA_REVISION"),"file":super::FILES[index].1,
        "model":name,"cap":CAP,"expected":base.output_tokens,"context_tokens":base.context_tokens});
    if metal || sized {
        meta["offload"] = json!(offload);
    }
    if matches!(workload, Titles) {
        meta["workload"] = json!("titles-v1");
    }
    writeln!(file, "{meta}").unwrap();
    if !matches!(workload, Titles) {
        assert!(all_correct);
    }
}

fn title_model() -> (Runtime, gen2::Model) {
    let (rt, [llama, _]) = super::runtime_for_matrix(IDS, super::FILES, true);
    let model = catalog_request(&rt)
        .gpu_layers(29)
        .candidates([llama.quality(Task::Assistant, 90).kv_type(KvType::F16)])
        .load()
        .unwrap();
    let offload = model.info().offload.unwrap();
    assert_eq!(offload.backend.as_deref(), Some("MTL"));
    assert_eq!((offload.layers, offload.total), (29, 29));
    (rt, model)
}

fn after_release(rt: &Runtime, id: gen2::planning::RequestId) -> gen2::planning::ExecutionAnalysis {
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let analysis = rt.explain_analyze(id).unwrap();
        if analysis.controller.slot_released_us.is_some() {
            return analysis;
        }
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
}

#[test]
#[ignore = "needs both pinned GGUFs, Metal and a new GEN2_ALLOCATION_FILE"]
fn title_reuse_control() {
    use gen2::{
        advanced::runtime::KvReuse,
        planning::{
            GenerationContext::{Created, Reused},
            NativePhase,
        },
    };

    let mut file = File::create_new(env::var_os("GEN2_ALLOCATION_FILE").unwrap()).unwrap();
    let (rt, model) = title_model();
    let offload = model.info().offload.unwrap();

    let observe = |round, expected| {
        let prompt = title_prompt(round);
        let reply = model
            .generate(prompt.clone())
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(CAP)
            .run()
            .unwrap();
        let report = reply.execution_report().unwrap();
        let analysis = after_release(&rt, report.request_id);
        let context = analysis.generation_context().unwrap();
        let native = &analysis.native;
        let prefill = &native[&NativePhase::Prefill];
        let prompt_tokens = report.prompt_tokens.unwrap();
        assert_eq!(context, expected);
        assert_eq!(report.kv_reuse, Some(KvReuse::Cold));
        assert_eq!(report.outcome, Outcome::Stop);
        assert!(!reply.text().trim().is_empty());
        assert_eq!(prefill.submitted_tokens, Some(u64::from(prompt_tokens)));
        json!({
            "round": round, "prompt": prompt, "prompt_tokens": prompt_tokens,
            "text": reply.text(), "tokens": report.completion_tokens.unwrap(),
            "outcome": report.outcome, "context": context, "kv": report.kv_reuse,
            "create": native.get(&NativePhase::ContextCreate),
            "reuse": native.get(&NativePhase::ContextReuse), "prefill": prefill,
        })
    };

    for group in 0..12 {
        let mut order = [(79, Created), (79, Reused), (81, Created), (81, Reused)];
        order.rotate_left(group % 4);
        for (predecessor, intended) in order {
            withdraw_context(&rt);
            let prior = observe(predecessor, Created);
            if intended == Created {
                withdraw_context(&rt);
            }
            let target = observe(80, intended);
            let row = json!({
                "group": group, "predecessor": predecessor, "intended": intended,
                "prior": prior, "target": target, "model": IDS[0], "file": super::FILES[0].1,
                "native": env!("GEN2_LLAMA_REVISION"), "offload": offload, "cap": CAP,
            });
            writeln!(file, "{row}").unwrap();
        }
    }
}

#[test]
#[ignore = "needs both pinned GGUFs, Metal and a new GEN2_ALLOCATION_FILE"]
fn title_prefill_control() {
    use gen2::{
        advanced::runtime::KvReuse,
        planning::{
            GenerationContext::{Created, Reused},
            NativePhase,
            PrefillPolicy::{FirstText, Responsive},
        },
    };

    let mut file = File::create_new(env::var_os("GEN2_ALLOCATION_FILE").unwrap()).unwrap();
    let (rt, model) = title_model();
    let offload = model.info().offload.unwrap();

    let round = 80;
    let prompt = title_prompt(round);
    for group in 0..30 {
        let mut order = [
            (Responsive, Created),
            (Responsive, Reused),
            (FirstText, Created),
            (FirstText, Reused),
        ];
        order.rotate_left(group % 4);
        for (policy, context) in order {
            let turn = model
                .generate(prompt.clone())
                .max_tokens(CAP)
                .greedy()
                .reasoning(ThinkingMode::Off)
                .prefill_policy(policy);
            if context == Created {
                withdraw_context(&rt);
            } else {
                turn.prepare_context().unwrap();
            }
            let reply = turn.run().unwrap();
            let report = reply.execution_report().unwrap();
            let analysis = after_release(&rt, report.request_id);
            assert_eq!(analysis.generation_context(), Some(context));
            assert_eq!(analysis.schedule.unwrap().prefill_policy, policy);
            assert_eq!(report.kv_reuse, Some(KvReuse::Cold));
            assert_eq!(report.outcome, Outcome::Stop);
            assert_eq!(report.prompt_tokens, Some(59));

            let native = &analysis.native;
            let prefill = &native[&NativePhase::Prefill];
            let stats = analysis
                .prefill
                .unwrap_or_else(|| panic!("missing batch record {analysis}"));
            let batches = stats.batch_tokens();
            assert_eq!(stats.last_batch_tokens(), batches.last().copied());
            assert_eq!(prefill.submitted_tokens, Some(59));
            assert_eq!(batches.iter().sum::<usize>(), 59);
            assert_eq!(batches.len() as u64, prefill.calls);

            let row = json!({
                "group": group, "policy": policy, "context": context, "round": round,
                "prompt": prompt, "text": reply.text(), "tokens": report.completion_tokens.unwrap(),
                "outcome": report.outcome, "kv": report.kv_reuse,
                "create": native.get(&NativePhase::ContextCreate),
                "reuse": native.get(&NativePhase::ContextReuse), "prefill": prefill,
                "batches": batches, "first_us": report.first_visible_us.unwrap(),
                "completion_us": report.elapsed_us, "model": IDS[0], "file": super::FILES[0].1,
                "native": env!("GEN2_LLAMA_REVISION"), "offload": offload,
            });
            writeln!(file, "{row}").unwrap();
        }
    }
}

#[test]
#[ignore = "needs both pinned GGUFs and Metal"]
fn title_explains_a_truncated_prompt_trace() {
    use gen2::planning::{NativePhase, PrefillPolicy};
    let (rt, model) = title_model();
    let reply = model
        .generate(title_prompt(80))
        .max_tokens(CAP)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .prefill_policy(PrefillPolicy::Interruptible)
        .run()
        .unwrap();
    let report = reply.execution_report().unwrap();
    let analysis = after_release(&rt, report.request_id);
    assert_eq!(report.prompt_tokens, Some(59));
    let native = &analysis.native[&NativePhase::Prefill];
    assert_eq!((native.calls, native.submitted_tokens), (15, Some(59)));
    let stats = analysis.prefill.unwrap();
    assert_eq!(stats.adaptive_steps, 15);
    assert_eq!(stats.batch_tokens(), &[4; 8]);
    assert_eq!(stats.last_batch_tokens(), Some(3));
    assert_eq!(json!(analysis)["prefill"]["last_batch_tokens"], 3);
    assert!(
        analysis
            .to_string()
            .contains("Last reported adaptive batch 3 tokens")
    );
}
