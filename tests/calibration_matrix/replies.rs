use super::{
    Calibration, CalibrationScope, IDS, MemoryPeaks, Outcome, Task, ThinkingMode, fixtures,
    meter::Meter,
};
use gen2::{
    Runtime, Session,
    planning::{CalibrationKey, KvType, Request, TrialOutcome},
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
    let mut session = Session::new();
    let mut peaks = MemoryPeaks::default();
    peaks.sample(rt).unwrap();
    let window = meter.start();
    let request = request();
    let mut trial = request.calibration_trial(SCOPE).unwrap();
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
    (key, row)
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

#[test]
#[ignore = "requires both pinned GGUFs on Apple silicon and a fresh GEN2_CATALOG_MATRIX path"]
fn review_catalog_replies() {
    let mut out = File::create_new(env::var_os("GEN2_CATALOG_MATRIX").unwrap()).unwrap();
    let meter = Meter::open();
    let (rt, [a, b]) = fixtures();
    let ids = [IDS[0], IDS[1], "qwen-q8"];
    let (var, digest) = super::FILES[1];
    let q8 = super::Candidate::verified_local(
        ids[2],
        env::var_os(var).unwrap(),
        hex::decode(digest).unwrap().try_into().unwrap(),
    )
    .unwrap();
    let catalog = [
        a.quality(Task::Assistant, 100).kv_type(KvType::F16),
        b.quality(Task::Assistant, 90).kv_type(KvType::F16),
        q8.quality(Task::Assistant, 90).kv_type(KvType::Q8),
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
