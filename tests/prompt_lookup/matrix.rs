use super::{meter::Meter, *};
use gen2::planning::{LookupCalibration, LookupWidth, RequestId};
use serde_json::{Value, json};
use std::{io::Write, time::Duration};

const CAP: usize = 16;
const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [2, 0, 1],
    [1, 2, 0],
    [0, 2, 1],
    [1, 0, 2],
    [2, 1, 0],
];

fn task(case: &str) -> (String, String) {
    const SENTENCE: &str = "The old bridge crosses the river north of the market. At noon we left.";
    match case {
        "copy" => (
            format!("Copy the passage exactly. Return only the passage.\n{SENTENCE}"),
            SENTENCE.to_owned(),
        ),
        "edit" => (
            format!(
                "Copy the passage below, replacing north with south. Return only the edited passage.\n{SENTENCE}"
            ),
            SENTENCE.replace("north", "south"),
        ),
        word => (repeat(word, CAP), vec![word; CAP].join(" ")),
    }
}

fn measure(model: &Model, meter: &Meter, word: &str, arm: usize) -> (RequestId, u64, Value) {
    let width = [None, Some(LookupWidth::Two), Some(LookupWidth::Four)][arm];
    let (input, expected) = task(word);
    let request = model
        .generate(input)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(CAP);
    let request = if let Some(w) = width {
        request.prompt_lookup_trial(w)
    } else {
        request
    };
    let plan = request.explain_schedule();
    assert_eq!(plan.lookup_trial, width);
    assert_eq!(plan.expected_context, Some(GenerationContext::Reused));
    let runtime = model.runtime();
    let window = meter.start();
    let reply = request.run().unwrap();
    let stats = runtime.stats();
    let reading = window.finish();
    assert_eq!(stats.active_sessions, 0);
    assert!(stats.estimated_resident_mb <= 4096);
    assert_eq!(reply.text(), expected);
    let report = reply.execution_report().unwrap();
    let id = report.request_id;
    let analysis = runtime.explain_analyze(id).unwrap();
    assert_eq!(analysis.schedule, Some(plan));
    assert_eq!(
        analysis.generation_context(),
        Some(GenerationContext::Reused)
    );
    assert_eq!(report.outcome, Outcome::Length);
    assert_eq!(report.completion_tokens, Some(CAP as u32));
    let draft = analysis.decode.unwrap().draft.unwrap_or_default();
    let decode = analysis.native[&NativePhase::Decode];
    let decodes = decode.calls;
    assert_eq!(decode.submitted_tokens, Some(decodes + draft.verified));
    let advanced = decodes + draft.accepted;
    assert!(advanced == CAP as u64 - 1 || (width.is_some() && advanced == CAP as u64));
    assert_eq!(draft.accepted > 0, width.is_some());
    (
        id,
        reading.microjoules().unwrap(),
        json!({
            "id": id,"arm": arm, "batches": analysis.prefill.unwrap().batch_tokens(),
            "first_us":report.first_visible_us,"completion_us":report.elapsed_us,
            "longest_gap_us":report.longest_text_gap_us, "managed_mb":stats.estimated_resident_mb,
            "decodes":decodes, "draft":draft, "reading":reading,
        }),
    )
}

#[test]
#[ignore = "requires a pinned Metal GGUF and a fresh GEN2_LOOKUP_OUTPUT"]
fn compare_lookup_widths() {
    compare(false);
}

#[test]
#[ignore = "requires a pinned Metal GGUF and a fresh GEN2_LOOKUP_OUTPUT"]
fn lookup_transfer() {
    compare(true);
}

fn compare(transfer: bool) {
    let mut file = File::create_new(env::var_os("GEN2_LOOKUP_OUTPUT").unwrap()).unwrap();
    let meter = Meter::open();
    let (model, capture) = pinned(1);
    let offset: usize = env::var("GEN2_LOOKUP_ORDER")
        .unwrap_or_else(|_| "0".to_owned())
        .parse()
        .unwrap();
    let first = Duration::from_millis(100);
    let block = Duration::from_millis(20);
    assert!(offset < ORDERS.len());
    let meta = json!({
        "model":capture.model, "sha256":capture.sha256, "device":capture.device,
        "native":capture.native, "offset":offset, "cap":CAP, "first":first, "block":block
    });
    writeln!(file, "{meta}").unwrap();
    model
        .generate("warm")
        .greedy()
        .max_tokens(CAP)
        .prepare_context()
        .unwrap();
    for arm in 0..3 {
        measure(&model, &meter, "yellow", arm);
    }
    let (cases, mut frozen) = if transfer {
        let choice = match capture.model.as_str() {
            "qwen3-0.6b" => Some(LookupWidth::Four),
            "llama-3.2-3b-instruct" => None,
            _ => panic!("no frozen choice"),
        };
        (["copy", "edit"], choice)
    } else {
        (["apple", "blue"], None)
    };
    for word in cases {
        let mut trials = LookupCalibration::new(&model, CAP as u32).unwrap();
        for i in 0..60 {
            let order = ORDERS[(i + offset) % ORDERS.len()];
            let mut rows = order.map(|arm| measure(&model, &meter, word, arm));
            writeln!(
                file,
                "{}",
                json!({"word":word,"group":i,"rows":rows.each_ref().map(|r|&r.2)})
            )
            .unwrap();
            rows.sort_by_key(|row| row.2["arm"].as_u64().unwrap());
            let ids = rows.each_ref().map(|r| r.0);
            let energy = rows.each_ref().map(|r| r.1);
            if i == 0 {
                assert!(
                    trials
                        .record_trials([ids[0], ids[2], ids[1]], true, Some(energy))
                        .is_err()
                );
                assert_eq!(trials.review(first, block).groups, 0);
            }
            trials.record_trials(ids, true, Some(energy)).unwrap();
            assert!(trials.record_trials(ids, true, Some(energy)).is_err());
            if i == 58 {
                assert_eq!(trials.review(first, block).preferred, None);
            }
        }
        let review = trials.review(first, block);
        assert_eq!(review.groups, 60);
        println!("{word} preferred {:?}", review.preferred);
        writeln!(
            file,
            "{}",
            json!({"word":word,"review":review, "frozen":frozen})
        )
        .unwrap();
        if !transfer {
            frozen = review.preferred;
        }
    }
}

#[test]
#[ignore = "requires a pinned Metal GGUF"]
fn trial_groups_cannot_reuse_rejected_evidence() {
    let meter = Meter::open();
    let (model, _) = pinned(1);
    model
        .generate("warm")
        .greedy()
        .max_tokens(CAP)
        .prepare_context()
        .unwrap();
    let mut trials = LookupCalibration::new(&model, CAP as u32).unwrap();
    let count = |table: &LookupCalibration| table.review(Duration::MAX, Duration::MAX).groups;
    let group = || [0, 1, 2].map(|i| measure(&model, &meter, "apple", i).0);
    let first = group();
    assert!(trials.record_trials([first[0]; 3], true, None).is_err());
    assert!(trials.record_trials(first, true, Some([0, 1, 2])).is_err());
    assert_eq!(count(&trials), 0);
    trials.record_trials(first, true, None).unwrap();
    assert_eq!(count(&trials), 1);
    let next = group();
    assert!(trials.record_trials(next, false, None).is_err());
    assert_eq!(count(&trials), 0);
    assert!(trials.record_trials(next, true, None).is_err());
    let last = group();
    trials.record_trials(last, true, None).unwrap();
    assert_eq!(count(&trials), 1);
    trials.reset();
    assert_eq!(count(&trials), 0);
    assert!(trials.record_trials(last, true, None).is_err());
}
