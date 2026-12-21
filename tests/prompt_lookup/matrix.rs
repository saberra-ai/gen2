use super::{meter::Meter, *};
use gen2::planning::{LookupCalibration, LookupFallback, LookupLimits, LookupWidth, RequestId};
use serde_json::{Value, json};
use std::{io::Write, time::Duration};

#[path = "retained.rs"]
mod retained;

const WIDTHS: [Option<LookupWidth>; 3] = [None, Some(LookupWidth::Two), Some(LookupWidth::Four)];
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

fn trial(model: &Model, input: String, arm: usize) -> gen2::model::Generation<'_> {
    let width = WIDTHS[arm];
    let request = model
        .generate(input)
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(CAP);
    if let Some(w) = width {
        request.prompt_lookup_trial(w)
    } else {
        request
    }
}

const REPLY_CAP: usize = 24;

struct CopyTask {
    input: String,
    expected: String,
    tokens: usize,
    cap: usize,
}

impl CopyTask {
    fn fixed(word: &str) -> Self {
        let (input, expected) = task(word);
        Self {
            input,
            expected,
            tokens: CAP,
            cap: CAP,
        }
    }

    fn passage(group: usize, held: bool) -> Self {
        let mut case = Self::fixed("copy");
        case.cap = REPLY_CAP;
        if !(group / 6 + group).is_multiple_of(2) {
            case.expected = "The bridge crosses the river north of the market. We left.".into();
            case.input = format!(
                "Copy the passage exactly. Return only the passage as it appears.\n{}",
                case.expected
            );
            case.tokens = 13;
        }
        if held {
            case.input = case.input.replace("market", "castle");
            case.expected = case.expected.replace("market", "castle");
        }
        case
    }

    fn outcome(&self) -> Outcome {
        if self.tokens == self.cap {
            Outcome::Length
        } else {
            Outcome::Stop
        }
    }
}

fn measure(model: &Model, meter: &Meter, word: &str, arm: usize) -> (RequestId, u64, Value) {
    complete(model, meter, &CopyTask::fixed(word), arm, None)
}

fn check_budget(a: &gen2::planning::ExecutionAnalysis, expected: Option<Duration>) {
    let budget = expected.map(|d| d.as_micros().try_into().unwrap_or(u64::MAX));
    assert_eq!(a.schedule.unwrap().lookup_block_budget_us, budget);
    let draft = a.decode.unwrap().draft.unwrap_or_default();
    let width = a.prefill.unwrap_or_default().lookup_width;
    if let (Some(us), Some(width)) = (budget, width)
        && draft.blocks > 0
    {
        let feedback = draft.lookup.unwrap();
        let slow = draft.max_block_us > us;
        assert_eq!(feedback.overruns, u8::from(slow));
        assert_eq!(
            feedback.proposal_limit,
            if slow { 0 } else { width.proposals() }
        );
        assert!(
            a.to_string()
                .contains(&format!("Lookup block budget {us} µs"))
        );
    } else {
        assert_eq!(draft.lookup, None);
    }
}

fn complete(
    model: &Model,
    meter: &Meter,
    case: &CopyTask,
    arm: usize,
    profile: Option<(&LookupCalibration, LookupLimits)>,
) -> (RequestId, u64, Value) {
    let request = trial(model, case.input.clone(), arm).max_tokens(case.cap);
    let request = if let Some((trials, limits)) = profile {
        request.calibrated_prompt_lookup(trials, limits)
    } else {
        request
    };
    let plan = request.explain_schedule();
    assert_eq!(plan.lookup_trial, WIDTHS[arm]);
    let width = plan.lookup_selection.map_or(WIDTHS[arm], |s| s.width);
    let arm = WIDTHS.iter().position(|w| *w == width).unwrap();
    assert_eq!(plan.expected_context, Some(GenerationContext::Reused));
    let runtime = model.runtime();
    let window = meter.start();
    let reply = request.stream().unwrap().finish().unwrap();
    let stats = runtime.stats();
    let reading = window.finish();
    assert_eq!(stats.active_sessions, 0);
    assert!(stats.estimated_resident_mb <= 4096);
    assert_eq!(reply.text(), case.expected);
    let report = reply.execution_report().unwrap();
    let id = report.request_id;
    let analysis = runtime.explain_analyze(id).unwrap();
    assert_eq!(analysis.schedule, Some(plan));
    check_budget(&analysis, profile.map(|(_, limits)| limits.block));
    assert_eq!(
        analysis.generation_context(),
        Some(GenerationContext::Reused)
    );
    assert_eq!(report.outcome, case.outcome());
    assert_eq!(report.completion_tokens, Some(case.tokens as u32));
    if profile.is_some() {
        assert!(
            analysis
                .to_string()
                .contains("Lookup replies   Up to 24 tokens")
        );
    }
    let draft = analysis.decode.unwrap().draft.unwrap_or_default();
    let decode = analysis.native[&NativePhase::Decode];
    let decodes = decode.calls;
    assert_eq!(decode.submitted_tokens, Some(decodes + draft.verified));
    let advanced = decodes + draft.accepted;
    if case.outcome() == Outcome::Stop {
        assert_eq!(advanced, case.tokens as u64);
    } else {
        assert!(advanced == CAP as u64 - 1 || (width.is_some() && advanced == CAP as u64));
    }
    assert_eq!(analysis.prefill.unwrap().lookup_fallback, None);
    assert_eq!(draft.accepted > 0, width.is_some());
    (
        id,
        reading.microjoules().unwrap(),
        json!({
            "text":reply.text(), "outcome":report.outcome, "selection":plan.lookup_selection,
            "lookup_block_budget_us":plan.lookup_block_budget_us,
            "id": id,"arm": arm, "batches": analysis.prefill.unwrap().batch_tokens(),
            "first_us":report.first_visible_us,"completion_us":report.elapsed_us,
            "longest_gap_us":report.longest_text_gap_us, "managed_mb":stats.estimated_resident_mb,
            "text_events":report.text_events, "tokens":report.completion_tokens,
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

fn interrupt_copy(
    model: &Model,
    case: &CopyTask,
    meter: &Meter,
    arm: usize,
    after: usize,
    offset_us: u64,
) -> (RequestId, bool, Value) {
    let request = trial(model, case.input.clone(), arm).max_tokens(case.cap);
    let plan = request.explain_schedule();
    assert_eq!(plan.expected_context, Some(GenerationContext::Reused));
    assert_eq!(plan.lookup_trial, WIDTHS[arm]);
    let runtime = model.runtime();
    let window = meter.start();
    let mut stream = request.stream().unwrap();
    let handle = stream.canceller();
    let mut seen = String::new();
    let mut events = 0;
    for item in stream.by_ref() {
        if let Event::TextDelta(t) = item.unwrap()
            && !t.is_empty()
        {
            seen.push_str(&t);
            events += 1;
            if events == after {
                break;
            }
        }
    }
    let boundary = Instant::now();
    assert_eq!(events, after);
    std::thread::sleep(Duration::from_micros(offset_us));
    let start = Instant::now();
    handle.cancel();
    let cancel_us = start.elapsed().as_micros();
    let reply = stream.finish().unwrap();
    let terminal_us = start.elapsed().as_micros();
    let release_us = loop {
        let timing = handle.controller_timing().unwrap();
        if timing.slot_released_us.is_some() {
            break timing.cancel_to_release_us;
        }
        assert!(start.elapsed() < Duration::from_secs(10));
        std::thread::yield_now();
    };
    let stats = runtime.stats();
    let reading = window.finish();
    assert_eq!(stats.active_sessions, 0);
    assert!(stats.estimated_resident_mb <= 4096);
    let partial = reply.text();
    assert!(partial.starts_with(&seen) && case.expected.starts_with(&partial));
    let report = reply.execution_report().unwrap();
    let id = report.request_id;
    let analysis = runtime.explain_analyze(id).unwrap();
    assert_eq!(analysis.schedule, Some(plan));
    assert_eq!(
        analysis.generation_context(),
        Some(GenerationContext::Reused)
    );
    assert_eq!(analysis.controller.cancel_to_release_us, release_us);
    let reset = analysis.native.contains_key(&NativePhase::ContextReset);
    let next = trial(model, case.input.clone(), arm).max_tokens(case.cap);
    let context = next.explain_schedule().expected_context.unwrap();
    let cancelled = report.outcome == Outcome::Cancelled;
    if cancelled {
        assert!(release_us.is_some() && !reset);
        assert_eq!(context, GenerationContext::Created);
        next.prepare_context().unwrap();
    } else {
        assert_eq!(report.outcome, case.outcome());
        assert_eq!(report.completion_tokens, Some(case.tokens as u32));
        assert!(partial == case.expected && reset);
        assert_eq!(context, GenerationContext::Reused);
    }
    let draft = analysis.decode.unwrap().draft.unwrap_or_default();
    (
        id,
        cancelled,
        json!({
            "id":id, "arm":arm, "batches":analysis.prefill.unwrap().batch_tokens(),
            "first_us":report.first_visible_us, "completion_us":report.elapsed_us,
            "longest_gap_us":report.longest_text_gap_us, "managed_mb":stats.estimated_resident_mb,
            "text_events":report.text_events, "tokens":report.completion_tokens,
            "decodes":analysis.native[&NativePhase::Decode].calls, "draft":draft, "reading":reading,
            "text":partial, "outcome":report.outcome,
            "cancelled":cancelled, "pause_us":start.duration_since(boundary).as_micros(),
            "cancel_us":cancel_us, "terminal_us":terminal_us, "release_us":release_us,
            "accepted":draft.accepted, "max_block_us":draft.max_block_us
        }),
    )
}

#[test]
#[ignore = "requires a pinned Metal GGUF and a fresh GEN2_LOOKUP_OUTPUT"]
fn lookup_delivery() {
    delivery(false);
}

#[test]
#[ignore = "requires a pinned Metal GGUF and a fresh GEN2_LOOKUP_OUTPUT"]
fn lookup_replies() {
    delivery(true);
}

fn delivery(replies: bool) {
    let cap = if replies { REPLY_CAP } else { CAP };
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    let mut file = File::create_new(env::var_os("GEN2_LOOKUP_OUTPUT").unwrap()).unwrap();
    let meter = Meter::open();
    let (model, capture) = pinned(1);
    let offset: usize = env::var("GEN2_LOOKUP_ORDER")
        .unwrap_or_else(|_| "0".to_owned())
        .parse()
        .unwrap();
    assert!(offset < ORDERS.len());
    let seed = env::var("GEN2_LOOKUP_SEED")
        .unwrap_or_else(|_| "7830".to_owned())
        .parse()
        .unwrap();
    let mut rng = StdRng::seed_from_u64(seed);
    writeln!(
        file,
        "{}",
        json!({
            "model":capture.model, "sha256":capture.sha256, "device":capture.device,
            "native":capture.native, "offset":offset, "cap":cap, "seed":seed, "replies":replies, "live_block_budget":replies
        })
    )
    .unwrap();
    trial(&model, task("copy").0, 0)
        .max_tokens(cap)
        .prepare_context()
        .unwrap();
    let case = |i| {
        if replies {
            CopyTask::passage(i, false)
        } else {
            CopyTask::fixed("copy")
        }
    };
    let warm = [0, 1, 2].map(|arm| complete(&model, &meter, &case(0), arm, None).0);
    let mut fixed = LookupCalibration::new(&model, cap as u32).unwrap();
    let mut trials = if replies {
        assert!(fixed.record_trials(warm, true, None).is_err());
        LookupCalibration::for_replies(&model, cap as u32).unwrap()
    } else {
        fixed
    };
    let mut attempts = 0;
    for group in 0..60 {
        let order = ORDERS[(group + offset) % ORDERS.len()];
        let input = case(group);
        let mut rows = order.map(|arm| complete(&model, &meter, &input, arm, None));
        writeln!(
            file,
            "{}",
            json!({"group":group,"rows":rows.each_ref().map(|r|&r.2)})
        )
        .unwrap();
        rows.sort_by_key(|r| r.2["arm"].as_u64().unwrap());
        let ids = rows.each_ref().map(|r| r.0);
        let energy = rows.each_ref().map(|r| r.1);
        trials.record_trials(ids, true, Some(energy)).unwrap();

        let after = rng.random_range(4..=6);
        let offset_us = rng.random_range(0..=2500);
        let order = ORDERS[(group + offset + 1) % ORDERS.len()];
        loop {
            assert!(attempts < 75, "too many cancellation races");
            attempts += 1;
            let mut stops =
                order.map(|arm| interrupt_copy(&model, &input, &meter, arm, after, offset_us));
            let matched = stops.iter().all(|r| r.1);
            writeln!(
                file,
                "{}",
                json!({
                    "group":group,"attempt":attempts,"matched":matched,"after":after,
                    "offset_us":offset_us,"rows":stops.each_ref().map(|r|&r.2)
                })
            )
            .unwrap();
            if matched {
                stops.sort_by_key(|r| r.2["arm"].as_u64().unwrap());
                trials
                    .record_cancellations(stops.map(|r| r.0), true)
                    .unwrap();
                break;
            }
        }
    }
    let first = Duration::from_millis(100);
    let limit = Duration::from_millis(20);
    for gap in [limit, Duration::from_millis(10)] {
        let review = trials.stream_review(first, limit, gap, limit);
        writeln!(file, "{}", json!({"review":review})).unwrap();
    }
    if replies {
        let limits = LookupLimits {
            first_visible: first,
            block: limit,
            gap: limit,
            cancellation: limit,
        };
        let review = trials.stream_review(first, limit, limit, limit);
        assert_eq!(review.reply_cap, Some(cap as u32));
        let changed = trial(&model, case(0).input, 0)
            .calibrated_prompt_lookup(&trials, limits)
            .explain_schedule();
        assert_eq!(
            changed.lookup_selection.unwrap().fallback,
            Some(LookupFallback::OutputLimit)
        );
        for held in 0..24 {
            let task = CopyTask::passage(held, true);
            let rows = [held % 2, 1 - held % 2].map(|i| {
                let profile = (i == 1).then_some((&trials, limits));
                let row = complete(&model, &meter, &task, 0, profile).2;
                if i == 1 {
                    assert_eq!(row["selection"]["width"], json!(review.preferred));
                    assert_eq!(row["selection"]["reply_cap"], cap);
                }
                row
            });
            writeln!(file, "{}", json!({"held":held,"rows":rows})).unwrap();
        }
    } else {
        for budget in [limit, Duration::MAX] {
            check_selection(&model, &trials, first.max(budget), budget);
        }
    }
}

fn check_selection(model: &Model, trials: &LookupCalibration, first: Duration, budget: Duration) {
    let limits = LookupLimits {
        first_visible: first,
        block: budget,
        gap: budget,
        cancellation: budget,
    };
    let width = trials
        .stream_review(first, budget, budget, budget)
        .preferred;
    let calibrated = |input| trial(model, input, 1).calibrated_prompt_lookup(trials, limits);
    let request = || calibrated(task("copy").0);
    let changed_cap = request().max_tokens(CAP + 1).explain_schedule();
    assert_eq!(
        changed_cap.lookup_selection.unwrap().fallback,
        Some(LookupFallback::OutputLimit)
    );
    assert_eq!(
        request()
            .priority(gen2::Priority::Background)
            .explain_schedule()
            .lookup_selection
            .unwrap()
            .fallback,
        Some(LookupFallback::Priority)
    );
    assert!(
        request()
            .prompt_lookup()
            .explain_schedule()
            .lookup_selection
            .is_none()
    );
    for case in ["copy", "edit"] {
        let (input, expected) = task(case);
        let request = calibrated(input.replace("market", "castle"));
        let plan = request.explain_schedule();
        let selection = plan.lookup_selection.unwrap();
        assert_eq!(selection.groups, 60);
        assert_eq!(selection.cancellation_groups, 60);
        assert_eq!(selection.width, width);
        assert_eq!(
            selection.fallback,
            width.is_none().then_some(LookupFallback::NoQualifiedWidth)
        );
        assert!(plan.lookup_trial.is_none());
        let reply = request.stream().unwrap().finish().unwrap();
        assert_eq!(reply.text(), expected.replace("market", "castle"));
        let rt = model.runtime();
        assert_eq!(rt.stats().active_sessions, 0);
        let analysis = rt
            .explain_analyze(reply.execution_report().unwrap().request_id)
            .unwrap();
        assert_eq!(analysis.schedule, Some(plan));
        check_budget(&analysis, Some(budget));
        let prefill = analysis.prefill.unwrap();
        let draft = analysis.decode.unwrap().draft.unwrap_or_default();
        println!(
            "budget {budget:?}, {case}, {selection:?}, batches {:?}, fallback {:?}, accepted {}",
            prefill.batch_tokens(),
            prefill.lookup_fallback,
            draft.accepted
        );
        let mismatch = case == "edit" && width.is_some();
        assert_eq!(
            prefill.lookup_fallback,
            mismatch.then_some(LookupFallback::Prefill)
        );
        assert_eq!(draft.accepted > 0, width.is_some() && !mismatch);
        if let Some(w) = width {
            assert!(draft.verified <= draft.blocks * w.proposals() as u64);
        }
    }
}
