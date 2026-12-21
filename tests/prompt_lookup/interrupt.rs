use super::*;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use std::{thread, time::Duration};

const PASSAGES: [&str; 6] = [
    "The last train leaves the station at noon. Walk past the bakery and turn left at the clock tower. The ticket office is on the other side of the street, next to the small post office.",
    "Place the bowl on a clean towel and pour in half the milk. Stir slowly until the mixture is smooth. Add the rest of the milk and leave the bowl in a cool room for an hour.",
    "We measured the water level every morning for six weeks. After the storm the river rose above the old stone wall. By the end of the month the path was dry enough to open again.",
    "The branch will close early on Friday for repairs. Please return any books to the box beside the main entrance. The reading room and the children's section will be open again on Monday morning.",
    "A narrow wooden staircase leads from the hall to the top floor. On a clear day you can see the lighthouse from the window above the landing. The door at the far end opens onto the roof.",
    "The team moved the first meeting to Tuesday and kept the second meeting on Thursday. Send the revised agenda to everyone before lunch. We will use the same room for both meetings this week.",
];
const CAP: usize = 96;
const PAIR_COUNT: usize = 24;

fn prompt(i: usize) -> String {
    format!(
        "Copy the passage below exactly. Return only the passage.\n{}",
        PASSAGES[i]
    )
}

#[derive(Serialize, Deserialize)]
struct Stop {
    lookup: bool,
    seen: String,
    partial: String,
    delay_us: u64,
    cancel_us: u64,
    terminal_us: u64,
    release_us: Option<u64>,
    cancelled: bool,
    reset: bool,
    spare: bool,
    barrier_us: u64,
    blocks: u64,
    accepted: u64,
    max_block_us: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    feedback: Option<Feedback>,
    max_pull_us: u64,
    max_decode_us: u64,
    max_sample_us: u64,
}

#[derive(Serialize, Deserialize, PartialEq, Debug)]
struct Point {
    passage: usize,
    after: usize,
    offset_us: u64,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    point: Point,
    stops: [Stop; 2],
}

#[derive(Serialize, Deserialize)]
struct Batch {
    copies: Capture,
    #[serde(skip_serializing_if = "Option::is_none")]
    block_budget_us: Option<u64>,
    seed: u64,
    trials: Vec<Trial>,
}

fn order(seed: u64, index: usize) -> [bool; 2] {
    let first = (index + index / PASSAGES.len()) % 2 == (seed % 2) as usize;
    [first, !first]
}

fn points(seed: u64) -> impl Iterator<Item = Point> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..=PAIR_COUNT).map(move |i| Point {
        passage: i % PASSAGES.len(),
        after: rng.random_range(8..=18),
        offset_us: rng.random_range(0..20_000),
    })
}

fn stop_at(model: &Model, point: &Point, lookup: bool, budget_us: Option<u64>) -> Stop {
    let request = model
        .generate(prompt(point.passage))
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(CAP);
    let request = configure(request, lookup, budget_us);
    request.prepare_context().unwrap();
    let preview = request.explain_schedule();
    assert_eq!(preview.expected_context, Some(GenerationContext::Reused));
    let mut stream = request.stream().unwrap();
    let handle = stream.canceller();
    let mut seen = String::new();
    let mut received = 0;
    for item in stream.by_ref() {
        if let Event::TextDelta(t) = item.unwrap()
            && !t.is_empty()
        {
            seen.push_str(&t);
            received += 1;
            if received == point.after {
                break;
            }
        }
    }
    assert_eq!(received, point.after);
    let boundary = Instant::now();
    thread::sleep(Duration::from_micros(point.offset_us));
    let start = Instant::now();
    handle.cancel();
    let cancel_us = start.elapsed().as_micros() as u64;
    let response = stream.finish().unwrap();
    let terminal_us = start.elapsed().as_micros() as u64;
    let release_us = loop {
        let snapshot = handle.controller_timing().unwrap();
        if snapshot.slot_released_us.is_some() {
            break snapshot.cancel_to_release_us;
        }
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "{snapshot:?} {point:?} {lookup} {}",
            response.text()
        );
        thread::yield_now();
    };
    let rt = model.runtime();
    assert_eq!(rt.stats().active_sessions, 0);
    let barrier_us = start.elapsed().as_micros() as u64;
    let report = response.execution_report().unwrap();

    assert!(matches!(report.outcome, Outcome::Cancelled | Outcome::Stop));
    let analysis = rt.explain_analyze(report.request_id).unwrap();
    assert_eq!(analysis.schedule, Some(preview));
    assert_eq!(analysis.controller.cancel_to_release_us, release_us);
    assert_eq!(
        analysis.generation_context(),
        Some(GenerationContext::Reused)
    );
    assert_eq!(
        analysis.schedule.unwrap().prompt_lookup,
        lookup.then_some(PromptLookupPolicy::TryLookup)
    );
    let reset = analysis.native.contains_key(&NativePhase::ContextReset);
    let next = model
        .generate("next")
        .greedy()
        .max_tokens(CAP)
        .explain_schedule()
        .expected_context
        .unwrap();
    let spare = next == GenerationContext::Reused;
    assert!(matches!(
        next,
        GenerationContext::Reused | GenerationContext::Created
    ));
    let stats = analysis.decode.unwrap();
    let d = stats.draft.unwrap_or_default();
    Stop {
        lookup,
        seen,
        partial: response.text(),
        cancelled: report.outcome == Outcome::Cancelled,
        reset,
        spare,
        delay_us: start.duration_since(boundary).as_micros() as u64,
        cancel_us,
        terminal_us,
        release_us,
        barrier_us,
        blocks: d.blocks,
        accepted: d.accepted,
        max_block_us: d.max_block_us,
        feedback: d.lookup.map(Feedback::from),
        max_pull_us: stats.max_us,
        max_decode_us: analysis.native[&NativePhase::Decode].max_us,
        max_sample_us: analysis.native[&NativePhase::Sampling].max_us,
    }
}

#[test]
#[ignore = "requires a pinned Metal GGUF, GEN2_LOOKUP_SEED and fresh GEN2_LOOKUP_OUTPUT"]
fn paired_stops() {
    let file = File::create_new(env::var_os("GEN2_LOOKUP_OUTPUT").unwrap()).unwrap();
    let seed = env::var("GEN2_LOOKUP_SEED").unwrap().parse().unwrap();
    let block_budget_us = env::var("GEN2_LOOKUP_BUDGET_US")
        .ok()
        .map(|s| s.parse::<u64>().unwrap());
    assert_ne!(block_budget_us, Some(0));
    let (model, mut copies) = pinned(1);
    model
        .generate("warm")
        .greedy()
        .max_tokens(CAP)
        .prepare_context()
        .unwrap();
    for lookup in [false, true] {
        run_with_budget(
            &model,
            &super::repeat("yellow", 16),
            16,
            lookup,
            block_budget_us,
        );
    }
    for i in 0..PASSAGES.len() {
        copies.pairs.push(
            order(seed, i)
                .map(|lookup| run_with_budget(&model, &prompt(i), CAP, lookup, block_budget_us)),
        );
    }
    let trials = points(seed)
        .enumerate()
        .map(|(i, point)| {
            let stops =
                order(seed, i).map(|lookup| stop_at(&model, &point, lookup, block_budget_us));
            Trial { point, stops }
        })
        .collect();
    let batch = Batch {
        copies,
        block_budget_us,
        seed,
        trials,
    };
    serde_json::to_writer(file, &batch).unwrap();
    batch.validate();
}

impl Batch {
    fn check_budget(&self, feedback: &Option<Feedback>, lookup: bool, longest: u64, blocks: u64) {
        let Some(us) = self.block_budget_us.filter(|_| lookup) else {
            assert!(feedback.is_none());
            return;
        };
        let state = feedback.as_ref().unwrap();
        assert_eq!(longest > us, state.overruns > 0);
        assert!(u64::from(state.overruns) <= blocks);
        assert!(matches!(
            (state.overruns, state.proposal_limit),
            (0, 4) | (1, 2 | 0) | (2, 0)
        ));
    }

    fn validate(&self) {
        assert_eq!(self.copies.pairs.len(), PASSAGES.len());
        for (i, [a, b]) in self.copies.pairs.iter().enumerate() {
            let (ordinary, lookup) = if order(self.seed, i)[0] {
                (b, a)
            } else {
                (a, b)
            };
            self.check_budget(
                &ordinary.feedback,
                false,
                ordinary.max_block_us,
                ordinary.blocks,
            );
            self.check_budget(&lookup.feedback, true, lookup.max_block_us, lookup.blocks);
            ordinary.validate(CAP, false);
            lookup.validate(CAP, true);
            assert_eq!(ordinary.batches, lookup.batches);
            assert_eq!(ordinary.text, PASSAGES[i]);
            assert_eq!(ordinary.text, lookup.text);
            assert_eq!(ordinary.tokens, lookup.tokens);
            assert!(!ordinary.length && !lookup.length);
            assert_eq!(ordinary.decodes, lookup.decodes + lookup.accepted);
            assert!(lookup.accepted > 0);
        }
        assert_eq!(self.trials.len(), PAIR_COUNT + 1);
        let mut first = [[0; 2]; PASSAGES.len()];
        let mut cancelled = [0; 2];
        for (i, (trial, point)) in self.trials.iter().zip(points(self.seed)).enumerate() {
            assert_eq!(trial.point, point);
            if i > 0 {
                first[point.passage][usize::from(trial.stops[0].lookup)] += 1;
            }
            for (j, row) in trial.stops.iter().enumerate() {
                assert_eq!(row.lookup, order(self.seed, i)[j]);
                self.check_budget(&row.feedback, row.lookup, row.max_block_us, row.blocks);
                assert!(!row.seen.is_empty() && row.partial.starts_with(&row.seen));
                assert!(PASSAGES[point.passage].starts_with(&row.partial));
                assert!(row.cancel_us <= row.terminal_us && row.terminal_us <= row.barrier_us);
                assert!(row.release_us.is_none_or(|us| us <= row.barrier_us));
                if row.cancelled {
                    cancelled[usize::from(row.lookup)] += usize::from(i > 0);
                    assert!(row.release_us.is_some() && !row.reset && !row.spare);
                } else {
                    assert_eq!(row.partial, PASSAGES[point.passage]);
                    assert!(row.reset && row.spare);
                }
                assert!(row.max_sample_us > 0 && row.max_decode_us > 0);
                if row.lookup {
                    assert!(row.blocks > 0 && row.accepted > 0 && row.max_block_us > 0);
                    assert!(row.accepted <= 4 * row.blocks);
                } else {
                    assert_eq!((row.blocks, row.accepted, row.max_block_us), (0, 0, 0));
                }
            }
        }
        assert_eq!(first, [[2, 2]; PASSAGES.len()]);
        assert!(
            cancelled.iter().all(|&n| n > 0),
            "no timed cancellation in one arm"
        );
    }
}

#[test]
fn replay_paired_stops() {
    let pins: serde_json::Value =
        serde_json::from_str(include_str!("../../benches/fixtures/embedded/models.json")).unwrap();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("benches/results/embedded/lookup/stops");
    for (name, model) in [("qwen", "qwen3-0.6b"), ("llama", "llama-3.2-3b-instruct")] {
        for (series, runs, budget) in [
            ("initial", 1..=3, None),
            ("recheck", 4..=4, None),
            ("standard", 5..=7, None),
            ("limited", 5..=7, Some(16_000)),
            ("fixed", 5..=7, None),
        ] {
            let launches = runs
                .map(|i| {
                    let path = if i < 5 {
                        root.join(format!("{name}-{i}.json"))
                    } else {
                        root.join(format!("budget/{name}-{series}-{i}.json"))
                    };
                    let batch: Batch = serde_json::from_reader(File::open(path).unwrap()).unwrap();
                    let capture = &batch.copies;
                    assert_eq!(capture.model, model);
                    assert_eq!(pins[model]["sha256"], capture.sha256);
                    assert_eq!(capture.native, "8642541b255bfb5dc39cd351a178be09013a55d6");
                    assert!(
                        capture.device.contains("MTL") && capture.device.contains("Apple M4 Pro")
                    );
                    assert_eq!(batch.seed, 7829 + i);
                    assert_eq!(batch.block_budget_us, budget);
                    batch.validate();
                    if series == "fixed" {
                        for row in capture.pairs.iter().flatten() {
                            assert!(row.verified <= 2 * row.blocks);
                        }
                        for row in batch.trials.iter().flat_map(|trial| &trial.stops) {
                            assert!(row.accepted <= 2 * row.blocks);
                        }
                    }
                    let mut savings = batch
                        .copies
                        .pairs
                        .iter()
                        .map(|[a, b]| {
                            let (ordinary, lookup) = if a.lookup { (b, a) } else { (a, b) };
                            100.0 * (1.0 - lookup.complete_us as f64 / ordinary.complete_us as f64)
                        })
                        .collect::<Vec<_>>();
                    savings.sort_by(f64::total_cmp);
                    let mid = savings.len() / 2;
                    println!(
                        "{name} {series} seed={} median paired saving={:.2}%",
                        batch.seed,
                        (savings[mid - 1] + savings[mid]) / 2.0
                    );
                    batch
                })
                .collect::<Vec<_>>();
            for lookup in [false, true] {
                let stops = launches
                    .iter()
                    .flat_map(|batch| &batch.trials[1..])
                    .flat_map(|trial| &trial.stops)
                    .filter(|s| s.lookup == lookup && s.cancelled)
                    .collect::<Vec<_>>();
                let cancelled = stops.len();
                let mut releases = stops
                    .iter()
                    .map(|s| s.release_us.unwrap())
                    .collect::<Vec<_>>();
                let mut terminals = stops.iter().map(|s| s.terminal_us).collect::<Vec<_>>();
                let p95 = |samples: &mut [u64]| {
                    samples.sort_unstable();
                    samples[(samples.len() * 95).div_ceil(100) - 1]
                };
                println!(
                    "{name} {series} lookup={lookup} cancelled={cancelled} completed={} release_p95_us={} terminal_p95_us={} release_max_us={} at_or_above_20ms={}",
                    launches.len() * PAIR_COUNT - cancelled,
                    p95(&mut releases),
                    p95(&mut terminals),
                    releases.last().unwrap(),
                    releases.iter().filter(|&&us| us >= 20_000).count()
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a pinned Metal GGUF"]
fn lookup_yields_to_a_second_generation() {
    let (model, _) = pinned(2);
    for budget_us in [None, Some(16_000)] {
        check_competing_requests(&model, budget_us);
    }
}

fn check_competing_requests(model: &Model, budget_us: Option<u64>) {
    use gen2::{Priority, planning::HostSignals};
    let rt = model.runtime();
    let deadline = Instant::now() + Duration::from_secs(30);
    let copy = |i| {
        let request = model
            .generate(prompt(i))
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(CAP)
            .start_before(deadline);
        configure(request, true, budget_us)
    };
    let peer = copy(0).priority(Priority::Background);
    let control = peer.priority_handle();
    let mut peer = peer.stream().unwrap();
    let handle = peer.canceller();
    for _ in 0..8 {
        assert!(peer.any(|e| matches!(e.unwrap(),Event::TextDelta(s) if !s.is_empty())));
    }

    let foreground = copy(1);
    let preview = foreground.explain_blocking_schedule();
    assert_eq!(preview.prompt_lookup, Some(PromptLookupPolicy::TryLookup));
    let answer = foreground.run().unwrap();
    assert_eq!(answer.text(), PASSAGES[1]);
    let report = answer.execution_report().unwrap();
    assert_eq!(report.plan.priority, Priority::Foreground);
    assert!(report.plan.has_start_deadline);
    assert!(
        handle
            .controller_timing()
            .unwrap()
            .slot_released_us
            .is_none()
    );
    assert_eq!(rt.stats().active_sessions, 1);
    let analysis = rt.explain_analyze(report.request_id).unwrap();
    assert!(analysis.controller.slot_released_us.is_some());
    assert_eq!(analysis.schedule, Some(preview));
    assert!(analysis.decode.unwrap().draft.is_none());
    assert!(!analysis.native.contains_key(&NativePhase::Draft));

    let pause = |paused| {
        let mut sample = HostSignals::at(Instant::now());
        sample.paused = paused;
        while !rt.update_host_signals(sample) {
            assert!(Instant::now() < deadline);
            thread::yield_now();
        }
    };
    pause(true);
    let probe = copy(2).run().unwrap();
    assert_eq!(probe.text(), PASSAGES[2]);
    assert!(
        handle
            .controller_timing()
            .unwrap()
            .slot_released_us
            .is_none()
    );
    control.set(Priority::Foreground);
    let done = peer.finish().unwrap();
    assert_eq!(done.text(), PASSAGES[0]);
    assert_eq!(rt.stats().active_sessions, 0);
    assert!(rt.host_state().paused);
    let id = done.execution_report().unwrap().request_id;
    let background = rt.explain_analyze(id).unwrap();
    assert_eq!(background.report.plan.priority, Priority::Background);
    let waits = background.yields.unwrap();
    assert!(waits.host_us > 0 && waits.other_turn_us > 0);
    let draft = background.decode.unwrap().draft.unwrap();
    assert!(draft.accepted > 0);
    assert_eq!(draft.lookup.is_some(), budget_us.is_some());
    pause(false);
    let normal = copy(1).run().unwrap();
    assert_eq!(normal.text(), answer.text());
    assert_eq!(rt.stats().active_sessions, 0);
    let id = normal.execution_report().unwrap().request_id;
    let draft = rt
        .explain_analyze(id)
        .unwrap()
        .decode
        .unwrap()
        .draft
        .unwrap();
    assert!(draft.accepted > 0);
    assert_eq!(draft.lookup.is_some(), budget_us.is_some());
}
