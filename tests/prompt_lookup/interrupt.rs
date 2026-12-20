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

fn stop_at(model: &Model, point: &Point, lookup: bool) -> Stop {
    let request = model
        .generate(prompt(point.passage))
        .greedy()
        .reasoning(ThinkingMode::Off)
        .max_tokens(CAP);
    let request = if lookup {
        request.prompt_lookup()
    } else {
        request
    };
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
    let (model, mut copies) = pinned();
    model
        .generate("warm")
        .greedy()
        .max_tokens(CAP)
        .prepare_context()
        .unwrap();
    for lookup in [false, true] {
        run(&model, &super::repeat("yellow", 16), 16, lookup);
    }
    for i in 0..PASSAGES.len() {
        copies
            .pairs
            .push(order(seed, i).map(|lookup| run(&model, &prompt(i), CAP, lookup)));
    }
    let trials = points(seed)
        .enumerate()
        .map(|(i, point)| {
            let stops = order(seed, i).map(|lookup| stop_at(&model, &point, lookup));
            Trial { point, stops }
        })
        .collect();
    let batch = Batch {
        copies,
        seed,
        trials,
    };
    serde_json::to_writer(file, &batch).unwrap();
    batch.validate();
}

impl Batch {
    fn validate(&self) {
        assert_eq!(self.copies.pairs.len(), PASSAGES.len());
        for (i, [a, b]) in self.copies.pairs.iter().enumerate() {
            let (ordinary, lookup) = if order(self.seed, i)[0] {
                (b, a)
            } else {
                (a, b)
            };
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
        for (i, (trial, point)) in self.trials.iter().zip(points(self.seed)).enumerate() {
            assert_eq!(trial.point, point);
            for (j, row) in trial.stops.iter().enumerate() {
                assert_eq!(row.lookup, order(self.seed, i)[j]);
                assert!(!row.seen.is_empty() && row.partial.starts_with(&row.seen));
                assert!(PASSAGES[point.passage].starts_with(&row.partial));
                assert!(row.cancel_us <= row.terminal_us && row.terminal_us <= row.barrier_us);
                assert!(row.release_us.is_none_or(|us| us <= row.barrier_us));
                if row.cancelled {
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
    }
}
