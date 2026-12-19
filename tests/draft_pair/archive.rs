use super::*;

fn consistent(sample: &Sample) -> bool {
    let Sample {
        task,
        prompt_tokens,
        cap,
        width,
        text,
        trace: t,
    } = sample;
    if *task >= TASKS.len()
        || !matches!(width, 0 | 1 | 2 | 4)
        || *cap != TASKS[*task].1
        || *prompt_tokens != [14, 34, 48, 42, 48, 42, 37, 48][*task]
    {
        return false;
    }
    let n = t.tokens.len();
    let delivered = n + usize::from(t.ended);
    let blocks = t.block_tokens.len();
    if n == 0
        || text.is_empty()
        || delivered > *cap
        || t.ended != (n < *cap)
        || t.tokens.iter().any(|id| !(0..151936).contains(id))
        || t.first_us == 0
        || t.max_block_us == 0
        || t.verify_us == 0
        || t.first_us
            .checked_add(t.draft_us)
            .and_then(|t1| t1.checked_add(t.verify_us))
            != Some(t.complete_us)
        || t.max_block_us > t.complete_us - t.first_us
        || t.max_block_us.saturating_mul(blocks as u64) < t.complete_us - t.first_us
        || t.target_calls != blocks + 1
        || t.target_calls > delivered
        || t.accepted != delivered - t.target_calls
        || t.accepted > t.verified
        || t.draft_calls != t.verified
        || t.rewinds > blocks
        || t.block_tokens.iter().any(|k| *k == 0 || *k > width + 1)
        || t.block_tokens.iter().sum::<usize>() + 1 != delivered
    {
        return false;
    }
    if *width == 0 {
        return t.draft_calls == 0 && t.draft_us == 0 && t.rewinds == 0;
    }
    let mut remaining = cap - 1;
    let mut offered = 0;
    for count in &t.block_tokens {
        offered += (*width).min(remaining - 1);
        remaining -= count;
    }
    t.draft_us > 0
        && t.verified > 0
        && t.verified <= offered
        && t.rewinds <= t.verified - t.accepted
}

#[test]
fn replay_serial_drafts() {
    let reference = archive(1);
    for launch in 1..=3 {
        let run = archive(launch);
        assert_eq!(run.launch, launch);
        assert_eq!((run.target.as_str(), run.draft.as_str()), (TARGET, DRAFT));
        assert_eq!(run.native, "8642541b255bfb5dc39cd351a178be09013a55d6");
        assert_eq!(run.device, "Apple M4 Pro 64 GB macOS 26.3 Metal");
        assert!(run.target_load_us > 0 && run.draft_load_us > 0);
        assert_eq!(run.samples.len(), TASKS.len() * 4);
        for (task, chunk) in run.samples.as_chunks::<4>().0.iter().enumerate() {
            let base = arm(&run, task, 0);
            for (s, width) in chunk.iter().zip(order(task, launch)) {
                assert_eq!((s.task, s.width), (task, width));
                assert!(consistent(s), "task {task} width {width}");
                let first = arm(&reference, task, width);
                assert_eq!(s.trace.tokens, first.trace.tokens);
                assert_eq!(s.text, first.text);
                assert_eq!(s.trace.block_tokens, first.trace.block_tokens);
                if task == 0 {
                    assert_eq!(s.text, "blue");
                    assert!(s.trace.ended);
                } else {
                    assert!(!s.trace.ended);
                }
                if task == 1 {
                    assert_eq!(s.text, ["apple"; 16].join(" "));
                }
                let diff = match (task, width) {
                    (4 | 7, 2 | 4) => Some(61),
                    (5, 2 | 4) => Some(123),
                    _ => None,
                };
                assert_eq!(first_difference(&base.trace, &s.trace), diff);
                assert_eq!(base.text == s.text, diff.is_none());
            }
        }
        for width in [1, 2, 4] {
            let mut gains = [4, 5, 6].map(|task| {
                100.0
                    * (1.0
                        - arm(&run, task, width).trace.complete_us as f64
                            / arm(&run, task, 0).trace.complete_us as f64)
            });
            gains.sort_by(f64::total_cmp);
            eprintln!(
                "launch {launch}, width {width}, median paired saving {:.1}%",
                gains[1]
            );
            assert!(gains[1] < 10.0);
        }
    }
}

#[test]
fn missing_costs_and_impossible_delivery_are_rejected() {
    let mut run = archive(1);
    let s = run
        .samples
        .iter_mut()
        .find(|s| s.task == 4 && s.width == 2)
        .unwrap();
    assert!(consistent(s));
    s.trace.draft_us -= 1;
    assert!(!consistent(s));
    s.trace.draft_us += 1;
    s.trace.block_tokens[0] += 1;
    assert!(!consistent(s));
    s.trace.block_tokens[0] -= 1;
    s.trace.accepted += 1;
    assert!(!consistent(s));
}

#[test]
fn target_alone_repeats_the_first_changed_decisions() {
    let run = archive(1);
    let probes: Vec<Boundary> = serde_json::from_str(include_str!(
        "../../benches/results/embedded/draft-pair/boundary.json"
    ))
    .unwrap();
    assert_eq!(probes.len(), 8);
    for (task, group) in [4, 5].into_iter().zip(probes.as_chunks::<4>().0.iter()) {
        let plain = &arm(&run, task, 0).trace;
        let other = &arm(&run, task, 2).trace;
        let position = first_difference(plain, other).unwrap();
        for (probe, rows) in group.iter().zip([1, 2, 3, 5]) {
            assert_eq!(
                (probe.task, probe.position, probe.rows),
                (task, position, rows)
            );
            assert_eq!(probe.plain_id, plain.tokens[position]);
            assert_eq!(probe.other_id, other.tokens[position]);
            if rows <= 2 {
                assert_eq!(probe.sampled_id, probe.plain_id);
                assert!(probe.plain_score > probe.other_score);
            } else {
                assert_eq!(probe.sampled_id, probe.other_id);
                assert!(probe.plain_score < probe.other_score);
            }
        }
    }
}
