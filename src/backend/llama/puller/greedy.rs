// llama_sampler_greedy_apply starts at token zero and replaces it only
// on strict improvement. Seeding every lane with token zero also preserves
// its special behavior when that first logit is NaN.
pub(in crate::backend::llama) fn argmax(logits: &[f32]) -> i32 {
    const LANES: usize = 16;
    let mut scores = [logits[0]; LANES];
    let mut ids = [0i32; LANES];
    let (chunks, remainder) = logits.as_chunks::<LANES>();
    let mut base = 0;
    for row in chunks {
        for i in 0..LANES {
            if row[i] > scores[i] {
                scores[i] = row[i];
                ids[i] = base + i as i32;
            }
        }
        base += LANES as i32;
    }
    let mut best = scores[0];
    let mut id = ids[0];
    for i in 1..LANES {
        if scores[i] > best || (scores[i] == best && ids[i] < id) {
            best = scores[i];
            id = ids[i];
        }
    }
    for (i, &score) in remainder.iter().enumerate() {
        if score > best {
            best = score;
            id = base + i as i32;
        }
    }
    id
}

#[test]
fn matches_llama_greedy_across_ties_nan_and_partial_rows() {
    let check = |logits: &[f32]| {
        let mut selected = 0;
        for i in 1..logits.len() {
            if logits[i] > logits[selected] {
                selected = i;
            }
        }
        assert_eq!(argmax(logits), selected as i32, "{logits:?}");
    };

    for len in 1..=65 {
        let mut logits = vec![f32::NEG_INFINITY; len];
        check(&logits);
        logits[len - 1] = 1.0;
        check(&logits);
        for i in 0..len {
            logits[i] = f32::INFINITY;
            check(&logits);
            logits[i] = f32::NAN;
            check(&logits);
            logits[i] = f32::NEG_INFINITY;
        }
    }

    let mut logits = [f32::NAN; 50];
    logits[0] = -1.0;
    for tie in [-0.0, 5.0, f32::INFINITY] {
        logits[15] = tie;
        logits[16] = tie.abs();
        logits[49] = tie;
        check(&logits);
    }
}
