#![cfg(all(feature = "validation", feature = "backend-llamacpp"))]

#[path = "support/grammar_decode.rs"]
mod workload;

#[test]
#[ignore = "pinned Metal GGUF, GEN2_FIRST_TEXT_MODEL and fresh GEN2_GRAMMAR_OUTPUT"]
fn checked_greedy_decode() {
    workload::run((0..=34).flat_map(|trial| {
        (0..2).map(move |position| (trial, (trial + position) % 2 == 1, "standalone"))
    }));
}

#[test]
#[ignore = "pinned Metal GGUF, GEN2_FIRST_TEXT_MODEL, GEN2_CONTEXT_REUSE and fresh GEN2_GRAMMAR_OUTPUT"]
fn checked_one_shot() {
    let reuse = match std::env::var("GEN2_CONTEXT_REUSE").unwrap().as_str() {
        "0" => false,
        "1" => true,
        _ => panic!("expected 0 or 1"),
    };
    workload::measure(
        (0..=34).flat_map(|trial| {
            (0..2).map(move |position| (trial, (trial + position) % 2 == 1, "one_shot"))
        }),
        Some(reuse),
    );
}
