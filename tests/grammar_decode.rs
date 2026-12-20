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
