use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(not(feature = "llama-grammar-lookahead"))]
const ARMS: [&str; 2] = ["control", "terminal"];
#[cfg(feature = "llama-grammar-lookahead")]
const ARMS: [&str; 2] = ["terminal", "lookahead"];

pub(super) static CONTROL: AtomicBool = AtomicBool::new(false);

mod workload {
    use crate as gen2;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/grammar_decode.rs"
    ));
}

#[test]
#[ignore = "requires a dedicated release process with a pinned Metal GGUF"]
fn alternating_grammar_end() {
    assert!(std::env::args().any(|a| a == "--exact"));
    let schedule = (0..=204).flat_map(|trial| {
        (0..2).flat_map(move |position| {
            let long = (trial + position) % 2 == 1;
            let control_first = ((trial / 2) % 2 == 0) ^ long;
            (0..2).map(move |side| {
                let control = (side == 0) == control_first;
                CONTROL.store(control, Ordering::Relaxed);
                (trial, long, ARMS[usize::from(!control)])
            })
        })
    });
    workload::run(schedule);
    CONTROL.store(false, Ordering::Relaxed);
}
