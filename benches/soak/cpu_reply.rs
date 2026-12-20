use gen2::{Runtime, model::ThinkingMode, planning::Outcome};
use std::time::Instant;

fn main() {
    let runtime = Runtime::builder()
        .resident_memory_budget_mb(4096)
        .execution_history(1)
        .build()
        .unwrap();
    let model = runtime
        .load_with(std::env::var_os("PIO_TEST_MODEL").unwrap())
        .gpu_layers(0)
        .context(2048)
        .load()
        .unwrap();
    let input = format!(
        "Repeat this sequence. Respond with only the sequence.\n{}",
        ["apple"; 16].join(" ")
    );
    let expected = ["apple"; 8].join(" ");
    println!("cycle,preload_us,answer_us,total_us,prompt,completion,first_visible_us");
    for cycle in 0..=8 {
        runtime.evict(&model).unwrap();
        assert_eq!(runtime.stats().resident_models, 0);
        assert_eq!(runtime.admission_ledger().unwrap().total_mb, Some(0));
        let start = Instant::now();
        runtime.preload(&model).unwrap();
        let ready = Instant::now();
        let response = model
            .generate(input.clone())
            .greedy()
            .reasoning(ThinkingMode::Off)
            .max_tokens(8)
            .run()
            .unwrap();
        let done = Instant::now();
        assert_eq!(model.info().offload.unwrap().layers, 0);
        let r = response.execution_report().unwrap();
        assert_eq!(r.outcome, Outcome::Length);
        assert_eq!(r.completion_tokens, Some(8));
        assert_eq!(response.text(), expected);
        println!(
            "{cycle},{},{},{},{},{},{}",
            (ready - start).as_micros(),
            (done - ready).as_micros(),
            (done - start).as_micros(),
            r.prompt_tokens.unwrap(),
            r.completion_tokens.unwrap(),
            r.first_visible_us.unwrap()
        );
    }
}
