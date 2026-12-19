#![cfg(feature = "backend-llamacpp")]

use gen2::{Runtime, Session, advanced::generation::GrammarSpec, output::FinishReason};

#[test]
#[ignore = "requires PIO_TEST_MODEL with native grammar and chat stop patterns"]
fn matched_stop_string_preserves_usage() {
    let runtime = Runtime::builder().execution_history(1).build().unwrap();
    let model = runtime
        .load_with(std::env::var_os("PIO_TEST_MODEL").unwrap())
        .gpu_layers(0)
        .context(2048)
        .load()
        .unwrap();
    let response = model
        .turn(&mut Session::new())
        .user("Repeat the given text.")
        .grammar(GrammarSpec::Regex(
            "Ecosystem\ncontinues!user hidden".into(),
        ))
        .unwrap()
        .max_tokens(32)
        .greedy()
        .run()
        .unwrap();

    assert_eq!(response.text(), "Ecosystem\ncontinues!");
    assert_eq!(*response.finish_reason(), FinishReason::Stop);
    assert!(response.stats.reported());
    let usage = response.usage();
    assert!(usage.prompt_tokens > 0);
    assert!(usage.completion_tokens > 0);
    let report = response.execution_report().unwrap();
    assert_eq!(report.prompt_tokens, Some(usage.prompt_tokens));
    assert_eq!(report.completion_tokens, Some(usage.completion_tokens));
}
