#![cfg(feature = "backend-llamacpp")]

use gen2::{
    FailureKind, Runtime, Session,
    model::ThinkingMode,
    planning::{Candidate, Task},
};

#[test]
#[ignore = "requires a local chat GGUF in PIO_TEST_MODEL"]
fn portable_turn() -> gen2::Result<()> {
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let runtime = |budget| {
        Runtime::builder()
            .catalog([Candidate::local("installed", &path)])
            .execution_history(1)
            .resident_memory_budget_mb(budget)
            .build()
    };
    let request = |rt: &Runtime| rt.auto().task(Task::Assistant).offline().context(2048);
    let limited = runtime(1)?;
    let error = request(&limited).load().unwrap_err();
    assert_eq!(error.failure_kind(), FailureKind::ResourceLimit);
    assert!(limited.models().is_empty());
    println!(
        "{}",
        serde_json::json!({
            "failure_kind": error.failure_kind().as_str(), "failure_code": error.code()
        })
    );

    let rt = runtime(4096)?;
    let selection = request(&rt);
    let preview = selection.explain_detailed()?;
    println!("{}", serde_json::to_string(&preview).unwrap());
    let model = selection.load()?;
    let response = model
        .turn(&mut Session::new())
        .user("List the first ten prime numbers.")
        .reasoning(ThinkingMode::Off)
        .greedy()
        .max_tokens(4)
        .stream()?
        .finish()?;
    let report = response.execution_report().unwrap();
    assert_eq!(
        report.completion_tokens,
        Some(response.usage().completion_tokens)
    );
    println!("{}", serde_json::to_string(report).unwrap());
    Ok(())
}
