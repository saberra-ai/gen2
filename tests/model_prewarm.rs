use gen2::{
    Error, Runtime,
    model::RequestCapabilities as Caps,
    planning::{HostSignals, Task},
};
use std::time::{Duration, Instant};

#[test]
fn expiry_and_background_veto_precede_catalog_work() -> gen2::Result<()> {
    let runtime = Runtime::builder().build()?;
    assert!(matches!(
        runtime.auto().prewarm_model(Instant::now()),
        Err(Error::DeadlineExceeded)
    ));
    let mut signals = HostSignals::at(Instant::now());
    signals.foreground = Some(false);
    assert!(runtime.update_host_signals(signals));
    assert!(matches!(
        runtime
            .auto()
            .prewarm_model(Instant::now() + Duration::from_secs(3)),
        Err(Error::Busy)
    ));
    assert!(runtime.models().is_empty());
    Ok(())
}

#[test]
fn explicit_task_wins_over_inferred_capabilities() -> gen2::Result<()> {
    let runtime = Runtime::builder().build()?;
    for (caps, expected) in [
        (Caps::empty(), Task::Assistant),
        (Caps::REQUEST_SCHEMA, Task::Extraction),
        (Caps::GRAMMAR | Caps::REQUIRED_TOOL, Task::Tools),
    ] {
        let request = runtime.auto().require(caps).classify();
        assert_eq!(request.explain()?.requirements.task, Some(expected));
        assert_eq!(
            request
                .task(Task::Assistant)
                .classify()
                .explain()?
                .requirements
                .task,
            Some(Task::Assistant)
        );
    }
    Ok(())
}

#[cfg(feature = "backend-llamacpp")]
#[test]
#[ignore = "requires a local GGUF"]
fn prewarm_and_foreground_share_one_loaded_model() -> gen2::Result<()> {
    let path = std::env::var_os("PIO_TEST_MODEL").unwrap();
    let runtime = Runtime::builder().build()?;
    let job = runtime
        .load_with(&path)
        .prewarm_model(Instant::now() + Duration::from_secs(60))?;
    let model = runtime.load_with(&path).load()?;
    assert_eq!(model.id(), job.wait()?.id());
    assert_eq!(runtime.models().len(), 1);
    assert!(
        !model
            .generate("Hello")
            .greedy()
            .max_tokens(16)
            .text()?
            .is_empty()
    );
    Ok(())
}
