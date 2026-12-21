#![cfg(all(feature = "backend-llamacpp", feature = "tokio", target_os = "macos"))]

use gen2::{
    Runtime,
    model::ThinkingMode,
    planning::{
        Delivery::{Complete, Stream},
        HostSignals,
        PrefillPolicy::{Interruptible, Responsive, Throughput},
        Pressure,
    },
};
use std::time::Instant;

#[tokio::test]
#[ignore = "requires a Metal chat GGUF in PIO_TEST_MODEL"]
async fn sync_and_tokio_use_the_same_delivery_policy_on_metal() -> gen2::Result<()> {
    let rt = Runtime::builder()
        .execution_history(1)
        .include_meta(false)
        .build()?;
    let model = rt
        .load_with(std::env::var_os("PIO_TEST_MODEL").unwrap())
        .context(2048)
        .load()?;
    let offload = model.info().offload.unwrap();
    assert_eq!(offload.backend.as_deref(), Some("MTL"));
    assert!(offload.layers > 0);
    let input = format!(
        "Repeat this sequence. Respond with only the sequence.\n{}",
        ["apple"; 96].join(" ")
    );
    for (pressure, policy, complete, stream) in [
        (None, None, Throughput, Responsive),
        (None, Some(Interruptible), Interruptible, Interruptible),
        (Some(Pressure::Constrained), None, Responsive, Responsive),
    ] {
        let mut signals = HostSignals::at(Instant::now());
        signals.pressure = pressure;
        assert!(rt.update_host_signals(signals));
        for (method, delivery) in [Complete, Complete, Complete, Complete, Stream, Stream]
            .into_iter()
            .enumerate()
        {
            let mut request = model
                .generate(input.clone())
                .greedy()
                .reasoning(ThinkingMode::Off)
                .max_tokens(2);
            if let Some(policy) = policy {
                request = request.prefill_policy(policy);
            }
            let receipt = request.execution_receipt().unwrap();
            let plan = request.explain_for(delivery);
            let expected = if delivery == Complete {
                complete
            } else {
                stream
            };
            assert_eq!(plan.schedule().prefill_policy, expected);
            assert_eq!(plan.schedule().delivery, Some(delivery));
            let text = match method {
                0 => request.run()?.text(),
                1 => request.run_async().await?.text(),
                2 => request.text()?,
                3 => request.text_async().await?,
                4 => request.stream()?.finish()?.text(),
                _ => request.stream_async().await?.finish().await?.text(),
            };
            assert!(!text.is_empty());
            assert_eq!(rt.stats().active_sessions, 0);
            let actual = receipt.explain_analyze().unwrap();
            assert_eq!(actual.schedule.as_ref(), Some(plan.schedule()));
            let prefill = actual.prefill.unwrap();
            if expected == Throughput {
                assert_eq!(prefill.steps, 1);
                assert!(prefill.fallback.is_none());
            } else {
                assert!(prefill.steps > 1);
            }
        }
    }
    Ok(())
}
