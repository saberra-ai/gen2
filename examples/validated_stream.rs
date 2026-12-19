use gen2::{
    Event, RequestSchema, Runtime, Session,
    model::RequestCapabilities,
    planning::{Calibration, CalibrationScope, Candidate, Measurement, Task, TrialOutcome},
};

#[derive(serde::Deserialize, gen2::schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct Order {
    reference: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("expected a local GGUF path")?;
    let digest = std::env::args_os().nth(2);
    let candidate = if let Some(value) = &digest {
        let mut expected = [0; 32];
        hex::decode_to_slice(
            value.to_str().ok_or("expected a hex SHA-256 digest")?,
            &mut expected,
        )?;
        Candidate::verified_local("installed", path, expected)?
    } else {
        Candidate::local("installed", path)
    };
    let runtime = Runtime::builder()
        .catalog([candidate])
        .resident_memory_budget_mb(4096)
        .execution_history(2)
        .build()?;
    let request = runtime
        .auto()
        .offline()
        .task(Task::Extraction)
        .require(RequestCapabilities::REQUEST_SCHEMA | RequestCapabilities::EXACT_CONTEXT)
        .context(2048);
    let request = if digest.is_some() {
        request.expected_output_tokens(13)
    } else {
        request
    };
    eprintln!("{}", request.explain()?);
    let message = "Please send an invoice for order B-219.";
    let schema = RequestSchema::<Order>::new()?
        .string_enum_at("/properties/reference", ["A-349", "B-219", "C-700"])?;
    let mut session = Session::new();
    let mut trial = if digest.is_some() {
        Some(request.calibration_trial(CalibrationScope {
            device: "local example, single process",
            workload: "order reference v1, fresh session, greedy, 64 token limit",
        })?)
    } else {
        None
    };
    let model;
    let turn = if let Some(t) = &mut trial {
        t.turn(&mut session)?
    } else {
        model = request.load()?;
        model.turn(&mut session)
    };
    let turn = turn
        .user(format!(
            "Extract the order reference into a JSON object with field reference. {message}"
        ))
        .max_tokens(64)
        .greedy();
    let id = turn.request_id().ok_or("enable execution history")?;
    let mut stream = turn.prepare_request(&schema)?.stream()?;
    for event in stream.by_ref() {
        if let Event::TextDelta(delta) = event? {
            eprint!("{delta}");
        }
    }
    eprintln!();
    let order = stream
        .finish()
        .and_then(|answer| answer.check(|order| message.contains(&order.reference)));
    let analysis = runtime.explain_analyze(id).ok_or("analysis evicted")?;
    eprintln!("{analysis}");
    if let Some(mut trial) = trial {
        let mut table = Calibration::new(1);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            let outcome = trial.record(&mut table, order.is_ok(), None, Default::default())?;
            if outcome != TrialOutcome::Pending {
                eprintln!("Trial {outcome:?}");
                break;
            }
            if std::time::Instant::now() >= deadline {
                eprintln!("Controller release still pending");
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    } else if let Some(sample) = Measurement::validated_json(&analysis, order.is_ok(), 0, 0, None) {
        eprintln!("Turn sample {sample:?}");
    }
    println!("{}", order?.value().reference);
    Ok(())
}

#[test]
fn invoice_schema_allows_only_the_order_reference() {
    let schema = RequestSchema::<Order>::new().unwrap();
    assert_eq!(schema.as_json()["additionalProperties"], false);
    assert!(serde_json::from_str::<Order>(r#"{"reference":"B-219","amount":"50.00"}"#).is_err());
    assert_eq!(
        serde_json::from_str::<Order>(r#"{"reference":"B-219"}"#)
            .unwrap()
            .reference,
        "B-219"
    );
}
